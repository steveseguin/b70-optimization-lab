// bench_attn_prep_nopriv.cpp: Tier-1 Card-0 resource gate + cold-L2 16-round paired ABBA shootout
// for Mega-Win #58D (src/attn_prep_nopriv.hpp — Zero-Private-Stack ApoDcNoPrivK & ApoRtNoPrivK<8, DO_BIAS>).
//
// Stages:
//   1. Fail-hard 0 B private & 0 B spill gate on ALL 3 candidate kernels:
//        ApoDcNoPrivK, ApoRtNoPrivK<8, true>, ApoRtNoPrivK<8, false> (+ incumbent readout).
//   2. Fail-closed live Sysman free VRAM preflight covering rotating multi-bank 48-layer pools + 36 MiB L2 flush + 256 MiB.
//   3. Pre-timing untimed 0-ULP verification on BOTH Dc (short) and Rt (long) checking ALL outputs + canary guards.
//   4. 16-round 4-half cold-L2 (36 MiB L2 flush before EVERY timed half + rotating banks) paired ABBA timing
//      48-launch Inkling-2 schedules across M in {2, 4, 8}:
//        * 1xB70 (HKV=8, NH=24): 48 Dc @ short (tab_live=256) AND 48 Rt @ long (tab_live=1024)
//        * TP=2  (8 full HKV=4, NH=12 + 40 SWA HKV=8, NH=24): 48 Dc @ short AND 40 Rt + 8 Dc @ long
//        * TP=4  (8 full HKV=2, NH=6  + 40 SWA HKV=8, NH=24): 48 Dc @ short AND 40 Rt + 8 Dc @ long
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/attn_prep_opt.hpp"
#include "../src/attn_prep_nopriv.hpp"

using namespace ink;
namespace ap = ink::aponp;

namespace {

constexpr int NLAYERS = 48;
constexpr int MAX_M = 8;
constexpr int MAX_NH = 24;
constexpr int MAX_NKVH = 8;
constexpr int EXT = 1024;
constexpr int VLD = 1024;
constexpr size_t GUARD_F32 = 32u;
constexpr size_t GUARD_F16 = 64u;
constexpr uint32_t POISON_A_32 = 0x41234567u;
constexpr uint32_t POISON_B_32 = 0x41765432u;
constexpr uint16_t POISON_A_16 = 0x4234u;
constexpr uint16_t POISON_B_16 = 0x4567u;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

int parse_env_int_strict(const char *name, int def, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (v == nullptr) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < static_cast<long>(min_v) || x > static_cast<long>(max_v)) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "' (expected integer in [" +
                                    std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
    }
    return static_cast<int>(x);
}

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct L2FlushK {
    uint32_t *buf;
    size_t n;
    uint32_t salt;
    void operator()(sycl::id<1> idx) const {
        const size_t i = idx[0];
        if (i < n) buf[i] = buf[i] ^ salt;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, uint32_t salt, bool *skip_free) {
    wait_event_checked(q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}), skip_free);
}

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

void fill_dev_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dst), bits, n), skip_free);
}

template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_spill(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("[resource] %-42s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-42s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-42s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// Inkling-2 physical layer layout: 8 full-attention apps (every 6th app: 5, 11, 17, 23, 29, 35, 41, 47) + 40 SWA apps.
bool is_full_app(int il) noexcept { return (il % 6) == 5; }

struct BankPool {
    // Packed contiguous per-bank arrays sliced across 48 layers (minimizes allocation count while preserving per-layer addresses)
    DevBuf<float> tau;        // [NLAYERS][MAX_M]
    DevBuf<float> Q;          // [NLAYERS][MAX_M * MAX_NH * 128]
    DevBuf<float> q_clip;     // [NLAYERS][MAX_NH * 128]
    DevBuf<float> Kr, Vr;     // [NLAYERS][MAX_M * MAX_NKVH * 128]
    DevBuf<float> dynK, dynV; // [NLAYERS][MAX_M * MAX_NKVH * 4]
    DevBuf<float> k_conv, v_conv; // [NLAYERS][MAX_NKVH * 128 * 4]
    DevBuf<float> st_in, st_out;  // [NLAYERS][2 * MAX_NKVH * 128 * 3]
    DevBuf<uint16_t> Kc, Vc;  // [NLAYERS][VLD * MAX_NKVH * 128]
    DevBuf<float> R, Rc;      // [NLAYERS][MAX_M * MAX_NH * 16]
    DevBuf<float> rel_clip;   // [NLAYERS][MAX_NH * 16]
    DevBuf<float> rel_bias;   // [NLAYERS][EXT * 16]
    DevBuf<float> tab;        // [NLAYERS][MAX_M * MAX_NH * EXT]
};

constexpr size_t Q_STRIDE = static_cast<size_t>(MAX_M) * MAX_NH * ap::WG;
constexpr size_t QCLIP_STRIDE = static_cast<size_t>(MAX_NH) * ap::WG;
constexpr size_t KV_STRIDE = static_cast<size_t>(MAX_M) * MAX_NKVH * ap::WG;
constexpr size_t DYN_STRIDE = static_cast<size_t>(MAX_M) * MAX_NKVH * 4u;
constexpr size_t CONV_STRIDE = static_cast<size_t>(MAX_NKVH) * ap::WG * 4u;
constexpr size_t ST_STRIDE = 2u * static_cast<size_t>(MAX_NKVH) * ap::WG * 3u;
constexpr size_t CACHE_STRIDE = static_cast<size_t>(VLD) * MAX_NKVH * ap::WG;
constexpr size_t R_STRIDE = static_cast<size_t>(MAX_M) * MAX_NH * ap::LN;
constexpr size_t RCLIP_STRIDE = static_cast<size_t>(MAX_NH) * ap::LN;
constexpr size_t RBIAS_STRIDE = static_cast<size_t>(EXT) * ap::LN;
constexpr size_t TAB_STRIDE = static_cast<size_t>(MAX_M) * MAX_NH * EXT;

void sanity_check_both_modes(Device &d, bool *skip_free) {
    check_not_poisoned(skip_free);
    constexpr int M = 8, NH = 24, NKVH = 8, KD = NKVH * ap::WG, POS0 = 16;
    const size_t q_el = static_cast<size_t>(M) * NH * ap::WG;
    const size_t kv_el = static_cast<size_t>(M) * KD;
    const size_t st_el = 2u * KD * 3u;
    const size_t cache_el = static_cast<size_t>(VLD) * KD;
    const size_t cache_tot = GUARD_F16 * 2u + cache_el;
    const size_t r_el = static_cast<size_t>(M) * NH * ap::LN;
    const size_t tab_el = static_cast<size_t>(M) * NH * EXT;

    for (ap::Mode mode : {ap::Mode::Dc, ap::Mode::Rt}) {
        check_not_poisoned(skip_free);
        {
            const bool full = (mode == ap::Mode::Dc);
            const int tab_live = (mode == ap::Mode::Dc) ? 256 : 1024;
            const int km = full ? 0x7fffffff : 1023;

            // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard!
            std::vector<float> htau(M, 1.0f), hQ0(q_el), hqc(NH * ap::WG), hKr(kv_el), hVr(kv_el);
            std::vector<float> hdynK(M * NKVH * 4), hdynV(M * NKVH * 4), hkc(KD * 4), hvc(KD * 4);
            std::vector<float> hstin(st_el), hR(r_el), hrc_w(NH * ap::LN), hrb(EXT * ap::LN);
            std::vector<float> hQ_r(GUARD_F32 * 2 + q_el), hQ_c(GUARD_F32 * 2 + q_el);
            std::vector<float> hst_r(GUARD_F32 * 2 + st_el), hst_c(GUARD_F32 * 2 + st_el);
            std::vector<float> hRc_r(GUARD_F32 * 2 + r_el), hRc_c(GUARD_F32 * 2 + r_el);
            std::vector<float> htab_r(GUARD_F32 * 2 + tab_el), htab_c(GUARD_F32 * 2 + tab_el);
            std::vector<uint16_t> hKc_r(cache_tot), hKc_c(cache_tot), hVc_r(cache_tot), hVc_c(cache_tot);

            Rng rng(mode == ap::Mode::Dc ? 0x58DAAAull : 0x58DBBBull);
            auto fill = [&](std::vector<float> &v, float lo, float hi) { for (float &x : v) x = rng.next_f32(lo, hi); };
            fill(hQ0, -2.0f, 2.0f); fill(hqc, 0.5f, 1.2f); fill(hKr, -2.0f, 2.0f); fill(hVr, -2.0f, 2.0f);
            fill(hdynK, -0.5f, 0.5f); fill(hdynV, -0.5f, 0.5f); fill(hkc, -0.5f, 0.5f); fill(hvc, -0.5f, 0.5f);
            fill(hstin, -1.5f, 1.5f); fill(hR, -2.0f, 2.0f); fill(hrc_w, 0.5f, 1.2f); fill(hrb, -0.8f, 0.8f);

            DevBuf<float> dtau(d.q, M, skip_free), dqc(d.q, hqc.size(), skip_free);
            DevBuf<float> dKr(d.q, kv_el, skip_free), dVr(d.q, kv_el, skip_free);
            DevBuf<float> ddynK(d.q, hdynK.size(), skip_free), ddynV(d.q, hdynV.size(), skip_free);
            DevBuf<float> dkc(d.q, hkc.size(), skip_free), dvc(d.q, hvc.size(), skip_free);
            DevBuf<float> dstin(d.q, st_el, skip_free), dR(d.q, r_el, skip_free);
            DevBuf<float> drcw(d.q, hrc_w.size(), skip_free), drb(d.q, hrb.size(), skip_free);
            DevBuf<float> dQ_r(d.q, hQ_r.size(), skip_free), dQ_c(d.q, hQ_c.size(), skip_free);
            DevBuf<float> dst_r(d.q, hst_r.size(), skip_free), dst_c(d.q, hst_c.size(), skip_free);
            DevBuf<float> dRc_r(d.q, hRc_r.size(), skip_free), dRc_c(d.q, hRc_c.size(), skip_free);
            DevBuf<float> dtab_r(d.q, htab_r.size(), skip_free), dtab_c(d.q, htab_c.size(), skip_free);
            DevBuf<uint16_t> dKc_r(d.q, cache_tot, skip_free), dKc_c(d.q, cache_tot, skip_free);
            DevBuf<uint16_t> dVc_r(d.q, cache_tot, skip_free), dVc_c(d.q, cache_tot, skip_free);
            QueueDrainGuard qg{d.q, skip_free};

            upload_sync(d.q, dtau.data(), htau.data(), M, skip_free);
            upload_sync(d.q, dqc.data(), hqc.data(), hqc.size(), skip_free);
            upload_sync(d.q, dKr.data(), hKr.data(), kv_el, skip_free);
            upload_sync(d.q, dVr.data(), hVr.data(), kv_el, skip_free);
            upload_sync(d.q, ddynK.data(), hdynK.data(), hdynK.size(), skip_free);
            upload_sync(d.q, ddynV.data(), hdynV.data(), hdynV.size(), skip_free);
            upload_sync(d.q, dkc.data(), hkc.data(), hkc.size(), skip_free);
            upload_sync(d.q, dvc.data(), hvc.data(), hvc.size(), skip_free);
            upload_sync(d.q, dstin.data(), hstin.data(), st_el, skip_free);
            upload_sync(d.q, dR.data(), hR.data(), r_el, skip_free);
            upload_sync(d.q, drcw.data(), hrc_w.data(), hrc_w.size(), skip_free);
            upload_sync(d.q, drb.data(), hrb.data(), hrb.size(), skip_free);

            fill_dev_f32(d.q, dQ_r.data(), hQ_r.size(), POISON_A_32, skip_free);
            fill_dev_f32(d.q, dQ_c.data(), hQ_c.size(), POISON_B_32, skip_free);
            upload_sync(d.q, dQ_r.data() + GUARD_F32, hQ0.data(), q_el, skip_free);
            upload_sync(d.q, dQ_c.data() + GUARD_F32, hQ0.data(), q_el, skip_free);
            fill_dev_f32(d.q, dst_r.data(), hst_r.size(), POISON_A_32, skip_free);
            fill_dev_f32(d.q, dst_c.data(), hst_c.size(), POISON_B_32, skip_free);
            fill_dev_f32(d.q, dRc_r.data(), hRc_r.size(), POISON_A_32, skip_free);
            fill_dev_f32(d.q, dRc_c.data(), hRc_c.size(), POISON_B_32, skip_free);
            fill_dev_f32(d.q, dtab_r.data(), htab_r.size(), POISON_A_32, skip_free);
            fill_dev_f32(d.q, dtab_c.data(), htab_c.size(), POISON_B_32, skip_free);
            // Distinct per-arm finite FP16 poisons across payload + physical leading/trailing guards
            wait_event_checked(d.q.fill<uint16_t>(dKc_r.data(), POISON_A_16, cache_tot), skip_free);
            wait_event_checked(d.q.fill<uint16_t>(dKc_c.data(), POISON_B_16, cache_tot), skip_free);
            wait_event_checked(d.q.fill<uint16_t>(dVc_r.data(), POISON_A_16, cache_tot), skip_free);
            wait_event_checked(d.q.fill<uint16_t>(dVc_c.data(), POISON_B_16, cache_tot), skip_free);

            const float kv_scale = fz::conv_scale(full);
            fz::PrepArgs pa{};
            pa.ntok = M; pa.pos0 = POS0; pa.nh = NH; pa.nkvh = NKVH; pa.hd = ap::WG; pa.nr = ap::LN;
            pa.ext = EXT; pa.q0 = 0; pa.full = full; pa.tau = full ? dtau.data() : nullptr;
            pa.Q = dQ_r.data() + GUARD_F32; pa.q_clip = dqc.data(); pa.qk_clip = 4.5f;
            pa.Kr = dKr.data(); pa.Vr = dVr.data();
            pa.dynK = full ? ddynK.data() : nullptr; pa.dynV = full ? ddynV.data() : nullptr;
            pa.k_conv = dkc.data(); pa.v_conv = dvc.data();
            pa.st_in = dstin.data(); pa.st_out = dst_r.data() + GUARD_F32;
            pa.Kc = reinterpret_cast<sycl::half *>(dKc_r.data() + GUARD_F16);
            pa.Vc = reinterpret_cast<sycl::half *>(dVc_r.data() + GUARD_F16);
            pa.vld = VLD; pa.km = km; pa.eps = 1e-6f; pa.kv_scale = kv_scale;
            pa.R = dR.data(); pa.Rc = dRc_r.data() + GUARD_F32;
            pa.rel_clip = drcw.data(); pa.rel_clip_thr = 2.5f;
            pa.rel_bias = drb.data(); pa.tab = dtab_r.data() + GUARD_F32; pa.tab_live = tab_live;

            if (mode == ap::Mode::Dc) wait_event_checked(apo::attn_prep_dc(d.q, pa, 8), skip_free);
            else wait_event_checked(apo::attn_prep_tiles<8, false>(d.q, pa, 2, true), skip_free);

            ap::Spec sp{};
            sp.mode = mode; sp.D = 8; sp.TR = 8; sp.S = 2; sp.bias_first = true;
            sp.ntok = M; sp.pos0 = POS0; sp.nh = NH; sp.nkvh = NKVH; sp.hd = ap::WG; sp.nr = ap::LN;
            sp.ext = EXT; sp.q0 = 0; sp.tab_live = tab_live; sp.vld = VLD; sp.km = km; sp.full = full;
            sp.qk_clip = 4.5f; sp.eps = 1e-6f; sp.kv_scale = kv_scale; sp.rel_clip_thr = 2.5f;
            sp.tau = full ? dtau.data() : nullptr; sp.tau_cap = full ? M : 0u;
            sp.Q = dQ_c.data() + GUARD_F32; sp.q_cap = q_el;
            sp.q_clip = dqc.data(); sp.q_clip_cap = hqc.size();
            sp.Kr = dKr.data(); sp.kr_cap = kv_el;
            sp.Vr = dVr.data(); sp.vr_cap = kv_el;
            sp.dynK = full ? ddynK.data() : nullptr; sp.dynk_cap = full ? hdynK.size() : 0u;
            sp.dynV = full ? ddynV.data() : nullptr; sp.dynv_cap = full ? hdynV.size() : 0u;
            sp.k_conv = dkc.data(); sp.k_conv_cap = hkc.size();
            sp.v_conv = dvc.data(); sp.v_conv_cap = hvc.size();
            sp.st_in = dstin.data(); sp.st_in_cap = st_el;
            sp.st_out = dst_c.data() + GUARD_F32; sp.st_out_cap = st_el;
            sp.Kc = dKc_c.data() + GUARD_F16; sp.kc_cap = cache_el;
            sp.Vc = dVc_c.data() + GUARD_F16; sp.vc_cap = cache_el;
            sp.R = dR.data(); sp.r_cap = r_el;
            sp.Rc = dRc_c.data() + GUARD_F32; sp.rc_cap = r_el;
            sp.rel_clip = drcw.data(); sp.rel_clip_cap = hrc_w.size();
            sp.rel_bias = drb.data(); sp.rel_bias_cap = hrb.size();
            sp.tab = dtab_c.data() + GUARD_F32; sp.tab_cap = tab_el;
            const ap::Plan pl = ap::Plan::make(sp);
            wait_event_checked(ap::launch(d.q, pl), skip_free);

            download_sync(d.q, hQ_r.data(), dQ_r.data(), hQ_r.size(), skip_free);
            download_sync(d.q, hQ_c.data(), dQ_c.data(), hQ_c.size(), skip_free);
            download_sync(d.q, hst_r.data(), dst_r.data(), hst_r.size(), skip_free);
            download_sync(d.q, hst_c.data(), dst_c.data(), hst_c.size(), skip_free);
            download_sync(d.q, hRc_r.data(), dRc_r.data(), hRc_r.size(), skip_free);
            download_sync(d.q, hRc_c.data(), dRc_c.data(), hRc_c.size(), skip_free);
            download_sync(d.q, htab_r.data(), dtab_r.data(), htab_r.size(), skip_free);
            download_sync(d.q, htab_c.data(), dtab_c.data(), htab_c.size(), skip_free);
            download_sync(d.q, hKc_r.data(), dKc_r.data(), cache_tot, skip_free);
            download_sync(d.q, hKc_c.data(), dKc_c.data(), cache_tot, skip_free);
            download_sync(d.q, hVc_r.data(), dVc_r.data(), cache_tot, skip_free);
            download_sync(d.q, hVc_c.data(), dVc_c.data(), cache_tot, skip_free);

            auto eq_f32 = [&](const char *tag, const std::vector<float> &a, const std::vector<float> &b, size_t n) {
                for (size_t g = 0; g < GUARD_F32; ++g) {
                    if (fbits(a[g]) != POISON_A_32 || fbits(a[GUARD_F32 + n + g]) != POISON_A_32 ||
                        fbits(b[g]) != POISON_B_32 || fbits(b[GUARD_F32 + n + g]) != POISON_B_32) {
                        throw std::runtime_error(std::string("sanity guard fail: ") + tag);
                    }
                }
                for (size_t i = 0; i < n; ++i) {
                    if (fbits(a[GUARD_F32 + i]) != fbits(b[GUARD_F32 + i])) {
                        throw std::runtime_error(std::string("sanity 0-ULP fail: ") + tag);
                    }
                }
            };
            eq_f32("Q", hQ_r, hQ_c, q_el);
            eq_f32("st_out", hst_r, hst_c, st_el);
            eq_f32("Rc", hRc_r, hRc_c, r_el);
            for (size_t g = 0; g < GUARD_F32; ++g) {
                if (fbits(htab_r[g]) != POISON_A_32 || fbits(htab_r[GUARD_F32 + tab_el + g]) != POISON_A_32 ||
                    fbits(htab_c[g]) != POISON_B_32 || fbits(htab_c[GUARD_F32 + tab_el + g]) != POISON_B_32) {
                    throw std::runtime_error("sanity guard fail: tab");
                }
            }
            for (int row = 0; row < M * NH; ++row) {
                for (int col = 0; col < EXT; ++col) {
                    const size_t idx = GUARD_F32 + static_cast<size_t>(row) * EXT + col;
                    if (col < tab_live) {
                        if (fbits(htab_r[idx]) != fbits(htab_c[idx])) throw std::runtime_error("sanity tab active 0-ULP fail");
                    } else {
                        if (fbits(htab_r[idx]) != POISON_A_32 || fbits(htab_c[idx]) != POISON_B_32) {
                            throw std::runtime_error("sanity tab tail clobber");
                        }
                    }
                }
            }

            // Verify Kc & Vc physical guards, active-slot 0-ULP match, and untouched-slot per-arm poisons
            std::vector<uint8_t> kc_mask(cache_el, 0u), vc_mask(cache_el, 0u);
            for (int t = 0; t < M; ++t) {
                const int slot = (POS0 + t) & km;
                for (int ch = 0; ch < KD; ++ch) {
                    kc_mask[static_cast<size_t>(slot) * KD + ch] = 1u;
                    vc_mask[static_cast<size_t>(ch) * VLD + slot] = 1u;
                }
            }
            auto check_u16 = [&](const char *tag, const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                                 const std::vector<uint8_t> &mask) {
                for (size_t g = 0; g < GUARD_F16; ++g) {
                    if (a[g] != POISON_A_16 || a[GUARD_F16 + cache_el + g] != POISON_A_16 ||
                        b[g] != POISON_B_16 || b[GUARD_F16 + cache_el + g] != POISON_B_16) {
                        throw std::runtime_error(std::string("sanity f16 guard fail: ") + tag);
                    }
                }
                for (size_t i = 0; i < cache_el; ++i) {
                    const uint16_t va = a[GUARD_F16 + i], vb = b[GUARD_F16 + i];
                    if (mask[i]) {
                        if (va != vb) throw std::runtime_error(std::string("sanity f16 active 0-ULP fail: ") + tag);
                    } else {
                        if (va != POISON_A_16 || vb != POISON_B_16) {
                            throw std::runtime_error(std::string("sanity f16 untouched clobber: ") + tag);
                        }
                    }
                }
            };
            check_u16("Kc", hKc_r, hKc_c, kc_mask);
            check_u16("Vc", hVc_r, hVc_c, vc_mask);
        }
        // Fail fast if QueueDrainGuard / DevBuf::reset() tripped skip_free during scope unwind!
        check_not_poisoned(skip_free);
    }
    std::printf("[sanity] Dc (full, short=256) & Rt (swa, long=1024) 0-ULP + active/untouched guards PASS\n");
}

} // namespace

int main() {
    bool skip_free = false;
    int rc = 1;
    try {
        const int rounds = parse_env_int_strict("APONP_ROUNDS", 16, 1, 64);
        const int nbanks = parse_env_int_strict("APONP_BANKS", 4, 1, 16);

        Device d(0);
        const bool unbalanced_banks = (rounds % nbanks) != 0;
        std::printf("=== bench_attn_prep_nopriv (#58D) on %s (rounds=%d, banks=%d)%s%s ===\n",
                    d.name().c_str(), rounds, nbanks,
                    rounds < 16 ? " [shortened]" : "",
                    unbalanced_banks ? " [unbalanced-banks]" : "");

        // Stage 1: Fail-hard 0 B private & 0 B spill gate on ALL 3 candidate kernels
        (void)query_kernel_spill<apo::ApoDcK>(d, "incumbent apo::ApoDcK");
        (void)query_kernel_spill<apo::ApoRtK<8, false>>(d, "incumbent apo::ApoRtK<8,false>");
        const auto r_dc = query_kernel_spill<ap::ApoDcNoPrivK>(d, "candidate ApoDcNoPrivK");
        const auto r_rt_t = query_kernel_spill<ap::ApoRtNoPrivK<8, true>>(d, "candidate ApoRtNoPrivK<8,true>");
        const auto r_rt_f = query_kernel_spill<ap::ApoRtNoPrivK<8, false>>(d, "candidate ApoRtNoPrivK<8,false>");
        if (!r_dc.has_value() || r_dc->first != 0u || r_dc->second != 0u ||
            !r_rt_t.has_value() || r_rt_t->first != 0u || r_rt_t->second != 0u ||
            !r_rt_f.has_value() || r_rt_f->first != 0u || r_rt_f->second != 0u) {
            std::fprintf(stderr, "RESOURCE_GATE_FAIL: ALL 3 candidate kernels require 0 B private and 0 B spill\n");
            return 1;
        }

        // Stage 2: Fail-closed live Sysman free VRAM preflight
        const size_t bank_f32_el = static_cast<size_t>(NLAYERS) * (
            MAX_M + Q_STRIDE + QCLIP_STRIDE + 2u * KV_STRIDE + 2u * DYN_STRIDE +
            2u * CONV_STRIDE + 2u * ST_STRIDE + 2u * R_STRIDE + RCLIP_STRIDE + RBIAS_STRIDE + TAB_STRIDE);
        const size_t bank_f16_el = static_cast<size_t>(NLAYERS) * 2u * CACHE_STRIDE;
        const size_t bank_bytes = bank_f32_el * sizeof(float) + bank_f16_el * sizeof(uint16_t);
        const size_t qinit_bytes = static_cast<size_t>(NLAYERS) * Q_STRIDE * sizeof(float);
        const size_t need_bytes = static_cast<size_t>(nbanks) * bank_bytes + qinit_bytes + L2_FLUSH_BYTES + (256ull << 20);
        size_t free_bytes = 0;
        if (!d.free_mem_opt(free_bytes) || free_bytes < need_bytes) {
            std::fprintf(stderr, "VRAM_PREFLIGHT_FAIL: free=%.1f MiB need=%.1f MiB\n",
                         static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(need_bytes) / (1024.0 * 1024.0));
            return 1;
        }
        std::printf("[vram] live Sysman free=%.1f MiB >= need=%.1f MiB (%.1f MiB/bank x %d) OK\n",
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(bank_bytes) / (1024.0 * 1024.0), nbanks);

        // Stage 3: Pre-timing 0-ULP check on Dc & Rt
        sanity_check_both_modes(d, &skip_free);
        check_not_poisoned(&skip_free);

        // Stage 4: Cold-L2 16-round paired ABBA across 48-launch schedules (inner cleanup scope!)
        {
            // Host seed buffers declared BEFORE DevBufs & QueueDrainGuard!
            std::vector<float> h_tau(NLAYERS * MAX_M, 1.0f);
            std::vector<float> h_Q(NLAYERS * Q_STRIDE);
            std::vector<float> h_qc(NLAYERS * QCLIP_STRIDE);
            std::vector<float> h_kv(NLAYERS * KV_STRIDE);
            std::vector<float> h_dyn(NLAYERS * DYN_STRIDE);
            std::vector<float> h_conv(NLAYERS * CONV_STRIDE);
            std::vector<float> h_st(NLAYERS * ST_STRIDE);
            std::vector<float> h_R(NLAYERS * R_STRIDE);
            std::vector<float> h_rcw(NLAYERS * RCLIP_STRIDE);
            std::vector<float> h_rb(NLAYERS * RBIAS_STRIDE);

            Rng rng(0x58D48000ull);
            auto fill_h = [&](std::vector<float> &v, float lo, float hi) {
                for (float &x : v) x = rng.next_f32(lo, hi);
            };
            fill_h(h_Q, -1.0f, 1.0f);
            fill_h(h_qc, 0.8f, 1.0f);
            fill_h(h_kv, -1.0f, 1.0f);
            fill_h(h_dyn, -0.25f, 0.25f);
            fill_h(h_conv, -0.25f, 0.25f);
            fill_h(h_st, -1.0f, 1.0f);
            fill_h(h_R, -1.0f, 1.0f);
            fill_h(h_rcw, 0.8f, 1.0f);
            fill_h(h_rb, -0.5f, 0.5f);

            std::vector<BankPool> banks(static_cast<size_t>(nbanks));
            DevBuf<float> d_Q_init(d.q, h_Q.size(), &skip_free);
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg{d.q, &skip_free};

            upload_sync(d.q, d_Q_init.data(), h_Q.data(), h_Q.size(), &skip_free);
            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0x5A5AA5A5u, L2_FLUSH_U32), &skip_free);

            for (int b = 0; b < nbanks; ++b) {
                auto &p = banks[b];
                p.tau = DevBuf<float>(d.q, h_tau.size(), &skip_free);
                p.Q = DevBuf<float>(d.q, h_Q.size(), &skip_free);
                p.q_clip = DevBuf<float>(d.q, h_qc.size(), &skip_free);
                p.Kr = DevBuf<float>(d.q, h_kv.size(), &skip_free);
                p.Vr = DevBuf<float>(d.q, h_kv.size(), &skip_free);
                p.dynK = DevBuf<float>(d.q, h_dyn.size(), &skip_free);
                p.dynV = DevBuf<float>(d.q, h_dyn.size(), &skip_free);
                p.k_conv = DevBuf<float>(d.q, h_conv.size(), &skip_free);
                p.v_conv = DevBuf<float>(d.q, h_conv.size(), &skip_free);
                p.st_in = DevBuf<float>(d.q, h_st.size(), &skip_free);
                p.st_out = DevBuf<float>(d.q, h_st.size(), &skip_free);
                p.Kc = DevBuf<uint16_t>(d.q, NLAYERS * CACHE_STRIDE, &skip_free);
                p.Vc = DevBuf<uint16_t>(d.q, NLAYERS * CACHE_STRIDE, &skip_free);
                p.R = DevBuf<float>(d.q, h_R.size(), &skip_free);
                p.Rc = DevBuf<float>(d.q, h_R.size(), &skip_free);
                p.rel_clip = DevBuf<float>(d.q, h_rcw.size(), &skip_free);
                p.rel_bias = DevBuf<float>(d.q, h_rb.size(), &skip_free);
                p.tab = DevBuf<float>(d.q, NLAYERS * TAB_STRIDE, &skip_free);

                if (b == 0) {
                    upload_sync(d.q, p.tau.data(), h_tau.data(), h_tau.size(), &skip_free);
                    upload_sync(d.q, p.Q.data(), h_Q.data(), h_Q.size(), &skip_free);
                    upload_sync(d.q, p.q_clip.data(), h_qc.data(), h_qc.size(), &skip_free);
                    upload_sync(d.q, p.Kr.data(), h_kv.data(), h_kv.size(), &skip_free);
                    upload_sync(d.q, p.Vr.data(), h_kv.data(), h_kv.size(), &skip_free);
                    upload_sync(d.q, p.dynK.data(), h_dyn.data(), h_dyn.size(), &skip_free);
                    upload_sync(d.q, p.dynV.data(), h_dyn.data(), h_dyn.size(), &skip_free);
                    upload_sync(d.q, p.k_conv.data(), h_conv.data(), h_conv.size(), &skip_free);
                    upload_sync(d.q, p.v_conv.data(), h_conv.data(), h_conv.size(), &skip_free);
                    upload_sync(d.q, p.st_in.data(), h_st.data(), h_st.size(), &skip_free);
                    upload_sync(d.q, p.R.data(), h_R.data(), h_R.size(), &skip_free);
                    upload_sync(d.q, p.rel_clip.data(), h_rcw.data(), h_rcw.size(), &skip_free);
                    upload_sync(d.q, p.rel_bias.data(), h_rb.data(), h_rb.size(), &skip_free);
                } else {
                    const auto &p0 = banks[0];
                    wait_event_checked(d.q.memcpy(p.tau.data(), p0.tau.data(), h_tau.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.Q.data(), p0.Q.data(), h_Q.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.q_clip.data(), p0.q_clip.data(), h_qc.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.Kr.data(), p0.Kr.data(), h_kv.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.Vr.data(), p0.Vr.data(), h_kv.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.dynK.data(), p0.dynK.data(), h_dyn.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.dynV.data(), p0.dynV.data(), h_dyn.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.k_conv.data(), p0.k_conv.data(), h_conv.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.v_conv.data(), p0.v_conv.data(), h_conv.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.st_in.data(), p0.st_in.data(), h_st.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.R.data(), p0.R.data(), h_R.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.rel_clip.data(), p0.rel_clip.data(), h_rcw.size() * sizeof(float)), &skip_free);
                    wait_event_checked(d.q.memcpy(p.rel_bias.data(), p0.rel_bias.data(), h_rb.size() * sizeof(float)), &skip_free);
                }
                wait_event_checked(d.q.fill<uint16_t>(p.Kc.data(), 0u, NLAYERS * CACHE_STRIDE), &skip_free);
                wait_event_checked(d.q.fill<uint16_t>(p.Vc.data(), 0u, NLAYERS * CACHE_STRIDE), &skip_free);
                fill_dev_f32(d.q, p.st_out.data(), h_st.size(), 0u, &skip_free);
                fill_dev_f32(d.q, p.Rc.data(), h_R.size(), 0u, &skip_free);
                fill_dev_f32(d.q, p.tab.data(), NLAYERS * TAB_STRIDE, 0u, &skip_free);
            }

            struct ScheduleCfg {
                const char *label;
                int M;
                int full_hkv;    // 8 (1xB70), 4 (TP=2), 2 (TP=4)
                int swa_hkv;     // 8
                int tab_live;    // 256 (short) or 1024 (long)
                bool use_rt_on_hkv8; // true: Rt on HKV=8 layers, Dc on HKV<8 layers; false: Dc on all 48
                const char *tags;    // [diag-Rt] / [emul-c0] provenance tags
            };

            const std::vector<ScheduleCfg> regimes = {
                {"1xB70 48xDc short M=2",  2, 8, 8,  256, false, ""},
                {"1xB70 48xDc short M=4",  4, 8, 8,  256, false, ""},
                {"1xB70 48xDc short M=8",  8, 8, 8,  256, false, ""},
                {"1xB70 48xRt long  M=2",  2, 8, 8, 1024, true,  " [diag-Rt]"},
                {"1xB70 48xRt long  M=4",  4, 8, 8, 1024, true,  " [diag-Rt]"},
                {"1xB70 48xRt long  M=8",  8, 8, 8, 1024, true,  ""},

                {"TP=2  48xDc short M=2",  2, 4, 8,  256, false, " [emul-c0]"},
                {"TP=2  48xDc short M=4",  4, 4, 8,  256, false, " [emul-c0]"},
                {"TP=2  48xDc short M=8",  8, 4, 8,  256, false, " [emul-c0]"},
                {"TP=2  40Rt+8Dc lg M=2",  2, 4, 8, 1024, true,  " [emul-c0][diag-Rt]"},
                {"TP=2  40Rt+8Dc lg M=4",  4, 4, 8, 1024, true,  " [emul-c0][diag-Rt]"},
                {"TP=2  40Rt+8Dc lg M=8",  8, 4, 8, 1024, true,  " [emul-c0]"},

                {"TP=4  48xDc short M=2",  2, 2, 8,  256, false, " [emul-c0]"},
                {"TP=4  48xDc short M=4",  4, 2, 8,  256, false, " [emul-c0]"},
                {"TP=4  48xDc short M=8",  8, 2, 8,  256, false, " [emul-c0]"},
                {"TP=4  40Rt+8Dc lg M=2",  2, 2, 8, 1024, true,  " [emul-c0][diag-Rt]"},
                {"TP=4  40Rt+8Dc lg M=4",  4, 2, 8, 1024, true,  " [emul-c0][diag-Rt]"},
                {"TP=4  40Rt+8Dc lg M=8",  8, 2, 8, 1024, true,  " [emul-c0]"},
            };

            uint32_t salt = 0x2468ACE1u;
            for (const auto &reg : regimes) {
                check_not_poisoned(&skip_free);
                // Pre-build 48-layer incumbent PrepArgs and candidate Plans per bank (zero host overhead inside timed region!)
                struct LayerItem {
                    bool is_rt;
                    fz::PrepArgs pa;
                    ap::Plan plan;
                };
                std::vector<std::vector<LayerItem>> sched(static_cast<size_t>(nbanks));
                for (int b = 0; b < nbanks; ++b) {
                    sched[b].reserve(NLAYERS);
                    auto &bp = banks[b];
                    for (int il = 0; il < NLAYERS; ++il) {
                        const bool full = is_full_app(il);
                        const int hkv = full ? reg.full_hkv : reg.swa_hkv;
                        const int nh = 3 * hkv;
                        const bool use_rt = reg.use_rt_on_hkv8 && (hkv >= 8);
                        const int km = full ? 0x7fffffff : 1023;
                        const float kv_scale = fz::conv_scale(full);
                        const int r_stride = (full && nh < MAX_NH) ? MAX_NH : 0;

                        fz::PrepArgs pa{};
                        pa.ntok = reg.M; pa.pos0 = 32; pa.nh = nh; pa.nkvh = hkv;
                        pa.hd = ap::WG; pa.nr = ap::LN; pa.ext = EXT; pa.q0 = 0;
                        pa.full = full; pa.tau = full ? (bp.tau.data() + static_cast<size_t>(il) * MAX_M) : nullptr;
                        pa.Q = bp.Q.data() + static_cast<size_t>(il) * Q_STRIDE;
                        pa.q_clip = bp.q_clip.data() + static_cast<size_t>(il) * QCLIP_STRIDE;
                        pa.qk_clip = 4.5f;
                        pa.Kr = bp.Kr.data() + static_cast<size_t>(il) * KV_STRIDE;
                        pa.Vr = bp.Vr.data() + static_cast<size_t>(il) * KV_STRIDE;
                        pa.dynK = full ? (bp.dynK.data() + static_cast<size_t>(il) * DYN_STRIDE) : nullptr;
                        pa.dynV = full ? (bp.dynV.data() + static_cast<size_t>(il) * DYN_STRIDE) : nullptr;
                        pa.k_conv = bp.k_conv.data() + static_cast<size_t>(il) * CONV_STRIDE;
                        pa.v_conv = bp.v_conv.data() + static_cast<size_t>(il) * CONV_STRIDE;
                        pa.st_in = bp.st_in.data() + static_cast<size_t>(il) * ST_STRIDE;
                        pa.st_out = bp.st_out.data() + static_cast<size_t>(il) * ST_STRIDE;
                        pa.Kc = reinterpret_cast<sycl::half *>(bp.Kc.data() + static_cast<size_t>(il) * CACHE_STRIDE);
                        pa.Vc = reinterpret_cast<sycl::half *>(bp.Vc.data() + static_cast<size_t>(il) * CACHE_STRIDE);
                        pa.vld = VLD; pa.km = km; pa.eps = 1e-6f; pa.kv_scale = kv_scale;
                        pa.R = bp.R.data() + static_cast<size_t>(il) * R_STRIDE;
                        pa.Rc = bp.Rc.data() + static_cast<size_t>(il) * R_STRIDE;
                        pa.rel_clip = bp.rel_clip.data() + static_cast<size_t>(il) * RCLIP_STRIDE;
                        pa.rel_clip_thr = 2.5f;
                        pa.rel_bias = bp.rel_bias.data() + static_cast<size_t>(il) * RBIAS_STRIDE;
                        pa.tab = bp.tab.data() + static_cast<size_t>(il) * TAB_STRIDE;
                        pa.tab_live = reg.tab_live;
                        pa.r_head_off = 0; pa.r_head_stride = r_stride;

                        ap::Spec sp{};
                        sp.mode = use_rt ? ap::Mode::Rt : ap::Mode::Dc;
                        sp.D = 8; sp.TR = 8; sp.S = 2; sp.bias_first = true;
                        sp.ntok = reg.M; sp.pos0 = 32; sp.nh = nh; sp.nkvh = hkv;
                        sp.hd = ap::WG; sp.nr = ap::LN; sp.ext = EXT; sp.q0 = 0;
                        sp.tab_live = reg.tab_live; sp.vld = VLD; sp.km = km; sp.full = full;
                        sp.r_head_off = 0; sp.r_head_stride = r_stride;
                        sp.qk_clip = 4.5f; sp.eps = 1e-6f; sp.kv_scale = kv_scale; sp.rel_clip_thr = 2.5f;
                        sp.tau = pa.tau; sp.tau_cap = full ? MAX_M : 0u;
                        sp.Q = pa.Q; sp.q_cap = Q_STRIDE;
                        sp.q_clip = pa.q_clip; sp.q_clip_cap = QCLIP_STRIDE;
                        sp.Kr = pa.Kr; sp.kr_cap = KV_STRIDE;
                        sp.Vr = pa.Vr; sp.vr_cap = KV_STRIDE;
                        sp.dynK = pa.dynK; sp.dynk_cap = full ? DYN_STRIDE : 0u;
                        sp.dynV = pa.dynV; sp.dynv_cap = full ? DYN_STRIDE : 0u;
                        sp.k_conv = pa.k_conv; sp.k_conv_cap = CONV_STRIDE;
                        sp.v_conv = pa.v_conv; sp.v_conv_cap = CONV_STRIDE;
                        sp.st_in = pa.st_in; sp.st_in_cap = ST_STRIDE;
                        sp.st_out = pa.st_out; sp.st_out_cap = ST_STRIDE;
                        sp.Kc = bp.Kc.data() + static_cast<size_t>(il) * CACHE_STRIDE; sp.kc_cap = CACHE_STRIDE;
                        sp.Vc = bp.Vc.data() + static_cast<size_t>(il) * CACHE_STRIDE; sp.vc_cap = CACHE_STRIDE;
                        sp.R = pa.R; sp.r_cap = R_STRIDE;
                        sp.Rc = pa.Rc; sp.rc_cap = R_STRIDE;
                        sp.rel_clip = pa.rel_clip; sp.rel_clip_cap = RCLIP_STRIDE;
                        sp.rel_bias = pa.rel_bias; sp.rel_bias_cap = RBIAS_STRIDE;
                        sp.tab = pa.tab; sp.tab_cap = TAB_STRIDE;

                        sched[b].push_back(LayerItem{use_rt, pa, ap::Plan::make(sp)});
                    }
                }

                auto run_inc = [&](int bank) -> double {
                    wait_event_checked(d.q.memcpy(banks[bank].Q.data(), d_Q_init.data(), h_Q.size() * sizeof(float)), &skip_free);
                    flush_l2(d.q, d_flush, salt++, &skip_free);
                    const double t0 = ink::now_s();
                    for (int il = 0; il < NLAYERS; ++il) {
                        const auto &it = sched[bank][il];
                        if (it.is_rt) (void)apo::attn_prep_tiles<8, false>(d.q, it.pa, 2, true);
                        else (void)apo::attn_prep_dc(d.q, it.pa, 8);
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3;
                };
                auto run_cand = [&](int bank) -> double {
                    wait_event_checked(d.q.memcpy(banks[bank].Q.data(), d_Q_init.data(), h_Q.size() * sizeof(float)), &skip_free);
                    flush_l2(d.q, d_flush, salt++, &skip_free);
                    const double t0 = ink::now_s();
                    for (int il = 0; il < NLAYERS; ++il) {
                        const auto &it = sched[bank][il];
                        if (it.is_rt) (void)ap::launch_rt_exact<8, true>(d.q, it.plan);
                        else (void)ap::launch_dc(d.q, it.plan);
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3;
                };

                // Warmup
                (void)run_inc(0);
                (void)run_cand(0);

                std::vector<double> inc_ms, cand_ms, delta_ms;
                inc_ms.reserve(static_cast<size_t>(rounds));
                cand_ms.reserve(static_cast<size_t>(rounds));
                delta_ms.reserve(static_cast<size_t>(rounds));
                int wins = 0;

                for (int r = 0; r < rounds; ++r) {
                    // Rotate starting bank across rounds so both arms sample all banks equally!
                    const int b_off = r % nbanks;
                    const int b0 = (b_off + 0) % nbanks;
                    const int b1 = (b_off + 1) % nbanks;
                    const int b2 = (b_off + 2) % nbanks;
                    const int b3 = (b_off + 3) % nbanks;
                    const double a1 = run_inc(b0);
                    const double c1 = run_cand(b1);
                    const double c2 = run_cand(b2);
                    const double a2 = run_inc(b3);
                    const double am = 0.5 * (a1 + a2);
                    const double cm = 0.5 * (c1 + c2);
                    inc_ms.push_back(am);
                    cand_ms.push_back(cm);
                    delta_ms.push_back(am - cm);
                    if (cm < am) ++wins;
                }

                const double med_inc = median_val(inc_ms);
                const double med_cand = median_val(cand_ms);
                const double med_delta = median_val(delta_ms);
                const double saved_pct = (med_inc > 0.0) ? (100.0 * med_delta / med_inc) : 0.0;
                const double speedup_x = (med_cand > 0.0) ? (med_inc / med_cand) : 0.0;
                std::printf("[ABBA] %-24s Incumbent=%6.3f ms  Candidate=%6.3f ms  MedDelta=%+7.4f ms  Saved=%+6.2f%%  Speedup=%.3fx  Wins=%2d/%d%s%s%s\n",
                            reg.label, med_inc, med_cand, med_delta, saved_pct, speedup_x, wins, rounds,
                            reg.tags, rounds < 16 ? " [shortened]" : "",
                            unbalanced_banks ? " [unbalanced-banks]" : "");
            }
            rc = 0;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        rc = 1;
    }
    if (skip_free) {
        std::fprintf(stderr, "FATAL: queue drain failed; non-zero exit\n");
        return 1;
    }
    return rc;
}
