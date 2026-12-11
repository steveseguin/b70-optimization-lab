// bench_ctl_out_norm_fused.cpp: Tier-1 Card-2 resource gate + cold-L2 16-round paired ABBA shootout
// for Mega-Win #60 Track D Lever #2 (src/ctl_out_norm_fused.hpp).
//
// Benchmarks faithful 24-application/step Inkling-2 chains (24 distinct layer weight/input sets per bank,
// shared scratch intermediates msg/inp/xdPe/xdPw matching live Engine::step() L2 locality, 36 MiB L2 flush
// before EVERY timed half):
//   1. DF2 Attn (nm=3, M in {5, 6, 7, 8}, mp=8):
//        Incumbent: ctl64::Rows64<PACK16> -> aip::rms_norm_pe_m (RmsPeK)          [48 launches]
//        Candidate: CtlOutNormPeTok1K                                             [24 launches]
//   2. Wide Attn (nm=3, W in {16, 32}, mp in {16, 32}):
//        Incumbent: ctl64w::Rows64WidePack16K -> rms3np::RmsNorm3NoPrivK -> xd::splite3<MP>  [72 launches]
//        Cand TOK1: CtlOutNormPeTok1K                                             [24 launches]
//        Cand TOK2: CtlOutNormPeTok2K                                             [24 launches]
//   3. Wide FFN (nm=1, W in {16, 32}, exact in-place fx):
//        Incumbent: ctl64w::Rows64WidePack16K (to ctl_y) -> ops::rms_norm (to fx) [48 launches]
//        Cand TOK1: CtlOutNormFfnTok1K (in-place fx)                              [24 launches]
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

#include "../src/attn_in_pe_only.hpp"
#include "../src/ctl_out_norm_fused.hpp"
#include "../src/ctl_out_pack64.hpp"
#include "../src/ctl_out_pack64_wide.hpp"
#include "../src/device.hpp"
#include "../src/ops.hpp"
#include "../src/rms_norm3_nopriv.hpp"
#include "../src/xmx_esimd.hpp"

using namespace ink;
namespace cn = ink::ctlnorm;
namespace r3 = ink::rms3np;

namespace {

constexpr int E = cn::ROWS; // 2304
constexpr int R = cn::COLS; // 64
constexpr int LAUNCHES = 24;
constexpr float MODEL_EPS = 1e-6f;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t XW_SLOT_U16 = 3u * 32u * 3072u; // 294,912 u16

int parse_env_int_strict(const char *name, int def, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (v == nullptr) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < static_cast<long>(min_v) || x > static_cast<long>(max_v)) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "'");
    }
    return static_cast<int>(x);
}

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) throw std::runtime_error("aborted after prior queue drain failure");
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
    uint16_t next_hi16() noexcept {
        const float f = next_f32(-0.5f, 0.5f);
        return static_cast<uint16_t>(fbits(f) >> 16);
    }
};

template <class T>
struct AlignedAlloc64 {
    using value_type = T;
    AlignedAlloc64() noexcept = default;
    template <class U> AlignedAlloc64(const AlignedAlloc64<U> &) noexcept {}
    T *allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
        const size_t raw = std::max<size_t>(1u, n * sizeof(T));
        const size_t bytes = (raw + 63u) & ~size_t(63u);
        void *p = std::aligned_alloc(64u, bytes);
        if (!p) throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) noexcept { std::free(p); }
    template <class U> bool operator==(const AlignedAlloc64<U> &) const noexcept { return true; }
};
template <class T> using AlignedVec = std::vector<T, AlignedAlloc64<T>>;

void fill_weight_pool_host(AlignedVec<uint8_t> &buf, size_t nslots, Rng &rng) {
    buf.assign(nslots * cn::F32_BYTES, 0u);
    AlignedVec<uint16_t> hi16(static_cast<size_t>(E) * R);
    for (size_t s = 0; s < nslots; ++s) {
        for (size_t i = 0; i < hi16.size(); ++i) hi16[i] = rng.next_hi16();
        uint8_t *slot = buf.data() + s * cn::F32_BYTES;
        std::memcpy(slot, hi16.data(), cn::HI16_BYTES);
        ctl64::repack_host(hi16.data(), reinterpret_cast<uint32_t *>(slot + cn::PACK_OFFSET), E, R);
    }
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
            std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-34s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *scenario,
                   int nbanks, int rounds, FInc &&run_inc, FCand &&run_cand) {
    check_not_poisoned(skip_free);
    // Warmup both arms once
    flush_l2(q, fbuf, 0x11111111u, skip_free);
    (void)run_inc(0);
    flush_l2(q, fbuf, 0x22222222u, skip_free);
    (void)run_cand(0);

    std::vector<double> va, vb, vd;
    va.reserve(static_cast<size_t>(rounds));
    vb.reserve(static_cast<size_t>(rounds));
    vd.reserve(static_cast<size_t>(rounds));
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const size_t b0 = static_cast<size_t>(2 * r) % static_cast<size_t>(nbanks);
        const size_t b1 = static_cast<size_t>(2 * r + 1) % static_cast<size_t>(nbanks);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 1), skip_free);
        const double a1 = run_inc(b0);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 2), skip_free);
        const double b1t = run_cand(b0);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 3), skip_free);
        const double b2t = run_cand(b1);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 4), skip_free);
        const double a2 = run_inc(b1);
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1t + b2t);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va); // us / 24 calls
    const double med_b = median_val(vb); // us / 24 calls
    const double med_d = median_val(vd); // +us = faster
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0;
    std::printf("%-38s | %2dx | %7.1f us | %7.1f us | %+7.1f us (%+5.1f%%) | %2d/%-2d\n",
                scenario, nbanks, med_a, med_b, med_d, pct, wins, rounds);
}

// Shared multi-bank 24-layer pool for Attention (nm=3) and FFN (nm=1)
struct AttnPool {
    size_t nslots = 0;
    int max_tok = 32;
    std::array<DevBuf<uint8_t>, 3> pg, pf;
    std::array<DevBuf<float>, 3> px, pcur, pmsg, pw;
    // Scratch buffers reused per layer (faithful to live Engine::step() L2 locality)
    std::array<DevBuf<float>, 3> s_ctl_y, s_inp;
    DevBuf<uint16_t> s_pe_inc, s_pe_cand;
    DevBuf<float> s_ffn_y_inc, s_ffn_y_cand;
};

AttnPool make_pool(Device &d, int nbanks, int max_tok, bool *skip_free) {
    AttnPool pool;
    pool.nslots = static_cast<size_t>(nbanks) * LAUNCHES;
    pool.max_tok = max_tok;
    const size_t x_el = static_cast<size_t>(max_tok) * R;
    const size_t vec_el = static_cast<size_t>(max_tok) * E;

    Rng rng(0x60EB00u);
    AlignedVec<uint8_t> hslot;
    std::vector<float> hx(pool.nslots * x_el), hv(pool.nslots * vec_el), hw(pool.nslots * E);

    for (int k = 0; k < 3; ++k) {
        pool.pg[k] = DevBuf<uint8_t>(d.q, pool.nslots * cn::F32_BYTES, skip_free);
        pool.pf[k] = DevBuf<uint8_t>(d.q, pool.nslots * cn::F32_BYTES, skip_free);
        pool.px[k] = DevBuf<float>(d.q, pool.nslots * x_el, skip_free);
        pool.pcur[k] = DevBuf<float>(d.q, pool.nslots * vec_el, skip_free);
        pool.pmsg[k] = DevBuf<float>(d.q, pool.nslots * vec_el, skip_free);
        pool.pw[k] = DevBuf<float>(d.q, pool.nslots * E, skip_free);
        pool.s_ctl_y[k] = DevBuf<float>(d.q, vec_el, skip_free);
        pool.s_inp[k] = DevBuf<float>(d.q, vec_el, skip_free);
    }
    pool.s_pe_inc = DevBuf<uint16_t>(d.q, 3u * XW_SLOT_U16, skip_free);
    pool.s_pe_cand = DevBuf<uint16_t>(d.q, 3u * XW_SLOT_U16, skip_free);
    pool.s_ffn_y_inc = DevBuf<float>(d.q, vec_el, skip_free);
    pool.s_ffn_y_cand = DevBuf<float>(d.q, vec_el, skip_free);

    for (int k = 0; k < 3; ++k) {
        fill_weight_pool_host(hslot, pool.nslots, rng);
        upload_sync(d.q, pool.pg[k].data(), hslot.data(), hslot.size(), skip_free);
        fill_weight_pool_host(hslot, pool.nslots, rng);
        upload_sync(d.q, pool.pf[k].data(), hslot.data(), hslot.size(), skip_free);

        for (float &v : hx) v = rng.next_f32(-1.5f, 1.5f);
        upload_sync(d.q, pool.px[k].data(), hx.data(), hx.size(), skip_free);
        for (float &v : hv) v = rng.next_f32(-2.0f, 2.0f);
        upload_sync(d.q, pool.pcur[k].data(), hv.data(), hv.size(), skip_free);
        for (float &v : hv) v = rng.next_f32(-2.0f, 2.0f);
        upload_sync(d.q, pool.pmsg[k].data(), hv.data(), hv.size(), skip_free);
        for (float &v : hw) v = rng.next_f32(0.5f, 1.5f);
        upload_sync(d.q, pool.pw[k].data(), hw.data(), hw.size(), skip_free);
    }
    return pool;
}

void sanity_check_pool(Device &d, AttnPool &pool, bool *skip_free) {
    const size_t x_el_max = static_cast<size_t>(pool.max_tok) * R;
    const size_t vec_el_max = static_cast<size_t>(pool.max_tok) * E;
    (void)x_el_max; (void)vec_el_max;

    // 1. DF2 Attn M=8 (slot 0)
    {
        const int M = 8, mp = 8;
        const size_t vec_f = static_cast<size_t>(M) * E;
        const size_t x_f = static_cast<size_t>(M) * R;
        const size_t pe_u16 = cn::pe_span_u16(mp);

        ctl64::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = M; jb.wg = ctl64::WG_DEFAULT;
        for (int k = 0; k < 3; ++k)
            jb.m[k] = {pool.pg[k].data(), pool.pf[k].data(), pool.px[k].data(), R,
                       CtlOp{pool.pcur[k].data(), pool.pmsg[k].data(), pool.s_ctl_y[k].data(), E}};
        wait_event_checked(ctl64::run(d.q, ctl64::make_plan(jb, ctl64::CTL64_PACK16)), skip_free);

        aip::NormDesc nd{};
        nd.nj = 3; nd.m = M; nd.mp = mp; nd.cols = E; nd.eps = MODEL_EPS;
        for (int k = 0; k < 3; ++k)
            nd.j[k] = {pool.s_ctl_y[k].data(), static_cast<size_t>(E), vec_f, pool.pw[k].data(), static_cast<size_t>(E),
                       pool.s_inp[k].data(), static_cast<size_t>(E), vec_f, nullptr, 0u};
        aip::Consumer cons{};
        for (int m = 0; m < aip::NMAT; ++m) { cons.present[m] = true; cons.xe[m] = true; }
        cons.in[0] = pool.s_inp[0].data(); cons.in[1] = pool.s_inp[1].data(); cons.in[2] = pool.s_inp[2].data();
        cons.launch = true; cons.xdPe = pool.s_pe_inc.data(); cons.pe_cap = 3u * aip::XE_SLOT;
        wait_event_checked(aip::rms_norm_pe_m(d.q, aip::admit_norm(nd, cons)), skip_free);

        cn::PeSpec sp{};
        sp.nt = M; sp.mp = mp; sp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            return cn::ModPeInput{pool.pg[k].data(), cn::F32_BYTES, pool.pf[k].data(), cn::F32_BYTES,
                                  pool.px[k].data(), R, x_f, pool.pcur[k].data(), vec_f,
                                  pool.pmsg[k].data(), vec_f, pool.pw[k].data(), E,
                                  pool.s_pe_cand.data() + static_cast<size_t>(k) * aip::XE_SLOT, aip::XE_SLOT, true};
        };
        sp.m0 = mk(0); sp.m1 = mk(1); sp.m2 = mk(2);
        wait_event_checked(cn::launch_pe_tok1(d.q, cn::PlanPe::make(sp)), skip_free);

        std::vector<uint16_t> ha(3u * aip::XE_SLOT), hb(3u * aip::XE_SLOT);
        download_sync(d.q, ha.data(), pool.s_pe_inc.data(), ha.size(), skip_free);
        download_sync(d.q, hb.data(), pool.s_pe_cand.data(), hb.size(), skip_free);
        for (int k = 0; k < 3; ++k)
            for (size_t i = 0; i < pe_u16; ++i)
                if (ha[static_cast<size_t>(k) * aip::XE_SLOT + i] != hb[static_cast<size_t>(k) * aip::XE_SLOT + i])
                    throw std::runtime_error("sanity_check_pool: DF2 M=8 0-ULP mismatch");
    }

    // 2. Wide Attn W=32 TOK1 & TOK2 (slot 0)
    {
        const int W = 32, mp = 32;
        const size_t vec_f = static_cast<size_t>(W) * E;
        const size_t x_f = static_cast<size_t>(W) * R;
        const size_t pe_u16 = cn::pe_span_u16(mp);

        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        for (int k = 0; k < 3; ++k) {
            jb.m[k] = {pool.pg[k].data(), pool.pf[k].data(), pool.px[k].data(), R,
                       CtlOp{pool.pcur[k].data(), pool.pmsg[k].data(), pool.s_ctl_y[k].data(), E},
                       cn::F32_BYTES, cn::F32_BYTES, x_f, vec_f, vec_f, vec_f, true};
        }
        wait_event_checked(ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)), skip_free);
        r3::Spec rsp{};
        rsp.n = E; rsp.nrows = W; rsp.eps = MODEL_EPS;
        auto mkr = [&](int k) {
            return r3::Job{pool.s_ctl_y[k].data(), vec_f, pool.s_inp[k].data(), vec_f, pool.pw[k].data(), E, E, E, nullptr, 0u};
        };
        rsp.j0 = mkr(0); rsp.j1 = mkr(1); rsp.j2 = mkr(2);
        wait_event_checked(r3::launch(d.q, r3::Plan::make(rsp)), skip_free);
        wait_event_checked(xd::splite3<32>(d.q, pool.s_inp[0].data(), pool.s_inp[1].data(), pool.s_inp[2].data(),
                                           E, W, E, pool.s_pe_inc.data(), XW_SLOT_U16), skip_free);

        cn::PeSpec sp{};
        sp.nt = W; sp.mp = mp; sp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            return cn::ModPeInput{pool.pg[k].data(), cn::F32_BYTES, pool.pf[k].data(), cn::F32_BYTES,
                                  pool.px[k].data(), R, x_f, pool.pcur[k].data(), vec_f,
                                  pool.pmsg[k].data(), vec_f, pool.pw[k].data(), E,
                                  pool.s_pe_cand.data() + static_cast<size_t>(k) * XW_SLOT_U16, XW_SLOT_U16, true};
        };
        sp.m0 = mk(0); sp.m1 = mk(1); sp.m2 = mk(2);
        const cn::PlanPe pl = cn::PlanPe::make(sp);

        std::vector<uint16_t> ha(3u * XW_SLOT_U16), hb(3u * XW_SLOT_U16);
        download_sync(d.q, ha.data(), pool.s_pe_inc.data(), ha.size(), skip_free);

        wait_event_checked(cn::launch_pe_tok1(d.q, pl), skip_free);
        download_sync(d.q, hb.data(), pool.s_pe_cand.data(), hb.size(), skip_free);
        for (int k = 0; k < 3; ++k)
            for (size_t i = 0; i < pe_u16; ++i)
                if (ha[static_cast<size_t>(k) * XW_SLOT_U16 + i] != hb[static_cast<size_t>(k) * XW_SLOT_U16 + i])
                    throw std::runtime_error("sanity_check_pool: Wide W=32 TOK1 0-ULP mismatch");

        wait_event_checked(d.q.fill<uint16_t>(pool.s_pe_cand.data(), 0x5555u, 3u * XW_SLOT_U16), skip_free);
        wait_event_checked(cn::launch_pe_tok2<3>(d.q, pl), skip_free);
        download_sync(d.q, hb.data(), pool.s_pe_cand.data(), hb.size(), skip_free);
        for (int k = 0; k < 3; ++k)
            for (size_t i = 0; i < pe_u16; ++i)
                if (ha[static_cast<size_t>(k) * XW_SLOT_U16 + i] != hb[static_cast<size_t>(k) * XW_SLOT_U16 + i])
                    throw std::runtime_error("sanity_check_pool: Wide W=32 TOK2 0-ULP mismatch");

        wait_event_checked(d.q.fill<uint16_t>(pool.s_pe_cand.data(), 0x5555u, 3u * XW_SLOT_U16), skip_free);
        wait_event_checked(cn::launch_pe_tok4(d.q, pl), skip_free);
        download_sync(d.q, hb.data(), pool.s_pe_cand.data(), hb.size(), skip_free);
        for (int k = 0; k < 3; ++k)
            for (size_t i = 0; i < pe_u16; ++i)
                if (ha[static_cast<size_t>(k) * XW_SLOT_U16 + i] != hb[static_cast<size_t>(k) * XW_SLOT_U16 + i])
                    throw std::runtime_error("sanity_check_pool: Wide W=32 TOK4 0-ULP mismatch");
    }

    // 3. Wide FFN W=32 (slot 0)
    {
        const int W = 32;
        const size_t vec_f = static_cast<size_t>(W) * E;
        const size_t x_f = static_cast<size_t>(W) * R;
        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 1; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        jb.m[0] = {pool.pg[0].data(), pool.pf[0].data(), pool.px[0].data(), R,
                   CtlOp{pool.pcur[0].data(), pool.pmsg[0].data(), pool.s_ctl_y[0].data(), E},
                   cn::F32_BYTES, cn::F32_BYTES, x_f, vec_f, vec_f, vec_f, true};
        wait_event_checked(ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)), skip_free);
        wait_event_checked(ops::rms_norm(d.q, pool.s_ctl_y[0].data(), pool.s_ffn_y_inc.data(), pool.pw[0].data(), E, W, MODEL_EPS), skip_free);

        cn::FfnSpec fsp{};
        fsp.g = pool.pg[0].data(); fsp.g_bytes = cn::F32_BYTES;
        fsp.f = pool.pf[0].data(); fsp.f_bytes = cn::F32_BYTES;
        fsp.x = pool.px[0].data(); fsp.ldx = R; fsp.x_floats = x_f;
        fsp.cur = pool.pcur[0].data(); fsp.cur_floats = vec_f;
        fsp.msg = pool.pmsg[0].data(); fsp.msg_floats = vec_f;
        fsp.w = pool.pw[0].data(); fsp.w_floats = E;
        fsp.y = pool.s_ffn_y_cand.data(); fsp.ldy = E; fsp.y_floats = vec_f;
        fsp.packed_verified = true; fsp.nt = W; fsp.eps = MODEL_EPS;
        wait_event_checked(cn::launch_ffn_tok1(d.q, cn::PlanFfn::make(fsp)), skip_free);

        std::vector<float> ha(vec_f), hb(vec_f);
        download_sync(d.q, ha.data(), pool.s_ffn_y_inc.data(), vec_f, skip_free);
        download_sync(d.q, hb.data(), pool.s_ffn_y_cand.data(), vec_f, skip_free);
        for (size_t i = 0; i < vec_f; ++i)
            if (fbits(ha[i]) != fbits(hb[i]))
                throw std::runtime_error("sanity_check_pool: Wide FFN W=32 0-ULP mismatch");
    }

    std::printf("SANITY_EXACT: PASS (DF2 M=8, Wide Attn W=32 TOK1&TOK2, Wide FFN W=32 — 0-ULP)\n");
}

void bench_df2_attn(Device &d, AttnPool &pool, DevBuf<uint32_t> &fbuf, bool *skip_free,
                    int M, int slices, int nbanks, int rounds) {
    const int mp = ink::pe_mp(M);
    const size_t x_stride = static_cast<size_t>(pool.max_tok) * R;
    const size_t vec_stride = static_cast<size_t>(pool.max_tok) * E;
    const size_t x_f = static_cast<size_t>(M) * R;
    const size_t vec_f = static_cast<size_t>(M) * E;

    std::vector<ctl64::Plan<CtlOp>> inc_ctl;
    std::vector<aip::NormPlan> inc_norm;
    std::vector<cn::PlanPe> cand_pl;
    inc_ctl.reserve(pool.nslots);
    inc_norm.reserve(pool.nslots);
    cand_pl.reserve(pool.nslots);

    for (size_t s = 0; s < pool.nslots; ++s) {
        ctl64::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = M; jb.wg = ctl64::WG_DEFAULT;
        aip::NormDesc nd{};
        nd.nj = 3; nd.m = M; nd.mp = mp; nd.cols = E; nd.eps = MODEL_EPS;
        cn::PeSpec sp{};
        sp.nt = M; sp.mp = mp; sp.eps = MODEL_EPS;

        for (int k = 0; k < 3; ++k) {
            const uint8_t *gp = pool.pg[k].data() + s * cn::F32_BYTES;
            const uint8_t *fp = pool.pf[k].data() + s * cn::F32_BYTES;
            const float *xp = pool.px[k].data() + s * x_stride;
            const float *curp = pool.pcur[k].data() + s * vec_stride;
            const float *msgp = pool.pmsg[k].data() + s * vec_stride;
            const float *wp = pool.pw[k].data() + s * E;
            jb.m[k] = {gp, fp, xp, R, CtlOp{curp, msgp, pool.s_ctl_y[k].data(), E}};
            nd.j[k] = {pool.s_ctl_y[k].data(), static_cast<size_t>(E), vec_f, wp, static_cast<size_t>(E),
                       pool.s_inp[k].data(), static_cast<size_t>(E), vec_f, nullptr, 0u};
            cn::ModPeInput mi{gp, cn::F32_BYTES, fp, cn::F32_BYTES, xp, R, x_f, curp, vec_f, msgp, vec_f, wp, E,
                              pool.s_pe_cand.data() + static_cast<size_t>(k) * aip::XE_SLOT, aip::XE_SLOT, true};
            if (k == 0) sp.m0 = mi; else if (k == 1) sp.m1 = mi; else sp.m2 = mi;
        }
        aip::Consumer cons{};
        for (int m = 0; m < aip::NMAT; ++m) { cons.present[m] = true; cons.xe[m] = true; }
        cons.in[0] = pool.s_inp[0].data(); cons.in[1] = pool.s_inp[1].data(); cons.in[2] = pool.s_inp[2].data();
        cons.launch = true; cons.xdPe = pool.s_pe_inc.data(); cons.pe_cap = 3u * aip::XE_SLOT;
        inc_ctl.push_back(ctl64::make_plan(jb, ctl64::CTL64_PACK16));
        inc_norm.push_back(aip::admit_norm(nd, cons));
        cand_pl.push_back(cn::PlanPe::make(sp));
    }

    auto run_inc = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            ctl64::run(d.q, inc_ctl[s]);
            aip::rms_norm_pe_m(d.q, inc_norm[s]);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            if (slices == 1) cn::launch_pe_tok1<1>(d.q, cand_pl[s]);
            else cn::launch_pe_tok1<3>(d.q, cand_pl[s]);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "DF2 Attn M=%d TOK1 WG%d (24L)", M, slices * 256);
    run_abba_cold(d.q, fbuf, skip_free, lbl, nbanks, rounds, run_inc, run_cand);
}

void bench_wide_attn(Device &d, AttnPool &pool, DevBuf<uint32_t> &fbuf, bool *skip_free,
                     int W, int mp, int tok_arm, int slices, int nbanks, int rounds) {
    const size_t x_stride = static_cast<size_t>(pool.max_tok) * R;
    const size_t vec_stride = static_cast<size_t>(pool.max_tok) * E;
    const size_t x_f = static_cast<size_t>(W) * R;
    const size_t vec_f = static_cast<size_t>(W) * E;

    std::vector<ctl64w::Plan<CtlOp>> inc_ctl;
    std::vector<r3::Plan> inc_rms3;
    std::vector<cn::PlanPe> cand_pl;
    inc_ctl.reserve(pool.nslots);
    inc_rms3.reserve(pool.nslots);
    cand_pl.reserve(pool.nslots);

    for (size_t s = 0; s < pool.nslots; ++s) {
        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        r3::Spec rsp{};
        rsp.n = E; rsp.nrows = W; rsp.eps = MODEL_EPS;
        cn::PeSpec sp{};
        sp.nt = W; sp.mp = mp; sp.eps = MODEL_EPS;

        for (int k = 0; k < 3; ++k) {
            const uint8_t *gp = pool.pg[k].data() + s * cn::F32_BYTES;
            const uint8_t *fp = pool.pf[k].data() + s * cn::F32_BYTES;
            const float *xp = pool.px[k].data() + s * x_stride;
            const float *curp = pool.pcur[k].data() + s * vec_stride;
            const float *msgp = pool.pmsg[k].data() + s * vec_stride;
            const float *wp = pool.pw[k].data() + s * E;
            jb.m[k] = {gp, fp, xp, R, CtlOp{curp, msgp, pool.s_ctl_y[k].data(), E},
                       cn::F32_BYTES, cn::F32_BYTES, x_f, vec_f, vec_f, vec_f, true};
            r3::Job rj{pool.s_ctl_y[k].data(), vec_f, pool.s_inp[k].data(), vec_f, wp, E, E, E, nullptr, 0u};
            if (k == 0) rsp.j0 = rj; else if (k == 1) rsp.j1 = rj; else rsp.j2 = rj;
            cn::ModPeInput mi{gp, cn::F32_BYTES, fp, cn::F32_BYTES, xp, R, x_f, curp, vec_f, msgp, vec_f, wp, E,
                              pool.s_pe_cand.data() + static_cast<size_t>(k) * XW_SLOT_U16, XW_SLOT_U16, true};
            if (k == 0) sp.m0 = mi; else if (k == 1) sp.m1 = mi; else sp.m2 = mi;
        }
        inc_ctl.push_back(ctl64w::Plan<CtlOp>::make(jb));
        inc_rms3.push_back(r3::Plan::make(rsp));
        cand_pl.push_back(cn::PlanPe::make(sp));
    }

    auto run_inc = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            ctl64w::launch_pack16_t1(d.q, inc_ctl[s]);
            r3::launch(d.q, inc_rms3[s]);
            if (mp == 16)
                xd::splite3<16>(d.q, pool.s_inp[0].data(), pool.s_inp[1].data(), pool.s_inp[2].data(),
                                E, W, E, pool.s_pe_inc.data(), XW_SLOT_U16);
            else
                xd::splite3<32>(d.q, pool.s_inp[0].data(), pool.s_inp[1].data(), pool.s_inp[2].data(),
                                E, W, E, pool.s_pe_inc.data(), XW_SLOT_U16);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            if (tok_arm == 4) {
                cn::launch_pe_tok4(d.q, cand_pl[s]);
            } else if (tok_arm == 2) {
                if (slices == 1) cn::launch_pe_tok2<1>(d.q, cand_pl[s]);
                else cn::launch_pe_tok2<3>(d.q, cand_pl[s]);
            } else {
                if (slices == 1) cn::launch_pe_tok1<1>(d.q, cand_pl[s]);
                else cn::launch_pe_tok1<3>(d.q, cand_pl[s]);
            }
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "Wide Attn W=%d TOK%d WG%d (24L)", W, tok_arm, slices * 256);
    run_abba_cold(d.q, fbuf, skip_free, lbl, nbanks, rounds, run_inc, run_cand);
}

void bench_wide_ffn(Device &d, AttnPool &pool, DevBuf<uint32_t> &fbuf, bool *skip_free,
                    int W, int slices, int nbanks, int rounds) {
    const size_t x_stride = static_cast<size_t>(pool.max_tok) * R;
    const size_t vec_stride = static_cast<size_t>(pool.max_tok) * E;
    const size_t x_f = static_cast<size_t>(W) * R;
    const size_t vec_f = static_cast<size_t>(W) * E;

    std::vector<ctl64w::Plan<CtlOp>> inc_ctl;
    std::vector<const float *> inc_w;
    std::vector<cn::PlanFfn> cand_pl;
    inc_ctl.reserve(pool.nslots);
    inc_w.reserve(pool.nslots);
    cand_pl.reserve(pool.nslots);

    for (size_t s = 0; s < pool.nslots; ++s) {
        const uint8_t *gp = pool.pg[0].data() + s * cn::F32_BYTES;
        const uint8_t *fp = pool.pf[0].data() + s * cn::F32_BYTES;
        const float *xp = pool.px[0].data() + s * x_stride;
        const float *curp = pool.pcur[0].data() + s * vec_stride;
        const float *msgp = pool.pmsg[0].data() + s * vec_stride;
        const float *wp = pool.pw[0].data() + s * E;

        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 1; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        jb.m[0] = {gp, fp, xp, R, CtlOp{curp, msgp, pool.s_ctl_y[0].data(), E},
                   cn::F32_BYTES, cn::F32_BYTES, x_f, vec_f, vec_f, vec_f, true};
        inc_ctl.push_back(ctl64w::Plan<CtlOp>::make(jb));
        inc_w.push_back(wp);

        cn::FfnSpec fsp{};
        fsp.g = gp; fsp.g_bytes = cn::F32_BYTES;
        fsp.f = fp; fsp.f_bytes = cn::F32_BYTES;
        fsp.x = xp; fsp.ldx = R; fsp.x_floats = x_f;
        fsp.cur = curp; fsp.cur_floats = vec_f;
        fsp.msg = msgp; fsp.msg_floats = vec_f;
        fsp.w = wp; fsp.w_floats = E;
        fsp.y = pool.s_ffn_y_cand.data(); fsp.ldy = E; fsp.y_floats = vec_f;
        fsp.packed_verified = true; fsp.nt = W; fsp.eps = MODEL_EPS;
        cand_pl.push_back(cn::PlanFfn::make(fsp));
    }

    auto run_inc = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            ctl64w::launch_pack16_t1(d.q, inc_ctl[s]);
            ops::rms_norm(d.q, pool.s_ctl_y[0].data(), pool.s_ffn_y_inc.data(), inc_w[s], E, W, MODEL_EPS);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            if (slices == 1) cn::launch_ffn_tok1<1>(d.q, cand_pl[s]);
            else cn::launch_ffn_tok1<3>(d.q, cand_pl[s]);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e6;
    };
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "Wide FFN  W=%d TOK1 WG%d (24L)", W, slices * 256);
    run_abba_cold(d.q, fbuf, skip_free, lbl, nbanks, rounds, run_inc, run_cand);
}

} // namespace

int main(int argc, char **argv) {
    try {
        int card = 2;
        if (argc > 1) card = std::atoi(argv[1]);
        else if (const char *ec = std::getenv("INK_CARD")) card = std::atoi(ec);

        const int rounds = parse_env_int_strict("BENCH_ROUNDS", 16, 1, 1000);
        const int nbanks = parse_env_int_strict("BENCH_BANKS", 4, 2, 16);

        Device d(card);
        bool skip_free = false;
        const char *short_tag = (rounds < 16) ? " [shortened]" : "";
        std::printf("[bench_ctl_out_norm_fused] card=%d mode=%s rounds=%d%s nbanks=%d\n", card,
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds, short_tag, nbanks);

        // Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate
        int spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *lbl) {
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s\n", lbl);
            }
        };
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok1K<1>>(d, "CAND::CtlOutNormPeTok1K<WG256>"), "PeTok1K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok1K<3>>(d, "CAND::CtlOutNormPeTok1K<WG768>"), "PeTok1K<3>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok2K<1>>(d, "CAND::CtlOutNormPeTok2K<WG256>"), "PeTok2K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok2K<3>>(d, "CAND::CtlOutNormPeTok2K<WG768>"), "PeTok2K<3>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok4K>(d, "CAND::CtlOutNormPeTok4K<WG768>"), "PeTok4K");
        req_zero(query_kernel_spill<cn::CtlOutNormFfnTok1K<1>>(d, "CAND::CtlOutNormFfnTok1K<WG256>"), "FfnTok1K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormFfnTok1K<3>>(d, "CAND::CtlOutNormFfnTok1K<WG768>"), "FfnTok1K<3>");
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/7 candidate kernels failed 0 B private & 0 B spill gate!\n", spill_fails);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (7/7 candidate kernels 0 B private & 0 B spill)\n");

        // Stage 2: Live Sysman Free VRAM Preflight
        {
            const size_t nslots = static_cast<size_t>(nbanks) * LAUNCHES;
            const size_t wt_bytes = nslots * 6ull * cn::F32_BYTES;
            const size_t act_bytes = nslots * 3ull * (32ull * R + 2ull * 32ull * E + E) * sizeof(float);
            const size_t scratch_bytes = 64ull << 20;
            const size_t pool_bytes = wt_bytes + act_bytes + scratch_bytes;
            const size_t preflight_need = pool_bytes + L2_FLUSH_BYTES + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  peak_need=%zu MiB (pool=%.1f MiB + 36 MiB L2 flush)\n",
                        free_bytes >> 20, preflight_need >> 20, static_cast<double>(pool_bytes) / (1024.0 * 1024.0));
            if (free_bytes < preflight_need) throw std::runtime_error("insufficient free VRAM");
        }

        // Allocate shared multi-bank pool + L2 flush buffer
        {
            AttnPool pool = make_pool(d, nbanks, 32, &skip_free);
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg{d.q, &skip_free};
            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0xA5A5A5A5u, d_flush.size()), &skip_free);

            // Stage 3: GPU 0-ULP Sanity Check
            sanity_check_pool(d, pool, &skip_free);

            // Stage 4: Cold-L2 Paired ABBA Shootout (24 launches/step)
            std::printf("\n=== Cold-L2 Paired ABBA (24 apps/step, E=2304, %d rounds%s, 36 MiB L2 flush/half) ===\n",
                        rounds, short_tag);
            std::printf("%-38s | %3s | %-10s | %-10s | %-20s | %s\n",
                        "Scenario", "Bnk", "Incumbent", "Candidate", "MedDelta (+faster)", "Wins");
            std::printf("---------------------------------------+-----+------------+------------+----------------------+------\n");

            // DF2 Attn (M = 5, 6, 7, 8): WG768
            bench_df2_attn(d, pool, d_flush, &skip_free, 5, 3, nbanks, rounds);
            bench_df2_attn(d, pool, d_flush, &skip_free, 6, 3, nbanks, rounds);
            bench_df2_attn(d, pool, d_flush, &skip_free, 7, 3, nbanks, rounds);
            bench_df2_attn(d, pool, d_flush, &skip_free, 8, 3, nbanks, rounds);

            // Wide Attn (W = 16, 32; TOK1 vs TOK2 vs TOK4)
            bench_wide_attn(d, pool, d_flush, &skip_free, 16, 16, 1, 3, nbanks, rounds);
            bench_wide_attn(d, pool, d_flush, &skip_free, 16, 16, 2, 3, nbanks, rounds);
            bench_wide_attn(d, pool, d_flush, &skip_free, 16, 16, 4, 3, nbanks, rounds);
            bench_wide_attn(d, pool, d_flush, &skip_free, 32, 32, 1, 1, nbanks, rounds);
            bench_wide_attn(d, pool, d_flush, &skip_free, 32, 32, 2, 3, nbanks, rounds);
            bench_wide_attn(d, pool, d_flush, &skip_free, 32, 32, 4, 3, nbanks, rounds);

            // Wide FFN (W = 16, 32; TOK1; WG768)
            bench_wide_ffn(d, pool, d_flush, &skip_free, 16, 3, nbanks, rounds);
            bench_wide_ffn(d, pool, d_flush, &skip_free, 32, 3, nbanks, rounds);
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) throw std::runtime_error("queue drain failed");
        std::printf("QUEUE_DRAIN_OK ZERO_GPU_FAULTS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_ctl_out_norm_fused error: %s\n", e.what());
        return 1;
    }
}
