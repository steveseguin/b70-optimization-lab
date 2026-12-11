// bench_tp2_combine_all8.cpp: Tier-1 Card-0 resource gate + cold-L2 16-round paired ABBA shootout
// for Mega-Win #57A (src/tp2_combine_all8.hpp — Barrier-free, SLM-free All-8-Slot TP Local Combine).
//
// Stages:
//   1. Fail-hard 0 B private & 0 B spill gate on ALL selected candidate kernels (3 arms x {flat, NS=1,2,3,5}),
//      plus diagnostic readout of incumbent TP2LocalCombineFlatK & TP2LocalCombineSegK<{1,2,3,5}>.
//   2. Fail-closed live Sysman free VRAM preflight covering the peak multi-bank 48-visit segmented pool
//      + 36 MiB L2 flush buffer + 256 MiB headroom.
//   3. GPU 0-ULP raw-uint32 sanity check vs live incumbent TP2LocalCombineFlatK / TP2LocalCombineSegK<NS>.
//   4. 16-round cold-L2 (36 MiB L2 flush before EVERY timed half) paired ABBA across 48 visits (E = 2304,
//      M in {1, 2, 4, 8}) for BOTH:
//        * Standalone combine: apples-to-apples Flat (same sloc), Flat (sloc=nullptr), and Seg NS in {1,2,3,5}
//        * Realistic producer+consumer (lightweight GPU producer writes y_src -> immediate combine, 48 visits)
//      across all 3 micro-variants (SG_BCAST, UNIFORM, SG_BCAST_VEC4; optional BENCH_WGC override).
#include <algorithm>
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
#include "../src/tp2_combine_all8.hpp"
#include "../src/tp2_moe.hpp"

using namespace ink;
namespace tp2c = ink::tp2c8;

namespace {

constexpr int MODEL_E = 2304;
constexpr int VISITS = 48;
constexpr size_t GUARD_EL = 32u;
constexpr uint32_t POISON_A = 0x41234567u;
constexpr uint32_t POISON_B = 0x41765432u;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20;      // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t COLD_POOL_MIN_BYTES = 48ull << 20; // >= 2.67x 18 MiB L2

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
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try {
        ev.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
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
    size_t bytes() const noexcept { return count * sizeof(T); }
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

// Lightweight producer kernel writing fresh y_src entries before combine (simulates moe_down L2-hot output).
struct ProdWriteFlatK {
    float *y_src;
    int K;
    int E;
    float bias;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int s = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        if (s < K && c < E) {
            ink::gptr(y_src)[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)] =
                bias + static_cast<float>((s + c) & 31) * 0.03125f;
        }
    }
};

struct ProdWriteSegK {
    float *y_src;
    const int32_t *sloc;
    int K;
    int E;
    int nseg;
    int mmax;
    float bias;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int s = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        if (s >= K || c >= E) return;
        const int loc = ink::gptr(sloc)[s];
        if (loc < 0) return;
        const int tl = loc >> 4;
        const int r = loc & 15;
        float *ys = ink::gptr(y_src);
        const size_t seg_stride = static_cast<size_t>(mmax) * static_cast<size_t>(E);
        const size_t base = (static_cast<size_t>(tl) * static_cast<size_t>(nseg) * static_cast<size_t>(mmax) +
                             static_cast<size_t>(r)) * static_cast<size_t>(E) + static_cast<size_t>(c);
        for (int g = 0; g < nseg; ++g) {
            ys[base + static_cast<size_t>(g) * seg_stride] = bias + static_cast<float>((s + g + c) & 31) * 0.03125f;
        }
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

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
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
    float next_f32(float lo = -2.0f, float hi = 2.0f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

int cold_bank_count(int min_banks, size_t bank_bytes) {
    const int need = (bank_bytes > 0u) ? static_cast<int>((COLD_POOL_MIN_BYTES + bank_bytes - 1u) / bank_bytes) : min_banks;
    return std::max({2, min_banks, need});
}

void sanity_check_gpu(Device &d, bool *skip_free, int arms_mask, int wg_c) {
    check_not_poisoned(skip_free);
    constexpr int M = 8;
    constexpr int K = M * tp2c::NU_SLOTS;
    constexpr int TILES = 64;
    constexpr int MMAX = 8;
    const size_t y_out_el = static_cast<size_t>(M) * MODEL_E;
    const size_t y_tot = GUARD_EL + y_out_el + GUARD_EL;

    for (int ns : {0, 1, 2, 3, 5}) {
        check_not_poisoned(skip_free);
        const bool seg = (ns > 0);
        const size_t y_src_el = seg ? (static_cast<size_t>(TILES) * static_cast<size_t>(ns) * MMAX * MODEL_E)
                                    : (static_cast<size_t>(K) * MODEL_E);
        // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard so they outlive drain!
        std::vector<float> h_ys(y_src_el), h_wt(K), h_es(tp2c::NE_EXPERTS), hr(y_tot), hc(y_tot);
        std::vector<int32_t> h_sl(K), h_id(K);
        Rng rng(0x57A000u + static_cast<uint64_t>(ns * 37));
        for (size_t i = 0; i < y_src_el; ++i) h_ys[i] = rng.next_f32(-2.0f, 2.0f);
        for (int i = 0; i < tp2c::NE_EXPERTS; ++i) h_es[i] = 0.5f + 0.01f * static_cast<float>(i);
        for (int s = 0; s < K; ++s) {
            h_id[s] = static_cast<int32_t>((s * 17 + ns * 3) % tp2c::NE_EXPERTS);
            h_wt[s] = rng.next_f32(-0.5f, 0.5f);
            h_sl[s] = seg ? (((s % TILES) << 4) | (s % MMAX)) : (s << 4);
        }

        DevBuf<float> d_ys(d.q, y_src_el, skip_free), d_wt(d.q, K, skip_free), d_es(d.q, tp2c::NE_EXPERTS, skip_free);
        DevBuf<int32_t> d_sl(d.q, K, skip_free), d_id(d.q, K, skip_free);
        DevBuf<float> d_yr(d.q, y_tot, skip_free), d_yc(d.q, y_tot, skip_free);
        QueueDrainGuard qg{d.q, skip_free};

        upload_sync(d.q, d_ys.data(), h_ys.data(), y_src_el, skip_free);
        upload_sync(d.q, d_sl.data(), h_sl.data(), K, skip_free);
        upload_sync(d.q, d_id.data(), h_id.data(), K, skip_free);
        upload_sync(d.q, d_wt.data(), h_wt.data(), K, skip_free);
        upload_sync(d.q, d_es.data(), h_es.data(), tp2c::NE_EXPERTS, skip_free);

        fill_dev_u32_f32(d.q, d_yr.data(), y_tot, POISON_A, skip_free);
        tp2m::CombineSpec cs{};
        cs.segmented = seg;
        cs.y_src = d_ys.data(); cs.y_src_cap = d_ys.size();
        cs.sloc = d_sl.data(); cs.sloc_cap = d_sl.size();
        cs.ids = d_id.data(); cs.ids_cap = d_id.size();
        cs.wts = d_wt.data(); cs.wts_cap = d_wt.size();
        cs.escale = d_es.data(); cs.escale_cap = d_es.size();
        cs.y_out = d_yr.data() + GUARD_EL; cs.y_out_cap = y_out_el;
        cs.ntok = M; cs.E = MODEL_E;
        cs.tiles = seg ? TILES : 0;
        cs.nseg = seg ? ns : 0;
        cs.mmax = seg ? MMAX : 0;
        wait_event_checked(tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs)), skip_free);
        download_sync(d.q, hr.data(), d_yr.data(), y_tot, skip_free);

        for (int a = 0; a < tp2c::NUM_ARMS; ++a) {
            if ((arms_mask & (1 << a)) == 0) continue;
            const auto arm = static_cast<tp2c::Arm>(a);
            fill_dev_u32_f32(d.q, d_yc.data(), y_tot, POISON_B, skip_free);
            tp2c::Spec sp{};
            sp.segmented = seg;
            sp.y_src = d_ys.data(); sp.y_src_cap = d_ys.size();
            sp.sloc = d_sl.data(); sp.sloc_cap = d_sl.size();
            sp.ids = d_id.data(); sp.ids_cap = d_id.size();
            sp.wts = d_wt.data(); sp.wts_cap = d_wt.size();
            sp.escale = d_es.data(); sp.escale_cap = d_es.size();
            sp.y_out = d_yc.data() + GUARD_EL; sp.y_out_cap = y_out_el;
            sp.ntok = M; sp.E = MODEL_E;
            sp.tiles = seg ? TILES : 0;
            sp.nseg = seg ? ns : 0;
            sp.mmax = seg ? MMAX : 0;
            sp.wg_c = wg_c;
            wait_event_checked(tp2c::launch(d.q, tp2c::Plan::make(sp, arm)), skip_free);
            download_sync(d.q, hc.data(), d_yc.data(), y_tot, skip_free);
            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (fbits(hr[i]) != POISON_A || fbits(hr[GUARD_EL + y_out_el + i]) != POISON_A ||
                    fbits(hc[i]) != POISON_B || fbits(hc[GUARD_EL + y_out_el + i]) != POISON_B) {
                    throw std::runtime_error("sanity_check_gpu: canary guard corrupted");
                }
            }
            for (size_t i = 0; i < y_out_el; ++i) {
                if (fbits(hr[GUARD_EL + i]) != fbits(hc[GUARD_EL + i]) || fbits(hc[GUARD_EL + i]) == POISON_B) {
                    throw std::runtime_error(std::string("sanity_check_gpu: 0-ULP mismatch arm=") + tp2c::arm_name(arm));
                }
            }
        }
    }
    std::printf("SANITY_EXACT: PASS (M=8 E=2304 flat + NS={1,2,3,5}, 0-ULP)\n");
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *scenario, const char *arm_lbl,
                   int nbanks, int rounds, FInc &&run_inc, FCand &&run_cand) {
    check_not_poisoned(skip_free);
    flush_l2(q, fbuf, 0x11111111u, skip_free);
    run_inc(0);
    flush_l2(q, fbuf, 0x22222222u, skip_free);
    run_cand(0);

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
    const double med_a = median_val(va);
    const double med_b = median_val(vb);
    const double med_d = median_val(vd); // +ms = faster
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0; // +% = faster
    std::printf("%-24s | %-13s | %2dx | %6.3f ms | %6.3f ms | %+7.3f ms (%+5.1f%%) | %2d/%-2d\n",
                scenario, arm_lbl, nbanks, med_a, med_b, med_d, pct, wins, rounds);
}

void bench_case(Device &d, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *label,
                bool segmented, int nseg, int M, bool with_prod, bool cand_null_sloc,
                int arms_mask, int wg_c, int min_banks, int rounds) {
    check_not_poisoned(skip_free);
    const int K = M * tp2c::NU_SLOTS;
    const int tiles = segmented ? std::min(K, 64) : 0;
    const int mmax = segmented ? 8 : 0; // incumbent CombinePlan requires mmax == 8 in segmented mode
    const size_t y_src_el = segmented
                                ? (static_cast<size_t>(tiles) * static_cast<size_t>(nseg) * static_cast<size_t>(mmax) * MODEL_E)
                                : (static_cast<size_t>(K) * MODEL_E);
    const size_t y_src_bytes = y_src_el * sizeof(float);
    const int nbanks = std::min(VISITS, cold_bank_count(min_banks, y_src_bytes));

    // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard so they outlive GPU drain!
    Rng rng(0x57AB00u + static_cast<uint64_t>(nseg * 97 + M * 13));
    std::vector<float> h_ys(y_src_el), h_es(tp2c::NE_EXPERTS, 1.0f), h_wt(K, 0.125f);
    std::vector<int32_t> h_sl(K), h_id(K);

    std::vector<DevBuf<float>> ys_banks;
    std::vector<DevBuf<int32_t>> sl_v, id_v;
    std::vector<DevBuf<float>> wt_v;
    ys_banks.reserve(static_cast<size_t>(nbanks));
    sl_v.reserve(VISITS); id_v.reserve(VISITS); wt_v.reserve(VISITS);
    for (int b = 0; b < nbanks; ++b) ys_banks.emplace_back(d.q, y_src_el, skip_free);
    for (int v = 0; v < VISITS; ++v) {
        sl_v.emplace_back(d.q, K, skip_free);
        id_v.emplace_back(d.q, K, skip_free);
        wt_v.emplace_back(d.q, K, skip_free);
    }
    DevBuf<float> d_es(d.q, tp2c::NE_EXPERTS, skip_free);
    DevBuf<float> d_yout(d.q, static_cast<size_t>(M) * MODEL_E, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    for (int b = 0; b < nbanks; ++b) {
        for (size_t i = 0; i < y_src_el; ++i) h_ys[i] = rng.next_f32(-1.0f, 1.0f);
        upload_sync(d.q, ys_banks[(size_t)b].data(), h_ys.data(), y_src_el, skip_free);
    }
    upload_sync(d.q, d_es.data(), h_es.data(), tp2c::NE_EXPERTS, skip_free);
    for (int v = 0; v < VISITS; ++v) {
        for (int s = 0; s < K; ++s) {
            h_id[s] = (v * 11 + s * 13) % tp2c::NE_EXPERTS;
            h_sl[s] = segmented ? (((s % tiles) << 4) | ((v + (s / tiles)) % mmax)) : (s << 4);
        }
        upload_sync(d.q, sl_v[(size_t)v].data(), h_sl.data(), K, skip_free);
        upload_sync(d.q, id_v[(size_t)v].data(), h_id.data(), K, skip_free);
        upload_sync(d.q, wt_v[(size_t)v].data(), h_wt.data(), K, skip_free);
    }

    // Pre-build incumbent CombinePlans (nbanks x VISITS)
    std::vector<tp2m::CombinePlan> inc_pl;
    inc_pl.reserve(static_cast<size_t>(VISITS * nbanks));
    for (int v = 0; v < VISITS; ++v) {
        for (int b = 0; b < nbanks; ++b) {
            tp2m::CombineSpec cs{};
            cs.segmented = segmented;
            cs.y_src = ys_banks[(size_t)b].data(); cs.y_src_cap = y_src_el;
            cs.sloc = sl_v[(size_t)v].data(); cs.sloc_cap = K;
            cs.ids = id_v[(size_t)v].data(); cs.ids_cap = K;
            cs.wts = wt_v[(size_t)v].data(); cs.wts_cap = K;
            cs.escale = (v >= 44) ? d_es.data() : nullptr; // L20-23 have escale (4/48 visits)
            cs.escale_cap = (v >= 44) ? tp2c::NE_EXPERTS : 0u;
            cs.y_out = d_yout.data(); cs.y_out_cap = d_yout.size();
            cs.ntok = M; cs.E = MODEL_E;
            cs.tiles = segmented ? tiles : 0;
            cs.nseg = segmented ? nseg : 0;
            cs.mmax = segmented ? mmax : 0;
            inc_pl.push_back(tp2m::CombinePlan::make(cs));
        }
    }

    const size_t prod_wg = 64u;
    const size_t prod_gc = ((static_cast<size_t>(MODEL_E) + prod_wg - 1u) / prod_wg) * prod_wg;
    const sycl::nd_range<2> prod_nr(sycl::range<2>(static_cast<size_t>(K), prod_gc), sycl::range<2>(1u, prod_wg));

    auto run_prod = [&](int v, size_t bi) {
        if (!with_prod) return;
        const float bias = 0.01f * static_cast<float>(v + 1);
        if (segmented) {
            d.q.parallel_for(prod_nr, ProdWriteSegK{ys_banks[bi].data(), sl_v[(size_t)v].data(), K, MODEL_E, nseg, mmax, bias});
        } else {
            d.q.parallel_for(prod_nr, ProdWriteFlatK{ys_banks[bi].data(), K, MODEL_E, bias});
        }
    };

    for (int a = 0; a < tp2c::NUM_ARMS; ++a) {
        if ((arms_mask & (1 << a)) == 0) continue;
        const auto arm = static_cast<tp2c::Arm>(a);

        std::vector<tp2c::Plan> cand_pl;
        cand_pl.reserve(static_cast<size_t>(VISITS * nbanks));
        const bool pass_sloc = segmented || !cand_null_sloc;
        for (int v = 0; v < VISITS; ++v) {
            for (int b = 0; b < nbanks; ++b) {
                tp2c::Spec sp{};
                sp.segmented = segmented;
                sp.y_src = ys_banks[(size_t)b].data(); sp.y_src_cap = y_src_el;
                sp.sloc = pass_sloc ? sl_v[(size_t)v].data() : nullptr;
                sp.sloc_cap = pass_sloc ? static_cast<size_t>(K) : 0u;
                sp.ids = id_v[(size_t)v].data(); sp.ids_cap = K;
                sp.wts = wt_v[(size_t)v].data(); sp.wts_cap = K;
                sp.escale = (v >= 44) ? d_es.data() : nullptr;
                sp.escale_cap = (v >= 44) ? tp2c::NE_EXPERTS : 0u;
                sp.y_out = d_yout.data(); sp.y_out_cap = d_yout.size();
                sp.ntok = M; sp.E = MODEL_E;
                sp.tiles = segmented ? tiles : 0;
                sp.nseg = segmented ? nseg : 0;
                sp.mmax = segmented ? mmax : 0;
                sp.wg_c = wg_c;
                cand_pl.push_back(tp2c::Plan::make(sp, arm));
            }
        }

        auto run_inc = [&](size_t b0) {
            const double t0 = ink::now_s();
            for (int v = 0; v < VISITS; ++v) {
                const size_t bi = (b0 + static_cast<size_t>(v)) % static_cast<size_t>(nbanks);
                run_prod(v, bi);
                tp2m::launch_local_combine(d.q, inc_pl[static_cast<size_t>(v) * static_cast<size_t>(nbanks) + bi]);
            }
            wait_checked(d.q, skip_free);
            return (ink::now_s() - t0) * 1e3;
        };
        auto run_cand = [&](size_t b0) {
            const double t0 = ink::now_s();
            for (int v = 0; v < VISITS; ++v) {
                const size_t bi = (b0 + static_cast<size_t>(v)) % static_cast<size_t>(nbanks);
                run_prod(v, bi);
                tp2c::launch(d.q, cand_pl[static_cast<size_t>(v) * static_cast<size_t>(nbanks) + bi]);
            }
            wait_checked(d.q, skip_free);
            return (ink::now_s() - t0) * 1e3;
        };
        run_abba_cold(d.q, fbuf, skip_free, label, tp2c::arm_name(arm), nbanks, rounds, run_inc, run_cand);
    }
    std::printf("-------------------------+---------------+-----+-----------+-----------+---------------------+------\n");
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        const int rounds = parse_env_int_strict("BENCH_ROUNDS", 16, 1, 1000);
        const int min_banks = parse_env_int_strict("BENCH_BANKS", 4, 2, 16);
        const int arms_mask = parse_env_int_strict("BENCH_ARMS_MASK", (1 << tp2c::NUM_ARMS) - 1, 1, (1 << tp2c::NUM_ARMS) - 1);
        const int wg_c = parse_env_int_strict("BENCH_WGC", 0, 0, 128);
        if (wg_c != 0 && !tp2c::wg_c_valid(wg_c))
            throw std::invalid_argument("BENCH_WGC must be 0 or in {16, 32, 64, 128}");

        Device d(card);
        bool skip_free = false;
        const char *short_tag = (rounds != 16) ? " [shortened]" : "";
        std::printf("[bench_tp2_combine_all8] card=%d mode=%s rounds=%d%s min_banks=%d arms_mask=0x%x wg_c=%d\n",
                    card,
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds, short_tag, min_banks, arms_mask, wg_c);

        // Stage 1: Resource Gate (0 B private & 0 B spill)
        (void)query_kernel_spill<tp2m::TP2LocalCombineFlatK>(d, "INC::TP2LocalCombineFlatK");
        (void)query_kernel_spill<tp2m::TP2LocalCombineSegK<1>>(d, "INC::TP2LocalCombineSegK<1>");
        (void)query_kernel_spill<tp2m::TP2LocalCombineSegK<2>>(d, "INC::TP2LocalCombineSegK<2>");
        (void)query_kernel_spill<tp2m::TP2LocalCombineSegK<3>>(d, "INC::TP2LocalCombineSegK<3>");
        (void)query_kernel_spill<tp2m::TP2LocalCombineSegK<5>>(d, "INC::TP2LocalCombineSegK<5>");

        int spill_checked = 0, spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *lbl) {
            ++spill_checked;
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s\n", lbl);
            }
        };
        auto check_arm = [&]<tp2c::Arm A>() {
            const char *an = tp2c::arm_name(A);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "CAND::Flat<%s>", an);
            req_zero(query_kernel_spill<tp2c::TP2CombineAll8FlatK<A>>(d, lbl), lbl);
            std::snprintf(lbl, sizeof(lbl), "CAND::Seg<NS=1,%s>", an);
            req_zero(query_kernel_spill<tp2c::TP2CombineAll8SegK<1, A>>(d, lbl), lbl);
            std::snprintf(lbl, sizeof(lbl), "CAND::Seg<NS=2,%s>", an);
            req_zero(query_kernel_spill<tp2c::TP2CombineAll8SegK<2, A>>(d, lbl), lbl);
            std::snprintf(lbl, sizeof(lbl), "CAND::Seg<NS=3,%s>", an);
            req_zero(query_kernel_spill<tp2c::TP2CombineAll8SegK<3, A>>(d, lbl), lbl);
            std::snprintf(lbl, sizeof(lbl), "CAND::Seg<NS=5,%s>", an);
            req_zero(query_kernel_spill<tp2c::TP2CombineAll8SegK<5, A>>(d, lbl), lbl);
        };
        if (arms_mask & (1 << 0)) check_arm.template operator()<tp2c::Arm::SG_BCAST>();
        if (arms_mask & (1 << 1)) check_arm.template operator()<tp2c::Arm::UNIFORM>();
        if (arms_mask & (1 << 2)) check_arm.template operator()<tp2c::Arm::SG_BCAST_VEC4>();
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/%d candidate kernels failed 0 B private & 0 B spill gate!\n",
                         spill_fails, spill_checked);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (%d/%d candidate kernels 0 B private & 0 B spill)\n",
                    spill_checked, spill_checked);

        // Stage 2: Live Sysman Free VRAM Preflight
        {
            const size_t peak_bank = 64ull * 5ull * 8ull * static_cast<size_t>(MODEL_E) * sizeof(float);
            const int peak_nb = std::min(VISITS, cold_bank_count(min_banks, peak_bank));
            const size_t preflight_need = static_cast<size_t>(peak_nb) * peak_bank + L2_FLUSH_BYTES + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  peak_need=%zu MiB (pool=%dx%.1f MiB + 36 MiB L2 flush)\n",
                        free_bytes >> 20, preflight_need >> 20, peak_nb, static_cast<double>(peak_bank) / (1024.0 * 1024.0));
            if (free_bytes < preflight_need) throw std::runtime_error("insufficient free VRAM");
        }

        // Stage 3: GPU 0-ULP Sanity Check
        sanity_check_gpu(d, &skip_free, arms_mask, wg_c);

        // Stage 4: 16-Round Cold-L2 Paired ABBA (48 visits, Standalone + Producer+Consumer)
        {
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg_flush{d.q, &skip_free};
            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0xA5A5A5A5u, d_flush.size()), &skip_free);

            std::printf("\n=== Cold-L2 Paired ABBA (48 visits, E=2304, %d rounds%s, 36 MiB L2 flush/half) ===\n",
                        rounds, short_tag);
            std::printf("%-24s | %-13s | %3s | %-9s | %-9s | %-19s | %s\n",
                        "Scenario", "Arm", "Bnk", "Incumbent", "Candidate", "MedDelta (+faster)", "Wins");
            std::printf("-------------------------+---------------+-----+-----------+-----------+---------------------+------\n");

            // Standalone apples-to-apples Flat (same sloc passed to incumbent & candidate) across M={1,2,4,8}
            for (int M : {1, 2, 4, 8}) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "FLAT(sloc)  48v M=%d", M);
                bench_case(d, d_flush, &skip_free, lbl, false, 0, M, false, false, arms_mask, wg_c, min_banks, rounds);
            }
            // Optional all-8 n_ff-split Flat (sloc=nullptr) clearly labeled separately across M={1,2,4,8}
            for (int M : {1, 2, 4, 8}) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "FLAT(null)  48v M=%d", M);
                bench_case(d, d_flush, &skip_free, lbl, false, 0, M, false, true, arms_mask, wg_c, min_banks, rounds);
            }
            // Standalone Segmented NS={1,2,3,5} across M={1,2,4,8}
            for (int ns : {1, 2, 3, 5}) {
                for (int M : {1, 2, 4, 8}) {
                    char lbl[48];
                    std::snprintf(lbl, sizeof(lbl), "SEG NS=%d    48v M=%d", ns, M);
                    bench_case(d, d_flush, &skip_free, lbl, true, ns, M, false, false, arms_mask, wg_c, min_banks, rounds);
                }
            }
            // Realistic Producer + Consumer (L2-hot freshly written y_src -> immediate combine, 48 visits)
            for (int M : {1, 2, 4, 8}) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "PROD+FLAT   48v M=%d", M);
                bench_case(d, d_flush, &skip_free, lbl, false, 0, M, true, false, arms_mask, wg_c, min_banks, rounds);
            }
            for (int M : {1, 2, 4, 8}) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "PROD+SEG2   48v M=%d", M);
                bench_case(d, d_flush, &skip_free, lbl, true, 2, M, true, false, arms_mask, wg_c, min_banks, rounds);
            }
            for (int M : {1, 2, 4, 8}) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "PROD+SEG5   48v M=%d", M);
                bench_case(d, d_flush, &skip_free, lbl, true, 5, M, true, false, arms_mask, wg_c, min_banks, rounds);
            }
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) {
            std::fprintf(stderr, "bench_tp2_combine_all8 error: queue drain failed\n");
            return 1;
        }
        std::printf("QUEUE_DRAIN_OK\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_tp2_combine_all8 error: %s\n", e.what());
        return 1;
    }
}
