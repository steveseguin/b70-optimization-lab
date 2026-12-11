// test_tp2_combine_all8.cpp: GPU + CPU bit-exactness and fail-closed resource/Plan verification for
// Mega-Win #57A (src/tp2_combine_all8.hpp — Barrier-free, SLM-free All-8-Slot TP Local Combine).
//
// Coverage:
//   - Fail-closed Plan::make validation (all negative cases + valid boundary cases).
//   - Strict oneAPI 2026.1 0 B private & 0 B spill gate across ALL 15 candidate kernels
//     (3 arms x {flat, seg NS=1, 2, 3, 5}).
//   - Live Sysman free VRAM preflight.
//   - Raw uint32_t 0-ULP bit-exactness vs BOTH live GPU incumbent (TP2LocalCombineFlatK / TP2LocalCombineSegK<NS>)
//     AND independent CPU reference (tp2c8::host_ref::eval) across:
//       * Flat and Segmented NS in {1, 2, 3, 5}
//       * All M in {1, 2, 3, 4, 5, 6, 7, 8}
//       * has_es in {false, true}
//       * Repeated/duplicate experts in a token's 8 slots
//       * Signed zeros (-0.0f!), subnormals, 0-valid slots (+0.0f), 1-valid slot (-0.0f) at E=32 & E=2304
//         (plus non-16-multiple E=20/22 verified directly against independent CPU reference)
//       * Adversarial sloc (loc < 0, tl >= tiles, r >= mmax) & out-of-range ids (< 0, >= 128)
//       * Distinct finite non-NaN canary guard rings checked on BOTH incumbent and candidate
//   - Direct sycl::aligned_alloc_device / sycl::free (NO Device::owned, NO pinned/USM-host memory),
//     single shared skip_free, wait_checked / wait_event_checked on EVERY wait including cleanup, ink::now_s().
#include <algorithm>
#include <bit>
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

constexpr size_t GUARD_EL = 32u;
constexpr uint32_t POISON_A = 0x41234567u; // distinct finite non-NaN (~10.2044439f)
constexpr uint32_t POISON_B = 0x41765432u; // distinct finite non-NaN (~15.3955555f)

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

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
        try {
            wait_checked(q, skip_free);
        } catch (...) {
        }
    }
};

// Direct device-USM RAII buffer (NOT registered in Device::owned, NO pinned/host USM).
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

template <class T>
struct HostAlignedBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit HostAlignedBuf(size_t n) : count(n) {
        const size_t raw = std::max<size_t>(1u, n) * sizeof(T);
        const size_t bytes = ((raw + 63u) / 64u) * 64u;
        ptr = static_cast<T *>(std::aligned_alloc(64u, bytes));
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
    }
    ~HostAlignedBuf() { std::free(ptr); }
    HostAlignedBuf(const HostAlignedBuf &) = delete;
    HostAlignedBuf &operator=(const HostAlignedBuf &) = delete;
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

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

// Device-only bit-exact sentinel fill (zero host staging buffer).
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

// On subnormal-stress mode (mode == 1), Xe2 may flush subnormal outputs to same-sign zero identically on both
// incumbent and candidate GPU kernels while x86 CPU keeps subnormals. Allow only that exact FTZ equivalence vs CPU;
// GPU-vs-GPU ALWAYS requires raw uint32_t bit equality (bi == bc).
bool cpu_gpu_match(uint32_t cpu_bits, uint32_t gpu_bits, int mode) noexcept {
    if (cpu_bits == gpu_bits) return true;
    if (mode != 1) return false;
    const float cf = ffrom(cpu_bits);
    if (std::fpclassify(cf) == FP_SUBNORMAL) {
        const uint32_t same_sign_zero = cpu_bits & 0x80000000u;
        return gpu_bits == same_sign_zero;
    }
    return false;
}

void test_plan_validation(int &checks, int &failures) {
    auto ok = [&](bool cond, const char *what) {
        ++checks;
        if (!cond) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL: %s\n", what);
        }
    };
    auto must_throw = [&](auto &&fn, const char *what) {
        ++checks;
        try {
            fn();
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (expected invalid_argument): %s\n", what);
        } catch (const std::invalid_argument &) {
        } catch (const std::exception &e) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (wrong exc '%s'): %s\n", e.what(), what);
        }
    };

    HostAlignedBuf<float> ys(64u * 5u * 8u * 64u);
    HostAlignedBuf<int32_t> sl(64u);
    HostAlignedBuf<int32_t> id(64u);
    HostAlignedBuf<float> wt(64u);
    HostAlignedBuf<float> es(128u);
    HostAlignedBuf<float> yo(8u * 64u);

    auto base_flat = [&]() {
        tp2c::Spec s{};
        s.segmented = false;
        s.y_src = ys.data(); s.y_src_cap = ys.size();
        s.sloc = sl.data(); s.sloc_cap = sl.size();
        s.ids = id.data(); s.ids_cap = id.size();
        s.wts = wt.data(); s.wts_cap = wt.size();
        s.escale = es.data(); s.escale_cap = es.size();
        s.y_out = yo.data(); s.y_out_cap = yo.size();
        s.ntok = 4; s.E = 64;
        return s;
    };
    auto base_seg = [&]() {
        tp2c::Spec s = base_flat();
        s.segmented = true;
        s.tiles = 32; s.nseg = 5; s.mmax = 8;
        return s;
    };

    // Valid cases
    for (int a = 0; a < tp2c::NUM_ARMS; ++a) {
        const auto arm = static_cast<tp2c::Arm>(a);
        ok(tp2c::Plan::make(base_flat(), arm).arm() == arm, "valid flat arm");
        ok(tp2c::Plan::make(base_seg(), arm).arm() == arm, "valid seg arm");
    }
    { auto s = base_flat(); s.sloc = nullptr; s.sloc_cap = 0; ok(tp2c::Plan::make(s).spec().sloc == nullptr, "flat null sloc"); }
    { auto s = base_flat(); s.escale = nullptr; s.escale_cap = 0; ok(tp2c::Plan::make(s).spec().escale == nullptr, "null escale"); }
    // Invalid Arm / ntok / E / wg_c / nseg / tiles / mmax
    must_throw([&] { (void)tp2c::Plan::make(base_flat(), static_cast<tp2c::Arm>(99)); }, "invalid Arm");
    { auto s = base_flat(); s.ntok = 0; must_throw([&] { (void)tp2c::Plan::make(s); }, "ntok=0"); }
    { auto s = base_flat(); s.ntok = 9; must_throw([&] { (void)tp2c::Plan::make(s); }, "ntok=9"); }
    { auto s = base_flat(); s.E = 15; must_throw([&] { (void)tp2c::Plan::make(s); }, "E=15"); }
    { auto s = base_flat(); s.E = 18; must_throw([&] { (void)tp2c::Plan::make(s, tp2c::Arm::SG_BCAST_VEC4); }, "vec4 E%4!=0"); }
    { auto s = base_flat(); s.wg_c = 24; must_throw([&] { (void)tp2c::Plan::make(s); }, "bad wg_c"); }
    { auto s = base_seg(); s.nseg = 4; must_throw([&] { (void)tp2c::Plan::make(s); }, "bad nseg=4"); }
    { auto s = base_seg(); s.tiles = 0; must_throw([&] { (void)tp2c::Plan::make(s); }, "tiles=0"); }
    { auto s = base_seg(); s.mmax = 17; must_throw([&] { (void)tp2c::Plan::make(s); }, "mmax=17"); }
    { auto s = base_seg(); s.sloc = nullptr; must_throw([&] { (void)tp2c::Plan::make(s); }, "seg null sloc"); }
    // Null/misaligned/short/overflow/wrap/overlap
    { auto s = base_flat(); s.y_src = ys.data() + 1; must_throw([&] { (void)tp2c::Plan::make(s, tp2c::Arm::SG_BCAST_VEC4); }, "vec4 y_src misalign"); }
    { auto s = base_flat(); s.y_out = yo.data() + 1; must_throw([&] { (void)tp2c::Plan::make(s, tp2c::Arm::SG_BCAST_VEC4); }, "vec4 y_out misalign"); }
    { auto s = base_flat(); s.y_src_cap = 1; must_throw([&] { (void)tp2c::Plan::make(s); }, "y_src_cap short"); }
    { auto s = base_flat(); s.y_out_cap = 1; must_throw([&] { (void)tp2c::Plan::make(s); }, "y_out_cap short"); }
    { auto s = base_flat(); s.escale_cap = 127; must_throw([&] { (void)tp2c::Plan::make(s); }, "escale_cap short"); }
    { auto s = base_flat(); s.y_src_cap = std::numeric_limits<size_t>::max() / 2u;
      must_throw([&] { (void)tp2c::Plan::make(s); }, "y_src_cap byte overflow"); }
    { auto s = base_flat(); s.y_src = reinterpret_cast<const float *>(static_cast<uintptr_t>(0) - 4096u);
      s.y_src_cap = 4096u;
      must_throw([&] { (void)tp2c::Plan::make(s); }, "y_src address wrap"); }
    { auto s = base_flat(); s.y_out = const_cast<float *>(ys.data()); must_throw([&] { (void)tp2c::Plan::make(s); }, "y_out overlaps y_src"); }
    { auto s = base_flat(); s.y_out = const_cast<float *>(wt.data()); s.y_out_cap = wt.size(); s.ntok = 1; s.E = 16;
      must_throw([&] { (void)tp2c::Plan::make(s); }, "y_out overlaps wts"); }
}

// Scenario modes:
//   0 = normal all-8-active random with repeated experts
//   1 = signed zero (-0.0f) and subnormals across all 8 slots
//   2 = adversarial sloc & ids (0-valid -> +0.0f, 1-valid -> -0.0f, negative sloc, tl>=tiles, r>=mmax, e<0, e>=128)
void run_exact_case(Device &d, bool *skip_free, bool segmented, int nseg, int ntok, int E, bool has_es,
                    int mode, uint64_t seed, int parity, int &checks, int &failures, uint64_t &digest) {
    check_not_poisoned(skip_free);
    const bool run_inc = ((E % 16) == 0); // tp2m::CombinePlan::make requires E % 16 == 0
    const int K = ntok * tp2c::NU_SLOTS;
    const int tiles = segmented ? std::max(8, K) : 0;
    const int mmax = segmented ? 8 : 0;
    const size_t y_src_el = segmented
                                ? (static_cast<size_t>(tiles) * static_cast<size_t>(nseg) * static_cast<size_t>(mmax) * static_cast<size_t>(E))
                                : (static_cast<size_t>(K) * static_cast<size_t>(E));
    const size_t y_out_el = static_cast<size_t>(ntok) * static_cast<size_t>(E);
    const size_t y_tot = GUARD_EL + y_out_el + GUARD_EL;

    // Declare ALL host transfer buffers BEFORE DevBufs & QueueDrainGuard so they strictly outlive GPU drain!
    HostAlignedBuf<float> h_ys(y_src_el);
    HostAlignedBuf<int32_t> h_sl(static_cast<size_t>(K));
    HostAlignedBuf<int32_t> h_id(static_cast<size_t>(K));
    HostAlignedBuf<float> h_wt(static_cast<size_t>(K));
    HostAlignedBuf<float> h_es(static_cast<size_t>(tp2c::NE_EXPERTS));
    HostAlignedBuf<float> h_cpu(y_tot);
    std::vector<float> h_inc(y_tot), h_cand(y_tot);

    Rng rng(seed);
    for (size_t i = 0; i < y_src_el; ++i) h_ys.data()[i] = rng.next_f32(-3.0f, 3.0f);
    for (int i = 0; i < tp2c::NE_EXPERTS; ++i) h_es.data()[i] = 0.5f + 0.01f * static_cast<float>(i);

    for (int t = 0; t < ntok; ++t) {
        for (int k = 0; k < tp2c::NU_SLOTS; ++k) {
            const int s = t * tp2c::NU_SLOTS + k;
            // Intentionally inject duplicate/repeated experts in slots 0/1 and 4/5!
            if (k == 1 || k == 5) h_id.data()[s] = h_id.data()[s - 1];
            else h_id.data()[s] = static_cast<int32_t>(rng.next_u32() % static_cast<uint32_t>(tp2c::NE_EXPERTS));
            h_wt.data()[s] = rng.next_f32(-0.5f, 0.5f);
            if (segmented) {
                const int tl = (t * 4 + (k >> 1)) % tiles;
                const int r = (k + t) % mmax;
                h_sl.data()[s] = (tl << 4) | r;
            } else {
                h_sl.data()[s] = (s << 4);
            }
        }
    }

    if (mode == 1) {
        // Signed zeros (-0.0f) and subnormals
        const float sub_p = ffrom(0x00000003u);
        const float sub_n = ffrom(0x80000005u);
        for (size_t i = 0; i < y_src_el; ++i) {
            const uint32_t sel = static_cast<uint32_t>(i) & 3u;
            h_ys.data()[i] = (sel == 0u) ? -0.0f : (sel == 1u) ? +0.0f : (sel == 2u) ? sub_p : sub_n;
        }
        for (int i = 0; i < K; ++i) h_wt.data()[i] = (i & 1) ? -1.0f : 1.0f;
        for (int i = 0; i < tp2c::NE_EXPERTS; ++i) h_es.data()[i] = (i & 1) ? -1.0f : 1.0f;
    } else if (mode == 2) {
        // Adversarial sloc & ids across tokens:
        //   t == 0: ALL 8 slots invalid (0 active -> must produce +0.0f!)
        //   t == 1 (if ntok > 1): ONLY slot 5 valid, producing -0.0f (must preserve -0.0f!)
        //   other t: mix of negative sloc, tl >= tiles, r >= mmax, ids < 0, ids >= 128, and valid slots
        for (int t = 0; t < ntok; ++t) {
            for (int k = 0; k < tp2c::NU_SLOTS; ++k) {
                const int s = t * tp2c::NU_SLOTS + k;
                if (t == 0) {
                    if (k == 0) h_sl.data()[s] = -1;
                    else if (k == 1) h_sl.data()[s] = -16;
                    else if (k == 2) h_id.data()[s] = -1;
                    else if (k == 3) h_id.data()[s] = 128;
                    else if (k == 4 && segmented) h_sl.data()[s] = (tiles << 4) | 0;
                    else if (k == 5 && segmented) h_sl.data()[s] = (0 << 4) | mmax;
                    else h_sl.data()[s] = -99;
                } else if (t == 1) {
                    if (k == 5) {
                        h_id.data()[s] = 7;
                        h_wt.data()[s] = -1.0f;
                        h_es.data()[7] = 1.0f;
                        if (segmented) {
                            h_sl.data()[s] = (2 << 4) | 3;
                            for (int g = 0; g < nseg; ++g) {
                                const size_t base = (static_cast<size_t>(2 * nseg + g) * static_cast<size_t>(mmax) + 3u) * static_cast<size_t>(E);
                                for (int c = 0; c < E; ++c) h_ys.data()[base + static_cast<size_t>(c)] = +0.0f;
                            }
                        } else {
                            h_sl.data()[s] = (s << 4);
                            for (int c = 0; c < E; ++c) h_ys.data()[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)] = +0.0f;
                        }
                    } else {
                        h_sl.data()[s] = -1;
                    }
                } else {
                    if (k == 0) h_sl.data()[s] = -1;
                    else if (k == 2 && segmented) h_sl.data()[s] = ((tiles + 3) << 4) | 1;
                    else if (k == 4 && segmented) h_sl.data()[s] = (1 << 4) | std::min(15, mmax + 1);
                    else if (k == 6) h_id.data()[s] = 999;
                }
            }
        }
    }

    DevBuf<float> d_ys(d.q, y_src_el, skip_free);
    DevBuf<int32_t> d_sl(d.q, static_cast<size_t>(K), skip_free);
    DevBuf<int32_t> d_id(d.q, static_cast<size_t>(K), skip_free);
    DevBuf<float> d_wt(d.q, static_cast<size_t>(K), skip_free);
    DevBuf<float> d_es(d.q, static_cast<size_t>(tp2c::NE_EXPERTS), skip_free);
    DevBuf<float> d_yr(d.q, y_tot, skip_free), d_yc(d.q, y_tot, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    upload_sync(d.q, d_ys.data(), h_ys.data(), y_src_el, skip_free);
    upload_sync(d.q, d_sl.data(), h_sl.data(), static_cast<size_t>(K), skip_free);
    upload_sync(d.q, d_id.data(), h_id.data(), static_cast<size_t>(K), skip_free);
    upload_sync(d.q, d_wt.data(), h_wt.data(), static_cast<size_t>(K), skip_free);
    upload_sync(d.q, d_es.data(), h_es.data(), static_cast<size_t>(tp2c::NE_EXPERTS), skip_free);

    const uint32_t pr = (parity & 1) ? POISON_B : POISON_A;
    const uint32_t pc = (parity & 1) ? POISON_A : POISON_B;

    // 1. Independent CPU Reference (tp2c8::host_ref::eval)
    for (size_t i = 0; i < y_tot; ++i) h_cpu.data()[i] = ffrom(pr);
    {
        tp2c::Spec hs{};
        hs.segmented = segmented;
        hs.y_src = h_ys.data(); hs.y_src_cap = h_ys.size();
        hs.sloc = h_sl.data(); hs.sloc_cap = h_sl.size();
        hs.ids = h_id.data(); hs.ids_cap = h_id.size();
        hs.wts = h_wt.data(); hs.wts_cap = h_wt.size();
        hs.escale = has_es ? h_es.data() : nullptr;
        hs.escale_cap = has_es ? h_es.size() : 0u;
        hs.y_out = h_cpu.data() + GUARD_EL; hs.y_out_cap = y_out_el;
        hs.ntok = ntok; hs.E = E;
        hs.tiles = tiles; hs.nseg = nseg; hs.mmax = mmax;
        tp2c::host_ref::eval(tp2c::Plan::make(hs, tp2c::Arm::SG_BCAST));
    }

    // 2. Live GPU Incumbent (TP2LocalCombineFlatK / TP2LocalCombineSegK<NS>) whenever E % 16 == 0
    int inc_guard = 0, inc_psurv = 0, inc_cpu_diff = 0;
    if (run_inc) {
        fill_dev_u32_f32(d.q, d_yr.data(), y_tot, pr, skip_free);
        tp2m::CombineSpec cs{};
        cs.segmented = segmented;
        cs.y_src = d_ys.data(); cs.y_src_cap = d_ys.size();
        cs.sloc = d_sl.data(); cs.sloc_cap = d_sl.size();
        cs.ids = d_id.data(); cs.ids_cap = d_id.size();
        cs.wts = d_wt.data(); cs.wts_cap = d_wt.size();
        cs.escale = has_es ? d_es.data() : nullptr;
        cs.escale_cap = has_es ? d_es.size() : 0u;
        cs.y_out = d_yr.data() + GUARD_EL; cs.y_out_cap = y_out_el;
        cs.ntok = ntok; cs.E = E;
        cs.tiles = segmented ? tiles : 0;
        cs.nseg = segmented ? nseg : 0;
        cs.mmax = segmented ? mmax : 0;
        wait_event_checked(tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs)), skip_free);
        download_sync(d.q, h_inc.data(), d_yr.data(), y_tot, skip_free);

        for (size_t i = 0; i < GUARD_EL; ++i) {
            if (fbits(h_inc[i]) != pr) ++inc_guard;
            if (fbits(h_inc[GUARD_EL + y_out_el + i]) != pr) ++inc_guard;
        }
        for (size_t i = 0; i < y_out_el; ++i) {
            const uint32_t bi = fbits(h_inc[GUARD_EL + i]);
            const uint32_t bh = fbits(h_cpu.data()[GUARD_EL + i]);
            if (bi == pr) ++inc_psurv;
            if (!cpu_gpu_match(bh, bi, mode)) ++inc_cpu_diff;
        }
    }

    // 3. Test ALL 3 candidate arms (skipping SG_BCAST_VEC4 only if E % 4 != 0)
    for (int a = 0; a < tp2c::NUM_ARMS; ++a) {
        const auto arm = static_cast<tp2c::Arm>(a);
        if (arm == tp2c::Arm::SG_BCAST_VEC4 && (E % 4) != 0) continue;

        fill_dev_u32_f32(d.q, d_yc.data(), y_tot, pc, skip_free);
        tp2c::Spec sp{};
        sp.segmented = segmented;
        sp.y_src = d_ys.data(); sp.y_src_cap = d_ys.size();
        sp.sloc = d_sl.data(); sp.sloc_cap = d_sl.size();
        sp.ids = d_id.data(); sp.ids_cap = d_id.size();
        sp.wts = d_wt.data(); sp.wts_cap = d_wt.size();
        sp.escale = has_es ? d_es.data() : nullptr;
        sp.escale_cap = has_es ? d_es.size() : 0u;
        sp.y_out = d_yc.data() + GUARD_EL; sp.y_out_cap = y_out_el;
        sp.ntok = ntok; sp.E = E;
        sp.tiles = segmented ? tiles : 0;
        sp.nseg = segmented ? nseg : 0;
        sp.mmax = segmented ? mmax : 0;
        wait_event_checked(tp2c::launch(d.q, tp2c::Plan::make(sp, arm)), skip_free);

        download_sync(d.q, h_cand.data(), d_yc.data(), y_tot, skip_free);
        int diffs_gpu = 0, diffs_cpu = 0, guard_err = inc_guard, psurv = inc_psurv;
        for (size_t i = 0; i < GUARD_EL; ++i) {
            if (fbits(h_cand[i]) != pc) ++guard_err;
            if (fbits(h_cand[GUARD_EL + y_out_el + i]) != pc) ++guard_err;
        }
        for (size_t i = 0; i < y_out_el; ++i) {
            const uint32_t bh = fbits(h_cpu.data()[GUARD_EL + i]);
            const uint32_t bc = fbits(h_cand[GUARD_EL + i]);
            if (run_inc && fbits(h_inc[GUARD_EL + i]) != bc) ++diffs_gpu;
            if (!cpu_gpu_match(bh, bc, mode)) ++diffs_cpu;
            if (bc == pc) ++psurv;
            digest = fnv1a_u64(&bc, sizeof(bc), digest);
        }
        ++checks;
        if (diffs_gpu != 0 || diffs_cpu != 0 || inc_cpu_diff != 0 || guard_err != 0 || psurv != 0) {
            ++failures;
            std::fprintf(stderr,
                         "FAIL arm=%s seg=%d ns=%d M=%d E=%d es=%d mode=%d inc=%d d_gpu=%d d_cpu=%d d_inc=%d guard=%d psurv=%d\n",
                         tp2c::arm_name(arm), (int)segmented, nseg, ntok, E, (int)has_es, mode, (int)run_inc,
                         diffs_gpu, diffs_cpu, inc_cpu_diff, guard_err, psurv);
        }
    }

    // 4. Flat-mode nullptr sloc test (all-8 owned fast-path without reading sloc) when mode != 2
    if (!segmented && mode != 2) {
        for (int a = 0; a < tp2c::NUM_ARMS; ++a) {
            const auto arm = static_cast<tp2c::Arm>(a);
            if (arm == tp2c::Arm::SG_BCAST_VEC4 && (E % 4) != 0) continue;
            fill_dev_u32_f32(d.q, d_yc.data(), y_tot, pc, skip_free);
            tp2c::Spec sp{};
            sp.segmented = false;
            sp.y_src = d_ys.data(); sp.y_src_cap = d_ys.size();
            sp.sloc = nullptr; sp.sloc_cap = 0u;
            sp.ids = d_id.data(); sp.ids_cap = d_id.size();
            sp.wts = d_wt.data(); sp.wts_cap = d_wt.size();
            sp.escale = has_es ? d_es.data() : nullptr;
            sp.escale_cap = has_es ? d_es.size() : 0u;
            sp.y_out = d_yc.data() + GUARD_EL; sp.y_out_cap = y_out_el;
            sp.ntok = ntok; sp.E = E;
            wait_event_checked(tp2c::launch(d.q, tp2c::Plan::make(sp, arm)), skip_free);
            download_sync(d.q, h_cand.data(), d_yc.data(), y_tot, skip_free);
            int diffs_gpu = 0, diffs_cpu = 0, guard_err = 0, psurv = 0;
            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (fbits(h_cand[i]) != pc || fbits(h_cand[GUARD_EL + y_out_el + i]) != pc) ++guard_err;
            }
            for (size_t i = 0; i < y_out_el; ++i) {
                const uint32_t bh = fbits(h_cpu.data()[GUARD_EL + i]);
                const uint32_t bc = fbits(h_cand[GUARD_EL + i]);
                if (run_inc && fbits(h_inc[GUARD_EL + i]) != bc) ++diffs_gpu;
                if (!cpu_gpu_match(bh, bc, mode)) ++diffs_cpu;
                if (bc == pc) ++psurv;
                digest = fnv1a_u64(&bc, sizeof(bc), digest);
            }
            ++checks;
            if (diffs_gpu != 0 || diffs_cpu != 0 || guard_err != 0 || psurv != 0) {
                ++failures;
                std::fprintf(stderr, "FAIL flat_null_sloc arm=%s M=%d E=%d es=%d mode=%d d_gpu=%d d_cpu=%d guard=%d psurv=%d\n",
                             tp2c::arm_name(arm), ntok, E, (int)has_es, mode, diffs_gpu, diffs_cpu, guard_err, psurv);
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const double t0 = ink::now_s();
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        Device d(card);
        bool skip_free = false;

        std::printf("[test_tp2_combine_all8] card=%d mode=%s\n", card,
#ifdef INK_NO_FMA
                    "NO_FMA"
#else
                    "FMA"
#endif
        );

        // Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate on ALL 15 candidate kernels
        (void)query_kernel_spill<tp2m::TP2LocalCombineFlatK>(d, "INC::TP2LocalCombineFlatK");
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
        check_arm.template operator()<tp2c::Arm::SG_BCAST>();
        check_arm.template operator()<tp2c::Arm::UNIFORM>();
        check_arm.template operator()<tp2c::Arm::SG_BCAST_VEC4>();
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/%d candidate kernels failed 0 B private & 0 B spill gate!\n",
                         spill_fails, spill_checked);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (%d/%d candidate kernels 0 B private & 0 B spill)\n",
                    spill_checked, spill_checked);

        // Stage 2: Live Sysman Free VRAM Preflight
        {
            const size_t need_bytes = (64ull * 5ull * 8ull * 2304ull * sizeof(float)) + (128ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  need=%zu MiB\n", free_bytes >> 20, need_bytes >> 20);
            if (free_bytes < need_bytes) throw std::runtime_error("insufficient free VRAM");
        }

        // Stage 3: Plan Validation + Comprehensive GPU/CPU Bit-Exactness
        int checks = 0, failures = 0, parity = 0;
        uint64_t digest = 14695981039346656037ull;
        test_plan_validation(checks, failures);

        // 3a. All M=1..8 x Flat + Seg NS in {1, 2, 3, 5} x has_es in {false, true} at E=2304 (GPU incumbent + CPU ref)
        for (int M = 1; M <= 8; ++M) {
            for (bool es : {false, true}) {
                run_exact_case(d, &skip_free, false, 0, M, 2304, es, 0, 1000u + static_cast<uint64_t>(M * 10 + es),
                               parity++, checks, failures, digest);
                for (int ns : {1, 2, 3, 5}) {
                    run_exact_case(d, &skip_free, true, ns, M, 2304, es, 0,
                                   2000u + static_cast<uint64_t>(M * 100 + ns * 10 + es),
                                   parity++, checks, failures, digest);
                }
            }
        }
        // 3b. Modes 1 (signed zero / subnormals) & 2 (hostile sloc/ids, 0-valid +0.0f, 1-valid -0.0f) at E=32 & E=2304
        //     verified against BOTH live GPU incumbent AND CPU reference!
        for (int E : {32, 2304}) {
            for (int M : {1, 2, 4, 8}) {
                for (int mode : {1, 2}) {
                    for (bool es : {false, true}) {
                        run_exact_case(d, &skip_free, false, 0, M, E, es, mode,
                                       5000u + static_cast<uint64_t>(E + M * 100 + mode * 10 + es),
                                       parity++, checks, failures, digest);
                        for (int ns : {1, 2, 3, 5}) {
                            run_exact_case(d, &skip_free, true, ns, M, E, es, mode,
                                           6000u + static_cast<uint64_t>(E + M * 1000 + ns * 100 + mode * 10 + es),
                                           parity++, checks, failures, digest);
                        }
                    }
                }
            }
        }
        // 3c. Non-16-multiple E=20 (all 3 arms) & E=22 (scalar arms) verified directly against CPU reference
        for (int E : {20, 22}) {
            for (int M : {1, 2, 8}) {
                for (int mode : {0, 1, 2}) {
                    run_exact_case(d, &skip_free, false, 0, M, E, true, mode,
                                   7000u + static_cast<uint64_t>(E * 100 + M * 10 + mode),
                                   parity++, checks, failures, digest);
                    run_exact_case(d, &skip_free, true, 5, M, E, true, mode,
                                   7500u + static_cast<uint64_t>(E * 100 + M * 10 + mode),
                                   parity++, checks, failures, digest);
                }
            }
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) {
            std::fprintf(stderr, "test_tp2_combine_all8 error: queue drain failed\n");
            return 1;
        }
        std::printf("TEST_TP2_COMBINE_ALL8: %d/%d PASS (%d FAIL) digest=0x%016llx elapsed=%.2fs\n",
                    checks - failures, checks, failures, static_cast<unsigned long long>(digest), ink::now_s() - t0);
        std::printf("QUEUE_DRAIN_OK\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_tp2_combine_all8 error: %s\n", e.what());
        return 1;
    }
}
