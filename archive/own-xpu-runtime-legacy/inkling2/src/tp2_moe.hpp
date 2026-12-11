#pragma once
// tp2_moe.hpp: Win #45 — Symmetric Lockstep 2xB70 TP=2 MoE + Column-Split Output Runtime (INK_TP2=<c0>,<c1>).
// Namespace: ink::tp2m
//
// STRICT HARDWARE SAFETY:
//   - ZERO GPU P2P / peer_access.
//   - ZERO pinned / USM-host memory (no sycl::malloc_host / usm::alloc::host).
//   - Ordinary pageable host buffers (std::vector<float>) + q.memcpy + q.wait_and_throw ONLY.
//   - 2-thread coordinator (Card1Worker) with abort-on-error TwoThreadBarrier so neither thread can ever deadlock.
//   - shared_ptr-backed latching sycl::async_handler on both TP=2 queues (wired into Device::check_async() inside #ifndef INK_WIDE_MULTI).
//
// OPT-IN NUMERICAL CONTRACT (INK_TP2=<c0>,<c1>):
//   - Default 1xB70 remains 100% bit-exact (0 ULP).
//   - Opt-in INK_TP2 splits experts [0,64) vs [64,128) with local weighted partial reduction + identical (card0 + card1)
//     add-reduce on both cards. This guarantees:
//       * 0-ULP batch invariance across M=1..8 (lossless speculative verification: check(M=2..8) == plain M=1 bits),
//       * 0-ULP lockstep identity between Card 0 and Card 1 across every layer and step,
//       * expected ~1e-7 associative FP32 rounding vs 1-card sequential 0..7 slot order (same class as baseline-v2/v6).
//
// Kernels (all sub_group_size<16>, targets 0 spills under grf_size<128>):
//   - TP2FilterGroupK      : 1-WG (128 threads) fused [e_lo, e_hi) expert filter + MoeGroups builder (sloc=-1 off-card)
//   - TP2LocalCombineFlatK : M=1..8 flat Y[K, E] local weighted combine (NVFP4 M=1 and XQ layers 20-23 M=1..8)
//   - TP2LocalCombineSegK  : M=2..8 segmented S local weighted combine (NVFP4 YSeg, exact combine_seg order)
//   - TP2AddReduceK        : elementwise y_out[i] = y_a[i] + y_b[i] (identical operand order on both cards!)
//   - TP2ConvTailK         : 4-tap depthwise post-FFN conv + residual + state save from pre-combined moe_sum
//                            (0 ULP bit-identical to fz::ffn_tail in BOTH FMA and -DINK_NO_FMA!)
//
// Host-only mode: define INK_TP2M_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are leaked by this header.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#define INK_TP2M_X86_SIMD 1
#endif

#if defined(INK_TP2M_HOST_ONLY) && !defined(INK_ROUTE_GRP_HOST_ONLY)
#define INK_ROUTE_GRP_HOST_ONLY 1
#define INK_TP2M_SET_RGO_HOST_ONLY 1
#endif
#include "moe_route_group_opt.hpp"
#ifdef INK_TP2M_SET_RGO_HOST_ONLY
#undef INK_ROUTE_GRP_HOST_ONLY
#undef INK_TP2M_SET_RGO_HOST_ONLY
#endif

#ifndef INK_TP2M_HOST_ONLY
#include "device.hpp"
#include "xmx_moe.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::tp2m {

inline constexpr int SG_SIZE = 16;
inline constexpr int TP_MAX = 4;               // max supported symmetric tensor-parallel world size (2 or 4)
inline constexpr int NE_EXPERTS = 128;
inline constexpr int NU_SLOTS = 8;
inline constexpr int CUT_DEFAULT = 64;         // TP=2 default split: Card 0 [0, 64), Card 1 [64, 128)
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 8;
inline constexpr int K_MAX = M_MAX * NU_SLOTS; // 64
inline constexpr int E_MIN = 16;
inline constexpr int E_MAX = 16384;
inline constexpr int NSEG_MAX = 16;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int WG_COMBINE = 128;
inline constexpr int WG_ADD_CONV = 32;         // 2D TP2AddConvTailK/TP2ConvTailK WG=(1,32): 72 WGs @ M=1, 576 WGs @ M=8
inline constexpr int WG_COMB_1 = 32;           // TP2LocalCombine at M=1: 72 WGs across 32 Xe2-cores
inline constexpr int WG_COMB_M = 64;           // TP2LocalCombine at M=2..8: 72..288 WGs
inline constexpr int PF_CHUNK = 2048;          // tokens per prefill host-staging chunk (18.9 MB/buf, 4x fewer syncs)
inline constexpr int PF_TT = 64;               // token stripe size for TP2ConvTailLargeK
inline constexpr int PF_MAX_TOK = 65536;       // upper bound on prefill tokens per step
inline constexpr int PF_MOE_TS = 16;           // slots per tile in prefill (matches MOE_TS)
inline constexpr uint32_t SPIN_BARRIER_ITERS = 8192u; // ~130-200 us Zen-5 spin before yield (avoids mid-step syscall jitter)
inline constexpr uint32_t SPIN_WORKER_ITERS = 8192u;  // ~130-200 us Zen-5 spin before futex park (0% idle server CPU)
inline constexpr size_t PAGE_ALIGN = 4096u;           // Win #53C: ordinary pageable 4096B alignment (ZERO mlock/malloc_host)
inline constexpr size_t SHARED_SUM_MIN = 4096u;       // Win #53C: TP=4 SHARED_SUM threshold (M>=2; M=1 stays duplicate)
inline constexpr int POLL_US_DEFAULT = 300;           // Win #53C: bounded user-space event-poll cap before OS sleep fallback
inline constexpr int POLL_US_MAX = 100000;            // Win #53C: hard 100 ms upper bound for INK_TP_POLL_US

// Ordinary pageable 4096-byte page-aligned C++20 allocator (ZERO mlock / ZERO malloc_host / ZERO GPU P2P).
template <class T, size_t Align = PAGE_ALIGN>
struct PageAlignedAllocator {
    using value_type = T;
    static_assert(Align >= alignof(T) && (Align & (Align - 1u)) == 0u,
                  "tp2m::PageAlignedAllocator: Align must be a power of two >= alignof(T)");

    PageAlignedAllocator() noexcept = default;
    template <class U>
    explicit PageAlignedAllocator(const PageAlignedAllocator<U, Align> &) noexcept {}

    [[nodiscard]] T *allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = (n == 0u) ? Align : (n * sizeof(T));
        return static_cast<T *>(::operator new(bytes, std::align_val_t{Align}));
    }
    void deallocate(T *p, size_t) noexcept {
        if (p) ::operator delete(p, std::align_val_t{Align});
    }
    template <class U>
    bool operator==(const PageAlignedAllocator<U, Align> &) const noexcept {
        return true;
    }
    template <class U>
    struct rebind {
        using other = PageAlignedAllocator<U, Align>;
    };
};

template <class T, size_t Align = PAGE_ALIGN>
using PageAlignedVec = std::vector<T, PageAlignedAllocator<T, Align>>;

// ---- shared scalar arithmetic helpers --------------------------------------------------------------------------

#ifdef INK_TP2M_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
#endif

// Exact tie-breaking greedy argmax merge between Card 0 [0, r1_off) and Card 1 [r1_off, vocab):
// Card 0's lower index wins ties (matches 1-card ops::argmax_rows2 bit-for-bit).
inline int32_t merge_argmax_pair(float v0, int32_t i0, float v1, int32_t i1, int32_t r1_off) noexcept {
    return (v1 > v0) ? (i1 + r1_off) : i0;
}

// Generalized N-way exact tie-breaking greedy argmax merge across ranks [0, tp_world) owning contiguous
// [r * chunk_vocab, (r + 1) * chunk_vocab) chunks. Lower global token ID strictly wins ties.
inline int32_t merge_argmax_n(const float *vals, const int32_t *idxs, int tp_world, int32_t chunk_vocab) noexcept {
    float best_v = vals[0];
    int32_t best_id = idxs[0];
    for (int r = 1; r < tp_world; ++r) {
        if (vals[r] > best_v) {
            best_v = vals[r];
            best_id = idxs[r] + r * chunk_vocab;
        }
    }
    return best_id;
}

// Exact pairwise-tree 4-way FP32 host reduction: out[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]).
// Executed identically on every rank's Zen-5 core with strict IEEE-754 order (no -ffast-math reassociation),
// guaranteeing 0-ULP bit-identity across scalar/AVX2/AVX-512F for all finite, signed-zero, and infinite inputs
// (distinct quiet-NaN payload selection is ISA/operand-order defined), Card0..3 lockstep, and M=1..8 batch-invariance.
inline void reduce_sum_f32_4_scalar(const float *__restrict__ p0, const float *__restrict__ p1,
                                    const float *__restrict__ p2, const float *__restrict__ p3,
                                    float *__restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const float s01 = add_f32(p0[i], p1[i]);
        const float s23 = add_f32(p2[i], p3[i]);
        out[i] = add_f32(s01, s23);
    }
}

#ifdef INK_TP2M_X86_SIMD
__attribute__((target("avx2")))
inline void reduce_sum_f32_4_avx2(const float *__restrict__ p0, const float *__restrict__ p1,
                                  const float *__restrict__ p2, const float *__restrict__ p3,
                                  float *__restrict__ out, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 v0 = _mm256_loadu_ps(p0 + i);
        const __m256 v1 = _mm256_loadu_ps(p1 + i);
        const __m256 v2 = _mm256_loadu_ps(p2 + i);
        const __m256 v3 = _mm256_loadu_ps(p3 + i);
        const __m256 s01 = _mm256_add_ps(v0, v1);
        const __m256 s23 = _mm256_add_ps(v2, v3);
        _mm256_storeu_ps(out + i, _mm256_add_ps(s01, s23));
    }
    for (; i < n; ++i) {
        const float s01 = add_f32(p0[i], p1[i]);
        const float s23 = add_f32(p2[i], p3[i]);
        out[i] = add_f32(s01, s23);
    }
}

__attribute__((target("avx512f")))
inline void reduce_sum_f32_4_avx512(const float *__restrict__ p0, const float *__restrict__ p1,
                                    const float *__restrict__ p2, const float *__restrict__ p3,
                                    float *__restrict__ out, size_t n) noexcept {
    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m512 v0 = _mm512_loadu_ps(p0 + i);
        const __m512 v1 = _mm512_loadu_ps(p1 + i);
        const __m512 v2 = _mm512_loadu_ps(p2 + i);
        const __m512 v3 = _mm512_loadu_ps(p3 + i);
        const __m512 s01 = _mm512_add_ps(v0, v1);
        const __m512 s23 = _mm512_add_ps(v2, v3);
        _mm512_storeu_ps(out + i, _mm512_add_ps(s01, s23));
    }
    for (; i < n; ++i) {
        const float s01 = add_f32(p0[i], p1[i]);
        const float s23 = add_f32(p2[i], p3[i]);
        out[i] = add_f32(s01, s23);
    }
}

// Runtime SIMD dispatch tier: 2 = AVX-512F + AVX2 (16/8 f32/iter), 1 = AVX2 (8 f32/iter), 0 = scalar.
inline int reduce_sum_simd_tier() noexcept {
    static const int tier = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return tier;
}
#else
inline int reduce_sum_simd_tier() noexcept { return 0; }
#endif

// Win #53C / #59B-v2: Legacy threshold constants kept at 4096u for backward compatibility; Win #59B-v2 lowers the
// runtime dispatch threshold to REDUCE4_SIMD_LOW_MIN (256u, gated by INK_TP_REDUCE_SIMD_LOW=1 default) so TP=4
// M=1..7 slices (1,152..4,032 floats) hit Zen-5 AVX-512F/AVX2 instead of falling back to baseline SSE2.
inline constexpr size_t REDUCE4_AVX2_MIN = 4096u;
inline constexpr size_t REDUCE4_SIMD_MIN = 4096u;
inline constexpr size_t REDUCE4_SIMD_LOW_MIN = 256u;

inline size_t reduce4_simd_min() noexcept {
    static const size_t thresh = []() noexcept -> size_t {
        const char *v = std::getenv("INK_TP_REDUCE_SIMD_LOW");
        if (!v) return REDUCE4_SIMD_LOW_MIN;
        if (v[0] == '1' && v[1] == '\0') return REDUCE4_SIMD_LOW_MIN;
        // Strict 0/1: "0" (or any malformed string rejected upfront by live_plan.hpp) falls back to REDUCE4_SIMD_MIN.
        return REDUCE4_SIMD_MIN;
    }();
    return thresh;
}

inline void reduce_sum_f32_4(const float *__restrict__ p0, const float *__restrict__ p1,
                             const float *__restrict__ p2, const float *__restrict__ p3,
                             float *__restrict__ out, size_t n) noexcept {
#ifdef INK_TP2M_X86_SIMD
    const int tier = reduce_sum_simd_tier();
    const size_t min_n = reduce4_simd_min();
    if (tier >= 2 && n >= min_n) {
        reduce_sum_f32_4_avx512(p0, p1, p2, p3, out, n);
        return;
    }
    if (tier >= 1 && n >= min_n) {
        reduce_sum_f32_4_avx2(p0, p1, p2, p3, out, n);
        return;
    }
#endif
    reduce_sum_f32_4_scalar(p0, p1, p2, p3, out, n);
}

// Disjoint 16-float (64-byte cache-line) aligned partition of [0, total) across ranks 0..world-1 (exact union == [0, total)).
inline void partition_range_16(size_t total, int rank, int world, size_t &lo, size_t &hi) noexcept {
    if (world <= 1 || total == 0u || rank < 0 || rank >= world) {
        lo = (rank == 0) ? 0u : total;
        hi = total;
        return;
    }
    const size_t n16 = (total + 15u) / 16u;
    const size_t b_lo = (n16 * static_cast<size_t>(rank)) / static_cast<size_t>(world);
    const size_t b_hi = (n16 * static_cast<size_t>(rank + 1)) / static_cast<size_t>(world);
    lo = std::min(total, b_lo * 16u);
    hi = (rank + 1 == world) ? total : std::min(total, b_hi * 16u);
}

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// Win #53C: Lock-free fast-path async error latch (zero mutex locks on error-free hot path).
struct AsyncErrState {
    alignas(64) std::atomic<bool> has_err{false};
    std::mutex mu;
    std::exception_ptr err;

    void latch(std::exception_ptr ep) noexcept {
        if (!ep) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!err) {
            err = ep;
            has_err.store(true, std::memory_order_release);
        }
    }

    void rethrow() {
        if (!has_err.load(std::memory_order_acquire)) return;
        std::exception_ptr e;
        {
            std::lock_guard<std::mutex> lk(mu);
            e = err;
            err = nullptr;
            has_err.store(false, std::memory_order_release);
        }
        if (e) std::rethrow_exception(e);
    }
};

enum class PollOutcome : int {
    IMMEDIATE = 0, // already complete on first status query (0 spins, 0 kernel sleep)
    POLLED = 1,    // completed during bounded user-space spin (0 kernel sleep)
    WAITED = 2,    // fell back to blocking wait (poll_us == 0 or exceeded poll_us)
};

// Win #53C: Bounded user-space event-poll driver.
// Always executes wait_fn() as a completion fence (even if is_complete_fn() throws!) so in-flight DMA
// completes before returning/unwinding and runtime exceptions are NEVER swallowed; bounded by poll_us
// so long prefill / idle burns 0.0% CPU.
template <class IsCompleteFn, class WaitFn, class PauseFn = void (*)()>
inline PollOutcome poll_complete_bounded(IsCompleteFn &&is_complete_fn, WaitFn &&wait_fn, int poll_us,
                                         PauseFn &&pause_fn = cpu_pause) {
    std::exception_ptr poll_err;
    PollOutcome outcome = PollOutcome::WAITED;
    if (poll_us > 0) {
        try {
            if (is_complete_fn()) {
                outcome = PollOutcome::IMMEDIATE;
            } else {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(poll_us);
                uint32_t iter = 0;
                while (true) {
                    if (is_complete_fn()) {
                        outcome = PollOutcome::POLLED;
                        break;
                    }
                    if ((++iter & 15u) == 0u && std::chrono::steady_clock::now() >= deadline) break;
                    pause_fn();
                }
            }
        } catch (...) {
            poll_err = std::current_exception();
        }
    }
    std::exception_ptr wait_err;
    try {
        wait_fn();
    } catch (...) {
        wait_err = std::current_exception();
    }
    if (poll_err) std::rethrow_exception(poll_err);
    if (wait_err) std::rethrow_exception(wait_err);
    return outcome;
}

// Win #53C: Combined poll + wait completion fence + AsyncErrState check.
// Guarantees BOTH wait_fn() AND st->rethrow() are attempted even if is_complete_fn() or wait_fn() throws.
template <class IsCompleteFn, class WaitFn, class PauseFn = void (*)()>
inline PollOutcome poll_and_check_async(IsCompleteFn &&is_complete_fn, WaitFn &&wait_fn,
                                        AsyncErrState *st, int poll_us, PauseFn &&pause_fn = cpu_pause) {
    return poll_complete_bounded(
        std::forward<IsCompleteFn>(is_complete_fn),
        [&]() {
            std::exception_ptr wait_err;
            try {
                wait_fn();
            } catch (...) {
                wait_err = std::current_exception();
            }
            if (st) st->rethrow();
            if (wait_err) std::rethrow_exception(wait_err);
        },
        poll_us, std::forward<PauseFn>(pause_fn));
}

// Alternates double-buffered host staging slot per actual TP exchange (race-free even under mixed TP/replicated layers).
inline constexpr int next_exchange_slot(int &exch_idx) noexcept {
    return (exch_idx++) & 1;
}

// Strict parser for INK_TP2=<c0>,<c1> (expected_world=2) and INK_TP4=<c0>,<c1>,<c2>,<c3> (expected_world=4).
// Returns false if env is nullptr, empty, or "0"; throws std::invalid_argument on any malformed/duplicate/OOB value.
inline bool parse_tp_cards(const char *env, int expected_world, int n_gpus, int *cards_out) {
    if (expected_world != 2 && expected_world != 4)
        throw std::invalid_argument("parse_tp_cards: expected_world must be 2 or 4");
    if (!cards_out)
        throw std::invalid_argument("parse_tp_cards: null cards_out");
    for (int i = 0; i < expected_world; ++i) cards_out[i] = -1;
    if (!env || env[0] == '\0') return false;
    if (std::strcmp(env, "0") == 0) return false;
    const char *tag = (expected_world == 4) ? "INK_TP4" : "INK_TP2";
    const char *fmt = (expected_world == 4) ? "'<c0>,<c1>,<c2>,<c3>'" : "'<card0>,<card1>'";
    const char *p = env;
    const char *end = env + std::strlen(env);
    for (int k = 0; k < expected_world; ++k) {
        const char *comma = std::strchr(p, ',');
        const char *tok_end = (k < expected_world - 1) ? comma : end;
        if (k < expected_world - 1 && !comma) {
            throw std::invalid_argument(std::string(tag) + ": expected " + fmt + " (expected " +
                                        std::to_string(expected_world) + " comma-separated card ids), got '" + env + "'");
        }
        if (k == expected_world - 1 && comma != nullptr) {
            throw std::invalid_argument(std::string(tag) + ": too many card ids (expected " + fmt + "), got '" + env + "'");
        }
        if (p == tok_end) {
            throw std::invalid_argument(std::string(tag) + ": empty card id in '" + env + "'");
        }
        for (const char *q = p; q < tok_end; ++q) {
            if (*q < '0' || *q > '9')
                throw std::invalid_argument(std::string(tag) + ": non-digit card id in '" + env + "'");
        }
        errno = 0;
        char *ep = nullptr;
        const long v = std::strtol(p, &ep, 10);
        if (errno != 0 || ep != tok_end || v < 0 || v >= n_gpus) {
            throw std::invalid_argument(std::string(tag) + ": card id out of range [0, " +
                                        std::to_string(n_gpus - 1) + "] in '" + env + "'");
        }
        const int cid = static_cast<int>(v);
        for (int prev = 0; prev < k; ++prev) {
            if (cards_out[prev] == cid)
                throw std::invalid_argument(std::string(tag) + ": card ids must be distinct in '" + env + "'");
        }
        cards_out[k] = cid;
        if (comma) p = comma + 1;
    }
    return true;
}

inline bool parse_tp2_cards(const char *env, int n_gpus, int &c0, int &c1) {
    int tmp[2] = {-1, -1};
    const bool ok = parse_tp_cards(env, 2, n_gpus, tmp);
    c0 = tmp[0];
    c1 = tmp[1];
    return ok;
}

inline bool parse_tp4_cards(const char *env, int n_gpus, int cards[4]) {
    return parse_tp_cards(env, 4, n_gpus, cards);
}

// Strict parser for INK_TP_POLL_US (bounded user-space poll microseconds in [0, POLL_US_MAX]).
// Returns POLL_US_DEFAULT if env is nullptr or empty; throws std::invalid_argument on non-digit or out-of-range values.
inline int parse_tp_poll_us(const char *env) {
    if (!env || env[0] == '\0') return POLL_US_DEFAULT;
    for (const char *p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9')
            throw std::invalid_argument(std::string("INK_TP_POLL_US: expected non-negative integer in [0, ") +
                                        std::to_string(POLL_US_MAX) + "], got '" + env + "'");
    }
    errno = 0;
    char *ep = nullptr;
    const long v = std::strtol(env, &ep, 10);
    if (errno != 0 || !ep || *ep != '\0' || v < 0 || v > POLL_US_MAX) {
        throw std::invalid_argument(std::string("INK_TP_POLL_US: out of range [0, ") +
                                    std::to_string(POLL_US_MAX) + "], got '" + env + "'");
    }
    return static_cast<int>(v);
}

// ---- host-side N-thread coordinator (hybrid spin-then-futex-park) & abort-safe spin barrier --------------------

inline void spin_pause_n(uint32_t &spins, uint32_t limit) noexcept {
    if (spins < limit) {
        ++spins;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    } else {
        std::this_thread::yield();
    }
}

inline void spin_pause(uint32_t &spins) noexcept {
    spin_pause_n(spins, SPIN_BARRIER_ITERS);
}

// Dedicated secondary abort exception thrown by SyncBarrier::arrive() so WorkerPool always rethrows the
// originating root-cause exception rather than masking a peer's failure with another rank's PeerAbortedError.
struct PeerAbortedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Reusable N-thread (2 or 4) acquire/release spin-barrier with immediate abort-on-error (deadlock-impossible).
// Separate 64-byte cache lines eliminate spin-vs-arrive false sharing across 2/4 concurrent TP threads.
struct SyncBarrier {
    alignas(64) std::atomic<uint64_t> phase{0};
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<bool> aborted{false};
    int n_ranks = 2;

    SyncBarrier() = default;
    explicit SyncBarrier(int ranks) { init(ranks); }
    SyncBarrier(const SyncBarrier &) = delete;
    SyncBarrier &operator=(const SyncBarrier &) = delete;

    void init(int ranks) {
        if (ranks != 2 && ranks != 4)
            throw std::invalid_argument("tp2m::SyncBarrier: ranks must be 2 or 4");
        n_ranks = ranks;
        reset();
    }

    void reset() noexcept {
        aborted.store(false, std::memory_order_relaxed);
        arrived.store(0, std::memory_order_relaxed);
        phase.store(0, std::memory_order_relaxed);
    }

    void abort() noexcept {
        aborted.store(true, std::memory_order_release);
    }

    bool wait() noexcept {
        const uint64_t cur = phase.load(std::memory_order_acquire);
        if (aborted.load(std::memory_order_acquire)) return false;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == n_ranks - 1) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(cur + 1ull, std::memory_order_release);
            return !aborted.load(std::memory_order_acquire);
        }
        uint32_t spins = 0;
        while (phase.load(std::memory_order_acquire) == cur) {
            if (aborted.load(std::memory_order_acquire)) return false;
            spin_pause_n(spins, SPIN_BARRIER_ITERS);
        }
        return !aborted.load(std::memory_order_acquire);
    }

    void arrive(const char *msg = "tp: peer aborted at barrier") {
        if (!wait()) throw PeerAbortedError(msg);
    }
};
using TwoThreadBarrier = SyncBarrier;

// Persistent worker pool driving peer cards (1 worker for TP=2, 3 workers for TP=4) concurrently with Rank 0.
// Hybrid spin-then-futex-park: spins SPIN_WORKER_ITERS (~130-200 us) on hot paths (<0.5 us dispatch, 0 syscalls),
// then parks on condition_variable (0% idle CPU between server requests). Lost wakeups prevented via Dekker seq_cst.
// RAII join on destruction, originating root-cause exception propagation across all ranks.
struct WorkerPool {
    struct alignas(64) Slot {
        std::atomic<uint64_t> req_seq{0};
        std::atomic<uint64_t> done_seq{0};
        std::atomic<bool> parked{false};
        std::atomic<bool> stop{false};
        std::mutex mtx;
        std::condition_variable cv;
        void (*thunk)(void *, int) = nullptr;
        void *ctx = nullptr;
        int rank = 0;
        std::exception_ptr err;
        std::thread thr;
    };

    std::array<std::unique_ptr<Slot>, TP_MAX - 1> slots{};
    int n_workers = 0;

    static bool is_peer_abort(const std::exception_ptr &ep) noexcept {
        if (!ep) return false;
        try {
            std::rethrow_exception(ep);
        } catch (const PeerAbortedError &) {
            return true;
        } catch (...) {
            return false;
        }
    }

    WorkerPool() = default;
    explicit WorkerPool(int workers) { init(workers); }

    void shutdown() noexcept {
        for (int w = 0; w < n_workers; ++w) {
            if (!slots[w]) continue;
            Slot &s = *slots[w];
            {
                std::lock_guard<std::mutex> lk(s.mtx);
                s.stop.store(true, std::memory_order_seq_cst);
            }
            s.cv.notify_one();
            if (s.thr.joinable()) s.thr.join();
            slots[w].reset();
        }
        n_workers = 0;
    }

    void init(int workers) {
        if (workers < 1 || workers > TP_MAX - 1)
            throw std::invalid_argument("tp2m::WorkerPool: workers must be in [1, 3]");
        if (n_workers == workers) return;
        shutdown();
        int started = 0;
        try {
            for (int w = 0; w < workers; ++w) {
                slots[w] = std::make_unique<Slot>();
                Slot *sp = slots[w].get();
                sp->rank = w + 1;
                sp->thr = std::thread([sp]() {
                    uint64_t seen = 0;
                    while (true) {
                        uint32_t spins = 0;
                        uint64_t cur = sp->req_seq.load(std::memory_order_acquire);
                        while (cur == seen) {
                            if (sp->stop.load(std::memory_order_acquire)) return;
                            if (spins < SPIN_WORKER_ITERS) {
                                spin_pause_n(spins, SPIN_WORKER_ITERS);
                            } else {
                                std::unique_lock<std::mutex> lk(sp->mtx);
                                sp->parked.store(true, std::memory_order_seq_cst);
                                cur = sp->req_seq.load(std::memory_order_seq_cst);
                                if (cur != seen || sp->stop.load(std::memory_order_seq_cst)) {
                                    sp->parked.store(false, std::memory_order_relaxed);
                                    break;
                                }
                                sp->cv.wait(lk, [sp, seen]() {
                                    return sp->req_seq.load(std::memory_order_acquire) != seen ||
                                           sp->stop.load(std::memory_order_acquire);
                                });
                                sp->parked.store(false, std::memory_order_relaxed);
                            }
                            cur = sp->req_seq.load(std::memory_order_acquire);
                        }
                        if (sp->stop.load(std::memory_order_acquire) && cur == seen) return;
                        seen = cur;
                        sp->err = nullptr;
                        try {
                            sp->thunk(sp->ctx, sp->rank);
                        } catch (...) {
                            sp->err = std::current_exception();
                        }
                        sp->done_seq.store(seen, std::memory_order_release);
                    }
                });
                ++started;
            }
        } catch (...) {
            for (int w = 0; w < workers; ++w) {
                if (!slots[w]) continue;
                Slot &s = *slots[w];
                if (w < started) {
                    {
                        std::lock_guard<std::mutex> lk(s.mtx);
                        s.stop.store(true, std::memory_order_seq_cst);
                    }
                    s.cv.notify_one();
                    if (s.thr.joinable()) s.thr.join();
                }
                slots[w].reset();
            }
            n_workers = 0;
            throw;
        }
        n_workers = workers;
    }

    ~WorkerPool() { shutdown(); }
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    template <class F>
    void run_all(int tp_world, F &&fn_by_rank) {
        if (tp_world < 2 || tp_world > TP_MAX || tp_world - 1 > n_workers)
            throw std::invalid_argument("tp2m::WorkerPool::run_all: invalid tp_world or uninitialized pool");
        using FT = std::remove_reference_t<F>;
        FT &ref = fn_by_rank;
        uint64_t next_seq[TP_MAX - 1]{};
        for (int w = 0; w < tp_world - 1; ++w) {
            Slot &s = *slots[w];
            s.ctx = &ref;
            s.thunk = [](void *p, int r) { (*static_cast<FT *>(p))(r); };
            const uint64_t next = s.req_seq.load(std::memory_order_relaxed) + 1ull;
            next_seq[w] = next;
            s.req_seq.store(next, std::memory_order_seq_cst);
            if (s.parked.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(s.mtx);
                s.cv.notify_one();
            }
        }

        std::exception_ptr errs[TP_MAX]{};
        try {
            ref(0);
        } catch (...) {
            errs[0] = std::current_exception();
        }

        for (int w = 0; w < tp_world - 1; ++w) {
            Slot &s = *slots[w];
            uint32_t spins = 0;
            while (s.done_seq.load(std::memory_order_acquire) != next_seq[w]) {
                spin_pause_n(spins, SPIN_BARRIER_ITERS);
            }
            errs[w + 1] = s.err;
            s.err = nullptr;
        }
        // Always prefer the first originating root-cause exception over any secondary PeerAbortedError.
        for (int r = 0; r < tp_world; ++r) {
            if (errs[r] && !is_peer_abort(errs[r])) std::rethrow_exception(errs[r]);
        }
        for (int r = 0; r < tp_world; ++r) {
            if (errs[r]) std::rethrow_exception(errs[r]);
        }
    }

    template <class F0, class F1>
    void run_pair(F0 &&f0, F1 &&f1) {
        if (n_workers < 1) init(1);
        run_all(2, [&](int r) {
            if (r == 0) f0();
            else f1();
        });
    }
};

struct Card1Worker : WorkerPool {
    Card1Worker() : WorkerPool(1) {}
};

// Pure 64-bit overflow-checked byte-range slicer for Win #46 / Win #48 TP=2 & TP=4 weight upload:
//   - 3D MoE expert tensors (.ffn_gate_up_exps.weight / .ffn_down_exps.weight, ne[2]==128):
//       tp_world==2: rank 0 gets [0, cut), rank 1 gets [cut, 128).
//       tp_world==4: cut must be 32 (128/4); rank r gets [r*32, (r+1)*32).
//   - 2D output.weight (ne[1]==vocab_padded):
//       rank 0 keeps full output.weight (for DFlash2/DSpark shortlist & fallback),
//       rank r >= 1 gets chunk [r * (vocab_padded/tp_world), (r+1) * (vocab_padded/tp_world)).
// Returns true iff the tensor should be sliced; throws std::invalid_argument on corrupted dimensions/overflow.
inline bool slice_tensor_bounds(const std::string &name, int n_dims, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                                uint64_t row_bytes, uint64_t total_bytes, int rank, int cut, int vocab_padded,
                                uint64_t &out_off, uint64_t &out_len, int64_t &out_ne1, int64_t &out_ne2,
                                int tp_world = 2) {
    out_off = 0; out_len = total_bytes; out_ne1 = ne1; out_ne2 = ne2;
    if (tp_world != 2 && tp_world != 4) throw std::invalid_argument("tp2m::slice_tensor_bounds: invalid tp_world");
    if (rank < 0 || rank >= tp_world) throw std::invalid_argument("tp2m::slice_tensor_bounds: invalid rank");
    if (tp_world == 2) {
        if (cut < 1 || cut >= NE_EXPERTS) throw std::invalid_argument("tp2m::slice_tensor_bounds: invalid cut");
    } else {
        if (cut != NE_EXPERTS / 4) throw std::invalid_argument("tp2m::slice_tensor_bounds: TP=4 requires cut=32");
    }
    auto mul64 = [](uint64_t a, uint64_t b, uint64_t &r) noexcept -> bool {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        r = a * b;
        return true;
    };
    auto ends_with = [](const std::string &s, const char *suf) noexcept -> bool {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    if (ends_with(name, ".ffn_gate_up_exps.weight") || ends_with(name, ".ffn_down_exps.weight")) {
        if (n_dims != 3 || ne0 <= 0 || ne1 <= 0 || ne2 != NE_EXPERTS || ne3 != 1 || row_bytes == 0)
            throw std::invalid_argument("tp2m::slice_tensor_bounds: unexpected expert tensor shape for " + name);
        uint64_t exp_bytes = 0, full_bytes = 0;
        if (!mul64(static_cast<uint64_t>(ne1), row_bytes, exp_bytes) ||
            !mul64(exp_bytes, static_cast<uint64_t>(NE_EXPERTS), full_bytes) || full_bytes != total_bytes)
            throw std::invalid_argument("tp2m::slice_tensor_bounds: expert byte size mismatch/overflow for " + name);
        const uint64_t e_lo = (tp_world == 2)
            ? static_cast<uint64_t>(rank == 0 ? 0 : cut)
            : static_cast<uint64_t>(rank) * static_cast<uint64_t>(cut);
        const uint64_t ne_loc = (tp_world == 2)
            ? static_cast<uint64_t>(rank == 0 ? cut : (NE_EXPERTS - cut))
            : static_cast<uint64_t>(cut);
        if (!mul64(e_lo, exp_bytes, out_off) || !mul64(ne_loc, exp_bytes, out_len) ||
            out_off > total_bytes || out_len == 0 || out_len > total_bytes - out_off)
            throw std::invalid_argument("tp2m::slice_tensor_bounds: expert slice out of bounds for " + name);
        out_ne2 = static_cast<int64_t>(ne_loc);
        return true;
    }
    if (rank > 0 && name == "output.weight") {
        if (n_dims != 2 || ne0 <= 0 || vocab_padded <= 0 || (vocab_padded % tp_world) != 0 ||
            ne1 != vocab_padded || ne2 != 1 || ne3 != 1 || row_bytes == 0)
            throw std::invalid_argument("tp2m::slice_tensor_bounds: unexpected output.weight shape");
        const uint64_t chunk_v = static_cast<uint64_t>(vocab_padded / tp_world);
        uint64_t chunk_bytes = 0, full_bytes = 0, off_bytes = 0;
        if (!mul64(chunk_v, row_bytes, chunk_bytes) ||
            !mul64(static_cast<uint64_t>(rank), chunk_bytes, off_bytes) ||
            !mul64(static_cast<uint64_t>(vocab_padded), row_bytes, full_bytes) || full_bytes != total_bytes ||
            off_bytes > total_bytes || chunk_bytes == 0 || chunk_bytes > total_bytes - off_bytes)
            throw std::invalid_argument("tp2m::slice_tensor_bounds: output.weight byte size mismatch/overflow");
        out_off = off_bytes;
        out_len = chunk_bytes;
        out_ne1 = static_cast<int64_t>(chunk_v);
        return true;
    }
    return false;
}

// Win #47 / #48: 8-Full-App-Only Head-Parallel Attention TP=2/TP=4 slicer config (derived dynamically from !h.swa[il]).
struct FullAttnSliceCfg {
    bool enabled = false;
    uint64_t full_phys_mask = 0; // bitmask of physical layers ip in [0, 63] that are exclusively full-context (!swa)
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_conv = 0;
    int tp_world = 2;            // 2 (TP=2) or 4 (TP=4)
};

enum class AttnSliceKind : int { NONE = 0, ROW_HALF = 1, COL_Q8_HALF = 2 };

inline bool parse_blk_layer(const std::string &name, int &out_ip, std::string_view &out_suf) noexcept {
    if (name.size() < 6 || name.compare(0, 4, "blk.") != 0) return false;
    size_t pos = 4;
    int ip = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        any = true;
        ip = ip * 10 + (name[pos] - '0');
        if (ip >= 64) return false;
        ++pos;
    }
    if (!any || pos >= name.size() || name[pos] != '.' || pos + 1 >= name.size()) return false;
    out_ip = ip;
    out_suf = std::string_view(name).substr(pos + 1);
    return true;
}

// Pure 64-bit overflow-checked slicer for exclusive full-context physical layers under Win #47/#48 (tp_world in {2, 4}):
//   - Row-sliced (ROW_HALF): attn_q, attn_gate, attn_k, attn_v, attn_k_conv_proj, attn_v_conv_proj (1/tp_world rows per rank).
//   - Column-sliced (COL_Q8_HALF): Q8_0 attn_output.weight (1/tp_world columns per rank, ne[0] % (256 * tp_world) == 0).
//   - Kept unsliced (NONE): attn_sink_proj, attn_rel, F32 clips/convs/norms/rel_bias.
inline AttnSliceKind slice_full_attn_bounds(const std::string &name, bool is_q8_0, int n_dims,
                                            int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                                            uint64_t row_bytes, uint64_t total_bytes, int rank,
                                            const FullAttnSliceCfg &cfg,
                                            uint64_t &out_off, uint64_t &out_len,
                                            int64_t &out_ne0, int64_t &out_ne1,
                                            uint64_t &out_src_rb, uint64_t &out_col_off, uint64_t &out_dst_rb) {
    out_off = 0; out_len = total_bytes; out_ne0 = ne0; out_ne1 = ne1;
    out_src_rb = row_bytes; out_col_off = 0; out_dst_rb = row_bytes;
    if (!cfg.enabled) return AttnSliceKind::NONE;
    if (cfg.tp_world != 2 && cfg.tp_world != 4)
        throw std::invalid_argument("tp2m::slice_full_attn_bounds: invalid tp_world");
    if (rank < 0 || rank >= cfg.tp_world) throw std::invalid_argument("tp2m::slice_full_attn_bounds: invalid rank");
    int ip = -1;
    std::string_view suf;
    if (!parse_blk_layer(name, ip, suf)) return AttnSliceKind::NONE;
    if ((cfg.full_phys_mask & (uint64_t{1} << ip)) == 0ull) return AttnSliceKind::NONE;

    auto mul64 = [](uint64_t a, uint64_t b, uint64_t &r) noexcept -> bool {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        r = a * b;
        return true;
    };
    const int tw = cfg.tp_world;
    if (cfg.n_embd <= 0 || cfg.n_head <= 0 || (cfg.n_head % tw) != 0 ||
        cfg.n_head_kv <= 0 || (cfg.n_head_kv % tw) != 0 || cfg.head_dim <= 0 || cfg.n_conv <= 0)
        throw std::invalid_argument("tp2m::slice_full_attn_bounds: invalid FullAttnSliceCfg");

    int64_t exp_rows = 0;
    if (suf == "attn_q.weight" || suf == "attn_gate.weight") {
        exp_rows = static_cast<int64_t>(cfg.n_head) * static_cast<int64_t>(cfg.head_dim);
    } else if (suf == "attn_k.weight" || suf == "attn_v.weight") {
        exp_rows = static_cast<int64_t>(cfg.n_head_kv) * static_cast<int64_t>(cfg.head_dim);
    } else if (suf == "attn_k_conv_proj.weight" || suf == "attn_v_conv_proj.weight") {
        exp_rows = static_cast<int64_t>(cfg.n_head_kv) * static_cast<int64_t>(cfg.n_conv);
    }
    if (exp_rows > 0) {
        if (n_dims != 2 || ne0 != cfg.n_embd || ne1 != exp_rows || (exp_rows % tw) != 0 ||
            ne2 != 1 || ne3 != 1 || row_bytes == 0)
            throw std::invalid_argument("tp2m::slice_full_attn_bounds: unexpected row-slice shape for " + name);
        const uint64_t chunk_r = static_cast<uint64_t>(exp_rows / tw);
        uint64_t chunk_b = 0, full_b = 0, off_b = 0;
        if (!mul64(chunk_r, row_bytes, chunk_b) || !mul64(static_cast<uint64_t>(rank), chunk_b, off_b) ||
            !mul64(static_cast<uint64_t>(exp_rows), row_bytes, full_b) || full_b != total_bytes ||
            chunk_b == 0 || off_b > total_bytes || chunk_b > total_bytes - off_b)
            throw std::invalid_argument("tp2m::slice_full_attn_bounds: row-slice byte mismatch/overflow for " + name);
        out_off = off_b;
        out_len = chunk_b;
        out_ne1 = static_cast<int64_t>(chunk_r);
        return AttnSliceKind::ROW_HALF;
    }

    if (suf == "attn_output.weight") {
        const int64_t exp_cols = static_cast<int64_t>(cfg.n_head) * static_cast<int64_t>(cfg.head_dim);
        if (!is_q8_0 || n_dims != 2 || ne0 != exp_cols || ne1 != cfg.n_embd || ne2 != 1 || ne3 != 1 ||
            (exp_cols % (256LL * tw)) != 0)
            throw std::invalid_argument("tp2m::slice_full_attn_bounds: unexpected Q8_0 attn_output shape for " + name);
        const uint64_t exp_rb = static_cast<uint64_t>(exp_cols / 32) * 34u;
        uint64_t full_b = 0, dst_b = 0, col_off = 0;
        if (row_bytes != exp_rb || (row_bytes % static_cast<uint64_t>(tw)) != 0u ||
            !mul64(static_cast<uint64_t>(ne1), row_bytes, full_b) || full_b != total_bytes)
            throw std::invalid_argument("tp2m::slice_full_attn_bounds: attn_output byte mismatch/overflow for " + name);
        const uint64_t chunk_rb = row_bytes / static_cast<uint64_t>(tw);
        if (!mul64(static_cast<uint64_t>(rank), chunk_rb, col_off) ||
            !mul64(static_cast<uint64_t>(ne1), chunk_rb, dst_b) || dst_b == 0 ||
            col_off > row_bytes || chunk_rb > row_bytes - col_off)
            throw std::invalid_argument("tp2m::slice_full_attn_bounds: attn_output dst overflow for " + name);
        out_ne0 = exp_cols / tw;
        out_ne1 = ne1;
        out_src_rb = row_bytes;
        out_dst_rb = chunk_rb;
        out_col_off = col_off;
        out_len = dst_b;
        return AttnSliceKind::COL_Q8_HALF;
    }
    return AttnSliceKind::NONE;
}

// Shared ordinary-pageable-host staging bridge owned by the driver (declared AFTER all Engines so ~Bridge joins
// WorkerPool BEFORE any Engine or Device destructs!). Supports tp_world in {2, 4}.
struct Bridge {
    SyncBarrier bar;
    std::vector<float> h_y[TP_MAX][2];      // [rank][buf], pre-allocated to M_MAX * E (ordinary pageable RAM; avoids 4K-aliasing)
    std::vector<float> h_sum[TP_MAX][2];    // [rank][buf], TP=4 M=1 (or INK_TP_SHARED_SUM=0) duplicate decode sum (M_MAX * E)
    std::vector<float> h_sum_shared[2];     // [buf], Win #53C TP=4 shared 4-way partitioned decode sum (M>=2, n>=4096)
    std::vector<float> h_y_pf[TP_MAX][2];   // [rank][buf], pre-allocated to PF_CHUNK * E for prefill exchange
    std::vector<float> h_sum_pf[2];         // [buf], TP=4 shared 4-way partitioned prefill reduced sum (PF_CHUNK * E)
    std::vector<float> h_lg_peer[TP_MAX];   // [rank >= 1], pre-allocated to M_MAX * chunk_vocab for full-logits stitch
    float h_amx_v[TP_MAX][M_MAX]{};         // per-rank greedy argmax values
    int32_t h_amx_i[TP_MAX][M_MAX]{};       // per-rank greedy argmax indices
    int32_t merged_ids[M_MAX]{};            // merged greedy tokens [0..nl-1]
    int tp_world = 2;                       // 2 (INK_TP2) or 4 (INK_TP4)
    int cut = CUT_DEFAULT;                  // 64 for TP=2 (or custom 1..127), 32 for TP=4
    int chunk_vocab = 0;                    // vocab_padded / tp_world (100512 for TP=2, 50256 for TP=4)
    int half_vocab = 0;                     // backwards-compat alias for chunk_vocab
    WorkerPool worker;                      // declared LAST so workers join FIRST during destruction!

    Bridge() = default;
    void init(int E, int chunk_v, int expert_cut = CUT_DEFAULT, int world = 2) {
        if (world != 2 && world != 4) throw std::invalid_argument("tp2m::Bridge: tp_world must be 2 or 4");
        if (E < E_MIN || E > E_MAX || (E % 16) != 0) throw std::invalid_argument("tp2m::Bridge: invalid E");
        if (chunk_v < 1) throw std::invalid_argument("tp2m::Bridge: invalid chunk_vocab");
        if (world == 2) {
            if (expert_cut < 1 || expert_cut >= NE_EXPERTS) throw std::invalid_argument("tp2m::Bridge: invalid expert_cut");
        } else {
            if (expert_cut != NE_EXPERTS / 4) throw std::invalid_argument("tp2m::Bridge: TP=4 requires expert_cut=32");
        }
        tp_world = world;
        cut = expert_cut;
        chunk_vocab = chunk_v;
        half_vocab = chunk_v;
        const size_t y_cap = static_cast<size_t>(M_MAX) * static_cast<size_t>(E);
        const size_t pf_cap = static_cast<size_t>(PF_CHUNK) * static_cast<size_t>(E);
        for (int r = 0; r < TP_MAX; ++r) {
            for (int b = 0; b < 2; ++b) {
                if (r < tp_world) {
                    h_y[r][b].assign(y_cap, 0.0f);
                    h_y_pf[r][b].assign(pf_cap, 0.0f);
                    if (tp_world == 4) {
                        h_sum[r][b].assign(y_cap, 0.0f);
                    } else {
                        h_sum[r][b].clear();
                    }
                } else {
                    h_y[r][b].clear();
                    h_y_pf[r][b].clear();
                    h_sum[r][b].clear();
                }
            }
            if (r >= 1 && r < tp_world) {
                h_lg_peer[r].assign(static_cast<size_t>(M_MAX) * static_cast<size_t>(chunk_v), 0.0f);
            } else {
                h_lg_peer[r].clear();
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (tp_world == 4) {
                h_sum_shared[b].assign(y_cap, 0.0f);
                h_sum_pf[b].assign(pf_cap, 0.0f);
            } else {
                h_sum_shared[b].clear();
                h_sum_pf[b].clear();
            }
        }
        bar.init(tp_world);
        worker.init(tp_world - 1);
    }

    void merge_greedy(int nl) noexcept {
        for (int t = 0; t < nl; ++t) {
            float vs[TP_MAX];
            int32_t is[TP_MAX];
            for (int r = 0; r < tp_world; ++r) {
                vs[r] = h_amx_v[r][t];
                is[r] = h_amx_i[r][t];
            }
            merged_ids[t] = merge_argmax_n(vs, is, tp_world, chunk_vocab);
        }
    }
};

// ---- host validation & immutable Plans -------------------------------------------------------------------------

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::tp2m::Plan: ") + msg);
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

} // namespace detail

struct FilterSpec {
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    int32_t *ntiles = nullptr;
    size_t ntiles_cap = 0;
    int32_t *tile_exp = nullptr;
    size_t tile_exp_cap = 0;
    int32_t *tile_s0 = nullptr;
    size_t tile_s0_cap = 0;
    int32_t *tile_n = nullptr;
    size_t tile_n_cap = 0;
    int32_t *slots = nullptr;
    size_t slots_cap = 0;
    int32_t *sloc = nullptr;
    size_t sloc_cap = 0;
    int ntok = 0;
    int e_lo = 0;
    int e_hi = 0;
};

class FilterPlan {
public:
    FilterPlan() = delete;
    FilterPlan(const FilterPlan &) = default;
    FilterPlan &operator=(const FilterPlan &) = delete;

    static FilterPlan make(const FilterSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [1, 8]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= NE_EXPERTS, "invalid [e_lo, e_hi) expert range");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);

        auto check_i32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr, name);
            require(aligned_ok(p, alignof(int32_t)), "int32 buffer misaligned");
            require(cap >= need && mul_ok(cap, sizeof(int32_t), bytes) && range_ok(p, bytes),
                    "int32 capacity too small or span overflow");
        };
        size_t b_ids = 0, b_nt = 0, b_te = 0, b_ts0 = 0, b_tn = 0, b_sl = 0, b_sloc = 0;
        check_i32(s.ids, s.ids_cap, K, b_ids, "null ids");
        check_i32(s.ntiles, s.ntiles_cap, 1u, b_nt, "null ntiles");
        check_i32(s.tile_exp, s.tile_exp_cap, K, b_te, "null tile_exp");
        check_i32(s.tile_s0, s.tile_s0_cap, K, b_ts0, "null tile_s0");
        check_i32(s.tile_n, s.tile_n_cap, K, b_tn, "null tile_n");
        check_i32(s.slots, s.slots_cap, K, b_sl, "null slots");
        check_i32(s.sloc, s.sloc_cap, K, b_sloc, "null sloc");

        const void *ptrs[7] = {s.ids, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots, s.sloc};
        const size_t bs[7] = {b_ids, b_nt, b_te, b_ts0, b_tn, b_sl, b_sloc};
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                require(!overlap(ptrs[i], bs[i], ptrs[j], bs[j]), "FilterSpec buffers overlap");

        return FilterPlan(s);
    }

    const FilterSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    FilterSpec s_{};
    bool valid_ = false;
    explicit FilterPlan(const FilterSpec &s) noexcept : s_(s), valid_(true) {}
};

struct CombineSpec {
    const float *y_src = nullptr;
    size_t y_src_cap = 0;
    const int32_t *sloc = nullptr;
    size_t sloc_cap = 0;
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    const float *wts = nullptr;
    size_t wts_cap = 0;
    const float *escale = nullptr;
    size_t escale_cap = 0;
    float *y_out = nullptr;
    size_t y_out_cap = 0;
    int ntok = 0;
    int E = 0;
    int tiles = 0;
    int nseg = 0;
    int mmax = 0;
    bool segmented = false;
};

class CombinePlan {
public:
    CombinePlan() = delete;
    CombinePlan(const CombinePlan &) = default;
    CombinePlan &operator=(const CombinePlan &) = delete;

    static CombinePlan make(const CombineSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "E must be a multiple of 16 in [16, 16384]");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);

        size_t y_src_need = 0;
        if (s.segmented) {
            require(s.tiles >= 1 && s.tiles <= K_MAX, "segmented tiles out of range");
            require(s.nseg >= 1 && s.nseg <= NSEG_MAX, "segmented nseg out of range");
            require(s.mmax == M_MAX, "segmented mmax must be 8");
            size_t t1 = 0, t2 = 0;
            require(mul_ok(static_cast<size_t>(s.tiles), static_cast<size_t>(s.nseg), t1) &&
                    mul_ok(t1, static_cast<size_t>(s.mmax), t2) &&
                    mul_ok(t2, static_cast<size_t>(s.E), y_src_need),
                    "y_src segmented span overflow");
        } else {
            require(s.tiles == 0 && s.nseg == 0 && s.mmax == 0, "flat mode requires tiles=nseg=mmax=0");
            require(mul_ok(K, static_cast<size_t>(s.E), y_src_need), "y_src flat span overflow");
        }

        size_t b_ys = 0, b_sloc = 0, b_ids = 0, b_wts = 0, b_es = 0, b_yo = 0;
        require(s.y_src != nullptr && aligned_ok(s.y_src, alignof(float)), "null or misaligned y_src");
        require(s.y_src_cap >= y_src_need && mul_ok(s.y_src_cap, sizeof(float), b_ys) && range_ok(s.y_src, b_ys),
                "y_src capacity too small or span overflow");
        require(s.sloc != nullptr && aligned_ok(s.sloc, alignof(int32_t)), "null or misaligned sloc");
        require(s.sloc_cap >= K && mul_ok(s.sloc_cap, sizeof(int32_t), b_sloc) && range_ok(s.sloc, b_sloc),
                "sloc capacity too small or span overflow");
        require(s.ids != nullptr && aligned_ok(s.ids, alignof(int32_t)), "null or misaligned ids");
        require(s.ids_cap >= K && mul_ok(s.ids_cap, sizeof(int32_t), b_ids) && range_ok(s.ids, b_ids),
                "ids capacity too small or span overflow");
        require(s.wts != nullptr && aligned_ok(s.wts, alignof(float)), "null or misaligned wts");
        require(s.wts_cap >= K && mul_ok(s.wts_cap, sizeof(float), b_wts) && range_ok(s.wts, b_wts),
                "wts capacity too small or span overflow");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)), "misaligned escale");
            require(s.escale_cap >= static_cast<size_t>(NE_EXPERTS) &&
                    mul_ok(s.escale_cap, sizeof(float), b_es) && range_ok(s.escale, b_es),
                    "escale capacity too small or span overflow");
        } else {
            require(s.escale_cap == 0, "null escale must have zero escale_cap");
        }

        size_t yo_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), yo_need), "y_out span overflow");
        require(s.y_out != nullptr && aligned_ok(s.y_out, alignof(float)), "null or misaligned y_out");
        require(s.y_out_cap >= yo_need && mul_ok(s.y_out_cap, sizeof(float), b_yo) && range_ok(s.y_out, b_yo),
                "y_out capacity too small or span overflow");

        require(!overlap(s.y_out, b_yo, s.y_src, b_ys), "y_out overlaps y_src");
        require(!overlap(s.y_out, b_yo, s.sloc, b_sloc), "y_out overlaps sloc");
        require(!overlap(s.y_out, b_yo, s.ids, b_ids), "y_out overlaps ids");
        require(!overlap(s.y_out, b_yo, s.wts, b_wts), "y_out overlaps wts");
        if (b_es > 0) require(!overlap(s.y_out, b_yo, s.escale, b_es), "y_out overlaps escale");

        return CombinePlan(s);
    }

    const CombineSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    CombineSpec s_{};
    bool valid_ = false;
    explicit CombinePlan(const CombineSpec &s) noexcept : s_(s), valid_(true) {}
};

struct AddSpec {
    const float *a = nullptr;
    size_t a_cap = 0;
    const float *b = nullptr;
    size_t b_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    size_t count = 0;
};

class AddPlan {
public:
    AddPlan() = delete;
    AddPlan(const AddPlan &) = default;
    AddPlan &operator=(const AddPlan &) = delete;

    static AddPlan make(const AddSpec &s) {
        using namespace detail;
        require(s.count >= 1 && s.count <= static_cast<size_t>(M_MAX) * static_cast<size_t>(E_MAX), "AddSpec count out of range");
        size_t ba = 0, bb = 0, bo = 0;
        require(s.a != nullptr && aligned_ok(s.a, alignof(float)), "null or misaligned a");
        require(s.b != nullptr && aligned_ok(s.b, alignof(float)), "null or misaligned b");
        require(s.out != nullptr && aligned_ok(s.out, alignof(float)), "null or misaligned out");
        require(s.a_cap >= s.count && mul_ok(s.a_cap, sizeof(float), ba) && range_ok(s.a, ba), "a capacity/span invalid");
        require(s.b_cap >= s.count && mul_ok(s.b_cap, sizeof(float), bb) && range_ok(s.b, bb), "b capacity/span invalid");
        require(s.out_cap >= s.count && mul_ok(s.out_cap, sizeof(float), bo) && range_ok(s.out, bo), "out capacity/span invalid");
        require(!overlap(s.out, bo, s.a, ba), "out overlaps a");
        require(!overlap(s.out, bo, s.b, bb), "out overlaps b");
        return AddPlan(s);
    }

    const AddSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    AddSpec s_{};
    bool valid_ = false;
    explicit AddPlan(const AddSpec &s) noexcept : s_(s), valid_(true) {}
};

struct ConvTailSpec {
    const float *moe_sum = nullptr;
    size_t moe_sum_cap = 0;
    const float *st_in = nullptr;
    size_t st_in_cap = 0;
    float *st_out = nullptr;
    size_t st_out_cap = 0;
    const float *cw = nullptr;
    size_t cw_cap = 0;
    const float *fi = nullptr;
    size_t fi_cap = 0;
    float *ffn_out = nullptr;
    size_t ffn_out_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    float *st_tok = nullptr;
    size_t st_tok_cap = 0;
    size_t sst = 0;
    int off = 0;
    int E = 0;
    int ntok = 0;
    float scale = 0.0f;
};

class ConvTailPlan {
public:
    ConvTailPlan() = delete;
    ConvTailPlan(const ConvTailPlan &) = default;
    ConvTailPlan &operator=(const ConvTailPlan &) = delete;

    static ConvTailPlan make(const ConvTailSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ConvTail ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "ConvTail E must be a multiple of 16 in [16, 16384]");
        require(s.off >= 0, "ConvTail off must be >= 0");
        require(std::isfinite(s.scale), "ConvTail scale must be finite");

        size_t act_need = 0, st_need = 0, cw_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), act_need), "ConvTail act overflow");
        require(mul_ok(static_cast<size_t>(s.off) + static_cast<size_t>(s.E), static_cast<size_t>(CONV_ST), st_need),
                "ConvTail state overflow");
        require(mul_ok(static_cast<size_t>(s.E), static_cast<size_t>(CONV_W), cw_need), "ConvTail cw overflow");

        auto check_f32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(float)), name);
            require(cap >= need && mul_ok(cap, sizeof(float), bytes) && range_ok(p, bytes),
                    "ConvTail capacity too small or span overflow");
        };
        size_t b_ms = 0, b_si = 0, b_so = 0, b_cw = 0, b_fi = 0, b_fo = 0, b_o = 0, b_stk = 0;
        check_f32(s.moe_sum, s.moe_sum_cap, act_need, b_ms, "null/misaligned moe_sum");
        check_f32(s.st_in, s.st_in_cap, st_need, b_si, "null/misaligned st_in");
        check_f32(s.st_out, s.st_out_cap, st_need, b_so, "null/misaligned st_out");
        check_f32(s.cw, s.cw_cap, cw_need, b_cw, "null/misaligned cw");
        check_f32(s.ffn_out, s.ffn_out_cap, act_need, b_fo, "null/misaligned ffn_out");
        require((s.fi == nullptr) == (s.out == nullptr), "ConvTail fi and out must both be null (bstart) or both non-null");
        if (s.fi != nullptr) {
            check_f32(s.fi, s.fi_cap, act_need, b_fi, "null/misaligned fi");
            check_f32(s.out, s.out_cap, act_need, b_o, "null/misaligned out");
        } else {
            require(s.fi_cap == 0 && s.out_cap == 0, "ConvTail null fi/out must have zero cap");
        }

        if (s.st_tok != nullptr) {
            size_t stk_need = 0;
            if (s.ntok > 1) {
                require(s.sst >= st_need, "ConvTail sst < st_need");
                size_t pref = 0;
                require(mul_ok(static_cast<size_t>(s.ntok - 2), s.sst, pref) &&
                        pref <= std::numeric_limits<size_t>::max() - st_need,
                        "ConvTail st_tok span overflow");
                stk_need = pref + st_need;
            }
            require(aligned_ok(s.st_tok, alignof(float)), "misaligned st_tok");
            require(s.st_tok_cap >= stk_need && mul_ok(s.st_tok_cap, sizeof(float), b_stk) && range_ok(s.st_tok, b_stk),
                    "ConvTail st_tok capacity too small or span overflow");
        } else {
            require(s.st_tok_cap == 0 && s.sst == 0, "null st_tok must have zero cap and sst");
        }

        // Outputs must not overlap inputs or each other (note st_in & st_out are double-buffered, never identical!)
        const void *ins[4] = {s.moe_sum, s.st_in, s.cw, s.fi};
        const size_t bin[4] = {b_ms, b_si, b_cw, b_fi};
        const void *outs[4] = {s.st_out, s.ffn_out, s.out, s.st_tok};
        const size_t bout[4] = {b_so, b_fo, b_o, b_stk};
        for (int oi = 0; oi < 4; ++oi) {
            if (!outs[oi] || bout[oi] == 0) continue;
            for (int ii = 0; ii < 4; ++ii)
                require(!overlap(outs[oi], bout[oi], ins[ii], bin[ii]), "ConvTail output overlaps input");
            for (int oj = oi + 1; oj < 4; ++oj)
                if (outs[oj] && bout[oj] > 0)
                    require(!overlap(outs[oi], bout[oi], outs[oj], bout[oj]), "ConvTail outputs overlap");
        }

        return ConvTailPlan(s);
    }

    const ConvTailSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    ConvTailSpec s_{};
    bool valid_ = false;
    explicit ConvTailPlan(const ConvTailSpec &s) noexcept : s_(s), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<FilterPlan> && !std::is_copy_assignable_v<FilterPlan>, "FilterPlan immutable");
static_assert(!std::is_default_constructible_v<CombinePlan> && !std::is_copy_assignable_v<CombinePlan>, "CombinePlan immutable");
static_assert(!std::is_default_constructible_v<AddPlan> && !std::is_copy_assignable_v<AddPlan>, "AddPlan immutable");
static_assert(!std::is_default_constructible_v<ConvTailPlan> && !std::is_copy_assignable_v<ConvTailPlan>, "ConvTailPlan immutable");

// ---- Win #46 Pillar 1 + Pillar 3 immutable Plans ---------------------------------------------------------------

struct RouteFilterSpec {
    const float *logits = nullptr;
    size_t logits_cap = 0;
    const float *bias = nullptr;
    size_t bias_cap = 0;
    int32_t *ids = nullptr;
    size_t ids_cap = 0;
    float *wts = nullptr;
    size_t wts_cap = 0;
    int32_t *ntiles = nullptr;
    size_t ntiles_cap = 0;
    int32_t *tile_exp = nullptr;
    size_t tile_exp_cap = 0;
    int32_t *tile_s0 = nullptr;
    size_t tile_s0_cap = 0;
    int32_t *tile_n = nullptr;
    size_t tile_n_cap = 0;
    int32_t *slots = nullptr;
    size_t slots_cap = 0;
    int32_t *sloc = nullptr;
    size_t sloc_cap = 0;
    int ntok = 0;
    int e_lo = 0;
    int e_hi = 0;
    int e_base = 0; // subtracted from emitted tile_exp (0 = global [0,128), e_lo = local [0, e_hi - e_lo))
    float wscale = 1.0f;
};

class RouteFilterPlan {
public:
    RouteFilterPlan() = delete;
    RouteFilterPlan(const RouteFilterPlan &) = default;
    RouteFilterPlan &operator=(const RouteFilterPlan &) = delete;

    static RouteFilterPlan make(const RouteFilterSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "RouteFilter ntok must be in [1, 8]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= NE_EXPERTS, "RouteFilter invalid [e_lo, e_hi)");
        require(s.e_base == 0 || s.e_base == s.e_lo, "RouteFilter e_base must be 0 or e_lo");
        require(std::isfinite(s.wscale), "RouteFilter wscale must be finite");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);
        const size_t lg_need = static_cast<size_t>(s.ntok) * static_cast<size_t>(NE_EXPERTS);

        auto check_f32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(float)), name);
            require(cap >= need && mul_ok(cap, sizeof(float), bytes) && range_ok(p, bytes),
                    "RouteFilter f32 capacity/span invalid");
        };
        auto check_i32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(int32_t)), name);
            require(cap >= need && mul_ok(cap, sizeof(int32_t), bytes) && range_ok(p, bytes),
                    "RouteFilter i32 capacity/span invalid");
        };
        size_t b_lg = 0, b_bs = 0, b_ids = 0, b_wts = 0, b_nt = 0, b_te = 0, b_ts0 = 0, b_tn = 0, b_sl = 0, b_sloc = 0;
        check_f32(s.logits, s.logits_cap, lg_need, b_lg, "null/misaligned logits");
        if (s.bias != nullptr) {
            check_f32(s.bias, s.bias_cap, static_cast<size_t>(NE_EXPERTS), b_bs, "misaligned bias");
        } else {
            require(s.bias_cap == 0, "null bias must have zero cap");
        }
        check_i32(s.ids, s.ids_cap, K, b_ids, "null/misaligned ids");
        check_f32(s.wts, s.wts_cap, K, b_wts, "null/misaligned wts");
        check_i32(s.ntiles, s.ntiles_cap, 1u, b_nt, "null/misaligned ntiles");
        check_i32(s.tile_exp, s.tile_exp_cap, K, b_te, "null/misaligned tile_exp");
        check_i32(s.tile_s0, s.tile_s0_cap, K, b_ts0, "null/misaligned tile_s0");
        check_i32(s.tile_n, s.tile_n_cap, K, b_tn, "null/misaligned tile_n");
        check_i32(s.slots, s.slots_cap, K, b_sl, "null/misaligned slots");
        check_i32(s.sloc, s.sloc_cap, K, b_sloc, "null/misaligned sloc");

        const void *ins[2] = {s.logits, s.bias};
        const size_t bin[2] = {b_lg, b_bs};
        const void *outs[8] = {s.ids, s.wts, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots, s.sloc};
        const size_t bout[8] = {b_ids, b_wts, b_nt, b_te, b_ts0, b_tn, b_sl, b_sloc};
        for (int oi = 0; oi < 8; ++oi) {
            for (int ii = 0; ii < 2; ++ii)
                if (ins[ii] && bin[ii] > 0)
                    require(!overlap(outs[oi], bout[oi], ins[ii], bin[ii]), "RouteFilter output overlaps input");
            for (int oj = oi + 1; oj < 8; ++oj)
                require(!overlap(outs[oi], bout[oi], outs[oj], bout[oj]), "RouteFilter outputs overlap");
        }
        return RouteFilterPlan(s);
    }

    const RouteFilterSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    RouteFilterSpec s_{};
    bool valid_ = false;
    explicit RouteFilterPlan(const RouteFilterSpec &s) noexcept : s_(s), valid_(true) {}
};

struct AddConvTailSpec {
    const float *y_a = nullptr;
    size_t y_a_cap = 0;
    const float *y_b = nullptr;
    size_t y_b_cap = 0;
    const float *st_in = nullptr;
    size_t st_in_cap = 0;
    float *st_out = nullptr;
    size_t st_out_cap = 0;
    const float *cw = nullptr;
    size_t cw_cap = 0;
    const float *fi = nullptr;
    size_t fi_cap = 0;
    float *ffn_out = nullptr;
    size_t ffn_out_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    float *st_tok = nullptr;
    size_t st_tok_cap = 0;
    size_t sst = 0;
    int off = 0;
    int E = 0;
    int ntok = 0;
    float scale = 0.0f;
};

class AddConvTailPlan {
public:
    AddConvTailPlan() = delete;
    AddConvTailPlan(const AddConvTailPlan &) = default;
    AddConvTailPlan &operator=(const AddConvTailPlan &) = delete;

    static AddConvTailPlan make(const AddConvTailSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "AddConvTail ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "AddConvTail E must be a multiple of 16 in [16, 16384]");
        require(s.off >= 0, "AddConvTail off must be >= 0");
        require(std::isfinite(s.scale), "AddConvTail scale must be finite");

        size_t act_need = 0, st_need = 0, cw_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), act_need), "AddConvTail act overflow");
        require(mul_ok(static_cast<size_t>(s.off) + static_cast<size_t>(s.E), static_cast<size_t>(CONV_ST), st_need),
                "AddConvTail state overflow");
        require(mul_ok(static_cast<size_t>(s.E), static_cast<size_t>(CONV_W), cw_need), "AddConvTail cw overflow");

        auto check_f32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(float)), name);
            require(cap >= need && mul_ok(cap, sizeof(float), bytes) && range_ok(p, bytes),
                    "AddConvTail capacity too small or span overflow");
        };
        size_t b_ya = 0, b_yb = 0, b_si = 0, b_so = 0, b_cw = 0, b_fi = 0, b_fo = 0, b_o = 0, b_stk = 0;
        check_f32(s.y_a, s.y_a_cap, act_need, b_ya, "null/misaligned y_a");
        check_f32(s.y_b, s.y_b_cap, act_need, b_yb, "null/misaligned y_b");
        check_f32(s.st_in, s.st_in_cap, st_need, b_si, "null/misaligned st_in");
        check_f32(s.st_out, s.st_out_cap, st_need, b_so, "null/misaligned st_out");
        check_f32(s.cw, s.cw_cap, cw_need, b_cw, "null/misaligned cw");
        check_f32(s.ffn_out, s.ffn_out_cap, act_need, b_fo, "null/misaligned ffn_out");
        require((s.fi == nullptr) == (s.out == nullptr), "AddConvTail fi and out must both be null (bstart) or both non-null");
        if (s.fi != nullptr) {
            check_f32(s.fi, s.fi_cap, act_need, b_fi, "null/misaligned fi");
            check_f32(s.out, s.out_cap, act_need, b_o, "null/misaligned out");
        } else {
            require(s.fi_cap == 0 && s.out_cap == 0, "AddConvTail null fi/out must have zero cap");
        }

        if (s.st_tok != nullptr) {
            size_t stk_need = 0;
            if (s.ntok > 1) {
                require(s.sst >= st_need, "AddConvTail sst < st_need");
                size_t pref = 0;
                require(mul_ok(static_cast<size_t>(s.ntok - 2), s.sst, pref) &&
                        pref <= std::numeric_limits<size_t>::max() - st_need,
                        "AddConvTail st_tok span overflow");
                stk_need = pref + st_need;
            }
            require(aligned_ok(s.st_tok, alignof(float)), "misaligned st_tok");
            require(s.st_tok_cap >= stk_need && mul_ok(s.st_tok_cap, sizeof(float), b_stk) && range_ok(s.st_tok, b_stk),
                    "AddConvTail st_tok capacity too small or span overflow");
        } else {
            require(s.st_tok_cap == 0 && s.sst == 0, "null st_tok must have zero cap and sst");
        }

        const void *ins[5] = {s.y_a, s.y_b, s.st_in, s.cw, s.fi};
        const size_t bin[5] = {b_ya, b_yb, b_si, b_cw, b_fi};
        const void *outs[4] = {s.st_out, s.ffn_out, s.out, s.st_tok};
        const size_t bout[4] = {b_so, b_fo, b_o, b_stk};
        for (int oi = 0; oi < 4; ++oi) {
            if (!outs[oi] || bout[oi] == 0) continue;
            for (int ii = 0; ii < 5; ++ii)
                require(!overlap(outs[oi], bout[oi], ins[ii], bin[ii]), "AddConvTail output overlaps input");
            for (int oj = oi + 1; oj < 4; ++oj)
                if (outs[oj] && bout[oj] > 0)
                    require(!overlap(outs[oi], bout[oi], outs[oj], bout[oj]), "AddConvTail outputs overlap");
        }
        return AddConvTailPlan(s);
    }

    const AddConvTailSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    AddConvTailSpec s_{};
    bool valid_ = false;
    explicit AddConvTailPlan(const AddConvTailSpec &s) noexcept : s_(s), valid_(true) {}
};

struct PrefillGroupSpec {
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    int32_t *ecount = nullptr;
    size_t ecount_cap = 0;
    int32_t *ntiles = nullptr;
    size_t ntiles_cap = 0;
    int32_t *tile_exp = nullptr;
    size_t tile_exp_cap = 0;
    int32_t *tile_s0 = nullptr;
    size_t tile_s0_cap = 0;
    int32_t *tile_n = nullptr;
    size_t tile_n_cap = 0;
    int32_t *slots = nullptr;
    size_t slots_cap = 0;
    int K = 0;
    int e_lo = 0;
    int e_hi = 0;
};

class PrefillGroupPlan {
public:
    PrefillGroupPlan() = delete;
    PrefillGroupPlan(const PrefillGroupPlan &) = default;
    PrefillGroupPlan &operator=(const PrefillGroupPlan &) = delete;

    static PrefillGroupPlan make(const PrefillGroupSpec &s) {
        using namespace detail;
        require(s.K >= NU_SLOTS && s.K <= PF_MAX_TOK * NU_SLOTS && (s.K % NU_SLOTS) == 0, "PrefillGroup K out of range");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= NE_EXPERTS, "PrefillGroup invalid [e_lo, e_hi)");
        const size_t ne_loc = static_cast<size_t>(s.e_hi - s.e_lo);
        const size_t Ku = static_cast<size_t>(s.K);
        const size_t tmax = ne_loc + Ku / static_cast<size_t>(PF_MOE_TS);

        auto check_i32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(int32_t)), name);
            require(cap >= need && mul_ok(cap, sizeof(int32_t), bytes) && range_ok(p, bytes),
                    "PrefillGroup i32 capacity/span invalid");
        };
        size_t b_ids = 0, b_ec = 0, b_nt = 0, b_te = 0, b_ts0 = 0, b_tn = 0, b_sl = 0;
        check_i32(s.ids, s.ids_cap, Ku, b_ids, "null/misaligned ids");
        check_i32(s.ecount, s.ecount_cap, ne_loc, b_ec, "null/misaligned ecount");
        check_i32(s.ntiles, s.ntiles_cap, 1u, b_nt, "null/misaligned ntiles");
        check_i32(s.tile_exp, s.tile_exp_cap, tmax, b_te, "null/misaligned tile_exp");
        check_i32(s.tile_s0, s.tile_s0_cap, tmax, b_ts0, "null/misaligned tile_s0");
        check_i32(s.tile_n, s.tile_n_cap, tmax, b_tn, "null/misaligned tile_n");
        check_i32(s.slots, s.slots_cap, Ku, b_sl, "null/misaligned slots");

        const void *ptrs[7] = {s.ids, s.ecount, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots};
        const size_t bs[7] = {b_ids, b_ec, b_nt, b_te, b_ts0, b_tn, b_sl};
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                require(!overlap(ptrs[i], bs[i], ptrs[j], bs[j]), "PrefillGroup buffers overlap");
        return PrefillGroupPlan(s);
    }

    const PrefillGroupSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    PrefillGroupSpec s_{};
    bool valid_ = false;
    explicit PrefillGroupPlan(const PrefillGroupSpec &s) noexcept : s_(s), valid_(true) {}
};

struct PrefillCombineSpec {
    const float *y_src = nullptr;
    size_t y_src_cap = 0;
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    const float *wts = nullptr;
    size_t wts_cap = 0;
    const float *escale = nullptr;
    size_t escale_cap = 0;
    float *y_out = nullptr;
    size_t y_out_cap = 0;
    int ntok = 0;
    int E = 0;
    int e_lo = 0;
    int e_hi = 0;
};

class PrefillCombinePlan {
public:
    PrefillCombinePlan() = delete;
    PrefillCombinePlan(const PrefillCombinePlan &) = default;
    PrefillCombinePlan &operator=(const PrefillCombinePlan &) = delete;

    static PrefillCombinePlan make(const PrefillCombineSpec &s) {
        using namespace detail;
        require(s.ntok >= 1 && s.ntok <= PF_MAX_TOK, "PrefillCombine ntok out of range");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "PrefillCombine E invalid");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= NE_EXPERTS, "PrefillCombine [e_lo, e_hi) invalid");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);
        size_t y_src_need = 0, y_out_need = 0;
        require(mul_ok(K, static_cast<size_t>(s.E), y_src_need), "PrefillCombine y_src overflow");
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), y_out_need), "PrefillCombine y_out overflow");

        size_t b_ys = 0, b_ids = 0, b_wts = 0, b_es = 0, b_yo = 0;
        require(s.y_src && aligned_ok(s.y_src, alignof(float)) && s.y_src_cap >= y_src_need &&
                mul_ok(s.y_src_cap, sizeof(float), b_ys) && range_ok(s.y_src, b_ys), "PrefillCombine y_src invalid");
        require(s.ids && aligned_ok(s.ids, alignof(int32_t)) && s.ids_cap >= K &&
                mul_ok(s.ids_cap, sizeof(int32_t), b_ids) && range_ok(s.ids, b_ids), "PrefillCombine ids invalid");
        require(s.wts && aligned_ok(s.wts, alignof(float)) && s.wts_cap >= K &&
                mul_ok(s.wts_cap, sizeof(float), b_wts) && range_ok(s.wts, b_wts), "PrefillCombine wts invalid");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)) && s.escale_cap >= static_cast<size_t>(NE_EXPERTS) &&
                    mul_ok(s.escale_cap, sizeof(float), b_es) && range_ok(s.escale, b_es), "PrefillCombine escale invalid");
        } else {
            require(s.escale_cap == 0, "PrefillCombine null escale must have zero cap");
        }
        require(s.y_out && aligned_ok(s.y_out, alignof(float)) && s.y_out_cap >= y_out_need &&
                mul_ok(s.y_out_cap, sizeof(float), b_yo) && range_ok(s.y_out, b_yo), "PrefillCombine y_out invalid");

        require(!overlap(s.y_out, b_yo, s.y_src, b_ys), "PrefillCombine y_out overlaps y_src");
        require(!overlap(s.y_out, b_yo, s.ids, b_ids), "PrefillCombine y_out overlaps ids");
        require(!overlap(s.y_out, b_yo, s.wts, b_wts), "PrefillCombine y_out overlaps wts");
        if (b_es > 0) require(!overlap(s.y_out, b_yo, s.escale, b_es), "PrefillCombine y_out overlaps escale");
        return PrefillCombinePlan(s);
    }

    const PrefillCombineSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    PrefillCombineSpec s_{};
    bool valid_ = false;
    explicit PrefillCombinePlan(const PrefillCombineSpec &s) noexcept : s_(s), valid_(true) {}
};

struct AddInPlaceSpec {
    float *dst = nullptr;
    size_t dst_cap = 0;
    const float *peer = nullptr;
    size_t peer_cap = 0;
    size_t count = 0;
    bool swap_order = false; // false: dst[i] = dst[i] + peer[i] (rank 0); true: dst[i] = peer[i] + dst[i] (rank 1)
};

class AddInPlacePlan {
public:
    AddInPlacePlan() = delete;
    AddInPlacePlan(const AddInPlacePlan &) = default;
    AddInPlacePlan &operator=(const AddInPlacePlan &) = delete;

    static AddInPlacePlan make(const AddInPlaceSpec &s) {
        using namespace detail;
        require(s.count >= 1 && s.count <= static_cast<size_t>(PF_MAX_TOK) * static_cast<size_t>(E_MAX),
                "AddInPlace count out of range");
        size_t bd = 0, bp = 0;
        require(s.dst && aligned_ok(s.dst, alignof(float)) && s.dst_cap >= s.count &&
                mul_ok(s.dst_cap, sizeof(float), bd) && range_ok(s.dst, bd), "AddInPlace dst invalid");
        require(s.peer && aligned_ok(s.peer, alignof(float)) && s.peer_cap >= s.count &&
                mul_ok(s.peer_cap, sizeof(float), bp) && range_ok(s.peer, bp), "AddInPlace peer invalid");
        require(!overlap(s.dst, bd, s.peer, bp), "AddInPlace dst overlaps peer");
        return AddInPlacePlan(s);
    }

    const AddInPlaceSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    AddInPlaceSpec s_{};
    bool valid_ = false;
    explicit AddInPlacePlan(const AddInPlaceSpec &s) noexcept : s_(s), valid_(true) {}
};

struct ConvTailLargeSpec {
    const float *moe_sum = nullptr;
    size_t moe_sum_cap = 0;
    const float *st_in = nullptr;
    size_t st_in_cap = 0;
    float *st_out = nullptr;
    size_t st_out_cap = 0;
    const float *cw = nullptr;
    size_t cw_cap = 0;
    const float *fi = nullptr;
    size_t fi_cap = 0;
    float *ffn_out = nullptr;
    size_t ffn_out_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    float *st_tok = nullptr;
    size_t st_tok_cap = 0;
    size_t sst = 0;
    int off = 0;
    int E = 0;
    int ntok = 0;
    float scale = 0.0f;
};

class ConvTailLargePlan {
public:
    ConvTailLargePlan() = delete;
    ConvTailLargePlan(const ConvTailLargePlan &) = default;
    ConvTailLargePlan &operator=(const ConvTailLargePlan &) = delete;

    static ConvTailLargePlan make(const ConvTailLargeSpec &s) {
        using namespace detail;
        require(s.ntok >= 1 && s.ntok <= PF_MAX_TOK, "ConvTailLarge ntok out of range");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "ConvTailLarge E invalid");
        require(s.off >= 0, "ConvTailLarge off must be >= 0");
        require(std::isfinite(s.scale), "ConvTailLarge scale must be finite");

        size_t act_need = 0, st_need = 0, cw_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), act_need), "ConvTailLarge act overflow");
        require(mul_ok(static_cast<size_t>(s.off) + static_cast<size_t>(s.E), static_cast<size_t>(CONV_ST), st_need),
                "ConvTailLarge state overflow");
        require(mul_ok(static_cast<size_t>(s.E), static_cast<size_t>(CONV_W), cw_need), "ConvTailLarge cw overflow");

        auto check_f32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(float)), name);
            require(cap >= need && mul_ok(cap, sizeof(float), bytes) && range_ok(p, bytes),
                    "ConvTailLarge capacity/span invalid");
        };
        size_t b_ms = 0, b_si = 0, b_so = 0, b_cw = 0, b_fi = 0, b_fo = 0, b_o = 0, b_stk = 0;
        check_f32(s.moe_sum, s.moe_sum_cap, act_need, b_ms, "null/misaligned moe_sum");
        check_f32(s.st_in, s.st_in_cap, st_need, b_si, "null/misaligned st_in");
        check_f32(s.st_out, s.st_out_cap, st_need, b_so, "null/misaligned st_out");
        check_f32(s.cw, s.cw_cap, cw_need, b_cw, "null/misaligned cw");
        check_f32(s.ffn_out, s.ffn_out_cap, act_need, b_fo, "null/misaligned ffn_out");
        require((s.fi == nullptr) == (s.out == nullptr), "ConvTailLarge fi and out must both be null (bstart) or both non-null");
        if (s.fi != nullptr) {
            check_f32(s.fi, s.fi_cap, act_need, b_fi, "null/misaligned fi");
            check_f32(s.out, s.out_cap, act_need, b_o, "null/misaligned out");
        } else {
            require(s.fi_cap == 0 && s.out_cap == 0, "ConvTailLarge null fi/out must have zero cap");
        }

        if (s.st_tok != nullptr) {
            size_t stk_need = 0;
            if (s.ntok > 1) {
                require(s.sst >= st_need, "ConvTailLarge sst < st_need");
                size_t pref = 0;
                require(mul_ok(static_cast<size_t>(s.ntok - 2), s.sst, pref) &&
                        pref <= std::numeric_limits<size_t>::max() - st_need,
                        "ConvTailLarge st_tok span overflow");
                stk_need = pref + st_need;
            }
            require(aligned_ok(s.st_tok, alignof(float)), "misaligned st_tok");
            require(s.st_tok_cap >= stk_need && mul_ok(s.st_tok_cap, sizeof(float), b_stk) && range_ok(s.st_tok, b_stk),
                    "ConvTailLarge st_tok capacity/span invalid");
        } else {
            require(s.st_tok_cap == 0 && s.sst == 0, "null st_tok must have zero cap and sst");
        }

        const void *ins[4] = {s.moe_sum, s.st_in, s.cw, s.fi};
        const size_t bin[4] = {b_ms, b_si, b_cw, b_fi};
        const void *outs[4] = {s.st_out, s.ffn_out, s.out, s.st_tok};
        const size_t bout[4] = {b_so, b_fo, b_o, b_stk};
        for (int oi = 0; oi < 4; ++oi) {
            if (!outs[oi] || bout[oi] == 0) continue;
            for (int ii = 0; ii < 4; ++ii)
                require(!overlap(outs[oi], bout[oi], ins[ii], bin[ii]), "ConvTailLarge output overlaps input");
            for (int oj = oi + 1; oj < 4; ++oj)
                if (outs[oj] && bout[oj] > 0)
                    require(!overlap(outs[oi], bout[oi], outs[oj], bout[oj]), "ConvTailLarge outputs overlap");
        }
        return ConvTailLargePlan(s);
    }

    const ConvTailLargeSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    ConvTailLargeSpec s_{};
    bool valid_ = false;
    explicit ConvTailLargePlan(const ConvTailLargeSpec &s) noexcept : s_(s), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<RouteFilterPlan> && !std::is_copy_assignable_v<RouteFilterPlan>, "RouteFilterPlan immutable");
static_assert(!std::is_default_constructible_v<AddConvTailPlan> && !std::is_copy_assignable_v<AddConvTailPlan>, "AddConvTailPlan immutable");
static_assert(!std::is_default_constructible_v<PrefillGroupPlan> && !std::is_copy_assignable_v<PrefillGroupPlan>, "PrefillGroupPlan immutable");
static_assert(!std::is_default_constructible_v<PrefillCombinePlan> && !std::is_copy_assignable_v<PrefillCombinePlan>, "PrefillCombinePlan immutable");
static_assert(!std::is_default_constructible_v<AddInPlacePlan> && !std::is_copy_assignable_v<AddInPlacePlan>, "AddInPlacePlan immutable");
static_assert(!std::is_default_constructible_v<ConvTailLargePlan> && !std::is_copy_assignable_v<ConvTailLargePlan>, "ConvTailLargePlan immutable");

// ---- host-executable reference models (matching GPU kernels bit-for-bit, with MUT mutation hooks) --------------
// MUT (host test only, always 0 on GPU):
//   1 = skip last slot k==7 in combine
//   2 = drop escale multiplication in combine
//   3 = drop b in add_reduce
//   4 = include off-range expert e == e_hi in filter_group
//   5 = drop tap i==3 in conv_tail

template <int MUT = 0>
inline void eval_filter_host(const FilterPlan &p) {
    detail::require(p.valid(), "eval_filter_host: invalid plan");
    const auto &s = p.spec();
    const int K = s.ntok * NU_SLOTS;
    for (int i = 0; i < K; ++i) {
        s.sloc[i] = -1;
        s.slots[i] = 0;
    }
    int ntt = 0, s0 = 0;
    const int hi = (MUT == 4 && s.e_hi < NE_EXPERTS) ? (s.e_hi + 1) : s.e_hi;
    for (int e = 0; e < NE_EXPERTS; ++e) {
        if (e < s.e_lo || e >= hi) continue;
        int cnt = 0;
        for (int i = 0; i < K; ++i) cnt += (s.ids[i] == e) ? 1 : 0;
        if (cnt == 0) continue;
        detail::require(cnt <= M_MAX, "eval_filter_host: expert count exceeds M_MAX");
        const int tl = ntt++;
        s.tile_exp[tl] = e;
        s.tile_s0[tl] = s0;
        s.tile_n[tl] = cnt;
        int r = 0;
        for (int i = 0; i < K; ++i) {
            if (s.ids[i] == e) {
                s.slots[s0 + r] = i;
                s.sloc[i] = (tl << 4) | r;
                ++r;
            }
        }
        s0 += cnt;
    }
    s.ntiles[0] = ntt;
}

template <int MUT = 0>
inline void eval_combine_host(const CombinePlan &p) {
    detail::require(p.valid(), "eval_combine_host: invalid plan");
    const auto &s = p.spec();
    const int k_end = (MUT == 1) ? (NU_SLOTS - 1) : NU_SLOTS;
    for (int t = 0; t < s.ntok; ++t) {
        for (int c = 0; c < s.E; ++c) {
            float acc = 0.0f;
            bool has = false;
            for (int k = 0; k < k_end; ++k) {
                const int slot = t * NU_SLOTS + k;
                const int loc = s.sloc[slot];
                if (loc < 0) continue;
                if (s.segmented) {
                    const int tl = loc >> 4;
                    const int r = loc & 15;
                    if (tl < 0 || tl >= s.tiles || r >= s.mmax) continue;
                }
                const int e = s.ids[slot];
                if (e < 0 || e >= NE_EXPERTS) continue;
                float v = 0.0f;
                if (s.segmented) {
                    const int tl = loc >> 4;
                    const int r = loc & 15;
                    for (int g = 0; g < s.nseg; ++g) {
                        const size_t idx = (static_cast<size_t>(tl * s.nseg + g) * static_cast<size_t>(s.mmax) +
                                            static_cast<size_t>(r)) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
                        v = add_f32(v, s.y_src[idx]);
                    }
                } else {
                    v = s.y_src[static_cast<size_t>(slot) * static_cast<size_t>(s.E) + static_cast<size_t>(c)];
                }
                if (s.escale && MUT != 2) v = mul_f32(v, s.escale[e]);
                v = mul_f32(v, s.wts[slot]);
                acc = has ? add_f32(acc, v) : v;
                has = true;
            }
            s.y_out[static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c)] = acc;
        }
    }
}

template <int MUT = 0>
inline void eval_add_host(const AddPlan &p) {
    detail::require(p.valid(), "eval_add_host: invalid plan");
    const auto &s = p.spec();
    for (size_t i = 0; i < s.count; ++i) s.out[i] = (MUT == 3) ? s.a[i] : add_f32(s.a[i], s.b[i]);
}

template <int MUT = 0>
inline void eval_conv_tail_host(const ConvTailPlan &p) {
    detail::require(p.valid(), "eval_conv_tail_host: invalid plan");
    const auto &s = p.spec();
    const int taps = (MUT == 5) ? (CONV_W - 1) : CONV_W;
    for (int t = 0; t < s.ntok; ++t) {
        for (int c = 0; c < s.E; ++c) {
            float win[CONV_W];
            for (int i = 0; i < CONV_W; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0)
                    ? s.moe_sum[static_cast<size_t>(tt) * static_cast<size_t>(s.E) + static_cast<size_t>(c)]
                    : s.st_in[(static_cast<size_t>(s.off) + static_cast<size_t>(c)) * 3u + static_cast<size_t>(3 + tt)];
            }
            float acc = 0.0f;
            for (int i = 0; i < taps; ++i) acc = mac_f32(acc, win[i], s.cw[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
            const float o = mul_f32(add_f32(win[3], acc), s.scale);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
            s.ffn_out[idx] = o;
            if (s.fi) s.out[idx] = add_f32(s.fi[idx], o);
            const size_t st_base = (static_cast<size_t>(s.off) + static_cast<size_t>(c)) * 3u;
            if (t == s.ntok - 1) {
                for (int k = 0; k < CONV_ST; ++k) s.st_out[st_base + static_cast<size_t>(k)] = win[1 + k];
            } else if (s.st_tok) {
                float *dst = s.st_tok + static_cast<size_t>(t) * s.sst;
                for (int k = 0; k < CONV_ST; ++k) dst[st_base + static_cast<size_t>(k)] = win[1 + k];
            }
        }
    }
}

// Host mirror of TP2RouteFilterK (exact ro::build/pop + rgo::mask_word + [e_lo, e_hi) filter -> local tile_exp = e - e_base).
template <int MUT = 0>
inline void eval_route_filter_host(const RouteFilterPlan &p) {
    detail::require(p.valid(), "eval_route_filter_host: invalid plan");
    const auto &s = p.spec();
    const int K = s.ntok * NU_SLOTS;
    for (int i = 0; i < K; ++i) {
        s.sloc[i] = -1;
        s.slots[i] = 0;
    }
    std::array<uint8_t, NE_EXPERTS * M_MAX> bytes{};
    for (int t = 0; t < s.ntok; ++t) {
        std::array<ro::LaneQ, SG_SIZE> qs{};
        std::array<float, SG_SIZE> p0s{};
        std::array<uint32_t, SG_SIZE> mlo{}, mhi{};
        for (int lane = 0; lane < SG_SIZE; ++lane) {
            float pr[ro::PER], sel[ro::PER];
            for (int u = 0; u < ro::PER; ++u) {
                const int e = lane + SG_SIZE * u;
                const float lg = s.logits[static_cast<size_t>(t) * NE_EXPERTS + static_cast<size_t>(e)];
                const float bs = s.bias ? s.bias[e] : 0.0f;
                pr[u] = 1.0f / (1.0f + std::exp(-lg));
                sel[u] = s.bias ? add_f32(pr[u], bs) : pr[u];
            }
            ro::build(qs[lane], sel, pr, lane);
            p0s[lane] = pr[0];
        }
        float w[NU_SLOTS]{};
        int picks[NU_SLOTS]{};
        for (int k = 0; k < NU_SLOTS; ++k) {
            float m = -std::numeric_limits<float>::infinity();
            bool has_val = false;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const float lv = ro::head_v(qs[lane]);
                if (!ro::is_nan(lv) && (!has_val || lv > m)) {
                    m = lv;
                    has_val = true;
                }
            }
            int b = ro::NONE;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const float lv = ro::head_v(qs[lane]);
                const int le = ro::head_e(qs[lane], lane);
                if (lv == m && le < b) b = le;
            }
            const int src_lane = b % SG_SIZE;
            w[k] = ro::wsrc(qs[src_lane], b, p0s[src_lane]);
            picks[k] = b;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const bool win = ro::head_e(qs[lane], lane) == b;
                ro::pop(qs[lane], win);
                rgo::mask_add(mlo[lane], mhi[lane], win, b, k);
            }
        }
        const float sum = ro::wsum(w);
        for (int k = 0; k < NU_SLOTS; ++k) {
            s.ids[static_cast<size_t>(t * NU_SLOTS + k)] = picks[k];
            s.wts[static_cast<size_t>(t * NU_SLOTS + k)] = ro::wnorm(w[k], sum, s.wscale);
        }
        for (int lane = 0; lane < SG_SIZE; ++lane) {
            for (int u = 0; u < ro::PER; ++u) {
                bytes[rgo::mask_at(lane + SG_SIZE * u, t)] = static_cast<uint8_t>(rgo::mask_byte(mlo[lane], mhi[lane], u));
            }
        }
    }
    const int max_h = (s.ntok == 1) ? 1 : M_MAX;
    int ntt = 0, s0 = 0;
    const int hi = (MUT == 4 && s.e_hi < NE_EXPERTS) ? (s.e_hi + 1) : s.e_hi;
    for (int e = 0; e < NE_EXPERTS; ++e) {
        if (e < s.e_lo || e >= hi) continue;
        uint64_t mask = rgo::mask_word(bytes, e);
        if (mask == 0ull) continue;
        const int cnt = std::popcount(mask);
        const int nt = (cnt + max_h - 1) / max_h;
        const int tl0 = ntt;
        ntt += nt;
        for (int j = 0; j < nt; ++j) {
            s.tile_exp[tl0 + j] = e - s.e_base;
            s.tile_s0[tl0 + j] = s0 + j * max_h;
            s.tile_n[tl0 + j] = std::min(max_h, cnt - j * max_h);
        }
        int r = 0;
        while (mask) {
            const int slot = std::countr_zero(mask);
            s.slots[s0 + r] = slot;
            const int t_idx = (max_h == 1) ? (tl0 + r) : (tl0 + (r >> 3));
            const int row = (max_h == 1) ? 0 : (r & 7);
            s.sloc[slot] = (t_idx << 4) | row;
            ++r;
            mask &= mask - 1ull;
        }
        s0 += cnt;
    }
    s.ntiles[0] = ntt;
}

template <int MUT = 0>
inline void eval_add_conv_tail_host(const AddConvTailPlan &p) {
    detail::require(p.valid(), "eval_add_conv_tail_host: invalid plan");
    const auto &s = p.spec();
    const int taps = (MUT == 5) ? (CONV_W - 1) : CONV_W;
    for (int c = 0; c < s.E; ++c) {
        const size_t st_base = (static_cast<size_t>(s.off) + static_cast<size_t>(c)) * 3u;
        float w0 = s.st_in[st_base + 0u];
        float w1 = s.st_in[st_base + 1u];
        float w2 = s.st_in[st_base + 2u];
        const float cw0 = s.cw[static_cast<size_t>(c) * 4u + 0u];
        const float cw1 = s.cw[static_cast<size_t>(c) * 4u + 1u];
        const float cw2 = s.cw[static_cast<size_t>(c) * 4u + 2u];
        const float cw3 = s.cw[static_cast<size_t>(c) * 4u + 3u];
        for (int t = 0; t < s.ntok; ++t) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
            const float w3 = (MUT == 3) ? s.y_a[idx] : add_f32(s.y_a[idx], s.y_b[idx]);
            float acc = 0.0f;
            acc = mac_f32(acc, w0, cw0);
            acc = mac_f32(acc, w1, cw1);
            acc = mac_f32(acc, w2, cw2);
            if (taps == CONV_W) acc = mac_f32(acc, w3, cw3);
            const float o = mul_f32(add_f32(w3, acc), s.scale);
            s.ffn_out[idx] = o;
            if (s.fi) s.out[idx] = add_f32(s.fi[idx], o);
            if (t == s.ntok - 1) {
                s.st_out[st_base + 0u] = w1;
                s.st_out[st_base + 1u] = w2;
                s.st_out[st_base + 2u] = w3;
            } else if (s.st_tok) {
                float *dst = s.st_tok + static_cast<size_t>(t) * s.sst;
                dst[st_base + 0u] = w1;
                dst[st_base + 1u] = w2;
                dst[st_base + 2u] = w3;
            }
            w0 = w1; w1 = w2; w2 = w3;
        }
    }
}

inline void eval_prefill_group_host(const PrefillGroupPlan &p) {
    detail::require(p.valid(), "eval_prefill_group_host: invalid plan");
    const auto &s = p.spec();
    const int ne_loc = s.e_hi - s.e_lo;
    int s0 = 0, t0 = 0;
    for (int el = 0; el < ne_loc; ++el) {
        const int eg = el + s.e_lo;
        int cnt = 0;
        for (int i = 0; i < s.K; ++i) {
            if (s.ids[i] == eg) {
                s.slots[s0 + cnt] = i;
                ++cnt;
            }
        }
        s.ecount[el] = cnt;
        const int nt = (cnt + PF_MOE_TS - 1) / PF_MOE_TS;
        for (int j = 0; j < nt; ++j) {
            s.tile_exp[t0 + j] = el;
            s.tile_s0[t0 + j] = s0 + j * PF_MOE_TS;
            s.tile_n[t0 + j] = std::min(PF_MOE_TS, cnt - j * PF_MOE_TS);
        }
        s0 += cnt;
        t0 += nt;
    }
    s.ntiles[0] = t0;
}

inline void eval_prefill_combine_host(const PrefillCombinePlan &p) {
    detail::require(p.valid(), "eval_prefill_combine_host: invalid plan");
    const auto &s = p.spec();
    for (int t = 0; t < s.ntok; ++t) {
        for (int c = 0; c < s.E; ++c) {
            float acc = 0.0f;
            bool has = false;
            for (int k = 0; k < NU_SLOTS; ++k) {
                const int slot = t * NU_SLOTS + k;
                const int e = s.ids[slot];
                if (e < s.e_lo || e >= s.e_hi) continue;
                float v = s.y_src[static_cast<size_t>(slot) * static_cast<size_t>(s.E) + static_cast<size_t>(c)];
                if (s.escale) v = mul_f32(v, s.escale[e]);
                v = mul_f32(v, s.wts[slot]);
                acc = has ? add_f32(acc, v) : v;
                has = true;
            }
            s.y_out[static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c)] = acc;
        }
    }
}

inline void eval_add_inplace_host(const AddInPlacePlan &p) {
    detail::require(p.valid(), "eval_add_inplace_host: invalid plan");
    const auto &s = p.spec();
    for (size_t i = 0; i < s.count; ++i) {
        s.dst[i] = s.swap_order ? add_f32(s.peer[i], s.dst[i]) : add_f32(s.dst[i], s.peer[i]);
    }
}

inline void eval_conv_tail_large_host(const ConvTailLargePlan &p) {
    detail::require(p.valid(), "eval_conv_tail_large_host: invalid plan");
    const auto &s = p.spec();
    for (int t0 = 0; t0 < s.ntok; t0 += PF_TT) {
        const int t1 = std::min(s.ntok, t0 + PF_TT);
        for (int c = 0; c < s.E; ++c) {
            const size_t st_base = (static_cast<size_t>(s.off) + static_cast<size_t>(c)) * 3u;
            auto load_ms = [&](int tt) -> float {
                return (tt >= 0)
                    ? s.moe_sum[static_cast<size_t>(tt) * static_cast<size_t>(s.E) + static_cast<size_t>(c)]
                    : s.st_in[st_base + static_cast<size_t>(3 + tt)];
            };
            float w0 = load_ms(t0 - 3), w1 = load_ms(t0 - 2), w2 = load_ms(t0 - 1);
            const float cw0 = s.cw[static_cast<size_t>(c) * 4u + 0u];
            const float cw1 = s.cw[static_cast<size_t>(c) * 4u + 1u];
            const float cw2 = s.cw[static_cast<size_t>(c) * 4u + 2u];
            const float cw3 = s.cw[static_cast<size_t>(c) * 4u + 3u];
            for (int t = t0; t < t1; ++t) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
                const float w3 = s.moe_sum[idx];
                float acc = 0.0f;
                acc = mac_f32(acc, w0, cw0);
                acc = mac_f32(acc, w1, cw1);
                acc = mac_f32(acc, w2, cw2);
                acc = mac_f32(acc, w3, cw3);
                const float o = mul_f32(add_f32(w3, acc), s.scale);
                s.ffn_out[idx] = o;
                if (s.fi) s.out[idx] = add_f32(s.fi[idx], o);
                if (t == s.ntok - 1) {
                    s.st_out[st_base + 0u] = w1;
                    s.st_out[st_base + 1u] = w2;
                    s.st_out[st_base + 2u] = w3;
                } else if (s.st_tok) {
                    float *dst = s.st_tok + static_cast<size_t>(t) * s.sst;
                    dst[st_base + 0u] = w1;
                    dst[st_base + 1u] = w2;
                    dst[st_base + 2u] = w3;
                }
                w0 = w1; w1 = w2; w2 = w3;
            }
        }
    }
}

// ---- SYCL device kernels & async-error helpers (sub_group_size<16>, targets 0 spills under grf_size<128>) ------
#ifndef INK_TP2M_HOST_ONLY

static_assert(SG_SIZE == SG, "tp2m SG_SIZE mismatch");

// Replaces dev.q with an in-order queue backed by a shared_ptr latching sycl::async_handler and wires dev.async_check.
inline std::shared_ptr<AsyncErrState> attach_latching_queue(Device &dev) {
    dev.q.wait();
    auto st = std::make_shared<AsyncErrState>();
    const bool profile = std::getenv("INK_PROF") && std::atoi(std::getenv("INK_PROF"));
    auto handler = [st](sycl::exception_list el) {
        for (const auto &e : el) st->latch(e);
    };
    if (profile) {
        dev.q = sycl::queue(dev.ctx, dev.dev, handler,
                            sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    } else {
        dev.q = sycl::queue(dev.ctx, dev.dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
    }
    dev.async_check = [st]() { st->rethrow(); };
    return st;
}

inline void rethrow_async(AsyncErrState &st) { st.rethrow(); }

inline void sync_queue(Device &dev, AsyncErrState *st) {
    std::exception_ptr wait_err;
    try {
        dev.q.wait_and_throw();
    } catch (...) {
        wait_err = std::current_exception();
    }
    if (st) rethrow_async(*st);
    if (wait_err) std::rethrow_exception(wait_err);
}

// Win #53C: Bounded user-space event-poll sync with guaranteed ev.wait_and_throw() completion fence + lock-free async check.
inline void sync_event(sycl::event &ev, AsyncErrState *st, int poll_us) {
    (void)poll_and_check_async(
        [&]() {
            return ev.get_info<sycl::info::event::command_execution_status>() ==
                   sycl::info::event_command_status::complete;
        },
        [&]() { ev.wait_and_throw(); },
        st, poll_us);
}

#ifndef INK_WIDE_MULTI
inline SliceFn make_tp2_slice_fn(int rank, int cut, int vocab_padded, FullAttnSliceCfg attn_cfg = {}, int tp_world = 2) {
    if (tp_world != 2 && tp_world != 4)
        throw std::invalid_argument("tp2m::make_tp2_slice_fn: invalid tp_world");
    if (attn_cfg.enabled && attn_cfg.tp_world != tp_world)
        throw std::invalid_argument("tp2m::make_tp2_slice_fn: attn_cfg.tp_world mismatch");
    return [rank, cut, vocab_padded, attn_cfg, tp_world](const Tensor &t, TensorSlice &sl) -> bool {
        if (t.ne.size() < 4) return false;
        uint64_t off = 0, len = 0;
        int64_t new_ne0 = t.ne[0], new_ne1 = t.ne[1], new_ne2 = t.ne[2];
        if (slice_tensor_bounds(t.name, t.n_dims, t.ne[0], t.ne[1], t.ne[2], t.ne[3],
                                t.row_bytes(), t.bytes, rank, cut, vocab_padded, off, len, new_ne1, new_ne2, tp_world)) {
            sl.strided = false;
            sl.byte_off = off;
            sl.byte_len = len;
            sl.desc = t;
            sl.desc.bytes = len;
            sl.desc.ne[1] = new_ne1;
            sl.desc.ne[2] = new_ne2;
            return true;
        }
        uint64_t src_rb = 0, col_off = 0, dst_rb = 0;
        const AttnSliceKind ak = slice_full_attn_bounds(
            t.name, t.type == G_Q8_0, t.n_dims, t.ne[0], t.ne[1], t.ne[2], t.ne[3],
            t.row_bytes(), t.bytes, rank, attn_cfg, off, len, new_ne0, new_ne1, src_rb, col_off, dst_rb);
        if (ak == AttnSliceKind::ROW_HALF) {
            sl.strided = false;
            sl.byte_off = off;
            sl.byte_len = len;
            sl.desc = t;
            sl.desc.bytes = len;
            sl.desc.ne[1] = new_ne1;
            return true;
        }
        if (ak == AttnSliceKind::COL_Q8_HALF) {
            sl.strided = true;
            sl.byte_off = 0;
            sl.byte_len = len;
            sl.nrows = static_cast<uint64_t>(new_ne1);
            sl.src_row_bytes = src_rb;
            sl.col_byte_off = col_off;
            sl.dst_row_bytes = dst_rb;
            sl.desc = t;
            sl.desc.bytes = len;
            sl.desc.ne[0] = new_ne0;
            sl.desc.ne[1] = new_ne1;
            return true;
        }
        return false;
    };
}
#endif

// Fused decode router + [e_lo, e_hi) filter + local MoeGroups builder (M=1..8, 1 WG x 128 threads).
struct TP2RouteFilterK {
    const float *logits;
    const float *bias;
    float wscale;
    int32_t *ids;
    float *wts;
    int32_t *ntiles;
    int32_t *tile_exp;
    int32_t *tile_s0;
    int32_t *tile_n;
    int32_t *slots;
    int32_t *sloc;
    int ntok;
    int e_lo;
    int e_hi;
    int e_base;
    sycl::local_accessor<uint8_t, 1> bytes;
    sycl::local_accessor<int, 1> sums;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        auto grp = it.get_group();
        const int t = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int e = t * SG_SIZE + lane;
        const int K = ntok * NU_SLOTS;
        if (e < K) {
            gptr(sloc)[e] = -1;
            gptr(slots)[e] = 0;
        }
        uint32_t mlo = 0u, mhi = 0u;
        if (t < ntok) {
            const float *lgp = gptr(logits) + static_cast<size_t>(t) * NE_EXPERTS;
            const float *bsp = bias ? gptr(bias) : nullptr;
            float p[ro::PER], sel[ro::PER], lg[ro::PER], bs[ro::PER];
#pragma unroll
            for (int u = 0; u < ro::PER; ++u) {
                const int ex = lane + SG_SIZE * u;
                lg[u] = lgp[ex];
                bs[u] = bsp ? bsp[ex] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < ro::PER; ++u) {
                p[u] = 1.0f / (1.0f + sycl::exp(-lg[u]));
                sel[u] = bsp ? (p[u] + bs[u]) : p[u];
            }
            ro::LaneQ qq;
            ro::build(qq, sel, p, lane);
            const float p0 = p[0];
            float w[NU_SLOTS];
            int mine = 0;
#pragma unroll
            for (int k = 0; k < NU_SLOTS; ++k) {
                const float lm = ro::head_v(qq);
                const int le = ro::head_e(qq, lane);
                const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
                const int b = sycl::reduce_over_group(sg, lm == m ? le : ro::NONE, sycl::minimum<int>());
                w[k] = sycl::select_from_group(sg, ro::wsrc(qq, b, p0), b % SG_SIZE);
                const bool win = (le == b);
                ro::pop(qq, win);
                mine = (lane == k) ? b : mine;
                rgo::mask_add(mlo, mhi, win, b, k);
            }
            const float s = ro::wsum(w);
            float wm = 0.0f;
#pragma unroll
            for (int k = 0; k < NU_SLOTS; ++k) wm = (lane == k) ? w[k] : wm;
            if (lane < NU_SLOTS) {
                gptr(ids)[static_cast<size_t>(t) * NU_SLOTS + static_cast<size_t>(lane)] = mine;
                gptr(wts)[static_cast<size_t>(t) * NU_SLOTS + static_cast<size_t>(lane)] = ro::wnorm(wm, s, wscale);
            }
        }
#pragma unroll
        for (int u = 0; u < ro::PER; ++u) {
            bytes[rgo::mask_at(lane + SG_SIZE * u, t)] = static_cast<uint8_t>(rgo::mask_byte(mlo, mhi, u));
        }
        sycl::group_barrier(grp);

        uint64_t mask = (e >= e_lo && e < e_hi) ? rgo::mask_word(bytes, e) : 0ull;
        const int cnt = sycl::popcount(mask);
        // Cap tile height to max_h = (ntok == 1 ? 1 : M_MAX) so repeated picks under all-(-Inf) bias never exceed
        // 1-row (ntok==1) or 8-row (ntok>1) staging / 4-bit sloc row bounds. Both sum(nt) and sum(cnt) <= K <= 64 < 128.
        const int max_h = (ntok == 1) ? 1 : M_MAX;
        const int nt = (cnt + max_h - 1) / max_h;
        const int mine_p = nt | (cnt << 7);
        const int scan = sycl::inclusive_scan_over_group(sg, mine_p, sycl::plus<int>());
        if (lane == SG_SIZE - 1) sums[t] = scan;
        sycl::group_barrier(grp);
        int prefix = scan;
        for (int j = 0; j < t; ++j) prefix += sums[j];
        const int tl0 = (prefix & 127) - nt;
        const int s0 = ((prefix >> 7) & 127) - cnt;
        if (t == M_MAX - 1 && lane == SG_SIZE - 1) {
            gptr(ntiles)[0] = prefix & 127;
        }
        if (!cnt) return;
        for (int j = 0; j < nt; ++j) {
            gptr(tile_exp)[tl0 + j] = e - e_base;
            gptr(tile_s0)[tl0 + j] = s0 + j * max_h;
            gptr(tile_n)[tl0 + j] = sycl::min(max_h, cnt - j * max_h);
        }
        int r = 0;
        while (mask) {
            const int slot = static_cast<int>(sycl::ctz(mask));
            gptr(slots)[s0 + r] = slot;
            const int t_idx = (max_h == 1) ? (tl0 + r) : (tl0 + (r >> 3));
            const int row = (max_h == 1) ? 0 : (r & 7);
            gptr(sloc)[slot] = (t_idx << 4) | row;
            ++r;
            mask &= mask - 1ull;
        }
    }
};

struct TP2FilterGroupK {
    const int32_t *ids;
    int32_t *ntiles;
    int32_t *tile_exp;
    int32_t *tile_s0;
    int32_t *tile_n;
    int32_t *slots;
    int32_t *sloc;
    int K;
    int e_lo;
    int e_hi;
    sycl::local_accessor<int32_t, 1> sm_ids;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int e = static_cast<int>(it.get_local_id(0));
        auto grp = it.get_group();
        if (e < K) {
            sm_ids[e] = ids[e];
            sloc[e] = -1;
            slots[e] = 0;
        }
        sycl::group_barrier(grp);

        int cnt = 0;
        if (e >= e_lo && e < e_hi) {
            for (int s = 0; s < K; ++s) cnt += (sm_ids[s] == e) ? 1 : 0;
        }
        const int act = (cnt > 0) ? 1 : 0;
        const int s0 = sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
        const int tl = sycl::exclusive_scan_over_group(grp, act, sycl::plus<int>());
        const int ntt = sycl::reduce_over_group(grp, act, sycl::plus<int>());
        if (e == 0) ntiles[0] = ntt;
        if (cnt > 0) {
            tile_exp[tl] = e;
            tile_s0[tl] = s0;
            tile_n[tl] = cnt;
            int r = 0;
            for (int s = 0; s < K; ++s) {
                if (sm_ids[s] == e) {
                    slots[s0 + r] = s;
                    sloc[s] = (tl << 4) | r;
                    ++r;
                }
            }
        }
    }
};

// 2D SLM-compacted flat local combine: 100 B SLM holds token t's active local slots in ascending k order.
struct TP2LocalCombineFlatK {
    const float *y_src;
    const int32_t *sloc;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;
    sycl::local_accessor<int32_t, 1> sm_slot;
    sycl::local_accessor<float, 1> sm_es;
    sycl::local_accessor<float, 1> sm_wt;
    sycl::local_accessor<int32_t, 1> sm_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        auto grp = it.get_group();
        if (lid == 0) {
            const int32_t *sl = gptr(sloc);
            const int32_t *id = gptr(ids);
            const float *wt = gptr(wts);
            const float *es = escale ? gptr(escale) : nullptr;
            int na = 0;
            for (int k = 0; k < NU_SLOTS; ++k) {
                const int s = t * NU_SLOTS + k;
                if (sl[s] < 0) continue;
                const int e = id[s];
                if (e < 0 || e >= NE_EXPERTS) continue;
                sm_slot[na] = s;
                sm_es[na] = es ? es[e] : 1.0f;
                sm_wt[na] = wt[s];
                ++na;
            }
            sm_n[0] = na;
        }
        sycl::group_barrier(grp);
        if (c >= E) return;

        const float *ys = gptr(y_src);
        const int na = sm_n[0];
        const bool has_es = (escale != nullptr);
        float acc = 0.0f;
        for (int i = 0; i < na; ++i) {
            const int s = sm_slot[i];
            float v = ys[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
            if (has_es) v = v * sm_es[i];
            v = v * sm_wt[i];
            acc = (i > 0) ? (acc + v) : v;
        }
        gptr(y_out)[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
    }
};

// 2D SLM-compacted segmented local combine: 100 B SLM holds token t's active local sloc/escale/wt in ascending k order.
template <int NS_FIXED = 5>
struct TP2LocalCombineSegK {
    const float *y_src;
    const int32_t *sloc;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;
    int tiles;
    int nseg;
    int mmax;
    sycl::local_accessor<int32_t, 1> sm_loc;
    sycl::local_accessor<float, 1> sm_es;
    sycl::local_accessor<float, 1> sm_wt;
    sycl::local_accessor<int32_t, 1> sm_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        auto grp = it.get_group();
        if (lid == 0) {
            const int32_t *sl = gptr(sloc);
            const int32_t *id = gptr(ids);
            const float *wt = gptr(wts);
            const float *es = escale ? gptr(escale) : nullptr;
            int na = 0;
            for (int k = 0; k < NU_SLOTS; ++k) {
                const int s = t * NU_SLOTS + k;
                const int loc = sl[s];
                if (loc < 0) continue;
                const int tl = loc >> 4;
                const int r = loc & 15;
                if (tl < 0 || tl >= tiles || r >= mmax) continue;
                const int e = id[s];
                if (e < 0 || e >= NE_EXPERTS) continue;
                sm_loc[na] = loc;
                sm_es[na] = es ? es[e] : 1.0f;
                sm_wt[na] = wt[s];
                ++na;
            }
            sm_n[0] = na;
        }
        sycl::group_barrier(grp);
        if (c >= E) return;

        const float *ys = gptr(y_src);
        const int na = sm_n[0];
        const bool has_es = (escale != nullptr);
        float acc = 0.0f;
        for (int i = 0; i < na; ++i) {
            const int loc = sm_loc[i];
            const int tl = loc >> 4;
            const int r = loc & 15;
            float v = 0.0f;
            if (nseg == NS_FIXED) {
                float seg[NS_FIXED];
#pragma unroll
                for (int g = 0; g < NS_FIXED; ++g) {
                    seg[g] = ys[(static_cast<size_t>(tl * NS_FIXED + g) * static_cast<size_t>(mmax) +
                                 static_cast<size_t>(r)) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
#pragma unroll
                for (int g = 0; g < NS_FIXED; ++g) v = v + seg[g];
            } else {
                for (int g = 0; g < nseg; ++g) {
                    v = v + ys[(static_cast<size_t>(tl * nseg + g) * static_cast<size_t>(mmax) +
                                static_cast<size_t>(r)) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
            }
            if (has_es) v = v * sm_es[i];
            v = v * sm_wt[i];
            acc = (i > 0) ? (acc + v) : v;
        }
        gptr(y_out)[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
    }
};

struct TP2AddReduceK {
    const float *a;
    const float *b;
    float *out;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < count) gptr(out)[i] = gptr(a)[i] + gptr(b)[i];
    }
};

// Fused decode add-reduce + 4-tap depthwise conv + residual + state save (M=1..8, 0 SLM, 0 barriers, sliding window).
// 0-ULP bit-identical to TP2AddReduceK + TP2ConvTailK and fz::ffn_tail in BOTH FMA and -DINK_NO_FMA.
struct TP2AddConvTailK {
    const float *y_a;
    const float *y_b;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    size_t sst;
    int off;
    int E;
    int ntok;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        if (t >= ntok || c >= E) return;

        const float *ya = gptr(y_a);
        const float *yb = gptr(y_b);
        const float *si = gptr(st_in);
        const float *w = gptr(cw);
        const float *fip = fi ? gptr(fi) : nullptr;
        float *fop = gptr(ffn_out);
        float *op = out ? gptr(out) : nullptr;
        float *so = gptr(st_out);
        float *stk = st_tok ? gptr(st_tok) : nullptr;

        const size_t st_base = (static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u;
        float win[CONV_W];
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) {
            const int tt = t - 3 + i;
            if (tt >= 0) {
                const size_t idx = static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c);
                win[i] = ya[idx] + yb[idx];
            } else {
                win[i] = si[st_base + static_cast<size_t>(3 + tt)];
            }
        }
        const size_t cw_base = static_cast<size_t>(c) * 4u;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) s = mac_f32(s, win[i], w[cw_base + static_cast<size_t>(i)]);
        const float o = (win[3] + s) * scale;

        const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
        fop[flat] = o;
        if (fip) op[flat] = fip[flat] + o;
        if (t == ntok - 1) {
            so[st_base + 0u] = win[1];
            so[st_base + 1u] = win[2];
            so[st_base + 2u] = win[3];
        } else if (stk) {
            float *dst = stk + static_cast<size_t>(t) * sst;
            dst[st_base + 0u] = win[1];
            dst[st_base + 1u] = win[2];
            dst[st_base + 2u] = win[3];
        }
    }
};

// Prefill 2-pass local [e_lo, e_hi) group builder (ntok > SB_MAX), emitting local tile_exp = el in [0, ne_loc).
struct TP2PrefillGroupPass1K {
    static constexpr int GW = 256;
    const int32_t *ids;
    int32_t *ecount;
    int K;
    int e_lo;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int el = static_cast<int>(it.get_group(0));
        const int eg = e_lo + el;
        const int l = static_cast<int>(it.get_local_id(0));
        const int32_t *idp = gptr(ids);
        int c = 0;
        for (int s = l; s < K; s += GW) {
            c += (idp[s] == eg) ? 1 : 0;
        }
        c = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
        if (l == 0) gptr(ecount)[el] = c;
    }
};

struct TP2PrefillGroupPass2K {
    static constexpr int GW = 256;
    const int32_t *ids;
    const int32_t *ecount;
    int32_t *ntiles;
    int32_t *tile_exp;
    int32_t *tile_s0;
    int32_t *tile_n;
    int32_t *slots;
    int K;
    int e_lo;
    int ne_loc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int el = static_cast<int>(it.get_group(0));
        const int eg = e_lo + el;
        const int l = static_cast<int>(it.get_local_id(0));
        auto grp = it.get_group();
        const int32_t *ecp = gptr(ecount);
        int ps = 0, pt = 0, tt = 0;
        for (int f = l; f < ne_loc; f += GW) {
            const int c = ecp[f];
            const int nt = (c + PF_MOE_TS - 1) / PF_MOE_TS;
            if (f < el) {
                ps += c;
                pt += nt;
            }
            tt += nt;
        }
        const int start = sycl::reduce_over_group(grp, ps, sycl::plus<int>());
        const int t0 = sycl::reduce_over_group(grp, pt, sycl::plus<int>());
        const int ntt = sycl::reduce_over_group(grp, tt, sycl::plus<int>());
        const int cnt = ecp[el];
        if (l == 0 && el == 0) gptr(ntiles)[0] = ntt;
        if (!cnt) return; // uniform across the entire work-group

        const int32_t *idp = gptr(ids);
        int32_t *slp = gptr(slots);
        int base = start;
        for (int s0 = 0; s0 < K; s0 += GW) {
            const int s = s0 + l;
            const int m = (s < K && idp[s] == eg) ? 1 : 0;
            const int r = sycl::exclusive_scan_over_group(grp, m, sycl::plus<int>());
            if (m) slp[base + r] = s;
            base += sycl::reduce_over_group(grp, m, sycl::plus<int>());
        }
        const int nt = (cnt + PF_MOE_TS - 1) / PF_MOE_TS;
        int32_t *tep = gptr(tile_exp);
        int32_t *ts0p = gptr(tile_s0);
        int32_t *tnp = gptr(tile_n);
        for (int t = l; t < nt; t += GW) {
            tep[t0 + t] = el;
            ts0p[t0 + t] = start + t * PF_MOE_TS;
            tnp[t0 + t] = sycl::min(PF_MOE_TS, cnt - t * PF_MOE_TS);
        }
    }
};

// Opt-in INK_TP2 prefill contract: rank-local sum([0,64)) + sum([64,128)) in exact ascending k=0..7 order matches
// TP2LocalCombine{Flat,Seg}K bit-for-bit (0-ULP prefill == decode parity; default 1xB70 remains 100% bit-exact).
struct TP2PrefillCombineK {
    const float *y_src;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;
    int e_lo;
    int e_hi;
    sycl::local_accessor<int32_t, 1> sm_slot;
    sycl::local_accessor<float, 1> sm_es;
    sycl::local_accessor<float, 1> sm_wt;
    sycl::local_accessor<int32_t, 1> sm_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        auto grp = it.get_group();
        if (lid == 0) {
            const int32_t *id = gptr(ids);
            const float *wt = gptr(wts);
            const float *es = escale ? gptr(escale) : nullptr;
            int na = 0;
            for (int k = 0; k < NU_SLOTS; ++k) {
                const int s = t * NU_SLOTS + k;
                const int e = id[s];
                if (e < e_lo || e >= e_hi) continue;
                sm_slot[na] = s;
                sm_es[na] = es ? es[e] : 1.0f;
                sm_wt[na] = wt[s];
                ++na;
            }
            sm_n[0] = na;
        }
        sycl::group_barrier(grp);
        if (c >= E) return;

        const float *ys = gptr(y_src);
        const int na = sm_n[0];
        const bool has_es = (escale != nullptr);
        float acc = 0.0f;
        for (int i = 0; i < na; ++i) {
            const int s = sm_slot[i];
            float v = ys[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
            if (has_es) v = v * sm_es[i];
            v = v * sm_wt[i];
            acc = (i > 0) ? (acc + v) : v;
        }
        gptr(y_out)[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
    }
};

// In-place symmetric add-reduce for prefill: rank 0 runs dst = dst + peer; rank 1 runs dst = peer + dst.
struct TP2AddInPlaceK {
    float *dst;
    const float *peer;
    size_t count;
    bool swap_order;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < count) {
            float *dp = gptr(dst);
            const float *pp = gptr(peer);
            dp[i] = swap_order ? (pp[i] + dp[i]) : (dp[i] + pp[i]);
        }
    }
};

// Striped prefill conv-tail (PF_TT=64 token stripes, 0 SLM, 0 barriers, 0-ULP identical to TP2AddConvTailK & fz::ffn_tail).
struct TP2ConvTailLargeK {
    const float *moe_sum;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    size_t sst;
    int off;
    int E;
    int ntok;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t0 = static_cast<int>(it.get_global_id(0)) * PF_TT;
        const int c = static_cast<int>(it.get_global_id(1));
        if (c >= E || t0 >= ntok) return;
        const int t1 = sycl::min(ntok, t0 + PF_TT);

        const float *ms = gptr(moe_sum);
        const float *si = gptr(st_in);
        const float *w = gptr(cw);
        const float *fip = fi ? gptr(fi) : nullptr;
        float *fop = gptr(ffn_out);
        float *op = out ? gptr(out) : nullptr;
        float *so = gptr(st_out);
        float *stk = st_tok ? gptr(st_tok) : nullptr;

        const size_t st_base = (static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u;
        auto load_ms = [&](int tt) -> float {
            return (tt >= 0)
                ? ms[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                : si[st_base + static_cast<size_t>(3 + tt)];
        };
        float w0 = load_ms(t0 - 3);
        float w1 = load_ms(t0 - 2);
        float w2 = load_ms(t0 - 1);
        const size_t cw_base = static_cast<size_t>(c) * 4u;
        const float cw0 = w[cw_base + 0u];
        const float cw1 = w[cw_base + 1u];
        const float cw2 = w[cw_base + 2u];
        const float cw3 = w[cw_base + 3u];

        for (int t = t0; t < t1; ++t) {
            const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            const float w3 = ms[flat];
            float s = 0.0f;
            s = mac_f32(s, w0, cw0);
            s = mac_f32(s, w1, cw1);
            s = mac_f32(s, w2, cw2);
            s = mac_f32(s, w3, cw3);
            const float o = (w3 + s) * scale;
            fop[flat] = o;
            if (fip) op[flat] = fip[flat] + o;
            if (t == ntok - 1) {
                so[st_base + 0u] = w1;
                so[st_base + 1u] = w2;
                so[st_base + 2u] = w3;
            } else if (stk) {
                float *dst = stk + static_cast<size_t>(t) * sst;
                dst[st_base + 0u] = w1;
                dst[st_base + 1u] = w2;
                dst[st_base + 2u] = w3;
            }
            w0 = w1;
            w1 = w2;
            w2 = w3;
        }
    }
};

// Bit-exact match to fz::ffn_tail's post-combine short conv + residual + state save (0 ULP diff in FMA & INK_NO_FMA).
struct TP2ConvTailK {
    const float *moe_sum;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    size_t sst;
    int off;
    int E;
    int ntok;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c = static_cast<int>(it.get_global_id(1));
        if (t >= ntok || c >= E) return;

        const float *ms = gptr(moe_sum);
        const float *si = gptr(st_in);
        const float *w = gptr(cw);
        float win[CONV_W];
        const size_t st_base = (static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u;
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) {
            const int tt = t - 3 + i;
            win[i] = (tt >= 0)
                ? ms[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                : si[st_base + static_cast<size_t>(3 + tt)];
        }
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) s = mac_f32(s, win[i], w[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
        const float o = (win[3] + s) * scale;

        const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
        gptr(ffn_out)[flat] = o;
        if (fi) gptr(out)[flat] = gptr(fi)[flat] + o;

        if (t == ntok - 1) {
            float *so = gptr(st_out);
#pragma unroll
            for (int k = 0; k < CONV_ST; ++k) so[st_base + static_cast<size_t>(k)] = win[1 + k];
        } else if (st_tok) {
            float *dst = gptr(st_tok) + static_cast<size_t>(t) * sst;
#pragma unroll
            for (int k = 0; k < CONV_ST; ++k) dst[st_base + static_cast<size_t>(k)] = win[1 + k];
        }
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

inline sycl::event launch_route_filter(sycl::queue &q, const RouteFilterPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_route_filter: invalid plan");
    const auto &s = p.spec();
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<uint8_t, 1> bytes(NE_EXPERTS * M_MAX, h);
        sycl::local_accessor<int, 1> sums(M_MAX, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(NE_EXPERTS), sycl::range<1>(NE_EXPERTS)),
                       TP2RouteFilterK{s.logits, s.bias, s.wscale, s.ids, s.wts, s.ntiles, s.tile_exp, s.tile_s0,
                                       s.tile_n, s.slots, s.sloc, s.ntok, s.e_lo, s.e_hi, s.e_base, bytes, sums});
    });
}

inline sycl::event launch_filter_group(sycl::queue &q, const FilterPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_filter_group: invalid plan");
    const auto &s = p.spec();
    const int K = s.ntok * NU_SLOTS;
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<int32_t, 1> sm_ids(K_MAX, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(NE_EXPERTS), sycl::range<1>(NE_EXPERTS)),
                       TP2FilterGroupK{s.ids, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots, s.sloc,
                                       K, s.e_lo, s.e_hi, sm_ids});
    });
}

template <int NS_V>
inline sycl::event launch_local_combine_seg_k(sycl::queue &q, const CombineSpec &s, const sycl::nd_range<2> &nr,
                                              const sycl::event *dep) {
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<int32_t, 1> sm_loc(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_es(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_wt(NU_SLOTS, h);
        sycl::local_accessor<int32_t, 1> sm_n(1, h);
        h.parallel_for(nr, TP2LocalCombineSegK<NS_V>{s.y_src, s.sloc, s.ids, s.wts, s.escale, s.y_out,
                                                     s.ntok, s.E, s.tiles, s.nseg, s.mmax, sm_loc, sm_es, sm_wt, sm_n});
    });
}

inline sycl::event launch_local_combine(sycl::queue &q, const CombinePlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_local_combine: invalid plan");
    const auto &s = p.spec();
    const size_t wg_c = (s.ntok == 1) ? static_cast<size_t>(WG_COMB_1) : static_cast<size_t>(WG_COMB_M);
    const size_t nwg_c = (static_cast<size_t>(s.E) + wg_c - 1u) / wg_c;
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(s.ntok), nwg_c * wg_c),
                               sycl::range<2>(1u, wg_c));
    if (s.segmented) {
        switch (s.nseg) {
        case 1: return launch_local_combine_seg_k<1>(q, s, nr, dep);
        case 2: return launch_local_combine_seg_k<2>(q, s, nr, dep);
        case 3: return launch_local_combine_seg_k<3>(q, s, nr, dep);
        case 5:
        default: return launch_local_combine_seg_k<5>(q, s, nr, dep);
        }
    }
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<int32_t, 1> sm_slot(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_es(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_wt(NU_SLOTS, h);
        sycl::local_accessor<int32_t, 1> sm_n(1, h);
        h.parallel_for(nr, TP2LocalCombineFlatK{s.y_src, s.sloc, s.ids, s.wts, s.escale, s.y_out,
                                                s.ntok, s.E, sm_slot, sm_es, sm_wt, sm_n});
    });
}

inline sycl::event launch_add_reduce(sycl::queue &q, const AddPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_add_reduce: invalid plan");
    const auto &s = p.spec();
    const size_t nwg = (s.count + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<1> nr(nwg * WG_COMBINE, WG_COMBINE);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2AddReduceK{s.a, s.b, s.out, s.count});
    });
}

inline sycl::event launch_add_conv_tail(sycl::queue &q, const AddConvTailPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_add_conv_tail: invalid plan");
    const auto &s = p.spec();
    const size_t nwg_c = (static_cast<size_t>(s.E) + WG_ADD_CONV - 1u) / WG_ADD_CONV;
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(s.ntok), nwg_c * WG_ADD_CONV),
                               sycl::range<2>(1u, WG_ADD_CONV));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2AddConvTailK{s.y_a, s.y_b, s.st_in, s.st_out, s.cw, s.fi, s.ffn_out, s.out,
                                           s.st_tok, s.sst, s.off, s.E, s.ntok, s.scale});
    });
}

inline sycl::event launch_prefill_group(sycl::queue &q, const PrefillGroupPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_prefill_group: invalid plan");
    const auto &s = p.spec();
    const int ne_loc = s.e_hi - s.e_lo;
    const sycl::nd_range<1> nr(static_cast<size_t>(ne_loc) * TP2PrefillGroupPass1K::GW, TP2PrefillGroupPass1K::GW);
    sycl::event e1 = q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2PrefillGroupPass1K{s.ids, s.ecount, s.K, s.e_lo});
    });
    return q.submit([&](sycl::handler &h) {
        h.depends_on(e1);
        h.parallel_for(nr, TP2PrefillGroupPass2K{s.ids, s.ecount, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n,
                                                 s.slots, s.K, s.e_lo, ne_loc});
    });
}

inline sycl::event launch_prefill_combine(sycl::queue &q, const PrefillCombinePlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_prefill_combine: invalid plan");
    const auto &s = p.spec();
    const size_t nwg_c = (static_cast<size_t>(s.E) + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(s.ntok), nwg_c * WG_COMBINE),
                               sycl::range<2>(1u, WG_COMBINE));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<int32_t, 1> sm_slot(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_es(NU_SLOTS, h);
        sycl::local_accessor<float, 1> sm_wt(NU_SLOTS, h);
        sycl::local_accessor<int32_t, 1> sm_n(1, h);
        h.parallel_for(nr, TP2PrefillCombineK{s.y_src, s.ids, s.wts, s.escale, s.y_out,
                                              s.ntok, s.E, s.e_lo, s.e_hi, sm_slot, sm_es, sm_wt, sm_n});
    });
}

inline sycl::event launch_add_inplace(sycl::queue &q, const AddInPlacePlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_add_inplace: invalid plan");
    const auto &s = p.spec();
    const size_t nwg = (s.count + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<1> nr(nwg * WG_COMBINE, WG_COMBINE);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2AddInPlaceK{s.dst, s.peer, s.count, s.swap_order});
    });
}

inline sycl::event launch_conv_tail_large(sycl::queue &q, const ConvTailLargePlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_conv_tail_large: invalid plan");
    const auto &s = p.spec();
    const size_t n_stripes = (static_cast<size_t>(s.ntok) + PF_TT - 1u) / PF_TT;
    const size_t nwg_c = (static_cast<size_t>(s.E) + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<2> nr(sycl::range<2>(n_stripes, nwg_c * WG_COMBINE), sycl::range<2>(1u, WG_COMBINE));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2ConvTailLargeK{s.moe_sum, s.st_in, s.st_out, s.cw, s.fi, s.ffn_out, s.out,
                                             s.st_tok, s.sst, s.off, s.E, s.ntok, s.scale});
    });
}

inline sycl::event launch_conv_tail(sycl::queue &q, const ConvTailPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_conv_tail: invalid plan");
    const auto &s = p.spec();
    const size_t nwg_c = (static_cast<size_t>(s.E) + WG_ADD_CONV - 1u) / WG_ADD_CONV;
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(s.ntok), nwg_c * WG_ADD_CONV),
                               sycl::range<2>(1u, WG_ADD_CONV));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2ConvTailK{s.moe_sum, s.st_in, s.st_out, s.cw, s.fi, s.ffn_out, s.out,
                                        s.st_tok, s.sst, s.off, s.E, s.ntok, s.scale});
    });
}

#endif // INK_TP2M_HOST_ONLY

} // namespace ink::tp2m

#ifdef INK_TP2M_X86_SIMD
#undef INK_TP2M_X86_SIMD
#endif
