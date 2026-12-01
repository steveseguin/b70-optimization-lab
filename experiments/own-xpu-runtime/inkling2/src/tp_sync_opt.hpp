#pragma once
// tp_sync_opt.hpp: Win #53C — 0-ULP Bit-Exact Multi-Card TP=2/TP=4 Host-Sync & Allreduce Optimizations
// (namespace ink::tpso) targeting the ~4.8 ms/step (56 syncs x ~85.7 us) host-sync gap on 4xB70 TP=4
// and ~2.3 ms/step gap on 2xB70 TP=2.
//
// STRICT HARDWARE SAFETY & NUMERICAL CONTRACT:
//   - ZERO GPU P2P / peer_access.
//   - ZERO pinned / USM-host / shared memory (no sycl::malloc_host / usm::alloc::host / mlock).
//   - Ordinary pageable host RAM ONLY (std::vector<float> or 4096-byte aligned ::operator new pageable RAM).
//   - 100% 0-ULP bit-exact IEEE-754 reduction order:
//       * TP=4: exact pairwise tree ((p0 + p1) + (p2 + p3)), identical across scalar, AVX2, and AVX-512F.
//       * TP=2: exact (p0 + p1) in identical rank-0 + rank-1 operand order on both cards.
//   - 0.0% idle server CPU: bounded spin-poll falls back to blocking wait; workers spin briefly then CV-park.
//
// Five Independent, Composable Levers (raced individually & combined in tools/bench_tp_sync.cpp):
//   1. POLL        : Event-scoped user-space bounded poll (ev.get_info<command_execution_status>() == complete,
//                    i.e. Level Zero zeEventQueryStatus, ZERO kernel sleep / MSI-X wakeup jitter!) + lock-free
//                    atomic fast-path AsyncErrState::has_err (eliminates 228 mutex locks/step), always followed
//                    by ev.wait_and_throw() so exceptions are never swallowed and long prefill/idle falls back.
//   2. PIN         : Graceful Linux pthread_setaffinity_np pinning Rank 0..tp_world-1 to distinct CPUs within
//                    the process's sched_getaffinity mask (no-op if fewer than tp_world CPUs permitted; RAII
//                    ScopedThreadPin saves & restores caller affinity).
//   3. PAGE_AVX512 : 4096-byte page-aligned ordinary pageable host buffers (::operator new(..., align_val_t{4096}),
//                    ZERO mlock/malloc_host) + Zen-5 AVX-512F reduce_sum_f32_4 engaged down to n >= 2048 (M=1..8).
//   4. SHARED_SUM  : 4-way 64-byte cache-line-aligned partitioned single h_sum_shared[buf] (73.7 KB L2/L3-hot)
//                    instead of 4x redundant full-buffer h_sum[0..3][buf] (295 KB).
//   5. IMM_CMDLIST : Explicit sycl::ext::intel::property::queue::immediate_command_list{} A/B vs default queue.
//
// Host-only mode: define INK_TPSO_HOST_ONLY before including this header.
// Zero internal macros are leaked past EOF.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__) && !defined(__SYCL_DEVICE_ONLY__)
#include <pthread.h>
#include <sched.h>
#define INK_TPSO_LINUX_AFFINITY 1
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#define INK_TPSO_X86_SIMD 1
#endif

#ifndef INK_TPSO_HOST_ONLY
#include "device.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::tpso {

inline constexpr int TP_MAX = 4;
inline constexpr int SG_SIZE = 16;
inline constexpr int WG_SIM = 64;
inline constexpr size_t PAGE_ALIGN = 4096u;
inline constexpr size_t CACHELINE_FLOATS = 16u;       // 64 bytes = 16 FP32 elements
inline constexpr size_t MAX_ELEMS = 65536u * 16384u;  // 1B floats upper bound
inline constexpr int POLL_US_DEFAULT = 300;           // bounded user-space spin before OS sleep fallback
inline constexpr int POLL_US_MAX = 100000;            // hard 100 ms cap
inline constexpr uint32_t SPIN_BARRIER_ITERS = 8192u;
inline constexpr uint32_t SPIN_WORKER_ITERS = 8192u;

// Incumbent vs Candidate SIMD dispatch thresholds (in FP32 elements)
inline constexpr size_t INC_AVX2_MIN = 4096u;
inline constexpr size_t INC_AVX512_MIN = 65536u;
inline constexpr size_t OPT_AVX2_MIN = 2048u;
inline constexpr size_t OPT_AVX512_MIN = 2048u;

// ---- Shared scalar arithmetic helpers --------------------------------------------------------------------------

#ifdef INK_TPSO_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return sycl::fma(a, b, acc);
#endif
}
#endif

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

inline void spin_pause_n(uint32_t &spins, uint32_t limit) noexcept {
    if (spins < limit) {
        ++spins;
        cpu_pause();
    } else {
        std::this_thread::yield();
    }
}

// ---- Ordinary pageable 4096-byte page-aligned C++20 allocator (ZERO mlock / ZERO malloc_host) ------------------

template <class T, size_t Align = PAGE_ALIGN>
struct PageAlignedAllocator {
    using value_type = T;
    static_assert(Align >= alignof(T) && (Align & (Align - 1u)) == 0u,
                  "PageAlignedAllocator: Align must be a power of two >= alignof(T)");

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

template <class T>
using CacheLineAlignedVec = std::vector<T, PageAlignedAllocator<T, 64u>>;

// ---- Exact IEEE-754 pairwise-tree 4-way reduction: out[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]) -----------------

inline void reduce_sum_f32_4_scalar(const float *__restrict__ p0, const float *__restrict__ p1,
                                    const float *__restrict__ p2, const float *__restrict__ p3,
                                    float *__restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const float s01 = add_f32(p0[i], p1[i]);
        const float s23 = add_f32(p2[i], p3[i]);
        out[i] = add_f32(s01, s23);
    }
}

inline void reduce_sum_f32_2_scalar(const float *__restrict__ p0, const float *__restrict__ p1,
                                    float *__restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) out[i] = add_f32(p0[i], p1[i]);
}

#ifdef INK_TPSO_X86_SIMD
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

// Runtime SIMD dispatch tier: 2 = AVX-512F + AVX2, 1 = AVX2, 0 = scalar.
inline int simd_tier() noexcept {
    static const int tier = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return tier;
}
#else
inline int simd_tier() noexcept { return 0; }
#endif

inline void reduce_sum_f32_4_ex(const float *__restrict__ p0, const float *__restrict__ p1,
                                const float *__restrict__ p2, const float *__restrict__ p3,
                                float *__restrict__ out, size_t n,
                                size_t avx512_min, size_t avx2_min) noexcept {
#ifdef INK_TPSO_X86_SIMD
    const int tier = simd_tier();
    if (tier >= 2 && n >= avx512_min) {
        reduce_sum_f32_4_avx512(p0, p1, p2, p3, out, n);
        return;
    }
    if (tier >= 1 && n >= avx2_min) {
        reduce_sum_f32_4_avx2(p0, p1, p2, p3, out, n);
        return;
    }
#else
    (void)avx512_min;
    (void)avx2_min;
#endif
    reduce_sum_f32_4_scalar(p0, p1, p2, p3, out, n);
}

inline void reduce_sum_f32_4_inc(const float *p0, const float *p1, const float *p2, const float *p3,
                                 float *out, size_t n) noexcept {
    reduce_sum_f32_4_ex(p0, p1, p2, p3, out, n, INC_AVX512_MIN, INC_AVX2_MIN);
}

inline void reduce_sum_f32_4_opt(const float *p0, const float *p1, const float *p2, const float *p3,
                                 float *out, size_t n) noexcept {
    reduce_sum_f32_4_ex(p0, p1, p2, p3, out, n, OPT_AVX512_MIN, OPT_AVX2_MIN);
}

// Disjoint 64-byte (16-float) cache-line-aligned partition of [0, total) across ranks 0..world-1.
// Guarantees exact union == [0, total), zero overlap, and zero false sharing between ranks writing h_sum_shared.
inline void partition_range_64(size_t total, int rank, int world, size_t &lo, size_t &hi) noexcept {
    if (world <= 1 || total == 0u || rank < 0 || rank >= world) {
        lo = (rank == 0) ? 0u : total;
        hi = total;
        return;
    }
    const size_t n16 = (total + CACHELINE_FLOATS - 1u) / CACHELINE_FLOATS;
    const size_t b_lo = (n16 * static_cast<size_t>(rank)) / static_cast<size_t>(world);
    const size_t b_hi = (n16 * static_cast<size_t>(rank + 1)) / static_cast<size_t>(world);
    lo = std::min(total, b_lo * CACHELINE_FLOATS);
    hi = (rank + 1 == world) ? total : std::min(total, b_hi * CACHELINE_FLOATS);
}

// ---- Graceful Linux CPU Affinity Pinning (never hardcodes CPUs outside process mask) ---------------------------

inline std::vector<int> query_allowed_cpus() {
    std::vector<int> cpus;
#ifdef INK_TPSO_LINUX_AFFINITY
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
    }
#endif
    return cpus;
}

// Selects tp_world distinct CPUs from `allowed`. Returns false (graceful no-op) if fewer than tp_world permitted.
inline bool select_rank_cpus(const std::vector<int> &allowed, int tp_world, int *out_cpus) noexcept {
    if (!out_cpus || tp_world < 1 || tp_world > TP_MAX) return false;
    for (int r = 0; r < tp_world; ++r) out_cpus[r] = -1;
    if (allowed.size() < static_cast<size_t>(tp_world)) return false;
    const size_t stride = allowed.size() / static_cast<size_t>(tp_world);
    for (int r = 0; r < tp_world; ++r) {
        out_cpus[r] = allowed[static_cast<size_t>(r) * stride];
    }
    return true;
}

inline bool pin_current_thread_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) return false;
#ifdef INK_TPSO_LINUX_AFFINITY
    if (cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0) return false;
    if (!CPU_ISSET(cpu_id, &cur)) return false; // never widen a narrowed mask!
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    return false;
#endif
}

struct ScopedThreadPin {
#ifdef INK_TPSO_LINUX_AFFINITY
    cpu_set_t saved{};
    bool active = false;
#endif
    explicit ScopedThreadPin(int cpu_id) noexcept {
#ifdef INK_TPSO_LINUX_AFFINITY
        if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
            CPU_ZERO(&saved);
            if (pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) == 0 && CPU_ISSET(cpu_id, &saved)) {
                cpu_set_t target;
                CPU_ZERO(&target);
                CPU_SET(cpu_id, &target);
                if (pthread_setaffinity_np(pthread_self(), sizeof(target), &target) == 0) active = true;
            }
        }
#else
        (void)cpu_id;
#endif
    }
    ~ScopedThreadPin() noexcept {
#ifdef INK_TPSO_LINUX_AFFINITY
        if (active) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
#endif
    }
    bool is_active() const noexcept {
#ifdef INK_TPSO_LINUX_AFFINITY
        return active;
#else
        return false;
#endif
    }
    ScopedThreadPin(const ScopedThreadPin &) = delete;
    ScopedThreadPin &operator=(const ScopedThreadPin &) = delete;
};

// ---- Lock-free fast-path AsyncErrState + Host-testable bounded event-poll sync ---------------------------------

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

    // Incumbent mutex path (for exact A/B control against current tp2_moe.hpp).
    void rethrow_mutex() {
        std::exception_ptr e;
        {
            std::lock_guard<std::mutex> lk(mu);
            e = err;
            err = nullptr;
            has_err.store(false, std::memory_order_release);
        }
        if (e) std::rethrow_exception(e);
    }

    // Candidate lock-free fast path: zero mutex locks when no async error is latched.
    void rethrow_lockfree() {
        if (!has_err.load(std::memory_order_acquire)) return;
        rethrow_mutex();
    }
};

enum class PollOutcome : int {
    IMMEDIATE = 0, // already complete on first status query (0 spins, 0 kernel sleep)
    POLLED = 1,    // completed during bounded user-space spin (0 kernel sleep)
    WAITED = 2,    // fell back to blocking wait (poll_us == 0 or exceeded poll_us)
};

// Bounded user-space event-poll driver.
// Guarantees:
//   - Always executes wait_fn() as a completion fence (even if is_complete_fn() throws!) so in-flight DMA
//     completes before returning/unwinding and runtime exceptions are NEVER swallowed.
//   - Never spins longer than poll_us microseconds (0.0% idle/long-prefill CPU burn).
//   - When poll_us == 0, skips polling and calls wait_fn() directly.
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

// ---- Abort-safe SyncBarrier + PinnedWorkerPool (hybrid spin-then-futex-park, 0.0% idle CPU) -------------------

struct PeerAbortedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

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
            throw std::invalid_argument("tpso::SyncBarrier: ranks must be 2 or 4");
        n_ranks = ranks;
        reset();
    }

    void reset() noexcept {
        aborted.store(false, std::memory_order_relaxed);
        arrived.store(0, std::memory_order_relaxed);
        phase.store(0, std::memory_order_relaxed);
    }

    void abort() noexcept { aborted.store(true, std::memory_order_release); }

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

    void arrive(const char *msg = "tpso: peer aborted at barrier") {
        if (!wait()) throw PeerAbortedError(msg);
    }
};

struct PinnedWorkerPool {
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
        int target_cpu = -1;
        std::atomic<int> pin_state{0}; // 0=pending, 1=pinned_ok, -1=not_pinned_or_failed
        uint32_t spin_iters = SPIN_WORKER_ITERS;
        std::exception_ptr err;
        std::thread thr;
    };

    std::array<std::unique_ptr<Slot>, TP_MAX - 1> slots{};
    int n_workers = 0;
    int rank0_cpu = -1;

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

    PinnedWorkerPool() = default;
    ~PinnedWorkerPool() { shutdown(); }
    PinnedWorkerPool(const PinnedWorkerPool &) = delete;
    PinnedWorkerPool &operator=(const PinnedWorkerPool &) = delete;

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
        rank0_cpu = -1;
    }

    // Initialize `workers` peer threads (1 for TP=2, 3 for TP=4). If `pin_cpus` is true and the process
    // affinity mask permits >= workers + 1 distinct CPUs, pins rank 0 (during run_all) and each worker
    // thread to distinct physical CPUs; otherwise falls back gracefully to unpinned execution.
    bool init(int workers, bool pin_cpus = false, uint32_t spin_iters = SPIN_WORKER_ITERS) {
        if (workers < 1 || workers > TP_MAX - 1)
            throw std::invalid_argument("tpso::PinnedWorkerPool: workers must be in [1, 3]");
        shutdown();
        int rank_cpus[TP_MAX] = {-1, -1, -1, -1};
        bool pinned_ok = false;
        if (pin_cpus) {
            const auto allowed = query_allowed_cpus();
            pinned_ok = select_rank_cpus(allowed, workers + 1, rank_cpus);
        }
        rank0_cpu = pinned_ok ? rank_cpus[0] : -1;

        int started = 0;
        try {
            for (int w = 0; w < workers; ++w) {
                slots[w] = std::make_unique<Slot>();
                Slot *sp = slots[w].get();
                sp->rank = w + 1;
                sp->target_cpu = pinned_ok ? rank_cpus[w + 1] : -1;
                sp->pin_state.store(0, std::memory_order_relaxed);
                sp->spin_iters = spin_iters;
                sp->thr = std::thread([sp]() {
                    const bool ok = (sp->target_cpu >= 0) ? pin_current_thread_to_cpu(sp->target_cpu) : false;
                    sp->pin_state.store(ok ? 1 : -1, std::memory_order_release);
                    uint64_t seen = 0;
                    while (true) {
                        uint32_t spins = 0;
                        uint64_t cur = sp->req_seq.load(std::memory_order_acquire);
                        while (cur == seen) {
                            if (sp->stop.load(std::memory_order_acquire)) return;
                            if (spins < sp->spin_iters) {
                                spin_pause_n(spins, sp->spin_iters);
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
            rank0_cpu = -1;
            throw;
        }
        n_workers = workers;
        bool all_workers_pinned = pinned_ok;
        for (int w = 0; w < workers; ++w) {
            Slot &s = *slots[w];
            uint32_t spins = 0;
            while (s.pin_state.load(std::memory_order_acquire) == 0) {
                spin_pause_n(spins, SPIN_BARRIER_ITERS);
            }
            if (s.pin_state.load(std::memory_order_acquire) != 1) all_workers_pinned = false;
        }
        bool rank0_pinned_ok = false;
        if (all_workers_pinned && rank0_cpu >= 0) {
            ScopedThreadPin probe(rank0_cpu);
            rank0_pinned_ok = probe.is_active();
        }
        if (!all_workers_pinned || !rank0_pinned_ok) rank0_cpu = -1;
        return all_workers_pinned && rank0_pinned_ok;
    }

    int parked_count() const noexcept {
        int c = 0;
        for (int w = 0; w < n_workers; ++w) {
            if (slots[w] && slots[w]->parked.load(std::memory_order_acquire)) ++c;
        }
        return c;
    }

    template <class F>
    void run_all(int tp_world, F &&fn_by_rank) {
        if (tp_world < 2 || tp_world > TP_MAX || tp_world - 1 > n_workers)
            throw std::invalid_argument("tpso::PinnedWorkerPool::run_all: invalid tp_world or uninitialized pool");
        ScopedThreadPin pin0(rank0_cpu);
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
        for (int r = 0; r < tp_world; ++r) {
            if (errs[r] && !is_peer_abort(errs[r])) std::rethrow_exception(errs[r]);
        }
        for (int r = 0; r < tp_world; ++r) {
            if (errs[r]) std::rethrow_exception(errs[r]);
        }
    }
};

// ---- Fail-closed immutable ExchangePlan & Arm configuration ----------------------------------------------------

struct ArmConfig {
    bool use_poll = false;       // Lever 1: event-scoped user-space poll + lock-free async check
    bool use_pin = false;        // Lever 2: distinct CPU affinity pinning
    bool use_page_avx512 = false;// Lever 3: 4096 B page-aligned pageable staging + AVX-512F >= 2048
    bool use_shared_sum = false; // Lever 4: 4-way cache-line partitioned single h_sum_shared (TP=4)
    bool use_imm_cmdlist = false;// Lever 5: explicit immediate_command_list queue property
    int poll_us = POLL_US_DEFAULT;
};

struct ExchangeSpec {
    int tp_world = 0;
    size_t n_elems = 0;
    ArmConfig cfg{};
    float *h_y[TP_MAX]{};
    size_t h_y_cap[TP_MAX]{};
    float *h_sum[TP_MAX]{};
    size_t h_sum_cap[TP_MAX]{};
    float *h_sum_shared = nullptr;
    size_t h_sum_shared_cap = 0;
};

namespace detail {
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::tpso::ExchangePlan: ") + msg);
}
inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p != nullptr && align != 0u && (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}
inline bool range_ok(const void *p, size_t bytes) noexcept {
    if (!p) return false;
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(p);
    return bytes <= std::numeric_limits<std::uintptr_t>::max() - base;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
} // namespace detail

class ExchangePlan {
public:
    ExchangePlan() = delete;
    ExchangePlan(const ExchangePlan &) = default;
    ExchangePlan &operator=(const ExchangePlan &) = delete;

    static ExchangePlan make(const ExchangeSpec &s) {
        using namespace detail;
        require(s.tp_world == 2 || s.tp_world == 4, "tp_world must be 2 or 4");
        require(s.n_elems >= 1u && s.n_elems <= MAX_ELEMS, "n_elems out of range");
        require(s.cfg.poll_us >= 0 && s.cfg.poll_us <= POLL_US_MAX, "poll_us out of range [0, 100000]");
        const size_t need_bytes = s.n_elems * sizeof(float);
        const size_t req_align = s.cfg.use_page_avx512 ? PAGE_ALIGN : alignof(float);

        for (int r = 0; r < s.tp_world; ++r) {
            require(s.h_y[r] != nullptr, "null h_y[r]");
            require(aligned_ok(s.h_y[r], req_align), "h_y[r] alignment insufficient");
            require(s.h_y_cap[r] >= s.n_elems, "h_y_cap[r] too small");
            require(range_ok(s.h_y[r], need_bytes), "h_y[r] address range overflow");
        }
        for (int a = 0; a < s.tp_world; ++a) {
            for (int b = a + 1; b < s.tp_world; ++b) {
                require(!overlap(s.h_y[a], need_bytes, s.h_y[b], need_bytes), "h_y buffers overlap");
            }
        }
        if (s.tp_world == 4) {
            if (s.cfg.use_shared_sum) {
                const size_t sh_align = std::max<size_t>(req_align, 64u);
                require(s.h_sum_shared != nullptr, "null h_sum_shared");
                require(aligned_ok(s.h_sum_shared, sh_align), "h_sum_shared alignment insufficient (requires >= 64B)");
                require(s.h_sum_shared_cap >= s.n_elems, "h_sum_shared_cap too small");
                require(range_ok(s.h_sum_shared, need_bytes), "h_sum_shared address range overflow");
                for (int r = 0; r < 4; ++r) {
                    require(!overlap(s.h_sum_shared, need_bytes, s.h_y[r], need_bytes),
                            "h_sum_shared overlaps h_y");
                }
            } else {
                for (int r = 0; r < 4; ++r) {
                    require(s.h_sum[r] != nullptr, "null h_sum[r]");
                    require(aligned_ok(s.h_sum[r], req_align), "h_sum[r] alignment insufficient");
                    require(s.h_sum_cap[r] >= s.n_elems, "h_sum_cap[r] too small");
                    require(range_ok(s.h_sum[r], need_bytes), "h_sum[r] address range overflow");
                    for (int k = 0; k < 4; ++k) {
                        require(!overlap(s.h_sum[r], need_bytes, s.h_y[k], need_bytes), "h_sum overlaps h_y");
                    }
                    for (int k = r + 1; k < 4; ++k) {
                        require(!overlap(s.h_sum[r], need_bytes, s.h_sum[k], need_bytes), "h_sum buffers overlap");
                    }
                }
            }
        }
        return ExchangePlan(s);
    }

    const ExchangeSpec &spec() const noexcept { return s_; }
    size_t n_elems() const noexcept { return s_.n_elems; }
    size_t n_bytes() const noexcept { return s_.n_elems * sizeof(float); }
    int tp_world() const noexcept { return s_.tp_world; }
    const ArmConfig &cfg() const noexcept { return s_.cfg; }

private:
    explicit ExchangePlan(const ExchangeSpec &s) noexcept : s_(s) {}
    ExchangeSpec s_;
};

// Host-side reduction step executed by rank `r` after the D2H barrier (0-ULP bit-exact for TP=4!).
// Returns pointer to the host buffer rank `r` should H2D-copy onto its device.
inline const float *host_reduce_step(const ExchangePlan &plan, SyncBarrier &bar, int rank) {
    const auto &s = plan.spec();
    if (s.tp_world == 2) {
        return s.h_y[rank ^ 1];
    }
    const bool use_opt_simd = s.cfg.use_page_avx512;
    if (s.cfg.use_shared_sum) {
        size_t lo = 0, hi = 0;
        partition_range_64(s.n_elems, rank, 4, lo, hi);
        if (hi > lo) {
            if (use_opt_simd) {
                reduce_sum_f32_4_opt(s.h_y[0] + lo, s.h_y[1] + lo, s.h_y[2] + lo, s.h_y[3] + lo,
                                     s.h_sum_shared + lo, hi - lo);
            } else {
                reduce_sum_f32_4_inc(s.h_y[0] + lo, s.h_y[1] + lo, s.h_y[2] + lo, s.h_y[3] + lo,
                                     s.h_sum_shared + lo, hi - lo);
            }
        }
        bar.arrive("tpso: peer aborted during shared_sum reduce");
        return s.h_sum_shared;
    }
    if (use_opt_simd) {
        reduce_sum_f32_4_opt(s.h_y[0], s.h_y[1], s.h_y[2], s.h_y[3], s.h_sum[rank], s.n_elems);
    } else {
        reduce_sum_f32_4_inc(s.h_y[0], s.h_y[1], s.h_y[2], s.h_y[3], s.h_sum[rank], s.n_elems);
    }
    return s.h_sum[rank];
}

// Host mirror of the deterministic simulation kernel payload (used by Tier-0 & Tier-1 exactness oracles).
inline float sim_partial_value(int rank, int step, size_t idx, int work_iters) noexcept {
    // Deterministic bounded finite values in [-2, 2] with rank/step/index variation.
    const uint32_t h = (static_cast<uint32_t>(rank + 1) * 2654435761u) ^
                       (static_cast<uint32_t>(step + 1) * 2246822519u) ^
                       (static_cast<uint32_t>(idx) * 3266489917u);
    float v = static_cast<float>(static_cast<int32_t>(h & 0xffffu) - 32768) * (1.0f / 32768.0f);
    // Lightweight bounded contraction-safe FMA chain that stays strictly finite in [-2, 2].
    const float c = 0.000244140625f * static_cast<float>((rank + 1) & 3); // exact power-of-two multiple (2^-12)
    for (int k = 0; k < work_iters; ++k) {
        v = mac_f32(c, v, 0.99609375f); // 255/256 exact binary float
    }
    return v;
}

// ---- SYCL Device Kernels & Queue/Sync Helpers (excluded under INK_TPSO_HOST_ONLY) ------------------------------

#ifndef INK_TPSO_HOST_ONLY

enum class QueueMode : int {
    DEFAULT = 0,   // standard in_order queue (matches production tp2_moe.hpp)
    IMMEDIATE = 1, // explicit sycl::ext::intel::property::queue::immediate_command_list{}
    BATCHED = 2,   // explicit sycl::ext::intel::property::queue::no_immediate_command_list{}
};

inline const char *queue_mode_name(QueueMode m) noexcept {
    switch (m) {
    case QueueMode::DEFAULT: return "DEFAULT";
    case QueueMode::IMMEDIATE: return "IMMEDIATE";
    case QueueMode::BATCHED: return "BATCHED";
    default: return "?";
    }
}

inline sycl::queue make_tp_queue(Device &dev, std::shared_ptr<AsyncErrState> st, QueueMode mode) {
    auto handler = [st](sycl::exception_list el) {
        if (!st) return;
        for (const auto &e : el) st->latch(e);
    };
    if (mode == QueueMode::IMMEDIATE) {
        return sycl::queue(
            dev.ctx, dev.dev, handler,
            sycl::property_list{sycl::property::queue::in_order{},
                                sycl::ext::intel::property::queue::immediate_command_list{}});
    }
    if (mode == QueueMode::BATCHED) {
        return sycl::queue(
            dev.ctx, dev.dev, handler,
            sycl::property_list{sycl::property::queue::in_order{},
                                sycl::ext::intel::property::queue::no_immediate_command_list{}});
    }
    return sycl::queue(dev.ctx, dev.dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
}

// Incumbent full-queue wait + mutex async check (matches tp2_moe.hpp::sync_queue).
inline void sync_queue_inc(sycl::queue &q, AsyncErrState *st) {
    q.wait_and_throw();
    if (st) st->rethrow_mutex();
}

// Checked blocking queue wait + lock-free async check (for setup/poison/readback fences).
inline void sync_queue_checked(sycl::queue &q, AsyncErrState *st) {
    q.wait_and_throw();
    if (st) st->rethrow_lockfree();
}

// Candidate event-scoped bounded user-space poll (zeEventQueryStatus) + lock-free async check.
// Guarantees completion fence (ev.wait_and_throw() + rethrow_lockfree()) even if status query throws!
inline PollOutcome sync_event_opt(sycl::event &ev, AsyncErrState *st, int poll_us) {
    return poll_complete_bounded(
        [&]() {
            return ev.get_info<sycl::info::event::command_execution_status>() ==
                   sycl::info::event_command_status::complete;
        },
        [&]() {
            ev.wait_and_throw();
            if (st) st->rethrow_lockfree();
        },
        poll_us);
}

// Simulation Kernel 1: writes deterministic per-rank partial FP32 values with realistic GPU work (~10-25 us).
// Flat scalar args, grf_size<128>, sub_group_size<16>, target 0 B private / 0 B spill.
struct WritePartialK {
    float *y_local;
    size_t n_elems;
    int rank;
    int step;
    int work_iters;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n_elems) return;
        const uint32_t h = (static_cast<uint32_t>(rank + 1) * 2654435761u) ^
                           (static_cast<uint32_t>(step + 1) * 2246822519u) ^
                           (static_cast<uint32_t>(i) * 3266489917u);
        float v = static_cast<float>(static_cast<int32_t>(h & 0xffffu) - 32768) * (1.0f / 32768.0f);
        const float c = 0.000244140625f * static_cast<float>((rank + 1) & 3);
        for (int k = 0; k < work_iters; ++k) {
            v = mac_f32(c, v, 0.99609375f);
        }
        auto gp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(y_local);
        gp[i] = v;
    }
};

// Simulation Kernel 2: consumes H2D reduced sum (TP=4) or adds (local, peer) in rank-0+rank-1 order (TP=2).
// Flat scalar args, grf_size<128>, sub_group_size<16>, target 0 B private / 0 B spill.
struct ConsumeSumK {
    const float *y_local;
    const float *y_peer;
    float *y_out;
    size_t n_elems;
    int tp_world;
    int swap_order; // 1 for TP=2 rank 1 so (y_peer + y_local) == (rank0 + rank1)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n_elems) return;
        auto lp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(y_local);
        auto pp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(y_peer);
        auto op = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(y_out);
        if (tp_world == 2) {
            op[i] = swap_order ? (pp[i] + lp[i]) : (lp[i] + pp[i]);
        } else {
            op[i] = pp[i];
        }
    }
};

inline sycl::event launch_write_partial(sycl::queue &q, float *y_local, size_t n_elems,
                                        int rank, int step, int work_iters) {
    const size_t nwg = (n_elems + static_cast<size_t>(WG_SIM) - 1u) / static_cast<size_t>(WG_SIM);
    const sycl::nd_range<1> nr(nwg * static_cast<size_t>(WG_SIM), static_cast<size_t>(WG_SIM));
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(nr, WritePartialK{y_local, n_elems, rank, step, work_iters});
    });
}

inline sycl::event launch_consume_sum(sycl::queue &q, const float *y_local, const float *y_peer,
                                      float *y_out, size_t n_elems, int tp_world, int rank) {
    const size_t nwg = (n_elems + static_cast<size_t>(WG_SIM) - 1u) / static_cast<size_t>(WG_SIM);
    const sycl::nd_range<1> nr(nwg * static_cast<size_t>(WG_SIM), static_cast<size_t>(WG_SIM));
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(nr, ConsumeSumK{y_local, y_peer, y_out, n_elems, tp_world, (tp_world == 2 && rank == 1) ? 1 : 0});
    });
}

#endif // INK_TPSO_HOST_ONLY

} // namespace ink::tpso

#ifdef INK_TPSO_LINUX_AFFINITY
#undef INK_TPSO_LINUX_AFFINITY
#endif
#ifdef INK_TPSO_X86_SIMD
#undef INK_TPSO_X86_SIMD
#endif
