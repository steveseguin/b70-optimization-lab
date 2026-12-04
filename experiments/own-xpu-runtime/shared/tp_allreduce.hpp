#pragma once
// shared/tp_allreduce.hpp — 0-ULP Bit-Exact Multi-Card TP=2/TP=4 Collective & Persistent Worker Pool
// Aligned with inkling2/src/tp_sync_opt.hpp (Win #53C):
//   - ZERO GPU P2P / ZERO pinned USM-host / ZERO mlock (4096-byte page-aligned ordinary pageable RAM ONLY)
//   - Exact 0-ULP IEEE-754 pairwise reduction tree (bit-identical across scalar, AVX2, and AVX-512F):
//       * TP=2: p0[i] + p1[i]
//       * TP=4: (p0[i] + p1[i]) + (p2[i] + p3[i])
//   - Persistent per-rank worker thread pool (0.0% idle CPU via hybrid spin-then-CV park, graceful CPU pinning)
//   - Abort-safe atomic spin barrier + bounded event-scoped user-space poll (zeEventQueryStatus) + wait_and_throw()
//
// Host-safe under -DB70_SHARED_HOST_ONLY (exposes reductions, partition_range_64, TPSyncBarrier, TPWorkerPool).

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__) && !defined(__SYCL_DEVICE_ONLY__)
  #include <pthread.h>
  #include <sched.h>
  #define B70_TP_LINUX_AFFINITY 1
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
  #include <immintrin.h>
  #define B70_TP_X86_SIMD 1
#endif

#ifndef B70_SHARED_HOST_ONLY
  #include "device.hpp"
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

inline constexpr int TP_MAX_RANKS = 4;
inline constexpr size_t TP_CACHELINE_FLOATS = 16u;       // 64 bytes = 16 FP32 elements
inline constexpr size_t TP_SIMD_MIN_ELEMS = 256u;        // engage AVX-512F / AVX2 down to 256 floats
inline constexpr size_t TP_LOCAL_REDUCE_MAX = 8192u;     // <= 32 KiB: single-barrier per-rank AVX-512 reduce
inline constexpr uint32_t TP_SPIN_BARRIER_ITERS = 32768u;
inline constexpr uint32_t TP_SPIN_WORKER_ITERS = 8192u;

inline void tp_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

inline void tp_spin_pause_n(uint32_t& spins, uint32_t limit) noexcept {
    if (spins < limit) {
        ++spins;
        tp_cpu_pause();
    } else {
        std::this_thread::yield();
    }
}

// ---- Exact 0-ULP IEEE-754 pairwise reductions (scalar, AVX2, AVX-512F) ----

inline void reduce_sum_f32_2_scalar(float* __restrict__ dst,
                                    const float* __restrict__ p0,
                                    const float* __restrict__ p1,
                                    size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = p0[i] + p1[i];
}

inline void reduce_sum_f32_4_scalar(float* __restrict__ dst,
                                    const float* __restrict__ p0,
                                    const float* __restrict__ p1,
                                    const float* __restrict__ p2,
                                    const float* __restrict__ p3,
                                    size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const float s01 = p0[i] + p1[i];
        const float s23 = p2[i] + p3[i];
        dst[i] = s01 + s23;
    }
}

#ifdef B70_TP_X86_SIMD
__attribute__((target("avx2")))
inline void reduce_sum_f32_2_avx2(float* __restrict__ dst,
                                  const float* __restrict__ p0,
                                  const float* __restrict__ p1,
                                  size_t n) noexcept {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 v0 = _mm256_loadu_ps(p0 + i);
        const __m256 v1 = _mm256_loadu_ps(p1 + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(v0, v1));
    }
    for (; i < n; ++i) dst[i] = p0[i] + p1[i];
}

__attribute__((target("avx512f")))
inline void reduce_sum_f32_2_avx512(float* __restrict__ dst,
                                    const float* __restrict__ p0,
                                    const float* __restrict__ p1,
                                    size_t n) noexcept {
    size_t i = 0;
    for (; i + 64u <= n; i += 64u) {
        const __m512 a0 = _mm512_loadu_ps(p0 + i);
        const __m512 b0 = _mm512_loadu_ps(p1 + i);
        const __m512 a1 = _mm512_loadu_ps(p0 + i + 16u);
        const __m512 b1 = _mm512_loadu_ps(p1 + i + 16u);
        const __m512 a2 = _mm512_loadu_ps(p0 + i + 32u);
        const __m512 b2 = _mm512_loadu_ps(p1 + i + 32u);
        const __m512 a3 = _mm512_loadu_ps(p0 + i + 48u);
        const __m512 b3 = _mm512_loadu_ps(p1 + i + 48u);
        _mm512_storeu_ps(dst + i,       _mm512_add_ps(a0, b0));
        _mm512_storeu_ps(dst + i + 16u, _mm512_add_ps(a1, b1));
        _mm512_storeu_ps(dst + i + 32u, _mm512_add_ps(a2, b2));
        _mm512_storeu_ps(dst + i + 48u, _mm512_add_ps(a3, b3));
    }
    for (; i + 16u <= n; i += 16u) {
        const __m512 v0 = _mm512_loadu_ps(p0 + i);
        const __m512 v1 = _mm512_loadu_ps(p1 + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(v0, v1));
    }
    for (; i < n; ++i) dst[i] = p0[i] + p1[i];
}

__attribute__((target("avx2")))
inline void reduce_sum_f32_4_avx2(float* __restrict__ dst,
                                  const float* __restrict__ p0,
                                  const float* __restrict__ p1,
                                  const float* __restrict__ p2,
                                  const float* __restrict__ p3,
                                  size_t n) noexcept {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 v0 = _mm256_loadu_ps(p0 + i);
        const __m256 v1 = _mm256_loadu_ps(p1 + i);
        const __m256 v2 = _mm256_loadu_ps(p2 + i);
        const __m256 v3 = _mm256_loadu_ps(p3 + i);
        const __m256 s01 = _mm256_add_ps(v0, v1);
        const __m256 s23 = _mm256_add_ps(v2, v3);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(s01, s23));
    }
    for (; i < n; ++i) {
        const float s01 = p0[i] + p1[i];
        const float s23 = p2[i] + p3[i];
        dst[i] = s01 + s23;
    }
}

__attribute__((target("avx512f")))
inline void reduce_sum_f32_4_avx512(float* __restrict__ dst,
                                    const float* __restrict__ p0,
                                    const float* __restrict__ p1,
                                    const float* __restrict__ p2,
                                    const float* __restrict__ p3,
                                    size_t n) noexcept {
    size_t i = 0;
    for (; i + 64u <= n; i += 64u) {
        const __m512 s01_0 = _mm512_add_ps(_mm512_loadu_ps(p0 + i),       _mm512_loadu_ps(p1 + i));
        const __m512 s23_0 = _mm512_add_ps(_mm512_loadu_ps(p2 + i),       _mm512_loadu_ps(p3 + i));
        const __m512 s01_1 = _mm512_add_ps(_mm512_loadu_ps(p0 + i + 16u), _mm512_loadu_ps(p1 + i + 16u));
        const __m512 s23_1 = _mm512_add_ps(_mm512_loadu_ps(p2 + i + 16u), _mm512_loadu_ps(p3 + i + 16u));
        const __m512 s01_2 = _mm512_add_ps(_mm512_loadu_ps(p0 + i + 32u), _mm512_loadu_ps(p1 + i + 32u));
        const __m512 s23_2 = _mm512_add_ps(_mm512_loadu_ps(p2 + i + 32u), _mm512_loadu_ps(p3 + i + 32u));
        const __m512 s01_3 = _mm512_add_ps(_mm512_loadu_ps(p0 + i + 48u), _mm512_loadu_ps(p1 + i + 48u));
        const __m512 s23_3 = _mm512_add_ps(_mm512_loadu_ps(p2 + i + 48u), _mm512_loadu_ps(p3 + i + 48u));
        _mm512_storeu_ps(dst + i,       _mm512_add_ps(s01_0, s23_0));
        _mm512_storeu_ps(dst + i + 16u, _mm512_add_ps(s01_1, s23_1));
        _mm512_storeu_ps(dst + i + 32u, _mm512_add_ps(s01_2, s23_2));
        _mm512_storeu_ps(dst + i + 48u, _mm512_add_ps(s01_3, s23_3));
    }
    for (; i + 16u <= n; i += 16u) {
        const __m512 v0 = _mm512_loadu_ps(p0 + i);
        const __m512 v1 = _mm512_loadu_ps(p1 + i);
        const __m512 v2 = _mm512_loadu_ps(p2 + i);
        const __m512 v3 = _mm512_loadu_ps(p3 + i);
        const __m512 s01 = _mm512_add_ps(v0, v1);
        const __m512 s23 = _mm512_add_ps(v2, v3);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(s01, s23));
    }
    for (; i < n; ++i) {
        const float s01 = p0[i] + p1[i];
        const float s23 = p2[i] + p3[i];
        dst[i] = s01 + s23;
    }
}

inline int tp_simd_tier() noexcept {
    static const int tier = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return tier;
}
#else
inline int tp_simd_tier() noexcept { return 0; }
#endif

// 0-ULP exact rank-order reductions (matches inkling2/src/tp_sync_opt.hpp bit-for-bit)
inline void reduce_sum_f32_2(float* dst, const float* p0, const float* p1, size_t n) noexcept {
#ifdef B70_TP_X86_SIMD
    if (n >= TP_SIMD_MIN_ELEMS) {
        const int tier = tp_simd_tier();
        if (tier >= 2) { reduce_sum_f32_2_avx512(dst, p0, p1, n); return; }
        if (tier >= 1) { reduce_sum_f32_2_avx2(dst, p0, p1, n); return; }
    }
#endif
    reduce_sum_f32_2_scalar(dst, p0, p1, n);
}

inline void reduce_sum_f32_4(float* dst, const float* p0, const float* p1,
                             const float* p2, const float* p3, size_t n) noexcept {
#ifdef B70_TP_X86_SIMD
    if (n >= TP_SIMD_MIN_ELEMS) {
        const int tier = tp_simd_tier();
        if (tier >= 2) { reduce_sum_f32_4_avx512(dst, p0, p1, p2, p3, n); return; }
        if (tier >= 1) { reduce_sum_f32_4_avx2(dst, p0, p1, p2, p3, n); return; }
    }
#endif
    reduce_sum_f32_4_scalar(dst, p0, p1, p2, p3, n);
}

// Disjoint 64-byte (16-float) cache-line-aligned partition of [0, total) across ranks 0..world-1.
inline void tp_partition_range_64(size_t total, int rank, int world, size_t& lo, size_t& hi) noexcept {
    if (world <= 1 || total == 0u || rank < 0 || rank >= world) {
        lo = (rank == 0) ? 0u : total;
        hi = total;
        return;
    }
    const size_t n16 = (total + TP_CACHELINE_FLOATS - 1u) / TP_CACHELINE_FLOATS;
    const size_t b_lo = (n16 * static_cast<size_t>(rank)) / static_cast<size_t>(world);
    const size_t b_hi = (n16 * static_cast<size_t>(rank + 1)) / static_cast<size_t>(world);
    lo = std::min(total, b_lo * TP_CACHELINE_FLOATS);
    hi = (rank + 1 == world) ? total : std::min(total, b_hi * TP_CACHELINE_FLOATS);
}

// ---- Graceful Linux CPU Affinity Pinning ----

inline std::vector<int> tp_query_allowed_cpus() {
    std::vector<int> cpus;
#ifdef B70_TP_LINUX_AFFINITY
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

inline std::string tp_read_sysfs_line(const std::string& path) noexcept {
#ifdef B70_TP_LINUX_AFFINITY
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return {};
    char buf[128]{};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) return {};
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
#else
    (void)path;
    return {};
#endif
}

// L3-cache-aware Same-CCX CPU selection:
// Keeps all TP ranks inside ONE shared L3 CCX on distinct physical cores (eliminating cross-CCD
// Infinity Fabric hops on spin barriers and AVX-512 reductions!), preferring a non-CPU-0 CCX
// when an equally sized CCX exists to avoid Linux timer/NVMe/NIC IRQ jitter on rank 0.
inline bool tp_select_rank_cpus(const std::vector<int>& allowed, int tp_world, int* out_cpus) noexcept {
    if (!out_cpus || tp_world < 1 || tp_world > TP_MAX_RANKS) return false;
    for (int r = 0; r < tp_world; ++r) out_cpus[r] = -1;
    if (allowed.size() < static_cast<size_t>(tp_world)) return false;

#ifdef B70_TP_LINUX_AFFINITY
    struct L3Group {
        std::string key;
        std::vector<int> phys_cpus;
        std::vector<std::string> seen_cores;
        bool has_cpu0 = false;
    };
    std::vector<L3Group> groups;
    for (int c : allowed) {
        std::string l3 = tp_read_sysfs_line("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list");
        if (l3.empty()) l3 = "default";
        std::string core_key = tp_read_sysfs_line("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        if (core_key.empty()) core_key = std::to_string(c);

        L3Group* grp = nullptr;
        for (auto& g : groups) {
            if (g.key == l3) { grp = &g; break; }
        }
        if (!grp) {
            groups.push_back(L3Group{l3, {}, {}, false});
            grp = &groups.back();
        }
        if (c == 0) grp->has_cpu0 = true;
        bool dup_core = false;
        for (const auto& sc : grp->seen_cores) {
            if (sc == core_key) { dup_core = true; break; }
        }
        if (!dup_core) {
            grp->seen_cores.push_back(core_key);
            grp->phys_cpus.push_back(c);
        }
    }

    // Pick best single L3 CCX with >= tp_world distinct physical cores (prefer non-CPU-0 CCX!)
    const L3Group* best = nullptr;
    for (const auto& g : groups) {
        if (static_cast<int>(g.phys_cpus.size()) < tp_world) continue;
        if (!best) {
            best = &g;
        } else if (best->has_cpu0 && !g.has_cpu0) {
            best = &g;
        } else if (best->has_cpu0 == g.has_cpu0 && g.phys_cpus.size() < best->phys_cpus.size()) {
            best = &g;
        }
    }
    if (best) {
        for (int r = 0; r < tp_world; ++r) out_cpus[r] = best->phys_cpus[static_cast<size_t>(r)];
        return true;
    }
#endif

    // Fallback: contiguous allowed CPUs (keeps threads local rather than striding across CCXs/sockets)
    for (int r = 0; r < tp_world; ++r) out_cpus[r] = allowed[static_cast<size_t>(r)];
    return true;
}

inline bool tp_pin_current_thread_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) return false;
#ifdef B70_TP_LINUX_AFFINITY
    if (cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0) return false;
    if (!CPU_ISSET(cpu_id, &cur)) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    return false;
#endif
}

struct TPScopedCpuPin {
#ifdef B70_TP_LINUX_AFFINITY
    cpu_set_t saved{};
    bool active = false;
#endif
    explicit TPScopedCpuPin(int cpu_id) noexcept {
#ifdef B70_TP_LINUX_AFFINITY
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
    ~TPScopedCpuPin() noexcept {
#ifdef B70_TP_LINUX_AFFINITY
        if (active) (void)pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
#endif
    }
    bool is_active() const noexcept {
#ifdef B70_TP_LINUX_AFFINITY
        return active;
#else
        return false;
#endif
    }
    TPScopedCpuPin(const TPScopedCpuPin&) = delete;
    TPScopedCpuPin& operator=(const TPScopedCpuPin&) = delete;
};

// ---- Abort-Safe Atomic Spin Barrier ----

struct TPPeerAbortedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TPSyncBarrier {
    alignas(64) std::atomic<uint64_t> phase{0};
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<bool> aborted{false};
    int n_ranks = 1;

    TPSyncBarrier() = default;
    explicit TPSyncBarrier(int ranks) { init(ranks); }
    TPSyncBarrier(const TPSyncBarrier&) = delete;
    TPSyncBarrier& operator=(const TPSyncBarrier&) = delete;

    void init(int ranks) {
        if (ranks < 1 || ranks > TP_MAX_RANKS)
            throw std::invalid_argument("TPSyncBarrier: ranks out of range [1, 4]");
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
        if (n_ranks <= 1) return !aborted.load(std::memory_order_acquire);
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
            tp_spin_pause_n(spins, TP_SPIN_BARRIER_ITERS);
        }
        return !aborted.load(std::memory_order_acquire);
    }

    void arrive(const char* msg = "TP: peer aborted at barrier") {
        if (!wait()) throw TPPeerAbortedError(msg);
    }
};

// ---- Persistent Per-Rank Worker Thread Pool (0.0% idle CPU via hybrid spin + CV park) ----

struct TPWorkerPool {
    struct alignas(64) Slot {
        std::atomic<uint64_t> req_seq{0};
        std::atomic<uint64_t> done_seq{0};
        std::atomic<bool> parked{false};
        std::atomic<bool> stop{false};
        std::mutex mtx;
        std::condition_variable cv;
        void (*thunk)(void*, int) = nullptr;
        void* ctx = nullptr;
        TPSyncBarrier* abort_bar = nullptr;
        int rank = 0;
        int target_cpu = -1;
        std::atomic<int> pin_state{0};
        uint32_t spin_iters = TP_SPIN_WORKER_ITERS;
        std::exception_ptr err;
        std::thread thr;
    };

    std::array<std::unique_ptr<Slot>, TP_MAX_RANKS - 1> slots{};
    int n_workers = 0;
    int rank0_cpu = -1;

    static bool is_peer_abort(const std::exception_ptr& ep) noexcept {
        if (!ep) return false;
        try {
            std::rethrow_exception(ep);
        } catch (const TPPeerAbortedError&) {
            return true;
        } catch (...) {
            return false;
        }
    }

    TPWorkerPool() = default;
    ~TPWorkerPool() { shutdown(); }
    TPWorkerPool(const TPWorkerPool&) = delete;
    TPWorkerPool& operator=(const TPWorkerPool&) = delete;

    void shutdown() noexcept {
        for (int w = 0; w < n_workers; ++w) {
            if (!slots[w]) continue;
            Slot& s = *slots[w];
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

    bool init(int workers, bool pin_cpus = true, uint32_t spin_iters = TP_SPIN_WORKER_ITERS) {
        if (workers < 1 || workers > TP_MAX_RANKS - 1)
            throw std::invalid_argument("TPWorkerPool: workers must be in [1, 3]");
        shutdown();
        int rank_cpus[TP_MAX_RANKS] = {-1, -1, -1, -1};
        bool pinned_ok = false;
        if (pin_cpus) {
            const auto allowed = tp_query_allowed_cpus();
            pinned_ok = tp_select_rank_cpus(allowed, workers + 1, rank_cpus);
        }
        rank0_cpu = pinned_ok ? rank_cpus[0] : -1;

        int started = 0;
        try {
            for (int w = 0; w < workers; ++w) {
                slots[w] = std::make_unique<Slot>();
                Slot* sp = slots[w].get();
                sp->rank = w + 1;
                sp->target_cpu = pinned_ok ? rank_cpus[w + 1] : -1;
                sp->pin_state.store(0, std::memory_order_relaxed);
                sp->spin_iters = spin_iters;
                sp->thr = std::thread([sp]() {
                    const bool ok = (sp->target_cpu >= 0) ? tp_pin_current_thread_to_cpu(sp->target_cpu) : false;
                    sp->pin_state.store(ok ? 1 : -1, std::memory_order_release);
                    uint64_t seen = 0;
                    while (true) {
                        uint32_t spins = 0;
                        uint64_t cur = sp->req_seq.load(std::memory_order_acquire);
                        while (cur == seen) {
                            if (sp->stop.load(std::memory_order_acquire)) return;
                            if (spins < sp->spin_iters) {
                                tp_spin_pause_n(spins, sp->spin_iters);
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
                            if (sp->abort_bar) sp->abort_bar->abort();
                        }
                        sp->done_seq.store(seen, std::memory_order_release);
                    }
                });
                ++started;
            }
        } catch (...) {
            for (int w = 0; w < workers; ++w) {
                if (!slots[w]) continue;
                Slot& s = *slots[w];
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
            Slot& s = *slots[w];
            uint32_t spins = 0;
            while (s.pin_state.load(std::memory_order_acquire) == 0) {
                tp_spin_pause_n(spins, TP_SPIN_BARRIER_ITERS);
            }
            if (s.pin_state.load(std::memory_order_acquire) != 1) all_workers_pinned = false;
        }
        bool rank0_pinned_ok = false;
        if (all_workers_pinned && rank0_cpu >= 0) {
            TPScopedCpuPin probe(rank0_cpu);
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
    void run_all(int tp_world, F&& fn_by_rank, TPSyncBarrier* abort_bar = nullptr) {
        if (tp_world <= 1) {
            fn_by_rank(0);
            return;
        }
        if (tp_world > TP_MAX_RANKS || tp_world - 1 > n_workers)
            throw std::invalid_argument("TPWorkerPool::run_all: invalid tp_world or uninitialized pool");
        if (abort_bar) abort_bar->reset();
        TPScopedCpuPin pin0(rank0_cpu);
        using FT = std::remove_reference_t<F>;
        FT& ref = fn_by_rank;
        uint64_t next_seq[TP_MAX_RANKS - 1]{};
        for (int w = 0; w < tp_world - 1; ++w) {
            Slot& s = *slots[w];
            s.ctx = &ref;
            s.abort_bar = abort_bar;
            s.thunk = [](void* p, int r) { (*static_cast<FT*>(p))(r); };
            const uint64_t next = s.req_seq.load(std::memory_order_relaxed) + 1ull;
            next_seq[w] = next;
            s.req_seq.store(next, std::memory_order_seq_cst);
            if (s.parked.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(s.mtx);
                s.cv.notify_one();
            }
        }

        std::exception_ptr errs[TP_MAX_RANKS]{};
        try {
            ref(0);
        } catch (...) {
            errs[0] = std::current_exception();
            if (abort_bar) abort_bar->abort();
        }

        for (int w = 0; w < tp_world - 1; ++w) {
            Slot& s = *slots[w];
            uint32_t spins = 0;
            while (s.done_seq.load(std::memory_order_acquire) != next_seq[w]) {
                tp_spin_pause_n(spins, TP_SPIN_BARRIER_ITERS);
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

#ifndef B70_SHARED_HOST_ONLY

// Bounded user-space event poll (eliminates Level Zero MSI-X / OS wakeup jitter while keeping 0.0% idle CPU).
// Fast path checks completion immediately (0 clock calls) and returns directly once complete without paying
// redundant sycl::event::wait_and_throw() teardown/lock overhead (~1.3 us/call saved!).
inline void sync_event_bounded(sycl::event& ev, int poll_us = 300) {
    if (poll_us > 0) {
        if (ev.get_info<sycl::info::event::command_execution_status>() ==
            sycl::info::event_command_status::complete) {
            return;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(poll_us);
        uint32_t iter = 0;
        while (true) {
            if (ev.get_info<sycl::info::event::command_execution_status>() ==
                sycl::info::event_command_status::complete) {
                return;
            }
            if ((++iter & 15u) == 0u && std::chrono::steady_clock::now() >= deadline) break;
            tp_cpu_pause();
        }
    }
    ev.wait_and_throw();
}

struct TPAllReduce {
    enum DiagTag : int {
        DIAG_OTHER = 0,
        DIAG_ATTN  = 1,
        DIAG_MOE   = 2
    };

    struct DiagBucket {
        uint64_t calls = 0;
        uint64_t total_bytes = 0;
        double d2h_enq_ns = 0.0;
        double d2h_wait_ns = 0.0;
        double bar1_wait_ns = 0.0;
        double skew_ns = 0.0;     // true max_r(t3) - min_r(t3) across ranks
        double reduce_ns = 0.0;
        double h2d_enq_ns = 0.0;
        double total_ns = 0.0;
    };

    struct alignas(64) RankDiag {
        // [0..2]: small (<= 8192 elems) other/attn/moe; [3..5]: large (> 8192 elems)
        DiagBucket b[6]{};
        int64_t last_t3_ns = 0;
    };

    int tp = 1;
    int poll_us = 300;
    bool diag_on = false;
    bool eventless_memcpy = true;
    size_t local_reduce_max = 2048u;
    std::vector<PageAlignedBuffer<float>> host_partials;
    std::vector<PageAlignedBuffer<float>> host_sum_local;
    PageAlignedBuffer<float> host_sum;
    TPSyncBarrier barrier;
    TPWorkerPool pool;
    std::array<RankDiag, TP_MAX_RANKS> diag_ranks{};

    ~TPAllReduce() {
        if (diag_on && tp > 1) report_diag(stderr);
    }

    void reset_diag() noexcept {
        for (auto& rd : diag_ranks) rd = RankDiag{};
    }

    void report_diag(FILE* f) const {
        if (!diag_on || tp <= 1) return;
        static const char* kNames[6] = {
            "small_other", "small_attn", "small_moe",
            "large_other", "large_attn", "large_moe"
        };
        bool any = false;
        for (int bi = 0; bi < 6; ++bi) {
            if (diag_ranks[0].b[bi].calls > 0) { any = true; break; }
        }
        if (!any) return;
        std::fprintf(f, "\n[B70_TP_DIAG] tp=%d poll_us=%d simd_tier=%d local_max=%zu cpus=%d",
                     tp, poll_us, tp_simd_tier(), local_reduce_max, pool.rank0_cpu);
        for (int w = 0; w < pool.n_workers; ++w) {
            std::fprintf(f, ",%d", pool.slots[w] ? pool.slots[w]->target_cpu : -1);
        }
        std::fprintf(f, "\n[B70_TP_DIAG] %-12s %6s %8s | %7s %8s %8s %8s %7s %7s | %8s\n",
                     "bucket", "calls", "avg_KiB",
                     "d2h_enq", "d2h_wait", "bar1_wt", "skew", "reduce", "h2d_enq", "total_us");
        for (int bi = 0; bi < 6; ++bi) {
            const uint64_t c = diag_ranks[0].b[bi].calls;
            if (c == 0) continue;
            double d2h_enq = 0.0, d2h_wait = 0.0, bar1_wt = 0.0, red = 0.0, h2d_enq = 0.0, tot = 0.0;
            for (int r = 0; r < tp; ++r) {
                d2h_enq  += diag_ranks[r].b[bi].d2h_enq_ns;
                d2h_wait += diag_ranks[r].b[bi].d2h_wait_ns;
                bar1_wt  += diag_ranks[r].b[bi].bar1_wait_ns;
                red      += diag_ranks[r].b[bi].reduce_ns;
                h2d_enq  += diag_ranks[r].b[bi].h2d_enq_ns;
                tot      += diag_ranks[r].b[bi].total_ns;
            }
            const double inv_all = 1.0 / (static_cast<double>(c) * static_cast<double>(tp) * 1e3);
            const double skew_us = diag_ranks[0].b[bi].skew_ns / (static_cast<double>(c) * 1e3);
            const double avg_kib = static_cast<double>(diag_ranks[0].b[bi].total_bytes) / (static_cast<double>(c) * 1024.0);
            std::fprintf(f, "[B70_TP_DIAG] %-12s %6llu %8.1f | %7.2f %8.2f %8.2f %8.2f %7.2f %7.2f | %8.2f\n",
                         kNames[bi], static_cast<unsigned long long>(c), avg_kib,
                         d2h_enq * inv_all, d2h_wait * inv_all, bar1_wt * inv_all,
                         skew_us, red * inv_all, h2d_enq * inv_all, tot * inv_all);
        }
        std::fflush(f);
    }

    void init(int tp_world, size_t max_elems) {
        tp = tp_world;
        poll_us = env_int("B70_TP_POLL_US", 300);
        diag_on = env_flag("B70_TP_DIAG", false);
        eventless_memcpy = env_flag("B70_TP_EVENTLESS", true);
        const int def_local_max = (tp >= 4) ? 2048 : 4096;
        local_reduce_max = static_cast<size_t>(std::max(0, env_int("B70_TP_LOCAL_MAX", def_local_max)));
        reset_diag();
        host_partials.resize(tp);
        host_sum_local.resize(tp);
        const size_t local_cap = std::min(max_elems, std::max(local_reduce_max, TP_LOCAL_REDUCE_MAX));
        for (int r = 0; r < tp; ++r) {
            host_partials[r].resize(max_elems);
            host_sum_local[r].resize(local_cap);
        }
        host_sum.resize(max_elems);
        barrier.init(tp);
        if (tp > 1) {
            const bool pin_cpus = env_flag("B70_TP_PIN", true);
            pool.init(tp - 1, pin_cpus, TP_SPIN_WORKER_ITERS);
        } else {
            pool.shutdown();
        }
    }

    template <class F>
    void run_parallel(F&& fn_by_rank) {
        pool.run_all(tp, std::forward<F>(fn_by_rank), &barrier);
    }

    inline void reduce_slice_exact(float* dst, size_t off, size_t seg) noexcept {
        if (tp == 2) {
            reduce_sum_f32_2(dst + off,
                             host_partials[0].data() + off,
                             host_partials[1].data() + off, seg);
        } else if (tp == 4) {
            reduce_sum_f32_4(dst + off,
                             host_partials[0].data() + off,
                             host_partials[1].data() + off,
                             host_partials[2].data() + off,
                             host_partials[3].data() + off, seg);
        } else {
            for (size_t i = off; i < off + seg; ++i) {
                float s = host_partials[0][i] + host_partials[1][i];
                for (int k = 2; k < tp; ++k) s += host_partials[k][i];
                dst[i] = s;
            }
        }
    }

    // Per-rank collective executed concurrently by all `tp` ranks inside run_parallel()!
    // Runs `while_d2h_inflight()` on CPU BEFORE blocking pageable D2H so CPU work (e.g. Layer-0 PLE
    // dequant) truly overlaps with the preceding GPU kernels already running on the in-order queue!
    // Uses 1-barrier local AVX-512 reduce for small decode vectors (<= local_reduce_max) and 2-barrier
    // partitioned same-CCX AVX-512 reduction for larger vectors (MTP verify / prefill). Bit-exact 0-ULP IEEE-754.
    template <class PreWaitFn>
    void sum_overwrite_rank_overlap(
        int r,
        sycl::queue& q,
        float* buf_dev,
        size_t count,
        PreWaitFn&& while_d2h_inflight,
        sycl::event* out_d2h = nullptr,
        sycl::event* out_h2d = nullptr,
        int diag_tag = DIAG_OTHER
    ) {
        if (tp <= 1) {
            while_d2h_inflight();
            return;
        }
        // Pageable D2H blocks synchronously inside Level Zero, so execute overlapped CPU work
        // while preceding GPU kernels are already executing on hardware BEFORE entering D2H!
        while_d2h_inflight();

        const bool diag = diag_on;
        const size_t bytes = count * sizeof(float);
        if (!diag && !out_d2h && eventless_memcpy) {
            // Eventless fast path: skips D2H (and when !out_h2d, H2D) SYCL event alloc/free cycles (~160+/step)
            sycl::ext::oneapi::experimental::memcpy(q, host_partials[r].data(), buf_dev, bytes);
            q.wait();
            barrier.arrive("TPAllReduce: peer aborted before host reduce");
            const float* src_sum = nullptr;
            if (count <= local_reduce_max && count <= host_sum_local[r].count) {
                float* dst = host_sum_local[r].data();
                reduce_slice_exact(dst, 0u, count);
                src_sum = dst;
            } else {
                size_t lo = 0, hi = 0;
                tp_partition_range_64(count, r, tp, lo, hi);
                if (hi > lo) reduce_slice_exact(host_sum.data(), lo, hi - lo);
                barrier.arrive("TPAllReduce: peer aborted during partitioned host reduce");
                src_sum = host_sum.data();
            }
            if (out_h2d) {
                *out_h2d = q.memcpy(buf_dev, src_sum, bytes);
            } else {
                sycl::ext::oneapi::experimental::memcpy(q, buf_dev, src_sum, bytes);
            }
            return;
        }

        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()
            ).count();
        };
        const int64_t t0 = diag ? clk_ns() : 0;
        sycl::event ev_d2h = q.memcpy(host_partials[r].data(), buf_dev, bytes);
        if (out_d2h) *out_d2h = ev_d2h;
        const int64_t t1 = diag ? clk_ns() : 0;
        const int64_t t2 = t1;
        sync_event_bounded(ev_d2h, poll_us);
        const int64_t t3 = diag ? clk_ns() : 0;
        if (diag) diag_ranks[r].last_t3_ns = t3;

        barrier.arrive("TPAllReduce: peer aborted before host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;

        int64_t skew_ns_sample = 0;
        if (diag && r == 0) {
            int64_t lo_t3 = diag_ranks[0].last_t3_ns;
            int64_t hi_t3 = lo_t3;
            for (int k = 1; k < tp; ++k) {
                const int64_t tk = diag_ranks[k].last_t3_ns;
                if (tk < lo_t3) lo_t3 = tk;
                if (tk > hi_t3) hi_t3 = tk;
            }
            skew_ns_sample = hi_t3 - lo_t3;
        }

        const float* src_sum = nullptr;
        if (count <= local_reduce_max && count <= host_sum_local[r].count) {
            float* dst = host_sum_local[r].data();
            reduce_slice_exact(dst, 0u, count);
            src_sum = dst;
        } else {
            size_t lo = 0, hi = 0;
            tp_partition_range_64(count, r, tp, lo, hi);
            if (hi > lo) reduce_slice_exact(host_sum.data(), lo, hi - lo);
            barrier.arrive("TPAllReduce: peer aborted during partitioned host reduce");
            src_sum = host_sum.data();
        }
        const int64_t t5 = diag ? clk_ns() : 0;

        sycl::event ev_h2d = q.memcpy(buf_dev, src_sum, bytes);
        if (out_h2d) *out_h2d = ev_h2d;
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += bytes;
            bk.d2h_enq_ns  += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns += static_cast<double>(t3 - t2);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns   += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns  += static_cast<double>(t6 - t5);
            bk.total_ns    += static_cast<double>(t6 - t0);
        }
    }

    void sum_overwrite_rank(
        int r,
        sycl::queue& q,
        float* buf_dev,
        size_t count,
        sycl::event* out_d2h = nullptr,
        sycl::event* out_h2d = nullptr,
        int diag_tag = DIAG_OTHER
    ) {
        sum_overwrite_rank_overlap(r, q, buf_dev, count, []() noexcept {}, out_d2h, out_h2d, diag_tag);
    }

    // Legacy host-driven API preserved for dense_graph.hpp & qwen35_graph.hpp (now backed by worker pool + AVX-512!)
    void sum_and_add_residual(
        std::vector<DeviceContext>& devs,
        const std::vector<float*>& partial_dev,
        const std::vector<float*>& x_dev,
        size_t count
    ) {
        if (tp <= 1) return;
        const int wg = 256;
        const size_t glob = ((count + wg - 1) / wg) * wg;
        run_parallel([&](int r) {
            sum_overwrite_rank(r, devs[r].q, partial_dev[r], count);
            float* pd = partial_dev[r];
            float* xd = x_dev[r];
            devs[r].q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                size_t i = it.get_global_id(0);
                if (i < count) xd[i] += pd[i];
            });
        });
    }

    // Legacy host-driven sum_overwrite (now backed by worker pool + AVX-512!)
    void sum_overwrite(
        std::vector<DeviceContext>& devs,
        const std::vector<float*>& buf_dev,
        size_t count,
        sycl::event* out_d2h0 = nullptr,
        sycl::event* out_h2d0 = nullptr
    ) {
        if (tp <= 1) return;
        run_parallel([&](int r) {
            sum_overwrite_rank(r, devs[r].q, buf_dev[r], count,
                               r == 0 ? out_d2h0 : nullptr,
                               r == 0 ? out_h2d0 : nullptr);
        });
    }
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70

#ifdef B70_TP_LINUX_AFFINITY
  #undef B70_TP_LINUX_AFFINITY
#endif
#ifdef B70_TP_X86_SIMD
  #undef B70_TP_X86_SIMD
#endif
