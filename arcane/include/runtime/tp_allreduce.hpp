#pragma once
// shared/tp_allreduce.hpp — FP32 and block-quantized multi-card collectives and persistent worker pool
// Aligned with inkling2/src/tp_sync_opt.hpp (Win #53C):
//   - ZERO pinned USM-host / ZERO mlock (4096-byte page-aligned ordinary pageable RAM ONLY)
//   - Wave-8K (B70_TP_P2P, default on): direct GPU peer-read allreduce (TPAllReduce::init_p2p / allreduce_p2p_rank):
//     per-card contexts, peers' partials imported by Level Zero IPC handle, 1 barrier, double-buffered, same exact
//     tree on the card. B70_TP_P2P=0 = the host path below, unchanged.
//   - Qwen4 TP=2/4: B70_TP_P2P_BF16=auto or 1 enables BF16 peer payloads for eligible balanced/speed
//     decode and verify collectives on the GPU mailbox path. 0 disables packing. Lossless always uses FP32.
//     Only the inputs are rounded (RNE); the pairwise sum and output stay FP32.
//   - Exact 0-ULP IEEE-754 pairwise reduction tree (bit-identical across scalar, AVX2, and AVX-512F):
//       * TP=2: p0[i] + p1[i]
//       * TP=4: (p0[i] + p1[i]) + (p2[i] + p3[i])
//   - Persistent per-rank worker thread pool (0.0% idle CPU via hybrid spin-then-CV park, graceful CPU pinning)
//   - Abort-safe atomic spin barrier + bounded event-scoped user-space poll (zeEventQueryStatus) + wait_and_throw()
//
// Host-safe under -DB70_SHARED_HOST_ONLY (exposes reductions, partition_range_64, TPSyncBarrier, TPWorkerPool).

#include "platform.hpp"
#include "dispatch_m.hpp"
#include "ze_dyn_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(_WIN32) && defined(__linux__) && !defined(__SYCL_DEVICE_ONLY__)
  #include <pthread.h>
  #include <sched.h>
  #define B70_TP_LINUX_AFFINITY 1
#endif

// The single-device Xe-LPG worker needs no host collectives or CPU dispatch runtime.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__) && !defined(B70_XE_LPG)
  #include <immintrin.h>
  #define B70_TP_X86_SIMD 1
#endif

#ifndef B70_SHARED_HOST_ONLY
  #include "device.hpp"
  #include <sycl/sycl.hpp>
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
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

// ---- Q16_64 Block-Scaled INT16 Prefill AllReduce Transport (15-bit mantissa, 51.6% of FP32 bytes) ----
// Contiguous layout for `count` floats (multiple of 64):
//   [0, 2 * count)                           : int16_t q[count]
//   [2 * count, 2 * count + (count / 64) * 4): float   scales[count / 64]  (where x ~= q * scale)
// Quantization rounds partials to a shared block scale. Returning their sum in FP32
// avoids a second quantization but cannot recover precision lost during D2H.
inline constexpr size_t TP_Q16_BLK = 64u;

inline constexpr size_t tp_q16_bytes(size_t count) noexcept {
    return count * sizeof(int16_t) + (count / TP_Q16_BLK) * sizeof(float);
}

inline void reduce_q16_blocks_scalar(uint8_t* __restrict__ dst_buf,
                                     const uint8_t* const* __restrict__ src_bufs,
                                     int tp, size_t total_count,
                                     size_t blk_lo, size_t blk_hi,
                                     bool out_f32) noexcept {
    const size_t q_bytes = total_count * sizeof(int16_t);
    int16_t* dst_q = out_f32 ? nullptr : reinterpret_cast<int16_t*>(dst_buf);
    float* dst_s   = out_f32 ? nullptr : reinterpret_cast<float*>(dst_buf + q_bytes);
    float* dst_f   = out_f32 ? reinterpret_cast<float*>(dst_buf) : nullptr;
    const int16_t* sq[TP_MAX_RANKS]{};
    const float*   ss[TP_MAX_RANKS]{};
    for (int r = 0; r < tp; ++r) {
        sq[r] = reinterpret_cast<const int16_t*>(src_bufs[r]);
        ss[r] = reinterpret_cast<const float*>(src_bufs[r] + q_bytes);
    }
    float tmp[TP_Q16_BLK];
    for (size_t b = blk_lo; b < blk_hi; ++b) {
        const size_t base = b * TP_Q16_BLK;
        float max_abs = 0.0f;
        if (tp == 2) {
            const float s0 = ss[0][b], s1 = ss[1][b];
            const int16_t* q0 = sq[0] + base;
            const int16_t* q1 = sq[1] + base;
            for (size_t k = 0; k < TP_Q16_BLK; ++k) {
                const float v = static_cast<float>(q0[k]) * s0 + static_cast<float>(q1[k]) * s1;
                if (out_f32) dst_f[base + k] = v;
                else {
                    tmp[k] = std::isfinite(v) ? v : 0.0f;
                    max_abs = std::max(max_abs, std::fabs(tmp[k]));
                }
            }
        } else if (tp == 4) {
            const float s0 = ss[0][b], s1 = ss[1][b], s2 = ss[2][b], s3 = ss[3][b];
            const int16_t* q0 = sq[0] + base;
            const int16_t* q1 = sq[1] + base;
            const int16_t* q2 = sq[2] + base;
            const int16_t* q3 = sq[3] + base;
            for (size_t k = 0; k < TP_Q16_BLK; ++k) {
                const float v01 = static_cast<float>(q0[k]) * s0 + static_cast<float>(q1[k]) * s1;
                const float v23 = static_cast<float>(q2[k]) * s2 + static_cast<float>(q3[k]) * s3;
                const float v = v01 + v23;
                if (out_f32) dst_f[base + k] = v;
                else {
                    tmp[k] = std::isfinite(v) ? v : 0.0f;
                    max_abs = std::max(max_abs, std::fabs(tmp[k]));
                }
            }
        } else {
            for (size_t k = 0; k < TP_Q16_BLK; ++k) {
                float v = 0.0f;
                for (int r = 0; r < tp; ++r) v += static_cast<float>(sq[r][base + k]) * ss[r][b];
                if (out_f32) dst_f[base + k] = v;
                else {
                    tmp[k] = std::isfinite(v) ? v : 0.0f;
                    max_abs = std::max(max_abs, std::fabs(tmp[k]));
                }
            }
        }
        if (!out_f32) {
            dst_s[b] = max_abs * (1.0f / 32767.0f);
            const float inv = (max_abs > 0.0f) ? (32767.0f / max_abs) : 0.0f;
            int16_t* oq = dst_q + base;
            for (size_t k = 0; k < TP_Q16_BLK; ++k) {
                const float scaled = std::isfinite(inv) ? tmp[k] * inv : (tmp[k] / max_abs) * 32767.0f;
                oq[k] = static_cast<int16_t>(std::lrintf(std::clamp(scaled, -32767.0f, 32767.0f)));
            }
        }
    }
}

#ifdef B70_TP_X86_SIMD
__attribute__((target("avx512f")))
inline void reduce_q16_blocks_avx512(uint8_t* __restrict__ dst_buf,
                                     const uint8_t* const* __restrict__ src_bufs,
                                     int tp, size_t total_count,
                                     size_t blk_lo, size_t blk_hi,
                                     bool out_f32) noexcept {
    const size_t q_bytes = total_count * sizeof(int16_t);
    int16_t* dst_q = out_f32 ? nullptr : reinterpret_cast<int16_t*>(dst_buf);
    float* dst_s   = out_f32 ? nullptr : reinterpret_cast<float*>(dst_buf + q_bytes);
    float* dst_f   = out_f32 ? reinterpret_cast<float*>(dst_buf) : nullptr;
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512 v_lo = _mm512_set1_ps(-32767.0f);
    const __m512 v_hi = _mm512_set1_ps(32767.0f);

    #define B70_Q16_LOAD16(ptr, vs) \
        _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32( \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)))), (vs))
    #define B70_Q16_PACK16(rv, vinv, outp) do { \
        const __m512 _scaled = _mm512_mul_ps((rv), (vinv)); \
        const __m512i _qi = _mm512_cvtps_epi32(_mm512_max_ps(v_lo, _mm512_min_ps(v_hi, _scaled))); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(outp), _mm512_cvtsepi32_epi16(_qi)); \
    } while (0)

    if (tp == 2) {
        const int16_t* q0_all = reinterpret_cast<const int16_t*>(src_bufs[0]);
        const int16_t* q1_all = reinterpret_cast<const int16_t*>(src_bufs[1]);
        const float* s0_all = reinterpret_cast<const float*>(src_bufs[0] + q_bytes);
        const float* s1_all = reinterpret_cast<const float*>(src_bufs[1] + q_bytes);
        for (size_t b = blk_lo; b < blk_hi; ++b) {
            const size_t base = b * TP_Q16_BLK;
            const __m512 vs0 = _mm512_set1_ps(s0_all[b]);
            const __m512 vs1 = _mm512_set1_ps(s1_all[b]);
            const __m512 r0 = _mm512_add_ps(B70_Q16_LOAD16(q0_all + base,      vs0), B70_Q16_LOAD16(q1_all + base,      vs1));
            const __m512 r1 = _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 16, vs0), B70_Q16_LOAD16(q1_all + base + 16, vs1));
            const __m512 r2 = _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 32, vs0), B70_Q16_LOAD16(q1_all + base + 32, vs1));
            const __m512 r3 = _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 48, vs0), B70_Q16_LOAD16(q1_all + base + 48, vs1));
            if (out_f32) {
                _mm512_storeu_ps(dst_f + base,      r0);
                _mm512_storeu_ps(dst_f + base + 16, r1);
                _mm512_storeu_ps(dst_f + base + 32, r2);
                _mm512_storeu_ps(dst_f + base + 48, r3);
            } else {
                const __m512i a0 = _mm512_and_si512(_mm512_castps_si512(r0), abs_mask);
                const __m512i a1 = _mm512_and_si512(_mm512_castps_si512(r1), abs_mask);
                const __m512i a2 = _mm512_and_si512(_mm512_castps_si512(r2), abs_mask);
                const __m512i a3 = _mm512_and_si512(_mm512_castps_si512(r3), abs_mask);
                // Magnitude bits sort NaNs and infinities above every finite float.
                const float max_abs = std::bit_cast<float>(_mm512_reduce_max_epi32(
                    _mm512_max_epi32(_mm512_max_epi32(a0, a1), _mm512_max_epi32(a2, a3))));
                const float inv = (max_abs > 0.0f) ? (32767.0f / max_abs) : 0.0f;
                if (!std::isfinite(max_abs) || !std::isfinite(inv)) {
                    reduce_q16_blocks_scalar(dst_buf, src_bufs, tp, total_count, b, b + 1u, false);
                    continue;
                }
                dst_s[b] = max_abs * (1.0f / 32767.0f);
                const __m512 vinv = _mm512_set1_ps(inv);
                B70_Q16_PACK16(r0, vinv, dst_q + base);
                B70_Q16_PACK16(r1, vinv, dst_q + base + 16);
                B70_Q16_PACK16(r2, vinv, dst_q + base + 32);
                B70_Q16_PACK16(r3, vinv, dst_q + base + 48);
            }
        }
    } else if (tp == 4) {
        const int16_t* q0_all = reinterpret_cast<const int16_t*>(src_bufs[0]);
        const int16_t* q1_all = reinterpret_cast<const int16_t*>(src_bufs[1]);
        const int16_t* q2_all = reinterpret_cast<const int16_t*>(src_bufs[2]);
        const int16_t* q3_all = reinterpret_cast<const int16_t*>(src_bufs[3]);
        const float* s0_all = reinterpret_cast<const float*>(src_bufs[0] + q_bytes);
        const float* s1_all = reinterpret_cast<const float*>(src_bufs[1] + q_bytes);
        const float* s2_all = reinterpret_cast<const float*>(src_bufs[2] + q_bytes);
        const float* s3_all = reinterpret_cast<const float*>(src_bufs[3] + q_bytes);
        for (size_t b = blk_lo; b < blk_hi; ++b) {
            const size_t base = b * TP_Q16_BLK;
            const __m512 vs0 = _mm512_set1_ps(s0_all[b]);
            const __m512 vs1 = _mm512_set1_ps(s1_all[b]);
            const __m512 vs2 = _mm512_set1_ps(s2_all[b]);
            const __m512 vs3 = _mm512_set1_ps(s3_all[b]);
            const __m512 r0 = _mm512_add_ps(
                _mm512_add_ps(B70_Q16_LOAD16(q0_all + base,      vs0), B70_Q16_LOAD16(q1_all + base,      vs1)),
                _mm512_add_ps(B70_Q16_LOAD16(q2_all + base,      vs2), B70_Q16_LOAD16(q3_all + base,      vs3)));
            const __m512 r1 = _mm512_add_ps(
                _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 16, vs0), B70_Q16_LOAD16(q1_all + base + 16, vs1)),
                _mm512_add_ps(B70_Q16_LOAD16(q2_all + base + 16, vs2), B70_Q16_LOAD16(q3_all + base + 16, vs3)));
            const __m512 r2 = _mm512_add_ps(
                _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 32, vs0), B70_Q16_LOAD16(q1_all + base + 32, vs1)),
                _mm512_add_ps(B70_Q16_LOAD16(q2_all + base + 32, vs2), B70_Q16_LOAD16(q3_all + base + 32, vs3)));
            const __m512 r3 = _mm512_add_ps(
                _mm512_add_ps(B70_Q16_LOAD16(q0_all + base + 48, vs0), B70_Q16_LOAD16(q1_all + base + 48, vs1)),
                _mm512_add_ps(B70_Q16_LOAD16(q2_all + base + 48, vs2), B70_Q16_LOAD16(q3_all + base + 48, vs3)));
            if (out_f32) {
                _mm512_storeu_ps(dst_f + base,      r0);
                _mm512_storeu_ps(dst_f + base + 16, r1);
                _mm512_storeu_ps(dst_f + base + 32, r2);
                _mm512_storeu_ps(dst_f + base + 48, r3);
            } else {
                const __m512i a0 = _mm512_and_si512(_mm512_castps_si512(r0), abs_mask);
                const __m512i a1 = _mm512_and_si512(_mm512_castps_si512(r1), abs_mask);
                const __m512i a2 = _mm512_and_si512(_mm512_castps_si512(r2), abs_mask);
                const __m512i a3 = _mm512_and_si512(_mm512_castps_si512(r3), abs_mask);
                // Magnitude bits sort NaNs and infinities above every finite float.
                const float max_abs = std::bit_cast<float>(_mm512_reduce_max_epi32(
                    _mm512_max_epi32(_mm512_max_epi32(a0, a1), _mm512_max_epi32(a2, a3))));
                const float inv = (max_abs > 0.0f) ? (32767.0f / max_abs) : 0.0f;
                if (!std::isfinite(max_abs) || !std::isfinite(inv)) {
                    reduce_q16_blocks_scalar(dst_buf, src_bufs, tp, total_count, b, b + 1u, false);
                    continue;
                }
                dst_s[b] = max_abs * (1.0f / 32767.0f);
                const __m512 vinv = _mm512_set1_ps(inv);
                B70_Q16_PACK16(r0, vinv, dst_q + base);
                B70_Q16_PACK16(r1, vinv, dst_q + base + 16);
                B70_Q16_PACK16(r2, vinv, dst_q + base + 32);
                B70_Q16_PACK16(r3, vinv, dst_q + base + 48);
            }
        }
    } else {
        reduce_q16_blocks_scalar(dst_buf, src_bufs, tp, total_count, blk_lo, blk_hi, out_f32);
    }

    #undef B70_Q16_LOAD16
    #undef B70_Q16_PACK16
}
#endif

inline void tp_reduce_q16_slice(uint8_t* dst_buf,
                                const uint8_t* const* src_bufs,
                                int tp, size_t total_count,
                                size_t blk_lo, size_t blk_hi,
                                bool out_f32) noexcept {
    if (blk_hi <= blk_lo) return;
#ifdef B70_TP_X86_SIMD
    if (tp_simd_tier() >= 2 && (tp == 2 || tp == 4)) {
        reduce_q16_blocks_avx512(dst_buf, src_bufs, tp, total_count, blk_lo, blk_hi, out_f32);
        return;
    }
#endif
    reduce_q16_blocks_scalar(dst_buf, src_bufs, tp, total_count, blk_lo, blk_hi, out_f32);
}

// ---- Q12_64 Block-Scaled 12-Bit Prefill D2H Transport (11-bit mantissa, 39.1% of FP32 bytes!) ----
// Contiguous layout for `count` floats (multiple of 64):
//   [0, count)                                 : uint8_t lo[count]        (low 8 bits of q + 2048)
//   [count, count + count / 2)                 : uint8_t hi[count / 2]    (per 64-blk: lo nib = k=0..31, hi nib = k=32..63)
//   [count + count / 2, ... + (count / 64) * 4): float   scales[count/64] (x ~= (u - 2048) * scale)
// Q12 rounds partials more coarsely than Q16 and reduces D2H bytes by another 24.2%.
inline constexpr size_t TP_Q12_BLK = 64u;

inline constexpr size_t tp_q12_bytes(size_t count) noexcept {
    return count + (count / 2u) + (count / TP_Q12_BLK) * sizeof(float);
}

inline void reduce_q12_to_f32_scalar(float* __restrict__ dst_f,
                                     const uint8_t* const* __restrict__ src_bufs,
                                     int tp, size_t total_count,
                                     size_t blk_lo, size_t blk_hi) noexcept {
    const size_t hi_off = total_count;
    const size_t sc_off = total_count + (total_count / 2u);
    const uint8_t* slo[TP_MAX_RANKS]{};
    const uint8_t* shi[TP_MAX_RANKS]{};
    const float*   ssc[TP_MAX_RANKS]{};
    for (int r = 0; r < tp; ++r) {
        slo[r] = src_bufs[r];
        shi[r] = src_bufs[r] + hi_off;
        ssc[r] = reinterpret_cast<const float*>(src_bufs[r] + sc_off);
    }
    auto dec = [](uint8_t lo_b, uint8_t nib, float sc) noexcept -> float {
        const int q = (static_cast<int>(lo_b) | (static_cast<int>(nib) << 8)) - 2048;
        return static_cast<float>(q) * sc;
    };
    for (size_t b = blk_lo; b < blk_hi; ++b) {
        const size_t base = b * TP_Q12_BLK;
        const size_t bhi  = b * 32u;
        if (tp == 2) {
            const float s0 = ssc[0][b], s1 = ssc[1][b];
            for (size_t k = 0; k < 32u; ++k) {
                const uint8_t h0 = shi[0][bhi + k], h1 = shi[1][bhi + k];
                dst_f[base + k]      = dec(slo[0][base + k],      h0 & 0xFu, s0) + dec(slo[1][base + k],      h1 & 0xFu, s1);
                dst_f[base + 32 + k] = dec(slo[0][base + 32 + k], h0 >> 4,   s0) + dec(slo[1][base + 32 + k], h1 >> 4,   s1);
            }
        } else if (tp == 4) {
            const float s0 = ssc[0][b], s1 = ssc[1][b], s2 = ssc[2][b], s3 = ssc[3][b];
            for (size_t k = 0; k < 32u; ++k) {
                const uint8_t h0 = shi[0][bhi + k], h1 = shi[1][bhi + k];
                const uint8_t h2 = shi[2][bhi + k], h3 = shi[3][bhi + k];
                const float a01 = dec(slo[0][base + k], h0 & 0xFu, s0) + dec(slo[1][base + k], h1 & 0xFu, s1);
                const float a23 = dec(slo[2][base + k], h2 & 0xFu, s2) + dec(slo[3][base + k], h3 & 0xFu, s3);
                dst_f[base + k] = a01 + a23;
                const float b01 = dec(slo[0][base + 32 + k], h0 >> 4, s0) + dec(slo[1][base + 32 + k], h1 >> 4, s1);
                const float b23 = dec(slo[2][base + 32 + k], h2 >> 4, s2) + dec(slo[3][base + 32 + k], h3 >> 4, s3);
                dst_f[base + 32 + k] = b01 + b23;
            }
        } else {
            for (size_t k = 0; k < 32u; ++k) {
                float va = 0.0f, vb = 0.0f;
                for (int r = 0; r < tp; ++r) {
                    const uint8_t hr = shi[r][bhi + k];
                    va += dec(slo[r][base + k],      hr & 0xFu, ssc[r][b]);
                    vb += dec(slo[r][base + 32 + k], hr >> 4,   ssc[r][b]);
                }
                dst_f[base + k]      = va;
                dst_f[base + 32 + k] = vb;
            }
        }
    }
}

#ifdef B70_TP_X86_SIMD
__attribute__((target("avx512f")))
inline void reduce_q12_to_f32_avx512(float* __restrict__ dst_f,
                                     const uint8_t* const* __restrict__ src_bufs,
                                     int tp, size_t total_count,
                                     size_t blk_lo, size_t blk_hi) noexcept {
    const size_t hi_off = total_count;
    const size_t sc_off = total_count + (total_count / 2u);
    const __m512i v_0f   = _mm512_set1_epi32(0x0F);
    const __m512i v_2048 = _mm512_set1_epi32(2048);

    #define B70_Q12_DEC64(lo_p, hi_p, vs, o0, o1, o2, o3) do { \
        const __m512i _hx0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((hi_p) + 0))); \
        const __m512i _hx1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((hi_p) + 16))); \
        const __m512i _l0  = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((lo_p) + 0))); \
        const __m512i _l1  = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((lo_p) + 16))); \
        const __m512i _l2  = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((lo_p) + 32))); \
        const __m512i _l3  = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>((lo_p) + 48))); \
        o0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(_l0, _mm512_slli_epi32(_mm512_and_si512(_hx0, v_0f), 8)), v_2048)), (vs)); \
        o1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(_l1, _mm512_slli_epi32(_mm512_and_si512(_hx1, v_0f), 8)), v_2048)), (vs)); \
        o2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(_l2, _mm512_slli_epi32(_mm512_srli_epi32(_hx0, 4),    8)), v_2048)), (vs)); \
        o3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(_l3, _mm512_slli_epi32(_mm512_srli_epi32(_hx1, 4),    8)), v_2048)), (vs)); \
    } while (0)

    if (tp == 2) {
        const uint8_t* lo0 = src_bufs[0];          const uint8_t* lo1 = src_bufs[1];
        const uint8_t* hi0 = src_bufs[0] + hi_off; const uint8_t* hi1 = src_bufs[1] + hi_off;
        const float*   sc0 = reinterpret_cast<const float*>(src_bufs[0] + sc_off);
        const float*   sc1 = reinterpret_cast<const float*>(src_bufs[1] + sc_off);
        for (size_t b = blk_lo; b < blk_hi; ++b) {
            const size_t base = b * TP_Q12_BLK;
            const size_t bhi  = b * 32u;
            __m512 a0, a1, a2, a3, b0, b1, b2, b3;
            B70_Q12_DEC64(lo0 + base, hi0 + bhi, _mm512_set1_ps(sc0[b]), a0, a1, a2, a3);
            B70_Q12_DEC64(lo1 + base, hi1 + bhi, _mm512_set1_ps(sc1[b]), b0, b1, b2, b3);
            _mm512_storeu_ps(dst_f + base,      _mm512_add_ps(a0, b0));
            _mm512_storeu_ps(dst_f + base + 16, _mm512_add_ps(a1, b1));
            _mm512_storeu_ps(dst_f + base + 32, _mm512_add_ps(a2, b2));
            _mm512_storeu_ps(dst_f + base + 48, _mm512_add_ps(a3, b3));
        }
    } else if (tp == 4) {
        const uint8_t* lo0 = src_bufs[0];          const uint8_t* lo1 = src_bufs[1];
        const uint8_t* lo2 = src_bufs[2];          const uint8_t* lo3 = src_bufs[3];
        const uint8_t* hi0 = src_bufs[0] + hi_off; const uint8_t* hi1 = src_bufs[1] + hi_off;
        const uint8_t* hi2 = src_bufs[2] + hi_off; const uint8_t* hi3 = src_bufs[3] + hi_off;
        const float*   sc0 = reinterpret_cast<const float*>(src_bufs[0] + sc_off);
        const float*   sc1 = reinterpret_cast<const float*>(src_bufs[1] + sc_off);
        const float*   sc2 = reinterpret_cast<const float*>(src_bufs[2] + sc_off);
        const float*   sc3 = reinterpret_cast<const float*>(src_bufs[3] + sc_off);
        for (size_t b = blk_lo; b < blk_hi; ++b) {
            const size_t base = b * TP_Q12_BLK;
            const size_t bhi  = b * 32u;
            __m512 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
            B70_Q12_DEC64(lo0 + base, hi0 + bhi, _mm512_set1_ps(sc0[b]), a0, a1, a2, a3);
            B70_Q12_DEC64(lo1 + base, hi1 + bhi, _mm512_set1_ps(sc1[b]), b0, b1, b2, b3);
            B70_Q12_DEC64(lo2 + base, hi2 + bhi, _mm512_set1_ps(sc2[b]), c0, c1, c2, c3);
            B70_Q12_DEC64(lo3 + base, hi3 + bhi, _mm512_set1_ps(sc3[b]), d0, d1, d2, d3);
            _mm512_storeu_ps(dst_f + base,      _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0)));
            _mm512_storeu_ps(dst_f + base + 16, _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1)));
            _mm512_storeu_ps(dst_f + base + 32, _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2)));
            _mm512_storeu_ps(dst_f + base + 48, _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3)));
        }
    } else {
        reduce_q12_to_f32_scalar(dst_f, src_bufs, tp, total_count, blk_lo, blk_hi);
    }

    #undef B70_Q12_DEC64
}
#endif

inline void tp_reduce_q12_to_f32_slice(float* dst_f,
                                       const uint8_t* const* src_bufs,
                                       int tp, size_t total_count,
                                       size_t blk_lo, size_t blk_hi) noexcept {
    if (blk_hi <= blk_lo) return;
#ifdef B70_TP_X86_SIMD
    if (tp_simd_tier() >= 2 && (tp == 2 || tp == 4)) {
        reduce_q12_to_f32_avx512(dst_f, src_bufs, tp, total_count, blk_lo, blk_hi);
        return;
    }
#endif
    reduce_q12_to_f32_scalar(dst_f, src_bufs, tp, total_count, blk_lo, blk_hi);
}

// ---- Wave-8G BF16 TP Decode Wire (balanced / speed only: lossy, never used in lossless) ----
// Each rank rounds its FP32 partial to BF16 on the GPU (RNE), D2H/H2D move count * 2 bytes (half of FP32), the host
// sums the BF16 partials in FP32 in the fixed rank order of the FP32 path (TP=2: p0 + p1, TP=4: (p0 + p1) + (p2 + p3),
// otherwise left to right) and rounds the sum back to BF16 (RNE). Every rank receives identical bits. Rounding:
// exact round-to-nearest-even on the FP32 bits (Inf, -0 and subnormals follow the bits; overflow rounds to Inf);
// every NaN becomes the canonical quiet NaN 0x7FC0 so scalar, AVX-512 and the device pack agree bit for bit.
inline constexpr size_t TP_BF16_WIRE_MAX_ELEMS = 65536u;   // decode rows x hidden (8 x 8192) per collective
inline constexpr size_t TP_BF16_WIRE_MIN_ELEMS = 2048u;
inline constexpr uint16_t TP_BF16_QNAN = 0x7FC0u;

inline constexpr uint16_t tp_f32_bits_to_bf16_rne(uint32_t u) noexcept {
    return ((u & 0x7FFFFFFFu) > 0x7F800000u)
        ? TP_BF16_QNAN
        : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint16_t tp_f32_to_bf16_rne(float x) noexcept { return tp_f32_bits_to_bf16_rne(std::bit_cast<uint32_t>(x)); }
inline float tp_bf16_to_f32(uint16_t b) noexcept { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

inline void tp_reduce_bf16_scalar(uint16_t* __restrict__ dst, const uint16_t* const* __restrict__ srcs,
                                  int tp, size_t lo, size_t hi) noexcept {
    for (size_t i = lo; i < hi; ++i) {
        float s;
        if (tp == 4) {
            s = (tp_bf16_to_f32(srcs[0][i]) + tp_bf16_to_f32(srcs[1][i])) +
                (tp_bf16_to_f32(srcs[2][i]) + tp_bf16_to_f32(srcs[3][i]));
        } else {
            s = tp_bf16_to_f32(srcs[0][i]);
            for (int r = 1; r < tp; ++r) s += tp_bf16_to_f32(srcs[r][i]);
        }
        dst[i] = tp_f32_to_bf16_rne(s);
    }
}

#ifdef B70_TP_X86_SIMD
// 16 lanes per step: zero-extend 16 x u16 -> u32, << 16 = exact BF16 -> FP32; FP32 adds in the scalar order;
// RNE on the integer bits; NaN lanes -> 0x7FC0; VPMOVDW narrows (values < 2^16 after >> 16). Tail: scalar.
__attribute__((target("avx512f")))
inline void tp_reduce_bf16_avx512(uint16_t* __restrict__ dst, const uint16_t* const* __restrict__ srcs,
                                  int tp, size_t lo, size_t hi) noexcept {
    #define B70_BF16X16_LD(p) _mm512_castsi512_ps(_mm512_slli_epi32( \
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16))
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFF);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_qnan = _mm512_set1_epi32(TP_BF16_QNAN);
    size_t i = lo;
    for (; i + 16u <= hi; i += 16u) {
        __m512 s;
        if (tp == 4) {
            s = _mm512_add_ps(_mm512_add_ps(B70_BF16X16_LD(srcs[0] + i), B70_BF16X16_LD(srcs[1] + i)),
                              _mm512_add_ps(B70_BF16X16_LD(srcs[2] + i), B70_BF16X16_LD(srcs[3] + i)));
        } else {
            s = B70_BF16X16_LD(srcs[0] + i);
            for (int r = 1; r < tp; ++r) s = _mm512_add_ps(s, B70_BF16X16_LD(srcs[r] + i));
        }
        const __m512i u   = _mm512_castps_si512(s);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        __m512i rb = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, v_7fff), lsb), 16);
        rb = _mm512_mask_mov_epi32(rb, _mm512_cmp_ps_mask(s, s, _CMP_UNORD_Q), v_qnan);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(rb));
    }
    #undef B70_BF16X16_LD
    tp_reduce_bf16_scalar(dst, srcs, tp, i, hi);
}
#endif

// dst[lo, hi) = BF16(sum_r BF16 srcs[r][lo, hi)), bit-identical on every path.
inline void tp_reduce_bf16_slice(uint16_t* dst, const uint16_t* const* srcs, int tp, size_t lo, size_t hi) noexcept {
    if (hi <= lo || tp <= 0) return;
#ifdef B70_TP_X86_SIMD
    if (tp_simd_tier() >= 2 && hi - lo >= 16u) {
        tp_reduce_bf16_avx512(dst, srcs, tp, lo, hi);
        return;
    }
#endif
    tp_reduce_bf16_scalar(dst, srcs, tp, lo, hi);
}

// ---- Wave-8K direct GPU peer-read allreduce: host-safe contract (unit-tested in test_shared_cpu) ----
// B70_TP_P2P (default 1): on TP > 1 each rank's reduce kernel reads every rank's FP32 partial straight from card
// memory (peers' buffers imported into the reader's own per-card context by Level Zero IPC handle; never a shared
// multi-card SYCL context, which costs host RAM 1:1) and sums in the host reducer's exact order. B70_TP_P2P=0 keeps
// the host-RAM AVX-512F path and the BF16 wire exactly as before. Read once, at graph construction.
inline bool tp_p2p_env_enabled() { return env_flag("B70_TP_P2P", true); }

// The exact pairwise tree, shared by the device kernel (sycl::float4, lane by lane) and the host tests (float):
//   TP=2: p0 + p1;  TP=3: (p0 + p1) + p2;  TP=4: (p0 + p1) + (p2 + p3)
// = reduce_sum_f32_2 / reduce_sum_f32_4 / reduce_slice_exact's generic loop, so 0-ULP against the host path.
template <int TP, class T>
inline T tp_p2p_tree_sum(const T (&v)[TP]) noexcept {
    static_assert(TP >= 2 && TP <= TP_MAX_RANKS, "tp_p2p_tree_sum: TP must be 2..4");
    if constexpr (TP == 2) {
        return v[0] + v[1];
    } else if constexpr (TP == 3) {
        const T s01 = v[0] + v[1];
        return s01 + v[2];
    } else {
        const T s01 = v[0] + v[1];
        const T s23 = v[2] + v[3];
        return s01 + s23;
    }
}

// One rank's 1-barrier double buffer. cur() holds the rank's partial: every producer writes it, every consumer reads
// it. At an allreduce each rank waits for its producer, all ranks cross ONE barrier, then each rank's reduce kernel
// reads every rank's cur() and writes its OWN next(), and flip() makes next() current. After the flip peers may still
// be reading this rank's previous buffer, but only until the next barrier; the next writer of that buffer is the next
// reduce, launched after that barrier (which every rank reaches only after its queue drained its previous reduce).
// Rules that keep it race-free: never cache the cur() pointer across an allreduce, write only cur(), and every rank
// flips at every P2P allreduce (identical phases). reset() is safe once no reduce is in flight.
struct TpP2pDoubleBuffer {
    float* buf[2] = {nullptr, nullptr};
    uint32_t phase = 0u;

    void bind(float* base, size_t elems_per_phase) noexcept {
        buf[0] = base;
        buf[1] = base ? base + elems_per_phase : nullptr;
        phase = 0u;
    }
    bool bound() const noexcept { return buf[0] != nullptr && buf[1] != nullptr; }
    float* cur() const noexcept { return buf[phase & 1u]; }
    float* next() const noexcept { return buf[(phase & 1u) ^ 1u]; }
    void flip() noexcept { phase ^= 1u; }
    void reset() noexcept { phase = 0u; }
};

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

    void check_abort() const {
        if (aborted.load(std::memory_order_acquire))
            throw TPPeerAbortedError("TP: peer aborted during device wait");
    }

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

// ---- Wave-8K direct GPU peer-read reduce (grf_size<128>, sub-group 16, 4 elements per work item) ----
// dst[i] = tp_p2p_tree_sum<TP>({s0[i], .., s_{TP-1}[i]}) lane by lane on float4: the host reducer's order, adds only
// (built with -ffp-contract=off -fp-model=precise), so every rank's sum is bit-identical to reduce_slice_exact.
// s_k = rank k's partial as seen from this rank (its own buffer, or a peer's imported into this rank's context).
// One pointer per kernel argument (direct arguments: the driver makes each allocation resident per launch).
// Work item i < n4 sums float4 i; items n4 .. n4 + (count % 4) - 1 sum the scalar tail. All pointers 16-byte aligned.
inline sycl::float4 tp_p2p_load_bf16x4(const uint16_t* src, size_t i) noexcept {
    const sycl::ushort4 wire = reinterpret_cast<const sycl::ushort4*>(src)[i];
    return (wire.convert<uint32_t>() << 16).as<sycl::float4>();
}

inline sycl::ushort4 tp_p2p_pack_bf16x4(sycl::float4 v) noexcept {
    return sycl::ushort4{
        tp_f32_bits_to_bf16_rne(sycl::bit_cast<uint32_t>(v.x())),
        tp_f32_bits_to_bf16_rne(sycl::bit_cast<uint32_t>(v.y())),
        tp_f32_bits_to_bf16_rne(sycl::bit_cast<uint32_t>(v.z())),
        tp_f32_bits_to_bf16_rne(sycl::bit_cast<uint32_t>(v.w()))};
}

template <int TP, class Wire = float>
struct TpP2pReduceF32Kernel {
    const Wire* s0;
    const Wire* s1;
    const Wire* s2;
    const Wire* s3;
    float* dst;
    size_t n4;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <class Out>
    static Out load(const Wire* p, size_t i) {
        if constexpr (std::is_same_v<Wire, float>) {
            return reinterpret_cast<const Out*>(p)[i];
        } else if constexpr (std::is_same_v<Out, sycl::float4>) {
            return tp_p2p_load_bf16x4(p, i);
        } else {
            return tp_bf16_to_f32(p[i]);
        }
    }

    template <class Out>
    Out sum_at(size_t i) const {
        Out v[TP];
        v[0] = load<Out>(s0, i);
        v[1] = load<Out>(s1, i);
        if constexpr (TP >= 3) v[2] = load<Out>(s2, i);
        if constexpr (TP >= 4) v[3] = load<Out>(s3, i);
        return tp_p2p_tree_sum<TP>(v);
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n4) {
            reinterpret_cast<sycl::float4*>(dst)[i] = sum_at<sycl::float4>(i);
        } else {
            const size_t e = 4u * n4 + (i - n4);
            if (e < count) dst[e] = sum_at<float>(e);
        }
    }
};

inline constexpr size_t TP_P2P_REDUCE_WG = 256u;

// srcs[k] = rank k's partial as seen from the launching rank (k < tp); dst = the launching rank's own FP32 output.
template <class Wire>
inline sycl::event launch_tp_p2p_reduce(sycl::queue& q, int tp, const Wire* const* srcs, float* dst, size_t count) {
    static_assert(std::is_same_v<Wire, float> || std::is_same_v<Wire, uint16_t>);
    if (tp < 2 || tp > TP_MAX_RANKS) throw std::invalid_argument("launch_tp_p2p_reduce: tp must be 2..4");
    if (count == 0u) return sycl::event{};
    const size_t n4 = count / 4u;
    const size_t items = n4 + (count & 3u);
    const size_t glob = ((items + TP_P2P_REDUCE_WG - 1u) / TP_P2P_REDUCE_WG) * TP_P2P_REDUCE_WG;
    const sycl::nd_range<1> nr(glob, TP_P2P_REDUCE_WG);
    const Wire* s2 = (tp >= 3) ? srcs[2] : nullptr;
    const Wire* s3 = (tp >= 4) ? srcs[3] : nullptr;
    return q.submit([&](sycl::handler& h) {
        if (tp == 2) {
            h.parallel_for(nr, TpP2pReduceF32Kernel<2, Wire>{srcs[0], srcs[1], s2, s3, dst, n4, count});
        } else if (tp == 3) {
            h.parallel_for(nr, TpP2pReduceF32Kernel<3, Wire>{srcs[0], srcs[1], s2, s3, dst, n4, count});
        } else {
            h.parallel_for(nr, TpP2pReduceF32Kernel<4, Wire>{srcs[0], srcs[1], s2, s3, dst, n4, count});
        }
    });
}

inline sycl::event launch_tp_p2p_reduce_f32(sycl::queue& q, int tp, const float* const* srcs, float* dst, size_t count) {
    return launch_tp_p2p_reduce(q, tp, srcs, dst, count);
}

// System-scope release/acquire pairs publish payloads to peers. A fast peer can publish the next
// generation before its previous signal is read, including across uint32 wrap.
struct TpP2pGpuBarrier {
    static constexpr unsigned stride = 64 / sizeof(uint32_t);
    static constexpr unsigned timeout_slot = TP_MAX_RANKS * stride;
    // Own-device packing arrival count, on a separate cache line from peer signals
    // and the sticky timeout. The in-order queue gives each launch exclusive use.
    static constexpr unsigned pack_arrivals_slot = timeout_slot + stride;
    static constexpr size_t inbox_bytes = 4096;
    static_assert((pack_arrivals_slot + 1) * sizeof(uint32_t) <= inbox_bytes);
    // 262144 system-acquire polls took 40–67 ms on the two B70 driver stacks.
    // Keep a missing peer below the 5 s CCS job watchdog.
    static constexpr unsigned poll_limit = 18000000;
    using View = std::array<uint32_t*, TP_MAX_RANKS>;
    View boxes;
    uint32_t* own;
    int rank, world;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()() const {
        constexpr auto system = sycl::memory_scope::system;
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                      sycl::access::address_space::global_space>;
        Slot timeout(own[timeout_slot]);
        if (timeout.load(sycl::memory_order::relaxed)) return;
        sycl::atomic_fence(sycl::memory_order::release, system);
#pragma unroll
        for (int k = 0; k < TP_MAX_RANKS; ++k) {
            if (k < world) Slot(boxes[k][rank * stride]).store(seq, sycl::memory_order::release);
        }
        sycl::atomic_fence(sycl::memory_order::release, system);
        unsigned polls = 0;
        for (int k = 0; k < world; ++k) {
            Slot slot(own[k * stride]);
            while (static_cast<int32_t>(slot.load(sycl::memory_order::acquire) - seq) < 0) {
                if (++polls == poll_limit) {
                    timeout.store(seq, sycl::memory_order::relaxed);
                    return;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire, system);
    }
};

// The last packing group posts the signal. Earlier groups retire immediately:
// no group waits for another group on the same GPU to be scheduled.
struct TpP2pPackBf16GpuBarrier {
    TpP2pGpuBarrier mailbox;
    const float* src;
    uint16_t* packed;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t tid = it.get_global_linear_id();
        const size_t n4 = count / 4;
        for (size_t i = tid; i < n4; i += it.get_global_range(0)) {
            const auto v = reinterpret_cast<const sycl::float4*>(src)[i];
            reinterpret_cast<sycl::ushort4*>(packed)[i] = tp_p2p_pack_bf16x4(v);
        }
        if (tid < count % 4) {
            const size_t i = n4 * 4 + tid;
            packed[i] = tp_f32_to_bf16_rne(src[i]);
        }
        sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
        if (it.get_local_linear_id() != 0) return;
        const uint32_t groups = static_cast<uint32_t>(it.get_group_range(0));
        if (groups > 1) {
            // Each acq_rel RMW acquires all earlier groups' writes. The final
            // leader carries them into the mailbox's system-scope release.
            using Arrivals = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                              sycl::access::address_space::global_space>;
            Arrivals arrived(mailbox.own[TpP2pGpuBarrier::pack_arrivals_slot]);
            if (arrived.fetch_add(1u, sycl::memory_order::acq_rel) + 1u != groups) return;
            arrived.store(0u);
        }
        mailbox();
    }
};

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
        uint32_t next_t3 = 0;
        int64_t last_t3_ns[2]{};

        uint32_t publish_t3(int64_t value) noexcept {
            const uint32_t phase = next_t3++ & 1u;
            last_t3_ns[phase] = value;
            return phase;
        }
    };

    int tp = 1;
    int poll_us = 300;
    bool diag_on = false;
    bool eventless_memcpy = true;
    bool raw_l0_enabled = true;
    bool raw_l0_clsync = true;
    bool raw_l0_ready = false;
    size_t local_reduce_max = 2048u;
    std::vector<PageAlignedBuffer<float>> host_partials;
    std::vector<PageAlignedBuffer<float>> host_partials_alt;
    std::vector<PageAlignedBuffer<float>> host_sum_local;
    PageAlignedBuffer<float> host_sum;
    // Wave-8G BF16 decode wire: the same pageable page-aligned layout at 2 bytes per element (ping-pong partials
    // on the shared rank_ar_epoch, per-rank local sums, one partitioned sum), capped at TP_BF16_WIRE_MAX_ELEMS.
    std::vector<PageAlignedBuffer<uint16_t>> host_partials_bf16;
    std::vector<PageAlignedBuffer<uint16_t>> host_partials_bf16_alt;
    std::vector<PageAlignedBuffer<uint16_t>> host_sum_local_bf16;
    PageAlignedBuffer<uint16_t> host_sum_bf16;
    size_t bf16_cap = 0;
    std::array<uint32_t, TP_MAX_RANKS> rank_ar_epoch{};
    TPSyncBarrier barrier;
    TPWorkerPool pool;
    std::array<RankDiag, TP_MAX_RANKS> diag_ranks{};
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::array<const sycl::queue*, TP_MAX_RANKS> ccs_q_ptrs{};
    std::array<ze_command_list_handle_t, TP_MAX_RANKS> cl_ccs{};
    std::array<ze_event_pool_handle_t, TP_MAX_RANKS> l0_ev_pools{};
    std::array<ze_event_handle_t, TP_MAX_RANKS> l0_ev_d2h{};
    std::array<ze_event_handle_t, TP_MAX_RANKS> l0_ev_aux{};
#endif
    // Wave-8K direct GPU peer-read allreduce (init_p2p / allreduce_p2p_rank / release_p2p).
    bool p2p_ready = false;
    static constexpr size_t p2p_gpu_max_elems = 65536;
    bool p2p_gpu_barrier_enabled = false;
    bool p2p_gpu_ready = false;
    bool p2p_bf16_storage = false; // two packed phases following the mailbox in its IPC allocation
    std::array<uint32_t, TP_MAX_RANKS> p2p_gpu_seq{};
    static constexpr uint32_t kP2pGpuWarmCollectives = 256;
    std::array<std::array<uint32_t, TP_MAX_RANKS>, 4> p2p_gpu_warm_cnt{};
    // Each rank owns its readback until the workers join. A headless prefill can
    // leave a mailbox pending until the next output, snapshot or reset.
    std::array<bool, TP_MAX_RANKS> p2p_gpu_pending{};
    std::array<uint32_t, TP_MAX_RANKS> p2p_gpu_timeout{};
    std::array<TpP2pGpuBarrier::View, TP_MAX_RANKS> p2p_inbox{}; // [sender][owner], diagonal owns allocation
    size_t p2p_cap = 0;                                                    // FP32 elements per phase buffer
    std::array<std::array<float*, 2>, TP_MAX_RANKS> p2p_own{};             // [rank][phase], rank's own context
    std::array<std::array<std::array<const float*, 2>, TP_MAX_RANKS>, TP_MAX_RANKS> p2p_src{}; // [reader][owner][phase]
#if defined(B70_HAS_L0_BCS_INTEROP)
    std::array<std::array<void*, TP_MAX_RANKS>, TP_MAX_RANKS> p2p_import{}; // [reader][owner] opened in reader's context
    std::array<ze_ipc_mem_handle_t, TP_MAX_RANKS> p2p_export{};             // [owner] kept open until release_p2p() to avoid NEO IPC FD-reuse aliasing
    std::array<bool, TP_MAX_RANKS> p2p_export_valid{};
    std::array<ze_ipc_mem_handle_t, TP_MAX_RANKS> p2p_inbox_export{};
    std::array<bool, TP_MAX_RANKS> p2p_inbox_export_valid{};
    decltype(&zeMemFree) p2p_inbox_free = nullptr;
    std::array<ze_context_handle_t, TP_MAX_RANKS> p2p_native_ctx{};
    std::vector<sycl::queue> p2p_queues; // retain each queue and its context until all imports are closed
#endif

    ~TPAllReduce() {
        release_p2p();
        release_l0();
        if (diag_on && tp > 1) report_diag(stderr);
    }

    void release_l0() noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (raw_l0_ready) {
            const auto& api = L0FastApi::get();
            for (int r = 0; r < TP_MAX_RANKS; ++r) {
                if (l0_ev_d2h[r]) { api.ev_destroy(l0_ev_d2h[r]); l0_ev_d2h[r] = nullptr; }
                if (l0_ev_aux[r]) { api.ev_destroy(l0_ev_aux[r]); l0_ev_aux[r] = nullptr; }
                if (l0_ev_pools[r]) { api.pool_destroy(l0_ev_pools[r]); l0_ev_pools[r] = nullptr; }
                cl_ccs[r] = nullptr;
                ccs_q_ptrs[r] = nullptr;
            }
            raw_l0_ready = false;
        }
#endif
    }

    bool init_l0(const std::vector<DeviceContext>& devs) noexcept {
        release_l0();
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!raw_l0_enabled || tp <= 1 || static_cast<int>(devs.size()) < tp) return false;
        // Per-thread immediate command lists (mode 2) give each OS thread a distinct native handle; caching the
        // constructor thread's handle would synchronize the wrong command list on worker threads.
        if (env_int("UR_L0_USE_IMMEDIATE_COMMANDLISTS", 1) == 2 ||
            env_int("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", 1) == 2) {
            return false;
        }
        const auto& api = L0FastApi::get();
        if (!api.ok) return false;
        for (int r = 0; r < tp; ++r) {
            ze_command_list_handle_t cl = extract_l0_imm_cl(devs[r].q);
            if (!cl) { release_l0(); return false; }
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].dev);
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].ctx);
            ze_event_pool_desc_t pd{};
            pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            pd.count = 2;
            if (api.pool_create(ze_ctx, &pd, 1, &ze_dev, &l0_ev_pools[r]) != ZE_RESULT_SUCCESS || !l0_ev_pools[r]) {
                release_l0();
                return false;
            }
            ze_event_desc_t ed{};
            ed.stype  = ZE_STRUCTURE_TYPE_EVENT_DESC;
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.index  = 0;
            if (api.ev_create(l0_ev_pools[r], &ed, &l0_ev_d2h[r]) != ZE_RESULT_SUCCESS || !l0_ev_d2h[r]) {
                release_l0();
                return false;
            }
            ed.index  = 1;
            if (api.ev_create(l0_ev_pools[r], &ed, &l0_ev_aux[r]) != ZE_RESULT_SUCCESS || !l0_ev_aux[r]) {
                release_l0();
                return false;
            }
            cl_ccs[r] = cl;
            ccs_q_ptrs[r] = &devs[r].q;
        }
        raw_l0_ready = true;
        return true;
#else
        (void)devs;
        return false;
#endif
    }

    bool has_raw_l0() const noexcept { return raw_l0_ready && raw_l0_enabled; }

#if defined(B70_HAS_L0_BCS_INTEROP)
    void wait_event(const L0FastApi& api, ze_event_handle_t ev, int spin_us) const {
        api.spin_event(ev, spin_us, [this] { barrier.check_abort(); });
    }

    // A copy has already been submitted. A completion/reset failure must abort the
    // rank group instead of letting the caller resubmit against the same storage.
    void finish_d2h(const L0FastApi& api, int r, ze_event_handle_t ev) const {
        if (ev) {
            wait_event(api, ev, poll_us);
            api.check(api.ev_reset(ev), "D2H event reset");
        } else {
            for (;;) {
                const auto rc = api.cl_sync(cl_ccs[r], 1'000'000);
                if (rc != ZE_RESULT_NOT_READY) return api.check(rc, "D2H command list synchronize");
                barrier.check_abort();
            }
        }
    }
#endif

    inline bool raw_l0_d2h_sync(int r, void* host_dst, const void* dev_src, size_t bytes,
                                uint32_t* mailbox_timeout = nullptr) const {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!raw_l0_ready || !raw_l0_enabled || r < 0 || r >= tp || !cl_ccs[r]) return false;
        const auto& api = L0FastApi::get();
        auto ev = (raw_l0_clsync && api.cl_sync) ? nullptr : l0_ev_aux[r];
        // Keep both reads on the same immediate list. Only the last one signals.
        if (mailbox_timeout && api.append_copy(cl_ccs[r], mailbox_timeout,
                p2p_inbox[r][r] + TpP2pGpuBarrier::timeout_slot, sizeof(*mailbox_timeout),
                nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) return false;
        const auto rc = api.append_copy(cl_ccs[r], host_dst, dev_src, bytes, ev, 0, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            if (mailbox_timeout) api.check(rc, "D2H after mailbox status");
            return false;
        }
        finish_d2h(api, r, ev);
        return true;
#else
        (void)r; (void)host_dst; (void)dev_src; (void)bytes; (void)mailbox_timeout;
        return false;
#endif
    }

    inline bool raw_l0_h2d_async(int r, void* dev_dst, const void* host_src, size_t bytes) const noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!raw_l0_ready || !raw_l0_enabled || r < 0 || r >= tp || !cl_ccs[r]) return false;
        const auto& api = L0FastApi::get();
        return api.append_copy(cl_ccs[r], dev_dst, host_src, bytes, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
#else
        (void)r; (void)dev_dst; (void)host_src; (void)bytes;
        return false;
#endif
    }

    bool has_p2p() const noexcept { return p2p_ready; }

    void enqueue_p2p_timeout(int r, sycl::queue& q) {
        if (p2p_gpu_pending[r])
            q.memcpy(&p2p_gpu_timeout[r], p2p_inbox[r][r] + TpP2pGpuBarrier::timeout_slot, sizeof(uint32_t));
    }

    // Check before the existing rank barrier. A throw aborts that barrier and
    // run_parallel disables the mailbox after all workers have joined.
    void check_p2p_timeout(int r) {
        if (p2p_gpu_timeout[r]) throw std::runtime_error("tp_p2p_gpu_mailbox_timeout");
        p2p_gpu_pending[r] = false;
    }

    // Called after the reset drain, including when a headless chunk was abandoned.
    void reset_p2p_status() noexcept {
        for (uint32_t timeout : p2p_gpu_timeout)
            if (timeout) p2p_gpu_barrier_enabled = false;
        p2p_gpu_pending.fill(false);
        p2p_gpu_timeout.fill(0);
    }

    bool p2p_gpu_barrier_would_run(size_t count, const sycl::queue& q) const {
        return p2p_gpu_barrier_enabled && p2p_gpu_ready && !diag_on &&
               count <= p2p_gpu_max_elems && q.is_in_order();
    }

    bool p2p_bf16_would_run(size_t count, const sycl::queue& q) const {
        return p2p_bf16_storage && p2p_gpu_barrier_would_run(count, q);
    }

    uint16_t* p2p_bf16_phase(int reader, int owner, uint32_t phase) const noexcept {
        auto* data = reinterpret_cast<uint16_t*>(p2p_inbox[reader][owner] +
                                                 TpP2pGpuBarrier::inbox_bytes / sizeof(uint32_t));
        return data + phase * p2p_gpu_max_elems;
    }

#if defined(B70_HAS_L0_BCS_INTEROP)
    void release_gpu_inboxes() noexcept {
        const auto& api = L0FastApi::get();
        for (size_t r = 0; r < p2p_queues.size(); ++r) {
            auto ctx = p2p_native_ctx[r];
            for (size_t k = 0; k < p2p_queues.size(); ++k) {
                if (r != k && p2p_inbox[r][k]) {
                    api.close_ipc(ctx, p2p_inbox[r][k]);
                    p2p_inbox[r][k] = nullptr;
                }
            }
        }
        for (size_t k = 0; k < p2p_queues.size(); ++k) {
            auto ctx = p2p_native_ctx[k];
            if (p2p_inbox_export_valid[k]) api.put_ipc(ctx, p2p_inbox_export[k]);
            if (p2p_inbox[k][k]) p2p_inbox_free(ctx, p2p_inbox[k][k]);
            p2p_inbox_export_valid[k] = false;
            p2p_inbox[k][k] = nullptr;
        }
        p2p_gpu_ready = false;
        p2p_bf16_storage = false;
        p2p_gpu_seq.fill(0);
        for (auto& b : p2p_gpu_warm_cnt) b.fill(0);
        reset_p2p_status();
    }

    void init_gpu_inboxes(const std::vector<DeviceContext>& devs,
                          const std::array<ze_context_handle_t, TP_MAX_RANKS>& ctx,
                          const std::array<ze_device_handle_t, TP_MAX_RANKS>& dev) {
        const auto& api = L0FastApi::get();
        // The engine resolves Level Zero at runtime. Allocate a dedicated inbox BO
        // so exporting a 4 KiB page never exports an entire SYCL USM allocation pool.
        // Keep zeMemFree callable until the last inbox is released.
        static const ZeDynLoader lib;
        if (!lib) throw std::runtime_error("Level Zero loader unavailable");
        auto alloc = lib.symbol<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
        p2p_inbox_free = lib.symbol<decltype(&zeMemFree)>("zeMemFree");
        if (!alloc || !p2p_inbox_free || !api.put_ipc)
            throw std::runtime_error("Level Zero mailbox allocation/teardown unavailable");

        // A returned dma-buf FD may be reused across graph lifetimes. Read a
        // fresh owner tag through every import before allowing peer writes.
        static std::atomic<uint32_t> next_tag{1};
        const uint32_t first_tag = next_tag.fetch_add(TP_MAX_RANKS, std::memory_order_relaxed);
        for (int k = 0; k < tp; ++k) {
            const auto supports_system = [](const auto& scopes) {
                return std::find(scopes.begin(), scopes.end(), sycl::memory_scope::system) != scopes.end();
            };
            if (!devs[k].q.is_in_order() ||
                !supports_system(devs[k].dev.get_info<sycl::info::device::atomic_memory_scope_capabilities>()) ||
                !supports_system(devs[k].dev.get_info<sycl::info::device::atomic_fence_scope_capabilities>()))
                throw std::runtime_error("GPU barrier needs in-order queues and system-scope atomics/fences");
            ze_device_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            void* own = nullptr;
            const size_t bytes = TpP2pGpuBarrier::inbox_bytes +
                                 (p2p_bf16_storage ? 2 * p2p_gpu_max_elems * sizeof(uint16_t) : 0);
            api.check(alloc(ctx[k], &desc, bytes, 4096, dev[k], &own), "allocate P2P inbox");
            p2p_inbox[k][k] = static_cast<uint32_t*>(own);
            api.check(api.get_ipc(ctx[k], own, &p2p_inbox_export[k]), "export P2P inbox");
            p2p_inbox_export_valid[k] = true;
            for (int r = 0; r < tp; ++r) {
                if (r == k) continue;
                void* mapped = nullptr;
                api.check(api.open_ipc(ctx[r], dev[r], p2p_inbox_export[k], 0, &mapped), "import P2P inbox");
                p2p_inbox[r][k] = static_cast<uint32_t*>(mapped);
            }
            sycl::queue q = devs[k].q;
            const uint32_t tag = first_tag + k;
            q.memcpy(own, &tag, sizeof(tag));
            q.wait_and_throw();
        }
        for (int r = 0; r < tp; ++r) {
            sycl::queue q = devs[r].q;
            for (int k = 0; k < tp; ++k) {
                if (r == k) continue;
                uint32_t observed = 0;
                q.memcpy(&observed, p2p_inbox[r][k], sizeof(observed));
                q.wait_and_throw();
                if (observed != first_tag + k) throw std::runtime_error("P2P mailbox import tag mismatch");
            }
        }
        for (int r = 0; r < tp; ++r) {
            sycl::queue q = devs[r].q;
            q.memset(p2p_inbox[r][r], 0, TpP2pGpuBarrier::inbox_bytes);
            q.wait_and_throw();
        }
        p2p_gpu_ready = true;
    }
#endif

    // Drain all readers before unmapping, including after a partial initialization or aborted dispatch.
    void release_p2p() noexcept {
        p2p_gpu_barrier_enabled = false;
        p2p_bf16_storage = false;
#if defined(B70_HAS_L0_BCS_INTEROP)
        for (auto& q : p2p_queues) {
            try { q.wait_and_throw(); } catch (...) {}
        }
        if (p2p_gpu_ready) {
            for (size_t r = 0; r < p2p_queues.size(); ++r) {
                try {
                    uint32_t timeout = 0;
                    auto& q = p2p_queues[r];
                    q.memcpy(&timeout, p2p_inbox[r][r] + TpP2pGpuBarrier::timeout_slot, sizeof(timeout));
                    q.wait_and_throw();
                    if (timeout) std::fprintf(stderr, "[b70_engine] P2P GPU barrier timed out: rank=%zu seq=%u\n", r, timeout);
                } catch (...) {}
            }
        }
        release_gpu_inboxes();
        const auto& api = L0FastApi::get();
        for (int r = 0; r < TP_MAX_RANKS; ++r) {
            for (int k = 0; k < TP_MAX_RANKS; ++k) {
                void*& p = p2p_import[r][k];
                if (p && api.close_ipc && r < static_cast<int>(p2p_queues.size())) {
                    (void)api.close_ipc(p2p_native_ctx[r], p);
                }
                p = nullptr;
            }
        }
        // Do NOT call zeMemPutIpcHandle here: Intel NEO compute-runtime caches imported IPC mappings by
        // OS dma-buf FD integer without evicting on zeMemCloseIpcHandle / zeMemPutIpcHandle; closing the
        // exported FD causes subsequent zeMemGetIpcHandle calls in the same process to recycle the FD
        // number and silently alias a stale/freed peer BO! Holding <= 4 FDs for process lifetime is safe.
        for (int k = 0; k < TP_MAX_RANKS; ++k) {
            p2p_export_valid[k] = false;
            p2p_export[k] = ze_ipc_mem_handle_t{};
        }
        p2p_queues.clear();
#endif
        p2p_ready = false;
        p2p_cap = 0;
        for (auto& o : p2p_own) o = {nullptr, nullptr};
        for (auto& row : p2p_src) for (auto& s : row) s = {nullptr, nullptr};
    }

    // Map every rank's two-phase partial buffer (bufs[k] = [2 * cap] FP32 in card k's own context, phase 1 at
    // bufs[k] + cap) into every other rank's context: zeMemGetAddressRange finds the Level Zero allocation that holds
    // it (the SYCL USM pool may sub-allocate), zeMemGetIpcHandle exports that allocation, zeMemOpenIpcHandle maps it
    // in the reader's context, and the buffer's offset inside the allocation is re-applied. Needs tp 2..4,
    // zeDeviceCanAccessPeer for every ordered pair and 16-byte aligned buffers. On any failure nothing stays mapped,
    // has_p2p() stays false and `why` names the failure; callers keep the host path.
    // Host RAM (measured 2026-12-06, cards 0-3): the xe dma-buf export holds host pages 1:1 with each EXPORTED
    // allocation (/proc/meminfo GPUActive +64 MiB at TP=2 and +128 MiB at TP=4 for 32 MiB per card; +16 MiB at TP=2
    // for 8 MiB per card), independent of the number of importers and held for the process lifetime. The exported
    // buffer itself stays in VRAM (local passes over it run at the never-exported control's speed). A shared
    // multi-card SYCL context would instead cost host RAM 1:1 for every card byte (the whole model).
    bool init_p2p(const std::vector<DeviceContext>& devs, const std::array<float*, TP_MAX_RANKS>& bufs, size_t cap,
                  std::string* why = nullptr, bool enable_bf16_storage = false) {
        release_p2p();
        auto fail = [&](const std::string& msg) {
            release_p2p();
            if (why) *why = msg;
            return false;
        };
        if (tp < 2 || tp > TP_MAX_RANKS) return fail("tp=" + std::to_string(tp) + " (needs 2..4)");
        if (static_cast<int>(devs.size()) < tp || cap < 4u) return fail("need four floats per partial buffer");
#if defined(B70_HAS_L0_BCS_INTEROP)
        const auto& api = L0FastApi::get();
        if (!api.ipc_ok) return fail("Level Zero peer/IPC entry points not found");
        // Keep async readback storage alive through release_p2p on a failed submission.
        std::array<float, TP_MAX_RANKS> observed{};
        float got4[4]{};
        try {
            std::array<ze_context_handle_t, TP_MAX_RANKS> zc{};
            std::array<ze_device_handle_t, TP_MAX_RANKS> zd{};
            for (int r = 0; r < tp; ++r) {
                if (devs[r].dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return fail("not a Level Zero device");
                if (!bufs[r]) return fail("rank " + std::to_string(r) + " has no partial buffer");
                zc[r] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].ctx);
                zd[r] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].dev);
                p2p_queues.push_back(devs[r].q);
                p2p_native_ctx[r] = zc[r];
            }
            for (int r = 0; r < tp; ++r) {
                for (int k = 0; k < tp; ++k) {
                    if (r == k) continue;
                    ze_bool_t can = 0;
                    if (api.can_peer(zd[r], zd[k], &can) != ZE_RESULT_SUCCESS || !can)
                        return fail("card " + std::to_string(devs[r].card_idx) + " cannot access card " +
                                    std::to_string(devs[k].card_idx));
                }
            }
            const size_t need = 2u * cap * sizeof(float);
            for (int k = 0; k < tp; ++k) {
                void* base = nullptr;
                size_t size = 0;
                if (api.addr_range(zc[k], bufs[k], &base, &size) != ZE_RESULT_SUCCESS || !base)
                    return fail("zeMemGetAddressRange failed on card " + std::to_string(devs[k].card_idx));
                const uintptr_t b = reinterpret_cast<uintptr_t>(base);
                const uintptr_t p = reinterpret_cast<uintptr_t>(bufs[k]);
                if (p < b || (p - b) > size || size - (p - b) < need)
                    return fail("partial buffer outside its allocation on card " + std::to_string(devs[k].card_idx));
                const size_t off = static_cast<size_t>(p - b);
                // Keep exported IPC handle alive until release_p2p(): calling zeMemPutIpcHandle inside this loop
                // closes the dma-buf FD immediately so the next rank's zeMemGetIpcHandle recycles the same FD number,
                // which triggers a stale FD-keyed cache hit in Intel NEO zeMemOpenIpcHandle (aliasing card 0's buffer!).
                ze_ipc_mem_handle_t h{};
                if (api.get_ipc(zc[k], base, &h) != ZE_RESULT_SUCCESS)
                    return fail("zeMemGetIpcHandle failed on card " + std::to_string(devs[k].card_idx));
                p2p_export[k] = h;
                p2p_export_valid[k] = true;
                p2p_own[k] = {bufs[k], bufs[k] + cap};
                for (int r = 0; r < tp; ++r) {
                    if (r == k) {
                        p2p_src[r][k] = {bufs[k], bufs[k] + cap};
                        continue;
                    }
                    void* mapped = nullptr;
                    if (api.open_ipc(zc[r], zd[r], h, 0, &mapped) != ZE_RESULT_SUCCESS || !mapped) {
                        return fail("zeMemOpenIpcHandle failed: card " + std::to_string(devs[r].card_idx) + " <- card " +
                                    std::to_string(devs[k].card_idx));
                    }
                    p2p_import[r][k] = mapped;
                    const float* peer = reinterpret_cast<const float*>(static_cast<const uint8_t*>(mapped) + off);
                    if (peer == bufs[r]) {
                        return fail("zeMemOpenIpcHandle aliased local buffer on card " + std::to_string(devs[r].card_idx));
                    }
                    p2p_src[r][k] = {peer, peer + cap};
                }
            }
            for (int r = 0; r < tp; ++r) {
                for (int ph = 0; ph < 2; ++ph) {
                    if ((reinterpret_cast<uintptr_t>(p2p_own[r][ph]) & 15u) != 0u) return fail("unaligned partial buffer");
                    for (int k = 0; k < tp; ++k) {
                        if ((reinterpret_cast<uintptr_t>(p2p_src[r][k][ph]) & 15u) != 0u)
                            return fail("unaligned peer mapping");
                    }
                }
            }
            // Check each mapping as well as the GPU reducer. A permutation of
            // owners preserves the sum but sends gathers to the wrong rank.
            const auto rank_tag = [](int rank) { return static_cast<float>(1u << rank); };
            float want_tag = 0.0f;
            for (int r = 0; r < tp; ++r) {
                const float tag = rank_tag(r);
                want_tag += tag;
                float init4[4] = {tag, tag, tag, tag};
                sycl::queue q_copy = devs[r].q;
                q_copy.memcpy(p2p_own[r][0], init4, sizeof(init4));
                q_copy.wait_and_throw();
            }
            for (int r = 0; r < tp; ++r) {
                const float* srcs[TP_MAX_RANKS]{};
                for (int k = 0; k < tp; ++k) srcs[k] = p2p_src[r][k][0];
                sycl::queue q_copy = devs[r].q;
                (void)launch_tp_p2p_reduce_f32(q_copy, tp, srcs, p2p_own[r][1], 4u);
            }
            for (int r = 0; r < tp; ++r) {
                sycl::queue q_copy = devs[r].q;
                q_copy.wait_and_throw();
                for (int k = 0; k < tp; ++k)
                    q_copy.memcpy(&observed[k], p2p_src[r][k][0], sizeof(float));
                q_copy.memcpy(got4, p2p_own[r][1], sizeof(got4));
                q_copy.wait_and_throw();
                for (int k = 0; k < tp; ++k) {
                    if (observed[k] != rank_tag(k))
                        return fail("P2P import tag mismatch: reader " + std::to_string(r) +
                                    " owner " + std::to_string(k));
                }
                for (int l = 0; l < 4; ++l) {
                    if (got4[l] != want_tag) {
                        return fail("P2P hardware self-test mismatch on card " + std::to_string(devs[r].card_idx) +
                                    " (got=" + std::to_string(got4[l]) + ", want=" + std::to_string(want_tag) + ")");
                    }
                }
            }
            const char* mode = std::getenv("B70_TP_P2P_GPU_BARRIER");
            p2p_gpu_barrier_enabled = !mode || !*mode || std::strcmp(mode, "auto") == 0 ||
                                      std::strcmp(mode, "1") == 0;
            if (p2p_gpu_barrier_enabled && !diag_on) {
                try {
                    const char* wire = std::getenv("B70_TP_P2P_BF16");
                    p2p_bf16_storage = enable_bf16_storage && (tp == 2 || tp == 4) &&
                                       (!wire || !*wire || std::strcmp(wire, "auto") == 0 ||
                                        std::strcmp(wire, "1") == 0);
                    init_gpu_inboxes(devs, zc, zd);
                } catch (const std::exception& e) {
                    release_gpu_inboxes();
                    std::fprintf(stderr, "[b70_engine] TP=%d P2P mailbox unavailable (%s)\n", tp, e.what());
                }
            }
        } catch (const std::exception& e) {
            return fail(std::string("exception: ") + e.what());
        }
        p2p_cap = cap;
        p2p_ready = true;
        std::fprintf(stderr, "[b70_engine] TP=%d P2P %s\n", tp, p2p_gpu_ready ? "gpu-barrier" : "host-barrier");
        return true;
#else
        (void)bufs; (void)enable_bf16_storage;
        return fail("built without Level Zero interop");
#endif
    }

    // One rank's side of the direct peer-read allreduce; all `tp` ranks call it together inside run_parallel(), each
    // with the same in_phase (the ranks' TpP2pDoubleBuffer phase). The partial is p2p_own[r][in_phase]; the sum lands
    // in p2p_own[r][in_phase ^ 1], which is returned (the caller then flips its phase).
    // Each rank runs its own overlap callback before queuing its mailbox. The GPU mailbox does not
    // synchronize CPU callbacks across ranks. Host consumers of shared callback results need a CPU barrier. On in-order
    // queues the mailbox also orders the previous phase's peer reads before its buffer can be overwritten.
    // Large collectives and diagnostic measurements retain the host rendezvous.
    template <class PreWaitFn, class ReduceFn>
    float* allreduce_p2p_rank_custom(
        int r,
        sycl::queue& q,
        uint32_t in_phase,
        size_t count,
        PreWaitFn&& while_inflight,
        ReduceFn&& reduce_fn,
        sycl::event* out_mark = nullptr,
        sycl::event* out_reduce = nullptr,
        int diag_tag = DIAG_OTHER,
        bool allow_bf16 = false
    ) {
        if (!p2p_ready || r < 0 || r >= tp || count > p2p_cap)
            throw std::logic_error("TPAllReduce: P2P allreduce called outside its contract");
        while_inflight();
        const uint32_t ph = in_phase & 1u;
        const bool diag = diag_on;
        const bool use_gpu_bar = p2p_gpu_barrier_would_run(count, q);
        const float* srcs[TP_MAX_RANKS]{};
        for (int k = 0; k < tp; ++k) srcs[k] = p2p_src[r][k][ph];
        float* dst = p2p_own[r][ph ^ 1u];
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()
            ).count();
        };
        const int64_t t0 = diag ? clk_ns() : 0;
        bool waited = false;
        if (out_mark) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            const bool discard = q.has_property<sycl::ext::oneapi::property::queue::discard_events>();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
            if (discard) throw std::invalid_argument("TPAllReduce(p2p): requested events on a discard_events queue");
            *out_mark = q.ext_oneapi_submit_barrier();
            if (!use_gpu_bar) {
                sync_event_bounded(*out_mark, poll_us);
                waited = true;
            }
        }
        if (use_gpu_bar) {
            // Later layers, wider prefills and verify can each lazily load another kernel bundle.
            // Rendezvous on the host while each bucket warms so serialized multi-card zeModuleCreate
            // doesn't consume the GPU mailbox watchdog budget.
            const size_t warm_bkt = ::b70::verify_mode_on()
                ? 3u
                : (count <= 8192u ? 0u : (count <= 32768u ? 1u : 2u));
            if (p2p_gpu_warm_cnt[warm_bkt][r] < kP2pGpuWarmCollectives) {
                q.wait_and_throw();
                barrier.arrive("TPAllReduce(p2p): peer aborted during first GPU barrier warmup");
                ++p2p_gpu_warm_cnt[warm_bkt][r];
            }
            // Zero is the clear value of the sticky timeout word. UINT32_MAX
            // -> 1 is still a forward step in the signed-delta mailbox protocol.
            if (p2p_gpu_seq[r] == UINT32_MAX) p2p_gpu_seq[r] = 0;
            const uint32_t seq = ++p2p_gpu_seq[r];
            p2p_gpu_pending[r] = true;
            const TpP2pGpuBarrier mailbox{p2p_inbox[r], p2p_inbox[r][r], r, tp, seq};
            if constexpr (std::is_invocable_v<ReduceFn&, const uint16_t* const*, float*>) {
                if (allow_bf16 && p2p_bf16_storage) {
                    const uint16_t* peers[TP_MAX_RANKS]{};
                    for (int k = 0; k < tp; ++k) peers[k] = p2p_bf16_phase(r, k, ph);
                    // At most 16 groups, one float4 per work item at 16K elements.
                    const size_t groups = std::clamp((count + 1023u) / 1024u, size_t{1}, size_t{16});
                    q.parallel_for(sycl::nd_range<1>(groups * TP_P2P_REDUCE_WG, TP_P2P_REDUCE_WG),
                                   TpP2pPackBf16GpuBarrier{mailbox, srcs[r], p2p_bf16_phase(r, r, ph), count});
                    sycl::event ev_red = reduce_fn(peers, dst);
                    if (out_reduce) *out_reduce = std::move(ev_red);
                    return dst;
                }
            }
            q.single_task(mailbox);
            sycl::event ev_red = reduce_fn(srcs, dst);
            if (out_reduce) *out_reduce = std::move(ev_red);
            return dst;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!waited && raw_l0_ready && raw_l0_enabled && &q == ccs_q_ptrs[r] && cl_ccs[r]) {
            const auto& api = L0FastApi::get();
            const bool clsync = raw_l0_clsync && api.cl_sync;
            ze_event_handle_t ev = clsync ? nullptr : l0_ev_d2h[r];
            if (clsync || (ev && api.append_bar(cl_ccs[r], ev, 0, nullptr) == ZE_RESULT_SUCCESS)) {
                finish_d2h(api, r, ev);
                waited = true;
            }
        }
#endif
        if (!waited) q.wait_and_throw();
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? diag_ranks[r].publish_t3(t3) : 0u;

        barrier.arrive("TPAllReduce(p2p): peer aborted before the peer-read reduce");
        const int64_t t4 = diag ? clk_ns() : 0;
        const int64_t skew_ns_sample = (diag && r == 0) ? t3_skew_ns(stamp) : 0;

        sycl::event ev_red = reduce_fn(srcs, dst);
        if (out_reduce) *out_reduce = std::move(ev_red);
        if (diag) {
            const int64_t t5 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += count * sizeof(float);
            bk.d2h_wait_ns  += static_cast<double>(t3 - t0);  // producer wait
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns    += static_cast<double>(t5 - t4);  // reduce launch (the kernel itself is asynchronous)
            bk.total_ns     += static_cast<double>(t5 - t0);
        }
        return dst;
    }

    template <class PreWaitFn>
    float* allreduce_p2p_rank(
        int r,
        sycl::queue& q,
        uint32_t in_phase,
        size_t count,
        PreWaitFn&& while_inflight,
        sycl::event* out_mark = nullptr,
        sycl::event* out_reduce = nullptr,
        int diag_tag = DIAG_OTHER,
        bool allow_bf16 = false
    ) {
        return allreduce_p2p_rank_custom(
            r, q, in_phase, count, std::forward<PreWaitFn>(while_inflight),
            [&](const auto* const* srcs, float* dst) {
                return launch_tp_p2p_reduce(q, tp, srcs, dst, count);
            },
            out_mark, out_reduce, diag_tag, allow_bf16);
    }

    int64_t t3_skew_ns(uint32_t phase) const noexcept {
        int64_t lo = diag_ranks[0].last_t3_ns[phase];
        int64_t hi = lo;
        for (int k = 1; k < tp; ++k) {
            const auto t = diag_ranks[k].last_t3_ns[phase];
            lo = std::min(lo, t);
            hi = std::max(hi, t);
        }
        return hi - lo;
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
        release_p2p();
        release_l0();
        tp = tp_world;
        poll_us = env_int("B70_TP_POLL_US", 300);
        diag_on = env_flag("B70_TP_DIAG", false);
        eventless_memcpy = env_flag("B70_TP_EVENTLESS", true);
        raw_l0_enabled = env_flag("B70_TP_RAW_L0", true);
        raw_l0_clsync = env_flag("B70_TP_L0_CLSYNC", true);
        const int def_local_max = (tp >= 4) ? 2048 : 4096;
        local_reduce_max = static_cast<size_t>(std::max(0, env_int("B70_TP_LOCAL_MAX", def_local_max)));
        reset_diag();
        host_partials.resize(tp);
        host_partials_alt.resize(tp);
        host_sum_local.resize(tp);
        rank_ar_epoch.fill(0u);
        const size_t local_cap = std::min(max_elems, std::max(local_reduce_max, TP_LOCAL_REDUCE_MAX));
        for (int r = 0; r < tp; ++r) {
            host_partials[r].resize(max_elems);
            host_partials_alt[r].resize(max_elems);
            host_sum_local[r].resize(local_cap);
        }
        host_sum.resize(max_elems);
        bf16_cap = std::min(max_elems, TP_BF16_WIRE_MAX_ELEMS);
        host_partials_bf16.resize(tp);
        host_partials_bf16_alt.resize(tp);
        host_sum_local_bf16.resize(tp);
        for (int r = 0; r < tp; ++r) {
            host_partials_bf16[r].resize(bf16_cap);
            host_partials_bf16_alt[r].resize(bf16_cap);
            host_sum_local_bf16[r].resize(std::min(bf16_cap, local_cap));
        }
        host_sum_bf16.resize(bf16_cap);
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
        try {
            pool.run_all(tp, std::forward<F>(fn_by_rank), &barrier);
        } catch (...) {
            // Workers have joined. A failed submission may have advanced only
            // some sequences. Use the host rendezvous until the next P2P init.
            p2p_gpu_barrier_enabled = false;
            throw;
        }
    }

    inline std::vector<PageAlignedBuffer<float>>& partials_for_phase(uint32_t phase) noexcept {
        return (phase & 1u) ? host_partials_alt : host_partials;
    }

    inline void reduce_slice_exact(float* dst, size_t off, size_t seg, uint32_t phase = 0u) noexcept {
        auto& hp = partials_for_phase(phase);
        if (tp == 2) {
            reduce_sum_f32_2(dst + off,
                             hp[0].data() + off,
                             hp[1].data() + off, seg);
        } else if (tp == 4) {
            reduce_sum_f32_4(dst + off,
                             hp[0].data() + off,
                             hp[1].data() + off,
                             hp[2].data() + off,
                             hp[3].data() + off, seg);
        } else {
            for (size_t i = off; i < off + seg; ++i) {
                float s = hp[0][i] + hp[1][i];
                for (int k = 2; k < tp; ++k) s += hp[k][i];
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

        // Ping-pong double-buffered host_partials[phase&1]: guarantees 1-barrier local_reduce_max
        // is 100% race-free even under heavy OS preemption (no rank can reuse phase k until all
        // peers have crossed phase k+1's barrier after completing their phase-k reads!).
        const uint32_t ar_phase = rank_ar_epoch[r]++;
        auto& hp = partials_for_phase(ar_phase);

        const bool diag = diag_on;
        const size_t bytes = count * sizeof(float);
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()
            ).count();
        };
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!out_d2h && !out_h2d && raw_l0_ready && raw_l0_enabled &&
            &q == ccs_q_ptrs[r] && cl_ccs[r] && l0_ev_d2h[r]) {
            // Raw Level Zero immediate-CL fast path: zero SYCL event alloc/free, zero UR lock!
            // Uses zeCommandListHostSynchronize (skips event writeback + reset, -1.1 to -1.8 us/AR)
            // when available, falling back to reusable host-visible ze_event_handle_t spin.
            const auto& api = L0FastApi::get();
            auto ev = (raw_l0_clsync && api.cl_sync) ? nullptr : l0_ev_d2h[r];
            const int64_t t0 = diag ? clk_ns() : 0;
            const ze_result_t rc_d2h = api.append_copy(
                cl_ccs[r], hp[r].data(), buf_dev, bytes,
                ev, 0, nullptr);
            if (rc_d2h == ZE_RESULT_SUCCESS) {
                const int64_t t1 = diag ? clk_ns() : 0;
                finish_d2h(api, r, ev);
                const int64_t t3 = diag ? clk_ns() : 0;
                const uint32_t stamp = diag ? diag_ranks[r].publish_t3(t3) : 0u;
                barrier.arrive("TPAllReduce: peer aborted before host reduce");
                const int64_t t4 = diag ? clk_ns() : 0;
                const int64_t skew_ns_sample = (diag && r == 0) ? t3_skew_ns(stamp) : 0;
                const float* src_sum = nullptr;
                if (count <= local_reduce_max && count <= host_sum_local[r].count) {
                    float* dst = host_sum_local[r].data();
                    reduce_slice_exact(dst, 0u, count, ar_phase);
                    src_sum = dst;
                } else {
                    size_t lo = 0, hi = 0;
                    tp_partition_range_64(count, r, tp, lo, hi);
                    if (hi > lo) reduce_slice_exact(host_sum.data(), lo, hi - lo, ar_phase);
                    barrier.arrive("TPAllReduce: peer aborted during partitioned host reduce");
                    src_sum = host_sum.data();
                }
                const int64_t t5 = diag ? clk_ns() : 0;
                if (api.append_copy(cl_ccs[r], buf_dev, src_sum, bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    sycl::ext::oneapi::experimental::memcpy(q, buf_dev, src_sum, bytes);
                }
                if (diag) {
                    const int64_t t6 = clk_ns();
                    const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
                    const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
                    auto& bk = diag_ranks[r].b[bi];
                    bk.calls++;
                    bk.total_bytes += bytes;
                    bk.d2h_enq_ns   += static_cast<double>(t1 - t0);
                    bk.d2h_wait_ns  += static_cast<double>(t3 - t1);
                    bk.bar1_wait_ns += static_cast<double>(t4 - t3);
                    if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
                    bk.reduce_ns    += static_cast<double>(t5 - t4);
                    bk.h2d_enq_ns   += static_cast<double>(t6 - t5);
                    bk.total_ns     += static_cast<double>(t6 - t0);
                }
                return;
            }
        }
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        const bool discard = q.has_property<sycl::ext::oneapi::property::queue::discard_events>();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        if (discard && (out_d2h || out_h2d))
            throw std::invalid_argument("TPAllReduce: requested events on a discard_events queue");
        const bool eventless = discard || (!diag && !out_d2h && eventless_memcpy);
        const int64_t t0 = diag ? clk_ns() : 0;
        std::optional<sycl::event> ev_d2h;
        if (eventless) {
            sycl::ext::oneapi::experimental::memcpy(q, hp[r].data(), buf_dev, bytes);
        } else {
            ev_d2h.emplace(q.memcpy(hp[r].data(), buf_dev, bytes));
            if (out_d2h) *out_d2h = *ev_d2h;
        }
        const int64_t t1 = diag ? clk_ns() : 0;
        if (eventless) q.wait_and_throw();
        else sync_event_bounded(*ev_d2h, poll_us);
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? diag_ranks[r].publish_t3(t3) : 0u;

        barrier.arrive("TPAllReduce: peer aborted before host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;

        const int64_t skew_ns_sample = (diag && r == 0) ? t3_skew_ns(stamp) : 0;

        const float* src_sum = nullptr;
        if (count <= local_reduce_max && count <= host_sum_local[r].count) {
            float* dst = host_sum_local[r].data();
            reduce_slice_exact(dst, 0u, count, ar_phase);
            src_sum = dst;
        } else {
            size_t lo = 0, hi = 0;
            tp_partition_range_64(count, r, tp, lo, hi);
            if (hi > lo) reduce_slice_exact(host_sum.data(), lo, hi - lo, ar_phase);
            barrier.arrive("TPAllReduce: peer aborted during partitioned host reduce");
            src_sum = host_sum.data();
        }
        const int64_t t5 = diag ? clk_ns() : 0;

        if (eventless && !out_h2d) {
            sycl::ext::oneapi::experimental::memcpy(q, buf_dev, src_sum, bytes);
        } else {
            sycl::event ev_h2d = q.memcpy(buf_dev, src_sum, bytes);
            if (out_h2d) *out_h2d = ev_h2d;
        }
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += bytes;
            bk.d2h_enq_ns  += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns += static_cast<double>(t3 - t1);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns   += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns  += static_cast<double>(t6 - t5);
            bk.total_ns    += static_cast<double>(t6 - t0);
        }
    }

    // Wave-8G BF16 decode wire (lossy: balanced / speed only, the caller never selects it in lossless). The protocol
    // of sum_overwrite_rank_overlap on BF16 bits: `while_d2h_inflight()` first, D2H of count * 2 bytes through the
    // raw Level Zero immediate list cl_ccs[r] (or SYCL), barrier, tp_reduce_bf16_slice (1-barrier local reduce up to
    // local_reduce_max, else partitioned + 2nd barrier), H2D of count * 2 bytes. ZERO sycl::malloc_host / mlock /
    // P2P: ordinary pageable page-aligned buffers. dev_bf16 is overwritten in place with the BF16 sum.
    template <class PreWaitFn>
    void allreduce_sum_bf16_rank(
        int r,
        sycl::queue& q,
        uint16_t* dev_bf16,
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
        if (count > bf16_cap || count > host_partials_bf16[r].count)
            throw std::length_error("TPAllReduce: BF16 wire count exceeds its host buffers");
        while_d2h_inflight();

        const uint32_t ar_phase = rank_ar_epoch[r]++;
        auto& hp = (ar_phase & 1u) ? host_partials_bf16_alt : host_partials_bf16;
        const bool diag = diag_on;
        const size_t bytes = count * sizeof(uint16_t);
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()
            ).count();
        };
        const int64_t t0 = diag ? clk_ns() : 0;

        // 1. D2H of this rank's BF16 partial.
        bool raw = false;
        int64_t t1 = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        const L0FastApi* api = nullptr;
        if (!out_d2h && !out_h2d && raw_l0_ready && raw_l0_enabled &&
            &q == ccs_q_ptrs[r] && cl_ccs[r] && l0_ev_d2h[r]) {
            api = &L0FastApi::get();
            auto ev = (raw_l0_clsync && api->cl_sync) ? nullptr : l0_ev_d2h[r];
            if (api->append_copy(cl_ccs[r], hp[r].data(), dev_bf16, bytes, ev, 0, nullptr) == ZE_RESULT_SUCCESS) {
                t1 = diag ? clk_ns() : 0;
                finish_d2h(*api, r, ev);
                raw = true;
            }
        }
#endif
        bool eventless = true;
        if (!raw) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            const bool discard = q.has_property<sycl::ext::oneapi::property::queue::discard_events>();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
            if (discard && (out_d2h || out_h2d))
                throw std::invalid_argument("TPAllReduce: requested events on a discard_events queue");
            eventless = discard || (!diag && !out_d2h && eventless_memcpy);
            if (eventless) {
                sycl::ext::oneapi::experimental::memcpy(q, hp[r].data(), dev_bf16, bytes);
                t1 = diag ? clk_ns() : 0;
                q.wait_and_throw();
            } else {
                sycl::event ev_d2h = q.memcpy(hp[r].data(), dev_bf16, bytes);
                if (out_d2h) *out_d2h = ev_d2h;
                t1 = diag ? clk_ns() : 0;
                sync_event_bounded(ev_d2h, poll_us);
            }
        }
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? diag_ranks[r].publish_t3(t3) : 0u;

        // 2. Host reduce: FP32 sums of the BF16 partials in the fixed rank order, RNE back to BF16.
        barrier.arrive("TPAllReduce(bf16): peer aborted before host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;
        const int64_t skew_ns_sample = (diag && r == 0) ? t3_skew_ns(stamp) : 0;
        const uint16_t* srcs[TP_MAX_RANKS]{};
        for (int k = 0; k < tp; ++k) srcs[k] = hp[k].data();
        const uint16_t* src_sum = nullptr;
        if (count <= local_reduce_max && count <= host_sum_local_bf16[r].count) {
            uint16_t* dst = host_sum_local_bf16[r].data();
            tp_reduce_bf16_slice(dst, srcs, tp, 0u, count);
            src_sum = dst;
        } else {
            size_t lo = 0, hi = 0;
            tp_partition_range_64(count, r, tp, lo, hi);
            if (hi > lo) tp_reduce_bf16_slice(host_sum_bf16.data(), srcs, tp, lo, hi);
            barrier.arrive("TPAllReduce(bf16): peer aborted during partitioned host reduce");
            src_sum = host_sum_bf16.data();
        }
        const int64_t t5 = diag ? clk_ns() : 0;

        // 3. H2D of the BF16 sum (same queue / immediate list, so it is ordered before the caller's unpack).
        bool h2d_done = false;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (raw) {
            if (api->append_copy(cl_ccs[r], dev_bf16, src_sum, bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                sycl::ext::oneapi::experimental::memcpy(q, dev_bf16, src_sum, bytes);
            }
            h2d_done = true;
        }
#endif
        if (!h2d_done) {
            if (eventless && !out_h2d) {
                sycl::ext::oneapi::experimental::memcpy(q, dev_bf16, src_sum, bytes);
            } else {
                sycl::event ev_h2d = q.memcpy(dev_bf16, src_sum, bytes);
                if (out_h2d) *out_h2d = ev_h2d;
            }
        }
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += bytes;
            bk.d2h_enq_ns   += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns  += static_cast<double>(t3 - t1);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns    += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns   += static_cast<double>(t6 - t5);
            bk.total_ns     += static_cast<double>(t6 - t0);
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

#if defined(B70_HAS_L0_BCS_INTEROP)
// Zero-Extra-Thread Raw Level Zero Hardware-BCS Pipeline Resources (S-Stage Depth-Lookahead Prefill).
// Runs directly on the existing `tp` CCX-pinned TPWorkerPool threads (ZERO CPU oversubscription!)
// using dedicated per-rank hardware BCS immediate command lists (`cl_bcs[r]`) + reusable host-visible
// Level Zero events (`ev_comp`, `ev_ar`, `ev_d2h`) — ZERO SYCL event alloc/free, ZERO UR lock contention!
// Strictly ordinary 4096B pageable host RAM + documented Level Zero C API (ZERO pinned host / ZERO P2P).
struct TPBcsPipe {
    static constexpr int MAX_SLOTS = 16;

    int tp = 1;
    bool initialized = false;
    std::array<ze_command_list_handle_t, TP_MAX_RANKS> cl_ccs{}; // borrowed from devs[r].q
    std::array<ze_command_list_handle_t, TP_MAX_RANKS> cl_bcs{}; // owned hardware BCS imm CL
    std::array<ze_event_pool_handle_t,   TP_MAX_RANKS> ev_pool{};
    std::array<std::array<ze_event_handle_t, MAX_SLOTS>, TP_MAX_RANKS> ev_comp{};
    std::array<std::array<ze_event_handle_t, MAX_SLOTS>, TP_MAX_RANKS> ev_ar{};
    std::array<ze_event_handle_t, TP_MAX_RANKS> ev_d2h{};

    TPBcsPipe() = default;
    ~TPBcsPipe() { release(); }
    TPBcsPipe(const TPBcsPipe&) = delete;
    TPBcsPipe& operator=(const TPBcsPipe&) = delete;

    bool ready() const noexcept { return initialized; }

    void release() noexcept {
        if (!initialized) return;
        const auto& api = L0FastApi::get();
        if (api.ok) {
            for (int r = 0; r < TP_MAX_RANKS; ++r) {
                for (int k = 0; k < MAX_SLOTS; ++k) {
                    if (ev_comp[r][k]) { api.ev_destroy(ev_comp[r][k]); ev_comp[r][k] = nullptr; }
                    if (ev_ar[r][k])   { api.ev_destroy(ev_ar[r][k]);   ev_ar[r][k]   = nullptr; }
                }
                if (ev_d2h[r])  { api.ev_destroy(ev_d2h[r]);    ev_d2h[r]  = nullptr; }
                if (ev_pool[r]) { api.pool_destroy(ev_pool[r]); ev_pool[r] = nullptr; }
                if (cl_bcs[r])  { api.destroy_cl(cl_bcs[r]);    cl_bcs[r]  = nullptr; }
                cl_ccs[r] = nullptr;
            }
        }
        initialized = false;
        tp = 1;
    }

    bool init(const std::vector<DeviceContext>& devs) noexcept {
        release();
        const int tp_world = static_cast<int>(devs.size());
        if (tp_world <= 1 || tp_world > TP_MAX_RANKS) return false;
        if (!env_flag("B70_TP_RAW_BCS", true)) return false;
        const auto& api = L0FastApi::get();
        if (!api.ok) return false;

        tp = tp_world;
        for (int r = 0; r < tp; ++r) {
            cl_ccs[r] = extract_l0_imm_cl(devs[r].q);
            cl_bcs[r] = create_l0_bcs_imm_cl(devs[r]);
            if (!cl_ccs[r] || !cl_bcs[r]) { release(); return false; }

            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].dev);
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[r].ctx);
            ze_event_pool_desc_t pd{};
            pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            pd.count = static_cast<uint32_t>(2 * MAX_SLOTS + 1);
            if (api.pool_create(ze_ctx, &pd, 1, &ze_dev, &ev_pool[r]) != ZE_RESULT_SUCCESS || !ev_pool[r]) {
                release();
                return false;
            }
            uint32_t idx = 0;
            auto mk = [&](ze_event_handle_t& out) -> bool {
                ze_event_desc_t ed{};
                ed.stype  = ZE_STRUCTURE_TYPE_EVENT_DESC;
                ed.index  = idx++;
                ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
                ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
                return api.ev_create(ev_pool[r], &ed, &out) == ZE_RESULT_SUCCESS && out != nullptr;
            };
            for (int k = 0; k < MAX_SLOTS; ++k) {
                if (!mk(ev_comp[r][k]) || !mk(ev_ar[r][k])) { release(); return false; }
            }
            if (!mk(ev_d2h[r])) { release(); return false; }
        }
        initialized = true;
        return true;
    }

    inline void ccs_signal_comp(int r, int slot) const {
        const auto& api = L0FastApi::get();
        api.check(api.ev_reset(ev_comp[r][slot]), "TP BCS event reset");
        api.check(api.append_bar(cl_ccs[r], ev_comp[r][slot], 0, nullptr), "TP BCS barrier append");
    }

    inline void ccs_wait_ar(int r, int slot) const {
        const auto& api = L0FastApi::get();
        api.check(api.append_bar(cl_ccs[r], nullptr, 1, const_cast<ze_event_handle_t*>(&ev_ar[r][slot])), "TP BCS barrier append");
    }

    // Execute one hardware BCS AllReduce for `slot`:
    //   1. Wait for ev_comp[r][slot] (pure user-space zeEventQueryStatus spin)
    //   2. Hardware BCS D2H into allreduce.host_partials[r] -> spin on ev_d2h[r]
    //   3. Barrier + 0-ULP partitioned AVX-512 reduce across all `tp` ranks
    //   4. Asynchronous hardware BCS H2D signaling ev_ar[r][slot] (Mode 0: signaled before CCS waits!)
    inline void run_bcs_ar(int r, int slot, TPAllReduce& ar, float* buf_dev, size_t count, int diag_tag) const {
        const auto& api = L0FastApi::get();
        const size_t bytes = count * sizeof(float);
        const bool diag = ar.diag_on;
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        ar.wait_event(api, ev_comp[r][slot], ar.poll_us);
        const int64_t t0 = diag ? clk_ns() : 0;
        api.check(api.append_copy(cl_bcs[r], ar.host_partials[r].data(), buf_dev, bytes, ev_d2h[r], 0, nullptr), "TP BCS copy append");
        const int64_t t1 = diag ? clk_ns() : 0;
        ar.wait_event(api, ev_d2h[r], std::max(ar.poll_us, 2000));
        api.check(api.ev_reset(ev_d2h[r]), "TP BCS event reset");
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? ar.diag_ranks[r].publish_t3(t3) : 0u;

        ar.barrier.arrive("TPBcsPipe: peer aborted before host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;

        const int64_t skew_ns_sample = (diag && r == 0) ? ar.t3_skew_ns(stamp) : 0;

        size_t lo = 0, hi = 0;
        tp_partition_range_64(count, r, tp, lo, hi);
        if (hi > lo) ar.reduce_slice_exact(ar.host_sum.data(), lo, hi - lo);
        ar.barrier.arrive("TPBcsPipe: peer aborted after host reduce");
        const int64_t t5 = diag ? clk_ns() : 0;

        api.check(api.ev_reset(ev_ar[r][slot]), "TP BCS event reset");
        api.check(api.append_copy(cl_bcs[r], buf_dev, ar.host_sum.data(), bytes, ev_ar[r][slot], 0, nullptr), "TP BCS copy append");
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = ar.diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += bytes;
            bk.d2h_enq_ns   += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns  += static_cast<double>(t3 - t1);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns    += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns   += static_cast<double>(t6 - t5);
            bk.total_ns     += static_cast<double>(t6 - t0);
        }
    }

    // Q16_64 block-scaled INT16 Hardware-BCS AllReduce (51.6% of FP32 PCIe bytes!).
    // If out_f32 == false: D2H q16_dev -> Q16_64 reduce -> H2D q16_dev (caller runs launch_tp_unpack_q16).
    // If out_f32 == true : D2H q16_dev -> FP32 reduce   -> H2D f32_dev (no GPU unpack needed).
    inline void run_bcs_ar_q16(int r, int slot, TPAllReduce& ar,
                               uint8_t* q16_dev, float* f32_dev,
                               size_t count, int diag_tag, bool out_f32) const {
        const auto& api = L0FastApi::get();
        const size_t q16_bytes = tp_q16_bytes(count);
        const size_t h2d_bytes = out_f32 ? (count * sizeof(float)) : q16_bytes;
        const bool diag = ar.diag_on;
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        ar.wait_event(api, ev_comp[r][slot], ar.poll_us);
        const int64_t t0 = diag ? clk_ns() : 0;
        api.check(api.append_copy(cl_bcs[r], ar.host_partials[r].data(), q16_dev, q16_bytes, ev_d2h[r], 0, nullptr), "TP BCS copy append");
        const int64_t t1 = diag ? clk_ns() : 0;
        ar.wait_event(api, ev_d2h[r], std::max(ar.poll_us, 2000));
        api.check(api.ev_reset(ev_d2h[r]), "TP BCS event reset");
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? ar.diag_ranks[r].publish_t3(t3) : 0u;

        ar.barrier.arrive("TPBcsPipe: peer aborted before Q16 host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;

        const int64_t skew_ns_sample = (diag && r == 0) ? ar.t3_skew_ns(stamp) : 0;

        const size_t n_blks = count / TP_Q16_BLK;
        size_t b_lo = 0, b_hi = 0;
        tp_partition_range_64(n_blks, r, tp, b_lo, b_hi);
        const uint8_t* src_ptrs[TP_MAX_RANKS]{};
        for (int k = 0; k < tp; ++k) {
            src_ptrs[k] = reinterpret_cast<const uint8_t*>(ar.host_partials[k].data());
        }
        tp_reduce_q16_slice(reinterpret_cast<uint8_t*>(ar.host_sum.data()),
                            src_ptrs, tp, count, b_lo, b_hi, out_f32);
        ar.barrier.arrive("TPBcsPipe: peer aborted after Q16 host reduce");
        const int64_t t5 = diag ? clk_ns() : 0;

        api.check(api.ev_reset(ev_ar[r][slot]), "TP BCS event reset");
        void* h2d_dst = out_f32 ? static_cast<void*>(f32_dev) : static_cast<void*>(q16_dev);
        api.check(api.append_copy(cl_bcs[r], h2d_dst, ar.host_sum.data(), h2d_bytes, ev_ar[r][slot], 0, nullptr), "TP BCS copy append");
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = ar.diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += q16_bytes;
            bk.d2h_enq_ns   += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns  += static_cast<double>(t3 - t1);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns    += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns   += static_cast<double>(t6 - t5);
            bk.total_ns     += static_cast<double>(t6 - t0);
        }
    }

    // Q12_64 D2H (39.1% of FP32 bytes) followed by FP32 reduction and H2D.
    inline void run_bcs_ar_q12(int r, int slot, TPAllReduce& ar,
                               uint8_t* q12_dev, float* f32_dev,
                               size_t count, int diag_tag) const {
        const auto& api = L0FastApi::get();
        const size_t q12_bytes = tp_q12_bytes(count);
        const size_t h2d_bytes = count * sizeof(float);
        const bool diag = ar.diag_on;
        auto clk_ns = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        ar.wait_event(api, ev_comp[r][slot], ar.poll_us);
        const int64_t t0 = diag ? clk_ns() : 0;
        api.check(api.append_copy(cl_bcs[r], ar.host_partials[r].data(), q12_dev, q12_bytes, ev_d2h[r], 0, nullptr), "TP BCS copy append");
        const int64_t t1 = diag ? clk_ns() : 0;
        ar.wait_event(api, ev_d2h[r], std::max(ar.poll_us, 2000));
        api.check(api.ev_reset(ev_d2h[r]), "TP BCS event reset");
        const int64_t t3 = diag ? clk_ns() : 0;
        const uint32_t stamp = diag ? ar.diag_ranks[r].publish_t3(t3) : 0u;

        ar.barrier.arrive("TPBcsPipe: peer aborted before Q12 host reduce");
        const int64_t t4 = diag ? clk_ns() : 0;

        const int64_t skew_ns_sample = (diag && r == 0) ? ar.t3_skew_ns(stamp) : 0;

        const size_t n_blks = count / TP_Q12_BLK;
        size_t b_lo = 0, b_hi = 0;
        tp_partition_range_64(n_blks, r, tp, b_lo, b_hi);
        const uint8_t* src_ptrs[TP_MAX_RANKS]{};
        for (int k = 0; k < tp; ++k) {
            src_ptrs[k] = reinterpret_cast<const uint8_t*>(ar.host_partials[k].data());
        }
        tp_reduce_q12_to_f32_slice(ar.host_sum.data(), src_ptrs, tp, count, b_lo, b_hi);
        ar.barrier.arrive("TPBcsPipe: peer aborted after Q12 host reduce");
        const int64_t t5 = diag ? clk_ns() : 0;

        api.check(api.ev_reset(ev_ar[r][slot]), "TP BCS event reset");
        api.check(api.append_copy(cl_bcs[r], f32_dev, ar.host_sum.data(), h2d_bytes, ev_ar[r][slot], 0, nullptr), "TP BCS copy append");
        if (diag) {
            const int64_t t6 = clk_ns();
            const int tag_clamped = (diag_tag >= 0 && diag_tag <= 2) ? diag_tag : 0;
            const int bi = ((count <= TP_LOCAL_REDUCE_MAX) ? 0 : 3) + tag_clamped;
            auto& bk = ar.diag_ranks[r].b[bi];
            bk.calls++;
            bk.total_bytes += q12_bytes;
            bk.d2h_enq_ns   += static_cast<double>(t1 - t0);
            bk.d2h_wait_ns  += static_cast<double>(t3 - t1);
            bk.bar1_wait_ns += static_cast<double>(t4 - t3);
            if (r == 0) bk.skew_ns += static_cast<double>(skew_ns_sample);
            bk.reduce_ns    += static_cast<double>(t5 - t4);
            bk.h2d_enq_ns   += static_cast<double>(t6 - t5);
            bk.total_ns     += static_cast<double>(t6 - t0);
        }
    }
};
#endif // B70_HAS_L0_BCS_INTEROP

struct tp_pack_q16_64;
struct tp_unpack_q16_64;
struct tp_pack_q12_64;

// Map nonfinite inputs to zero before measuring the block. Tiny finite blocks can
// overflow the reciprocal, so normalize before multiplying in that case.
template <int Limit>
inline sycl::int4 tp_quantize_block(sycl::sub_group sg, sycl::float4 raw, float& scale) {
    const auto v = sycl::select(sycl::float4(0.0f), raw, sycl::isfinite(raw));
    const float m = sycl::fmax(sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y())),
                               sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w())));
    const float max_abs = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
    constexpr float limit = static_cast<float>(Limit);
    scale = max_abs * (1.0f / limit);
    const float inv = max_abs > 0.0f ? limit / max_abs : 0.0f;
    const auto scaled = sycl::isfinite(inv) ? v * inv : (v / max_abs) * limit;
    return sycl::rint(sycl::clamp(scaled, -limit, limit)).template convert<int>();
}

inline void launch_tp_pack_q16(sycl::queue& q, const float* src, uint8_t* dst_buf, size_t count) {
    const size_t n_blks = count / TP_Q16_BLK;
    if (n_blks == 0u) return;
    int16_t* dst_q = reinterpret_cast<int16_t*>(dst_buf);
    float*   dst_s = reinterpret_cast<float*>(dst_buf + count * sizeof(int16_t));
    constexpr size_t WG = 256u; // 16 subgroups x 16 lanes = 16 blocks of 64 floats per WG
    const size_t n_wgs = (n_blks + 15u) / 16u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<tp_pack_q16_64>(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t blk = static_cast<size_t>(it.get_group_linear_id()) * 16u
                                 + static_cast<size_t>(sg.get_group_linear_id());
                if (blk >= n_blks) return;
                const uint32_t lane = sg.get_local_linear_id();
                const size_t idx4 = blk * 16u + static_cast<size_t>(lane);
                const sycl::float4 v = reinterpret_cast<const sycl::float4*>(src)[idx4];
                float scale;
                const auto qs = tp_quantize_block<32767>(sg, v, scale).convert<int16_t>();
                reinterpret_cast<sycl::short4*>(dst_q)[idx4] = qs;
                if (lane == 0u) dst_s[blk] = scale;
            });
    });
}

inline void launch_tp_unpack_q16(sycl::queue& q, const uint8_t* src_buf, float* dst, size_t count) {
    const size_t n_blks = count / TP_Q16_BLK;
    if (n_blks == 0u) return;
    const int16_t* src_q = reinterpret_cast<const int16_t*>(src_buf);
    const float*   src_s = reinterpret_cast<const float*>(src_buf + count * sizeof(int16_t));
    constexpr size_t WG = 256u;
    const size_t n_wgs = (n_blks + 15u) / 16u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<tp_unpack_q16_64>(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t blk = static_cast<size_t>(it.get_group_linear_id()) * 16u
                                 + static_cast<size_t>(sg.get_group_linear_id());
                if (blk >= n_blks) return;
                const uint32_t lane = sg.get_local_linear_id();
                const size_t idx4 = blk * 16u + static_cast<size_t>(lane);
                const float scale = src_s[blk];
                const sycl::short4 qs = reinterpret_cast<const sycl::short4*>(src_q)[idx4];
                const sycl::float4 v{
                    static_cast<float>(qs.x()) * scale,
                    static_cast<float>(qs.y()) * scale,
                    static_cast<float>(qs.z()) * scale,
                    static_cast<float>(qs.w()) * scale};
                reinterpret_cast<sycl::float4*>(dst)[idx4] = v;
            });
    });
}

inline void launch_tp_pack_q12(sycl::queue& q, const float* src, uint8_t* dst_buf, size_t count) {
    const size_t n_blks = count / TP_Q12_BLK;
    if (n_blks == 0u) return;
    uint8_t* dst_lo = dst_buf;
    uint8_t* dst_hi = dst_buf + count;
    float*   dst_s  = reinterpret_cast<float*>(dst_buf + count + (count / 2u));
    constexpr size_t WG = 256u; // 16 subgroups x 16 lanes = 16 blocks of 64 floats per WG
    const size_t n_wgs = (n_blks + 15u) / 16u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<tp_pack_q12_64>(
            sycl::nd_range<1>(n_wgs * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t blk = static_cast<size_t>(it.get_group_linear_id()) * 16u
                                 + static_cast<size_t>(sg.get_group_linear_id());
                if (blk >= n_blks) return;
                const uint32_t lane = sg.get_local_linear_id();
                const size_t idx4 = blk * 16u + static_cast<size_t>(lane);
                const sycl::float4 v = reinterpret_cast<const sycl::float4*>(src)[idx4];
                float scale;
                const auto u = (tp_quantize_block<2047>(sg, v, scale) + 2048).convert<uint32_t>();
                const uint32_t u0 = u.x(), u1 = u.y(), u2 = u.z(), u3 = u.w();
                reinterpret_cast<sycl::uchar4*>(dst_lo)[idx4] = sycl::uchar4{
                    static_cast<uint8_t>(u0 & 0xFFu), static_cast<uint8_t>(u1 & 0xFFu),
                    static_cast<uint8_t>(u2 & 0xFFu), static_cast<uint8_t>(u3 & 0xFFu)};
                const uint32_t my_hi4 = ((u0 >> 8) & 0xFu)
                                      | (((u1 >> 8) & 0xFu) << 8)
                                      | (((u2 >> 8) & 0xFu) << 16)
                                      | (((u3 >> 8) & 0xFu) << 24);
                const uint32_t peer_hi4 = sycl::select_from_group(sg, my_hi4, (lane + 8u) & 15u);
                if (lane < 8u) {
                    reinterpret_cast<uint32_t*>(dst_hi)[blk * 8u + static_cast<size_t>(lane)] =
                        my_hi4 | (peer_hi4 << 4);
                }
                if (lane == 0u) dst_s[blk] = scale;
            });
    });
}

// ---- Wave-8G BF16 decode wire: FP32 <-> BF16 pack / unpack (grf_size<128>, 4 elements per work item) ----
// Pack rounds with tp_f32_bits_to_bf16_rne (the host reducer's rule, NaN -> 0x7FC0); unpack is exact (bits << 16).
// src / dst must be 16-byte (FP32) and 8-byte (BF16) aligned and count a multiple of 4 (callers check).
struct TpPackBf16Kernel {
    const float* src;
    uint16_t* dst;
    size_t n4;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n4) return;
        const sycl::float4 v = reinterpret_cast<const sycl::float4*>(src)[i];
        reinterpret_cast<sycl::ushort4*>(dst)[i] = tp_p2p_pack_bf16x4(v);
    }
};

struct TpUnpackBf16Kernel {
    const uint16_t* src;
    float* dst;
    size_t n4;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n4) return;
        reinterpret_cast<sycl::float4*>(dst)[i] = tp_p2p_load_bf16x4(src, i);
    }
};

inline constexpr size_t TP_BF16_WIRE_WG = 128u;

inline void launch_tp_pack_bf16(sycl::queue& q, const float* src, uint16_t* dst, size_t count) {
    if (count == 0u) return;
    if ((count & 3u) != 0u) throw std::invalid_argument("launch_tp_pack_bf16: count must be a multiple of 4");
    const size_t n4 = count / 4u;
    const size_t glob = ((n4 + TP_BF16_WIRE_WG - 1u) / TP_BF16_WIRE_WG) * TP_BF16_WIRE_WG;
    prof_emit(q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(glob, TP_BF16_WIRE_WG), TpPackBf16Kernel{src, dst, n4});
    }));
}

inline void launch_tp_unpack_bf16(sycl::queue& q, const uint16_t* src, float* dst, size_t count) {
    if (count == 0u) return;
    if ((count & 3u) != 0u) throw std::invalid_argument("launch_tp_unpack_bf16: count must be a multiple of 4");
    const size_t n4 = count / 4u;
    const size_t glob = ((n4 + TP_BF16_WIRE_WG - 1u) / TP_BF16_WIRE_WG) * TP_BF16_WIRE_WG;
    prof_emit(q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(glob, TP_BF16_WIRE_WG), TpUnpackBf16Kernel{src, dst, n4});
    }));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70

#ifdef B70_TP_LINUX_AFFINITY
  #undef B70_TP_LINUX_AFFINITY
#endif
#ifdef B70_TP_X86_SIMD
  #undef B70_TP_X86_SIMD
#endif
