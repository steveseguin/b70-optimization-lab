#pragma once
// DFlash-2's two BF16 projections, conv_proj (1664 x 6656, ten per proposal) and selector_hidden (256 x 6656), as one ESIMD
// XMX launch for 1 .. 16 rows on Xe2 (BMG-G31).
//
// launch_gemm(BF16) takes three launches for them: it splits x into two BF16 planes in memory, multiplies with K cut into 4
// or 8 parts, and adds up partial results in memory. Here KS threads form a work-group on the same 16 columns:
//   W   the GGML_BF16 rows [N][K] as they are. A transposed 2D load of 8 dwords by 16 rows is [K / 2 = 8][N = 16][2 K], the
//       VNNI operand of a BF16 DPAS.
//   x   FP32 rows, 2D loads of 16 K by 8 rows, rounded to BF16 in registers. PARTS = 2 also multiplies the rounded rest, as
//       launch_gemm does; PARTS = 1 drops it.
//   y   the parts meet in SLM and are added in ascending order: the same bits on every run.
// So there is no split launch, no reduction launch and no scratch: neither XmxScratchPool nor a buffer of the assistant.
//
// Note on baseline comparison: for conv_proj (1664 x 6656, 6656 % 256 == 0) launch_gemm uses ks=4 at M >= 8;
// for selector (256 x 6656, 6656 % 1024 == 512), launch_gemm misses both 2048 and 1024 divisibility gates and uses ks=1
// (and bypasses XMX at M < 8). Other KS values sum K in a different order so last bits differ; only the drafter runs this
// and the target verifies every draft. Lossless stays on launch_gemm.
#include "xe2_q4k_muse_vnni_dpas.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::muse::bf16fast {

inline constexpr int kMaxRows = 16;
inline constexpr int kStep = 32;            // K per step of a thread: one cache line of a weight row
inline constexpr int kMaxDim = 1 << 20;     // keeps every size and 2D surface below in range
inline constexpr int kKs[] = {1, 2, 4, 8, 13, 16, 26, 52};   // threads per 16 columns that are compiled

inline constexpr bool ks_ok(int ks, int K) noexcept {
    for (int v : kKs)
        if (v == ks) return K / kStep >= ks;
    return false;
}
// Measured Card-0 PICK winners (all PARTS=2 for relL2 ~2.5e-6, 0 spills):
//   conv_proj (1664 x 6656): M <= 8 -> ks=26 (465 us, 1.21x), M >= 9 -> ks=4 (459 us, 1.27x, 483 GB/s)
//   selector  ( 256 x 6656): ks=16 (171-183 us, 1.34-1.40x)
inline constexpr int select_ks(int N, int K, int M = 16) noexcept {
    if (N == 1664 && K == 6656) return M <= 8 ? 26 : 4;
    if (N == 256 && K == 6656) return 16;
    for (int ks : {26, 16, 13, 8, 4, 2})
        if (N / 16 * ks <= 2048 && ks_ok(ks, K)) return ks;
    return 1;
}
static_assert(select_ks(1664, 6656, 4) == 26 && select_ks(1664, 6656, 16) == 4 && select_ks(256, 6656, 16) == 16);

// Host checks only; the launcher submits nothing unless they pass.
inline bool project_ok(const uint8_t* w, const float* x, const float* y, int N, int K, int M, int ks, int parts) noexcept {
    if (M < 1 || M > kMaxRows || N < 16 || N % 16 || N > kMaxDim || K < 256 || K % 256 || K > kMaxDim) return false;
    if ((ks && !ks_ok(ks, K)) || (parts != 1 && parts != 2)) return false;
    const uintptr_t pw = uintptr_t(w), px = uintptr_t(x), py = uintptr_t(y);
    if (!pw || !px || !py || ((pw | px | py) & 63u)) return false;
    const size_t bw = size_t(N) * K * 2, bx = size_t(M) * K * 4, by = size_t(M) * N * 4;
    if (bw > UINTPTR_MAX - pw || bx > UINTPTR_MAX - px || by > UINTPTR_MAX - py) return false;
    const auto apart = [&](uintptr_t p, size_t n) { return py + by <= p || p + n <= py; };
    return apart(pw, bw) && apart(px, bx);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

// bf16_split2: nearest, ties to even, in integers. NaN stays NaN unless its payload is all ones.
ESIMD_INLINE es::simd<uint32_t, 128> round_bf16(es::simd<float, 128> v) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, 128> odd = (u >> 16) & 1u;
    return (u + 0x7fffu + odd) >> 16;
}
ESIMD_INLINE es::simd<bf16, 128> as_bf16(es::simd<uint32_t, 128> u) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 128> h = u;
    return h.template bit_cast_view<bf16>();
}

template <int MT, int KS, int PARTS>
struct ProjectKernel : ::b70::q4k_muse_vnni::EsimdProps {   // grf_size<128>
    static constexpr uint32_t kPart = MT * 512;
    const uint32_t* w;
    const float* x;
    float* y;
    int N, K, M;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) es::slm_init<KS * kPart>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int col = int(it.get_group(0)) * 16, part = int(it.get_local_id(0)), steps = K / kStep;
        const int end = (part + 1) * steps / KS * kStep;
        const unsigned w_pitch = unsigned(K) * 2u - 1u, x_pitch = unsigned(K) * 4u - 1u;
        es::simd<float, 128> acc[MT];   // [8 rows][16 columns]
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        #pragma unroll 1
        for (int k = part * steps / KS * kStep; k < end; k += kStep) {
            es::simd<uint32_t, 128> b[2];
            es::simd<float, 128> v[2][MT];
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                b[h] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w, w_pitch, unsigned(N) - 1u, w_pitch, k / 2 + h * 8, col);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int i = 0; i < MT; ++i)   // rows past M lie outside the surface, read as zero and are not stored
                    v[h][i] = esx::lsc_load_2d<float, 16, 8>(x, x_pitch, unsigned(M) - 1u, x_pitch, k + h * 16, i * 8);
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const es::simd<bf16, 256> wb = b[h].template bit_cast_view<bf16>();
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const es::simd<uint32_t, 128> hi = round_bf16(v[h][i]);
                    acc[i] = xmx::dpas<8, 8, float>(acc[i], wb, as_bf16(hi));
                    if constexpr (PARTS == 2) {
                        es::simd<uint32_t, 128> up = hi << 16;
                        const es::simd<float, 128> rest = v[h][i] - up.template bit_cast_view<float>();
                        acc[i] = xmx::dpas<8, 8, float>(acc[i], wb, as_bf16(round_bf16(rest)));
                    }
                }
            }
        }
        if constexpr (KS == 1) {
            #pragma unroll
            for (int r = 0; r < MT * 8; ++r)
                if (r < M) es::block_store<float, 16>(y + size_t(r) * N + col, row(acc, r), al);
        } else {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    es::slm_block_store<float, 64>(uint32_t(part) * kPart + uint32_t(i * 512 + h * 256),
                                                   es::simd<float, 64>(acc[i].template select<64, 1>(h * 64)), al);
            }
            es::barrier();
            #pragma unroll 1
            for (int r = part; r < M; r += KS) {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(r) * 64u, al);
                #pragma unroll 1
                for (int p = 1; p < KS; ++p) v += es::slm_block_load<float, 16>(uint32_t(p) * kPart + uint32_t(r) * 64u, al);
                es::block_store<float, 16>(y + size_t(r) * N + col, v, al);
            }
        }
    }

private:
    ESIMD_INLINE static es::simd<float, 16> row(const es::simd<float, 128> (&acc)[MT], int r) SYCL_ESIMD_FUNCTION {
        return acc[r / 8].template select<16, 1>(r % 8 * 16);
    }
};

template <int KS, int PARTS>
inline void submit(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    const sycl::nd_range<1> grid(size_t(N / 16) * KS, KS);
    const auto* w32 = reinterpret_cast<const uint32_t*>(w);
    if (M <= 8) ::b70::prof_emit(q.parallel_for(grid, ProjectKernel<1, KS, PARTS>{{}, w32, x, y, N, K, M}));
    else        ::b70::prof_emit(q.parallel_for(grid, ProjectKernel<2, KS, PARTS>{{}, w32, x, y, N, K, M}));
}

// y [M, N] = x [M, K] . W^T. Every pointer is 64-byte aligned, the queue is in order. False: nothing was submitted.
// KS and PARTS are template arguments, so that only the test compiles the widths that the graph does not run.
template <int KS, int PARTS>
[[nodiscard]] inline bool try_project_with(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    if (!q.is_in_order() || !project_ok(w, x, y, N, K, M, KS, PARTS)) return false;
    submit<KS, PARTS>(q, w, x, y, N, K, M);
    return true;
}
[[nodiscard]] inline bool try_project(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    if (!q.is_in_order() || !project_ok(w, x, y, N, K, M, 0, 2)) return false;
    switch (select_ks(N, K, M)) {
        case 26: submit<26, 2>(q, w, x, y, N, K, M); return true;
        case 16: submit<16, 2>(q, w, x, y, N, K, M); return true;
        case 4:  submit<4,  2>(q, w, x, y, N, K, M); return true;
        default: return false;   // no Muse matrix; take launch_gemm
    }
}
#endif

} // namespace b70::muse::bf16fast
