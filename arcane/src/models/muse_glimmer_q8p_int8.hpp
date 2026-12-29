#pragma once
// Muse Glimmer 1.5 Q8_0 projections as planar GGML_Q8_0_P for Xe2 (BMG-G31), M = 1..512.
//
// A matrix holds [N, K] int8 codes and behind them [N, K / 32] FP16 scales, in the bytes of its Q8_0 rows. upload() splits the
// rows on the host on their way to the card, so no temporary device memory is needed at any context length. The surfaces of the
// 2D loads want at least 64-byte rows of scales, hence K >= 1024 in eligible().
//
//   Exact, every mode   SimtXmxQ80      the bits of GemvMRKernel<GGML_Q8_0>, N > 512. SimtXmxQ80Fast: the same bits, faster (Wave-2S)
//                       SimtXmxQ80Col16 the same bits, x once per 16 columns and one pass for 9 .. 16 rows (Wave-2Z)
//                       SimtXmxQ80M8    the same bits, 2 rows x 8 columns per thread for 6 .. 8 rows (Wave-2AA)
//                       SimtQ80PKpar    the bits of launch_gemv_kpar<GGML_Q8_0>, which launch_gemm takes for N <= 512
//                       launch_gemm     prompt chunks of 8 rows on: XmxExactGemmKernel adds up both layouts in the same order
//                       ExactTeamKernel its bits, but for the shapes whose K it splits (muse_glimmer_exact_team.hpp)
//   Balanced / Speed    Q8SplitKernel   s8 x s8 -> s32 DPAS, up to 32 rows: the threads of 16 columns split K
//                       Q8TeamKernel    above: a work-group loads the weights once and shares them through SLM
//
// A transposed 2D load of 32 K x 16 rows of codes is the VNNI operand as it is. Everything else is muse::kq: the matrix list, the
// rounded rows [M, K] with one scale per row and 256 K, the negated odd 32-K blocks and the bias. So the launches of a layer on
// one x share one QuantKernel, whatever the types of its matrices (B70_MUSE_Q8P_XMX, test_muse_2d_q8p_int8_gpu.cpp).
#include "muse_glimmer_kq_int8.hpp"
#include "muse_glimmer_loader.hpp"

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace b70::muse::q8p {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using hf = sycl::half;
using i8fast::Acc, i8fast::Props, i8fast::kBias;
using kq::Args, kq::Mats, kq::Plane;

// ---------------------------------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * size_t(K / 32) * 34; }
// Not the shapes that launch_gemm keeps off its XMX kernels up to 32 rows (N <= 256 with K <= 2048): the two layouts differ there.
inline constexpr bool eligible(uint32_t type, int N, int K) noexcept {
    return type == GGML_Q8_0 && N >= 16 && N % 16 == 0 && K >= 1024 && K % 256 == 0 && K <= kq::kMaxK && !(N <= 256 && K <= 2048);
}

// Q8_0 blocks (FP16 scale, 32 codes) of whole rows -> codes and scales.
inline void split_rows(const uint8_t* raw, size_t rows, int K, uint8_t* codes, uint8_t* scales) noexcept {
    for (size_t b = 0, blocks = rows * size_t(K / 32); b < blocks; ++b) {
        std::memcpy(scales + b * 2, raw + b * 34, 2);
        std::memcpy(codes + b * 32, raw + b * 34 + 2, 32);
    }
}

// Byte-identical fast/parallel planar split helpers (used by FastLoader and available for host callers).
inline void split_rows_vec(const uint8_t* raw, size_t rows, int K, uint8_t* codes, uint8_t* scales) noexcept {
    muse::split_rows_fast(raw, rows, K, codes, scales);
}
inline void split_rows_par(CpuWorkerPool& pool, const uint8_t* raw, size_t rows, int K, uint8_t* codes, uint8_t* scales) {
    muse::split_rows_parallel(pool, raw, rows, K, codes, scales);
}

// Raw rows on the host -> planar matrix on the card, as many rows at a time as `stage` holds. done(first raw byte, bytes): these
// rows have arrived.
template <class Done>
inline void upload(sycl::queue& q, const uint8_t* raw, uint8_t* w, int N, int K, std::vector<uint8_t>& stage, Done done) {
    const size_t row = weight_bytes(1, K), k = size_t(K);
    if (stage.size() < row) stage.resize(row);
    const size_t most = stage.size() / row;
    for (size_t r = 0; r < size_t(N); r += most) {
        const size_t n = std::min(most, size_t(N) - r);
        uint8_t* const scales = stage.data() + n * k;
        split_rows(raw + r * row, n, K, stage.data(), scales);
        q.memcpy(w + r * k, stage.data(), n * k);
        q.memcpy(w + size_t(N) * k + r * (k / 16), scales, n * (k / 16));
        q.wait_and_throw();
        done(raw + r * row, n * row);
    }
}

// The 2D surfaces of one matrix, for 16-column tiles from column n.
struct Tiles {
    const uint32_t *w, *d;
    unsigned ww, dw, nh;
    int n;
};
ESIMD_INLINE Tiles tiles(const Plane& p, int K, int n) SYCL_ESIMD_FUNCTION {
    return {p.w, p.w + size_t(p.N) * (K / 4), unsigned(K) - 1u, unsigned(K / 16) - 1u, unsigned(p.N) - 1u, n};
}
// How the 2D loads of weights use L1: as the driver has it, kept, or streaming through it. stream_l2 also goes past L2 (kq::kPastL2).
enum class Hint { none, cached, stream, stream_l2 };
template <Hint H> inline constexpr auto kL1 = H == Hint::none ? esx::cache_hint::none : H == Hint::cached ? esx::cache_hint::cached : esx::cache_hint::streaming;
template <Hint H> inline constexpr auto kL2 = H == Hint::none ? esx::cache_hint::none : H == Hint::stream_l2 ? esx::cache_hint::uncached : esx::cache_hint::cached;
template <Hint H = Hint::none>
ESIMD_INLINE es::simd<int8_t, 512> codes(const Tiles& t, int block) SYCL_ESIMD_FUNCTION {   // 32 K x 16 columns, VNNI
    es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false, kL1<H>, kL2<H>>(t.w, t.ww, t.nh, t.ww, block * 8, t.n);
    return v.template bit_cast_view<int8_t>();
}
template <int P, Hint H = Hint::none>   // P pairs of blocks, from the even one `block` on: [P][16 columns][2]
ESIMD_INLINE es::simd<uint32_t, P * 16> scales(const Tiles& t, int block) SYCL_ESIMD_FUNCTION {
    return esx::lsc_load_2d<uint32_t, P, 16, 1, true, false, kL1<H>, kL2<H>>(t.d, t.dw, t.nh, t.dw, block / 2, t.n);
}
template <int C>
ESIMD_INLINE es::simd<float, 16> scale_of(es::simd<uint32_t, C>& v, int i) SYCL_ESIMD_FUNCTION {
    return es::simd<float, 16>(es::simd<hf, 16>(v.template bit_cast_view<hf>().template select<16, 2>((i >> 1) * 32 + (i & 1))));
}

// ---------------------------------------------------------------------------------------------------------------------
// Exact kernels: the scalar kernels keep one FP32 sum per lane of a sub-group of 16, acc = fma(d, w0 x0 + w1 x1, acc), and add
// the lanes up as a halving tree.
// ---------------------------------------------------------------------------------------------------------------------
template <int P>   // P sums of 16 lanes: 0 .. 7 + 8 .. 15, then halves of that
ESIMD_INLINE es::simd<float, P> add_lanes(es::simd<float, P * 16>& acc) SYCL_ESIMD_FUNCTION {
    es::simd<float, P> out;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        es::simd<float, 8> v8 = acc.template select<8, 1>(p * 16) + acc.template select<8, 1>(p * 16 + 8);
        es::simd<float, 4> v4 = v8.template select<4, 1>(0) + v8.template select<4, 1>(4);
        es::simd<float, 2> v2 = v4.template select<2, 1>(0) + v4.template select<2, 1>(2);
        out.template select<1, 1>(p) = v2.template select<1, 1>(0) + v2.template select<1, 1>(1);
    }
    return out;
}
// zero: 0, but opaque to the compiler so neither product can fuse into a+b (SIMT uses -ffp-contract=off; ESIMD can still fuse).
ESIMD_INLINE es::simd<float, 16> unfused16(es::simd<float, 16> v, uint32_t zero) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> bits = v.template bit_cast_view<uint32_t>();
    bits ^= zero;
    return bits.template bit_cast_view<float>();
}
ESIMD_INLINE es::simd<float, 16> lanes_dot(const es::simd<float, 16>& w0, const es::simd<float, 16>& x0, const es::simd<float, 16>& w1,
                                           const es::simd<float, 16>& x1, uint32_t zero) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 16> a = unfused16(w0 * x0, zero);
    const es::simd<float, 16> b = unfused16(w1 * x1, zero);
    return a + b;
}

// a * b rounded to FP32, as an fma with a -0.0f that the compiler cannot see through: x + -0.0f is x for every x, -0.0f included, and an
// fma does not fuse into the sum of the products. One instruction, where unfused16() takes two.
template <int N>
ESIMD_INLINE es::simd<float, N> product(const es::simd<float, N>& a, const es::simd<float, N>& b, const es::simd<float, N>& minus0) SYCL_ESIMD_FUNCTION {
    return esx::fma<float, N>(a, b, minus0);
}

// SimtXmxQ80 below on fewer instructions and fewer messages, with its bits. The 16 products of half a block stay in the order of K, one
// register each, and only their sum pairs them up: lane l is the sum of 2 l and 2 l + 1. X2D: one 2D load has 16 K of all rows of x.
// H: Hint::none for the block loads of SimtXmxQ80, stream_l2 for weights that stream through L1 past L2.
template <int MR, int R, Hint H = Hint::none, bool X2D = true>
struct SimtXmxQ80Fast : Props {
    static_assert(MR >= 1 && MR <= kq::kExactRows && (R == 1 || R == 2 || R == 4) && MR * R <= 32 && (H == Hint::none || H == Hint::stream_l2));
    static constexpr int kCols = 16, kLocal = 16 / R;   // a work-group
    using V = es::simd<float, 16>;
    Args a;

    template <class T, int N, int A>
    ESIMD_INLINE static es::simd<T, N> load(const T* p) SYCL_ESIMD_FUNCTION {
        if constexpr (H == Hint::none) return es::block_load<T, N>(p, es::properties{es::alignment<A>});
        else return es::block_load<T, N>(p, es::properties{es::alignment<A>, es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::uncached>});
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int K = a.K;
        const unsigned width = unsigned(K) * 4u - 1u;
        es::simd<uint32_t, 16> sign = 0x80000000u | uint32_t(uintptr_t(a.X) & 63u);   // try_exact requires 64-byte aligned X
        const V minus0 = sign.template bit_cast_view<float>();
        const Plane p = kq::plane(a, int(it.get_global_id(0)) * R);
        const auto* const w = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(p.n) * K);
        const auto* const d = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(p.N) * K + size_t(p.n) * (K / 16));
        es::simd<float, MR * R * 16> acc = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < K / 256; ++b) {
            es::simd<uint32_t, R * 64> q;
            es::simd<uint32_t, R * 4> h;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                q.template select<64, 1>(r * 64) = load<uint32_t, 64, 64>(w + (size_t(r) * K + size_t(b) * 256) / 4);
                h.template select<4, 1>(r * 4) = load<uint32_t, 4, 16>(d + size_t(r) * (K / 64) + size_t(b) * 4);
            }
            const es::simd<float, R * 8> s = es::simd<hf, R * 8>(h.template bit_cast_view<hf>());
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {   // 64 K
                #pragma unroll
                for (int i = 0; i < 2; ++i) {   // a block: 32 K
                    const int k = b * 256 + g * 64 + i * 32;
                    es::simd<float, R * 32> f;
                    #pragma unroll
                    for (int r = 0; r < R; ++r)
                        f.template select<32, 1>(r * 32) = es::simd<int8_t, 32>(q.template bit_cast_view<int8_t>().template select<32, 1>(r * 256 + g * 64 + i * 32));
                    es::simd<float, MR * 32> x;   // [half][row][16] with X2D, else [row][half][16]
                    if constexpr (X2D) {
                        x.template select<MR * 16, 1>(0) = esx::lsc_load_2d<float, 16, MR, 1, false, false>(a.X, width, unsigned(MR) - 1u, width, k, 0);
                        x.template select<MR * 16, 1>(MR * 16) = esx::lsc_load_2d<float, 16, MR, 1, false, false>(a.X, width, unsigned(MR) - 1u, width, k + 16, 0);
                    } else {
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) x.template select<32, 1>(m * 32) = es::block_load<float, 32>(a.X + size_t(m) * K + k, es::properties{es::alignment<64>});
                    }
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const int x0 = X2D ? m * 16 : m * 32, x1 = X2D ? (MR + m) * 16 : m * 32 + 16;
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            es::simd<float, 32> t;
                            t.template select<16, 1>(0) = product<16>(f.template select<16, 1>(r * 32), x.template select<16, 1>(x0), minus0);
                            t.template select<16, 1>(16) = product<16>(f.template select<16, 1>(r * 32 + 16), x.template select<16, 1>(x1), minus0);
                            const V both = t.template select<16, 2>(0) + t.template select<16, 2>(1);
                            auto sum = acc.template select<16, 1>((m * R + r) * 16);
                            sum = esx::fma<float, 16>(s.template replicate_w<16, 1>(r * 8 + g * 2 + i), both, V(sum));
                        }
                    }
                }
            }
        }
        es::simd<float, MR * R> y = add_lanes<MR * R>(acc) + 0.0f;   // match GemvMRKernel (tot + 0.0f): turns -0.0f into +0.0f
        #pragma unroll
        for (int m = 0; m < MR; ++m)
            es::block_store<float, R>(p.y + size_t(m) * p.N + p.n, es::simd<float, R>(y.template select<R, 1>(m * R)), es::properties{es::alignment<R * 4>});
    }
};

// The bits of SimtXmxQ80 with the rows split over the threads instead of the columns: a thread has R rows of all 16 columns of a tile.
// SimtXmxQ80Fast reads every row of x once per column, 4 bytes per code, which binds 9 .. 16 rows to L1. Here x is read once per 16
// columns and stays in registers over them, and only the codes, 1 byte each, come again for every R rows, from SLM: the threads load
// 256 K of 16 / kLocal columns each, whole cache lines in the order of K, and share them: [16 columns][256 K], then [16 columns][8]
// scales. Lane l sums the codes 2 l and 2 l + 1. A float add cannot read every other float of a register, so the sum of the products of
// SimtXmxQ80Fast costs moves for every row and column. Here the even and the odd x part once per 16 columns, and the codes as they
// become floats: two products, an add and an fma are left.
//   DYN_M  a.M <= MR rows, else a.M == MR
//   BUFS   tiles in SLM. 2: the next one is loaded before and stored behind the sums of this one. 3: it is stored before them, loaded
//          a step earlier, and a split barrier spans the sums
template <int MR, Hint H = Hint::none, bool DYN_M = true, int R = 2, int BUFS = 3>
struct SimtXmxQ80Col16 : Props {
    static_assert((MR == 8 || MR == 16) && (R == 1 || R == 2) && (BUFS == 2 || BUFS == 3));
    static constexpr int kCols = 16, kLocal = MR / R, C = 16 / kLocal;   // a work-group, and the columns that a thread loads
    static constexpr uint32_t DOFF = 4096, BUF = DOFF + 512, SLM = BUFS * BUF;
    using V = es::simd<float, 16>;
    struct Part {
        es::simd<uint32_t, C * 64> q;
        es::simd<uint32_t, C * 4> h;
    };
    Args a;

    template <class T, int N, int A>
    ESIMD_INLINE static es::simd<T, N> read(const T* p) SYCL_ESIMD_FUNCTION {
        if constexpr (H == Hint::none) return es::block_load<T, N>(p, es::properties{es::alignment<A>});
        else return es::block_load<T, N>(p, es::properties{es::alignment<A>, es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::uncached>});
    }
    ESIMD_INLINE static void load(const uint32_t* w, const uint32_t* d, int K, int b, Part& v) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            v.q.template select<64, 1>(c * 64) = read<uint32_t, 64, 64>(w + (size_t(c) * K + size_t(b) * 256) / 4);
            v.h.template select<4, 1>(c * 4) = read<uint32_t, 4, 16>(d + size_t(c) * (K / 64) + size_t(b) * 4);
        }
    }
    ESIMD_INLINE static void store(uint32_t buf, int t, Part& v) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int c = 0; c < C; ++c)
            es::slm_block_store<uint32_t, 64>(buf + uint32_t(t * C + c) * 256u, es::simd<uint32_t, 64>(v.q.template select<64, 1>(c * 64)), es::properties{es::alignment<64>});
        const es::simd<float, C * 8> s = es::simd<hf, C * 8>(v.h.template bit_cast_view<hf>());
        es::slm_block_store<float, C * 8>(buf + DOFF + uint32_t(t) * (C * 32u), s, es::properties{es::alignment<(C * 32 < 64 ? C * 32 : 64)>});
    }
    ESIMD_INLINE static void signal() SYCL_ESIMD_FUNCTION {
        es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
        esx::split_barrier<esx::split_barrier_action::signal>();
    }
    ESIMD_INLINE static void wait() SYCL_ESIMD_FUNCTION { esx::split_barrier<esx::split_barrier_action::wait>(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int K = a.K, rows = DYN_M ? a.M : MR, steps = K / 256;
        const int t = int(it.get_local_id(0)), m0 = t * R;
        const bool live = m0 < rows;   // the others still load and meet every barrier
        const int m1 = m0 + R <= rows ? m0 + R - 1 : m0;   // the last row of this thread; an odd a.M has one of them twice
        es::simd<uint32_t, 16> sign = 0x80000000u | uint32_t(uintptr_t(a.X) & 63u);   // try_exact requires 64-byte aligned X
        const V minus0 = sign.template bit_cast_view<float>();
        const Plane p = kq::plane(a, int(it.get_group(0)) * 16);
        const int n = p.n + t * C;
        const auto* const w = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(n) * K);
        const auto* const d = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(p.N) * K + size_t(n) * (K / 16));
        es::simd<float, R * 256> acc = 0.0f;   // [row][column][lane]
        Part v;
        load(w, d, K, 0, v);
        store(0u, t, v);
        if constexpr (BUFS == 3)
            if (steps > 1) load(w, d, K, 1, v);   // try_exact has K >= 1024; a direct launch with K = 256 has no tile 1
        signal();
        wait();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            const uint32_t buf = uint32_t(b % BUFS) * BUF, next = uint32_t((b + 1) % BUFS) * BUF;
            if constexpr (BUFS == 3) {   // over tile b - 2, which every thread had read when it signalled in step b - 1
                if (b + 1 < steps) store(next, t, v);
                if (b + 2 < steps) load(w, d, K, b + 2, v);
                signal();
            } else {
                if (b + 1 < steps) load(w, d, K, b + 1, v);
            }
            if (live) {
                es::simd<float, 128> s;   // [column][block]
                s.template select<64, 1>(0) = es::slm_block_load<float, 64>(buf + DOFF, al);
                s.template select<64, 1>(64) = es::slm_block_load<float, 64>(buf + DOFF + 256u, al);
                #pragma unroll 1
                for (int g = 0; g < 2; ++g) {   // 128 K
                    es::simd<float, R * 128> x;   // [row][block][even, odd][16]
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float* const xr = a.X + size_t(r ? m1 : m0) * K + size_t(b) * 256 + g * 128;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            es::simd<float, 64> v64 = es::block_load<float, 64>(xr + h * 64, al);
                            #pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                x.template select<16, 1>(r * 128 + h * 64 + i * 32) = v64.template select<16, 2>(i * 32);
                                x.template select<16, 1>(r * 128 + h * 64 + i * 32 + 16) = v64.template select<16, 2>(i * 32 + 1);
                            }
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        es::simd<uint32_t, 32> q = es::slm_block_load<uint32_t, 32>(buf + uint32_t(c) * 256u + uint32_t(g) * 128u, al);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {   // a block: 32 K
                            const V f0 = es::simd<int8_t, 16>(q.template bit_cast_view<int8_t>().template select<16, 2>(i * 32));
                            const V f1 = es::simd<int8_t, 16>(q.template bit_cast_view<int8_t>().template select<16, 2>(i * 32 + 1));
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const V p0 = product<16>(f0, x.template select<16, 1>(r * 128 + i * 32), minus0);
                                const V p1 = product<16>(f1, x.template select<16, 1>(r * 128 + i * 32 + 16), minus0);
                                const V both = p0 + p1;
                                auto sum = acc.template select<16, 1>((r * 16 + c) * 16);
                                sum = esx::fma<float, 16>(s.template replicate_w<16, 1>(c * 8 + g * 4 + i), both, V(sum));
                            }
                        }
                    }
                }
            }
            if constexpr (BUFS == 2) {
                if (b + 1 < steps) store(next, t, v);
                signal();
            }
            wait();
        }
        if (!live) return;
        es::simd<float, R * 16> y = add_lanes<R * 16>(acc) + 0.0f;   // match GemvMRKernel (tot + 0.0f): turns -0.0f into +0.0f
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (r == 0 || m1 != m0) es::block_store<float, 16>(p.y + size_t(m0 + r) * p.N + p.n, V(y.template select<16, 1>(r * 16)), al);
    }
};

// The bits of SimtXmxQ80Col16 with R rows and CT of the 16 columns per thread, over the same ring of tiles in SLM. Thread t has
// the rows of t / (16 / CT). With R=2, CT=8 a code becomes a float once per two rows and x is read by only two column groups.
//   G      K per read of x and codes
//   ROT    the row groups rotate over the threads from one work-group to the next
//   DYN_M  a.M <= MR rows, else a.M == MR
template <int CT, int G, int BUFS = 3, int MR = 16, Hint H = Hint::none, int R = 4, bool ROT = false, bool DYN_M = true>
struct SimtXmxQ80Col16R4 : Props {
    static_assert((MR == 8 || MR == 16) && (R == 2 || R == 4) && (CT == 4 || CT == 8 || CT == 16) && (G == 64 || G == 128));
    static constexpr int SPLIT = 16 / CT, kCols = 16, kLocal = MR / R * SPLIT;
    static_assert(kLocal == 4 || kLocal == 8 || kLocal == 16);
    using Ring = SimtXmxQ80Col16<kLocal == 4 ? 8 : 16, H, true, kLocal == 16 ? 1 : 2, BUFS>;   // of kLocal threads
    static_assert(Ring::kLocal == kLocal);
    static constexpr uint32_t DOFF = Ring::DOFF, BUF = Ring::BUF;
    using V = es::simd<float, 16>;
    Args a;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Ring::SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int K = a.K, rows = DYN_M ? a.M : MR, steps = K / 256;
        const int t = int(it.get_local_id(0)), u = ROT ? (t + int(it.get_group(0))) % kLocal : t;
        const int m0 = u / SPLIT * R, c0 = u % SPLIT * CT;
        const bool live = m0 < rows;   // the others still load and meet every barrier
        es::simd<uint32_t, 16> sign = 0x80000000u | uint32_t(uintptr_t(a.X) & 63u);   // try_exact requires 64-byte aligned X
        const V minus0 = sign.template bit_cast_view<float>();
        const Plane p = kq::plane(a, int(it.get_group(0)) * 16);
        const int n = p.n + t * Ring::C;
        const auto* const w = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(n) * K);
        const auto* const d = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(p.N) * K + size_t(n) * (K / 16));
        es::simd<float, R * CT * 16> acc = 0.0f;   // [row][column][lane]
        typename Ring::Part v;
        Ring::load(w, d, K, 0, v);
        Ring::store(0u, t, v);
        if constexpr (BUFS == 3)
            if (steps > 1) Ring::load(w, d, K, 1, v);   // K=256 has no tile 1
        Ring::signal();
        Ring::wait();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            const uint32_t buf = uint32_t(b % BUFS) * BUF, next = uint32_t((b + 1) % BUFS) * BUF;
            if constexpr (BUFS == 3) {   // over tile b - 2, which every thread had read when it signalled in step b - 1
                if (b + 1 < steps) Ring::store(next, t, v);
                if (b + 2 < steps) Ring::load(w, d, K, b + 2, v);
                Ring::signal();
            } else {
                if (b + 1 < steps) Ring::load(w, d, K, b + 1, v);
            }
            if (live) {
                es::simd<float, CT * 8> s;   // [column][block]
                #pragma unroll
                for (int c = 0; c < CT; c += 4)
                    s.template select<32, 1>(c * 8) = es::slm_block_load<float, 32>(buf + DOFF + uint32_t(c0 + c) * 32u, al);
                #pragma unroll 1
                for (int g = 0; g < 256 / G; ++g) {
                    es::simd<float, R * G> x;   // [row][block][even, odd][16]
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int m = m0 + r < rows ? m0 + r : rows - 1;   // never past the last row
                        const float* const xr = a.X + size_t(m) * K + size_t(b) * 256 + g * G;
                        #pragma unroll
                        for (int h = 0; h < G / 64; ++h) {
                            es::simd<float, 64> v64 = es::block_load<float, 64>(xr + h * 64, al);
                            #pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                x.template select<16, 1>(r * G + h * 64 + i * 32) = v64.template select<16, 2>(i * 32);
                                x.template select<16, 1>(r * G + h * 64 + i * 32 + 16) = v64.template select<16, 2>(i * 32 + 1);
                            }
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < CT; ++c) {
                        es::simd<uint32_t, G / 4> q = es::slm_block_load<uint32_t, G / 4>(buf + uint32_t(c0 + c) * 256u + uint32_t(g * G), al);
                        #pragma unroll
                        for (int i = 0; i < G / 32; ++i) {   // a block: 32 K
                            const V f0 = es::simd<int8_t, 16>(q.template bit_cast_view<int8_t>().template select<16, 2>(i * 32));
                            const V f1 = es::simd<int8_t, 16>(q.template bit_cast_view<int8_t>().template select<16, 2>(i * 32 + 1));
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const V p0 = product<16>(f0, x.template select<16, 1>(r * G + i * 32), minus0);
                                const V p1 = product<16>(f1, x.template select<16, 1>(r * G + i * 32 + 16), minus0);
                                const V both = p0 + p1;
                                auto sum = acc.template select<16, 1>((r * CT + c) * 16);
                                sum = esx::fma<float, 16>(s.template replicate_w<16, 1>(c * 8 + g * (G / 32) + i), both, V(sum));
                            }
                        }
                    }
                }
            }
            if constexpr (BUFS == 2) {
                if (b + 1 < steps) Ring::store(next, t, v);
                Ring::signal();
            }
            Ring::wait();
        }
        if (!live) return;
        es::simd<float, R * CT> y = add_lanes<R * CT>(acc) + 0.0f;   // match GemvMRKernel (tot + 0.0f): turns -0.0f into +0.0f
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (m0 + r < rows)
                es::block_store<float, CT>(p.y + size_t(m0 + r) * p.N + p.n + c0, es::simd<float, CT>(y.template select<CT, 1>(r * CT)), es::properties{es::alignment<CT * 4>});
    }
};
using SimtXmxQ80M8 = SimtXmxQ80Col16R4<8, 128, 3, 8, Hint::none, 2, true, true>;

// GemvMRKernel<GGML_Q8_0, MR, *>: lane l sums the codes 2 l and 2 l + 1 of every block. A thread takes R columns.
template <int MR, int R>
struct SimtXmxQ80 : Props {
    static_assert(MR >= 1 && MR <= kq::kExactRows && (R == 1 || R == 2 || R == 4) && MR * R <= 32);
    static constexpr int kCols = 16, kLocal = 16 / R;   // a work-group
    Args a;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int K = a.K;
        const uint32_t zero = uint32_t(uintptr_t(a.X) & 63u);   // try_exact requires 64-byte aligned X
        const Plane p = kq::plane(a, int(it.get_global_id(0)) * R);
        const auto* const w = reinterpret_cast<const int8_t*>(p.w) + size_t(p.n) * K;
        const auto* const d = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(p.w) + size_t(p.N) * K + size_t(p.n) * (K / 16));
        es::simd<float, MR * R * 16> acc = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < K / 256; ++b) {
            es::simd<int8_t, R * 256> q;
            es::simd<uint32_t, R * 4> h;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                q.template select<256, 1>(r * 256) = es::block_load<int8_t, 256>(w + size_t(r) * K + size_t(b) * 256, al);
                h.template select<4, 1>(r * 4) = es::block_load<uint32_t, 4>(d + size_t(r) * (K / 64) + size_t(b) * 4, es::properties{es::alignment<16>});
            }
            const es::simd<float, R * 8> s = es::simd<hf, R * 8>(h.template bit_cast_view<hf>());
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {   // 64 K
                es::simd<float, R * 64> f;
                #pragma unroll
                for (int r = 0; r < R; ++r) f.template select<64, 1>(r * 64) = es::simd<int8_t, 64>(q.template select<64, 1>(r * 256 + g * 64));
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    es::simd<float, 64> x = es::block_load<float, 64>(a.X + size_t(m) * K + size_t(b) * 256 + g * 64, al);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        auto sum = acc.template select<16, 1>((m * R + r) * 16);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            sum = esx::fma<float, 16>(s.template replicate_w<16, 1>(r * 8 + g * 2 + i),
                                                      lanes_dot(f.template select<16, 2>(r * 64 + i * 32), x.template select<16, 2>(i * 32),
                                                                f.template select<16, 2>(r * 64 + i * 32 + 1), x.template select<16, 2>(i * 32 + 1), zero),
                                                      es::simd<float, 16>(sum));
                    }
                }
            }
        }
        es::simd<float, MR * R> y = add_lanes<MR * R>(acc) + 0.0f;   // match GemvMRKernel (tot + 0.0f): turns -0.0f into +0.0f
        #pragma unroll
        for (int m = 0; m < MR; ++m)
            es::block_store<float, R>(p.y + size_t(m) * p.N + p.n, es::simd<float, R>(y.template select<R, 1>(m * R)), es::properties{es::alignment<R * 4>});
    }
};

// launch_gemv_kpar<GGML_Q8_0>: WG_SG sub-groups take every WG_SG-th block, lane l the codes l and l + 16. Their sums are the
// lanes of one more tree, which has zeros above WG_SG. Here a thread takes two neighbours of them, one cache line of codes per
// column, and R columns.
template <int MR, int WG_SG, int R>
struct SimtQ80PKpar : Props {
    static_assert(MR >= 1 && MR <= kq::kExactRows && (WG_SG == 8 || WG_SG == 16) && (R == 1 || R == 2 || R == 4) && MR * R <= 16);
    static constexpr int kCols = R, kLocal = WG_SG / 2, P = MR * R * 2;
    static constexpr uint32_t PART = (uint32_t(P) * 4 + 63) / 64 * 64;
    using Part = es::simd<float, P>;   // [MR][R][two sub-groups]
    Args a;

    ESIMD_INLINE static Part part(int t) SYCL_ESIMD_FUNCTION {
        es::simd<float, PART / 4> v = es::slm_block_load<float, PART / 4>(uint32_t(t) * PART, es::properties{es::alignment<64>});
        return v.template select<P, 1>(0);
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kLocal * PART>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int K = a.K, t = int(it.get_local_id(0));
        const uint32_t zero = uint32_t(uintptr_t(a.X) & 63u);   // try_exact requires 64-byte aligned X
        const Plane p = kq::plane(a, int(it.get_group(0)) * R);
        const Tiles s = tiles(p, K, p.n);
        es::simd<float, P * 16> acc = 0.0f;
        #pragma unroll 1
        for (int b = t * 2; b < K / 32; b += WG_SG) {
            es::simd<uint32_t, R * 16> q = esx::lsc_load_2d<uint32_t, 16, R, 1, false, false>(s.w, s.ww, s.nh, s.ww, b * 8, s.n);
            es::simd<uint32_t, R> h = esx::lsc_load_2d<uint32_t, 1, R, 1, false, false>(s.d, s.dw, s.nh, s.dw, b / 2, s.n);
            const es::simd<float, R * 2> d = es::simd<hf, R * 2>(h.template bit_cast_view<hf>());
            es::simd<float, R * 64> f = es::simd<int8_t, R * 64>(q.template bit_cast_view<int8_t>());
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                es::simd<float, 64> x = es::block_load<float, 64>(a.X + size_t(m) * K + size_t(b) * 32, al);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto sum = acc.template select<16, 1>(((m * R + r) * 2 + i) * 16);
                        sum = esx::fma<float, 16>(d.template replicate_w<16, 1>(r * 2 + i),
                                                  lanes_dot(f.template select<16, 1>(r * 64 + i * 32), x.template select<16, 1>(i * 32),
                                                            f.template select<16, 1>(r * 64 + i * 32 + 16), x.template select<16, 1>(i * 32 + 16), zero),
                                                  es::simd<float, 16>(sum));
                    }
                }
            }
        }
        es::simd<float, PART / 4> mine = 0.0f;
        mine.template select<P, 1>(0) = add_lanes<P>(acc);
        es::slm_block_store<float, PART / 4>(uint32_t(t) * PART, mine, al);
        es::barrier();
        if (t) return;
        Part v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (WG_SG == 16) v[i] = part(i) + part(i + 4);
            else v[i] = part(i) + 0.0f;   // turns -0 into +0
        }
        v[0] += v[2];
        v[1] += v[3];
        v[0] += v[1];
        constexpr int C = MR * R, S = C > 1 ? 2 : 1;
        es::simd<float, C> y = v[0].template select<C, S>(0) + v[0].template select<C, S>(1);
        if constexpr (WG_SG == 16) y = y + 0.0f;   // GemvKParKernel adds its null bias (WG_SG == 8 already did above)
        #pragma unroll
        for (int m = 0; m < MR; ++m)
            es::block_store<float, R>(p.y + size_t(m) * p.N + p.n, es::simd<float, R>(y.template select<R, 1>(m * R)), es::properties{es::alignment<R * 4>});
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// GEMM on the rounded rows of kq::launch_quant, with the sums of kq::SplitKernel and kq::TeamKernel
// ---------------------------------------------------------------------------------------------------------------------
// Few rows. A work-group owns 8 MT WM rows of 16 columns; WK threads take every WK-th 256 K of them and add up through SLM. The
// bits of a row do not depend on M, WM or WN. P32: rows of kq::p32_scratch_bytes, as in kq::SplitKernel. WN: neighbouring tiles of 16
// columns in a work-group. AHEAD: a thread prefetches the 256 K after the ones it is at. MT = 4: a thread holds 17 .. 32 rows on one load of the
// weights. Without a fold it has registers for the sums per 256 K too, so on such scales the bits are those of MT = 2 with the same WK.
template <int WK, int WM, Hint H = Hint::none, bool P32 = false, int MT = 2, int WN = 1, bool AHEAD = false>
struct Q8SplitKernel : Props {
    static constexpr int WS = WM * WN, WG = WK * WS, TROWS = 8 * MT, ROWS = TROWS * WM, COLS = 16 * WN, kLocal = WG;
    static constexpr uint32_t PART = MT * 512u, SLM = WK > 1 ? uint32_t(WG) * PART : 64u;
    static_assert(WM >= 1 && WN >= 1 && (WK == 1 || WK == 2 || WK == 3 || WK == 4 || WK == 6 || WK == 8 || WK == 13 || WK == 26) &&
                  WG <= 64 && SLM <= 32 * 1024 && (!P32 || WM == 1) && (MT == 2 || (MT == 4 && WM == 1)));
    Args a;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WK > 1) es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), tk = id / WS, part = id % WS, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + part / WN * TROWS;
        const Plane p = kq::plane(a, int(it.get_group(1)) * COLS);
        const int n = p.n + part % WN * 16;
        const Tiles tl = tiles(p, a.K, n);
        const int rows = M - m0 < TROWS ? M - m0 : TROWS;
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;

        Acc acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        if (rows > 0) {
            #pragma unroll 1
            for (int b = tk; b < a.K / 256; b += WK) {
                if constexpr (AHEAD) {
                    if (b + WK < a.K / 256) {
                        constexpr auto keep = esx::cache_hint::cached;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) esx::lsc_prefetch_2d<uint32_t, 16, 16, 1, keep, keep>(tl.w, tl.ww, tl.nh, tl.ww, (b + WK) * 64 + i * 16, tl.n);
                        esx::lsc_prefetch_2d<uint32_t, 4, 16, 1, keep, keep>(tl.d, tl.dw, tl.nh, tl.dw, (b + WK) * 4, tl.n);
                    }
                }
                es::simd<uint32_t, 64> dv = scales<4, H>(tl, b * 8);
                if constexpr (P32) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const es::simd<int8_t, 512> w = codes<H>(tl, b * 8 + i);
                        const es::simd<float, 16> d = scale_of<64>(dv, i);
                        #pragma unroll
                        for (int h = 0; h < MT / 2; ++h) {   // 16 rows
                            if (h == 0 || rows > 16) {
                                es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                    reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                                es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b * 8 + i) * a.pad + m0 + h * 16, al);
                                kq::mac_p32(acc[h * 2], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d, s.template select<8, 1>(0));
                                if (rows > h * 16 + 8)
                                    kq::mac_p32(acc[h * 2 + 1], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d, s.template select<8, 1>(8));
                            }
                        }
                    }
                } else {
                    const es::simd<float, TROWS> s = es::block_load<float, TROWS>(a.scale + size_t(b) * a.pad + m0, al);   // pad is a multiple of 32
                    Acc t[MT];
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                    es::simd<float, 16> dsum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const es::simd<int8_t, 512> w = codes<H>(tl, b * 8 + i);
                        es::simd<float, 16> d = scale_of<64>(dv, i);
                        if (i & 1) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int h = 0; h < MT / 2; ++h) {   // 16 rows
                            if (h == 0 || rows > 16) {
                                es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                    reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                                kq::mac(t[h * 2], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                                if (rows > h * 16 + 8) kq::mac(t[h * 2 + 1], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                            }
                        }
                    }
                    kq::close_block<MT>(acc, t, dsum, s);
                }
            }
        }
        if constexpr (WK == 1) {
            if (rows <= 0) return;
            #pragma unroll
            for (int i = 0; i < MT; ++i) i8fast::store_rows(p.y, p.N, M, m0 + i * 8, n, acc[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint32_t o = uint32_t(id) * PART + uint32_t(i) * 512u;
                es::slm_block_store<float, 64>(o, es::simd<float, 64>(acc[i].template select<64, 1>(0)), al);
                es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(acc[i].template select<64, 1>(64)), al);
            }
            es::barrier();
            #pragma unroll 1
            for (int row = tk; row < rows; row += WK) {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(part) * PART + uint32_t(row) * 64u, al);
                #pragma unroll
                for (int k = 1; k < WK; ++k) v += es::slm_block_load<float, 16>(uint32_t(k * WS + part) * PART + uint32_t(row) * 64u, al);
                es::block_store<float, 16>(p.y + size_t(m0 + row) * p.N + n, v, al);
            }
        }
    }
};

// Two types on one x in one launch, up to 16 rows (MT = 2) or 32 (MT = 4) with a scale per 256 K: the columns of up to three matrices of
// type A, then one matrix of type B from column e3 on. WKA and WKB threads split the K of 16 columns. A work-group has whole column tiles of
// one side for both numbers, so its threads all take the same side, and each side has the bits of Q8SplitKernel or kq::SplitKernel with its
// WK and MT.
// The launch ends with its slowest thread: the two numbers should give every thread about the same bytes. A, B: Q80, kq::Q6, kq::Q5.
struct Q80 { static constexpr uint32_t TYPE = GGML_Q8_0_P; };

template <class A, class B, int WKA, int WKB = WKA, int MT = 2>
struct MixedSplitKernel : Props {
    static constexpr int WG = std::lcm(WKA, WKB), CA = WG / WKA, CB = WG / WKB;   // threads, and column tiles, of a work-group
    static constexpr int ROWS = 8 * MT, kLocal = WG;
    static constexpr uint32_t PART = MT * 512u, SLM = WG * PART;
    static_assert((MT == 2 || MT == 4) && WKA >= 2 && WKA <= 4 && WKB >= 1 && WKB <= 4 && WG <= 16 && SLM <= 24 * 1024 && A::TYPE != B::TYPE);
    Args a;

    // Every WK-th 256 K from tk on. The sums go to SLM.
    template <class Q, int WK>
    ESIMD_INLINE void sums(const Plane& p, int id, int tk, int m0, int rows) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        #pragma unroll 1
        for (int b = tk; b < a.K / 256; b += WK) {
            es::simd<float, ROWS> s = es::block_load<float, ROWS>(a.scale + size_t(b) * a.pad + m0, al);   // pad is a multiple of 32
            if constexpr (MT == 4 && Q::TYPE != GGML_Q8_0_P) {   // as kq::SplitKernel: no registers for sums per 256 K beside a fold
                Q::template tile<0>(kq::tile_at<Q>(p.w, a.K, p.n, b), [&](int i, const es::simd<int8_t, 512>& w, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                    if (i & 1) d = -d;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {   // 16 rows
                        if (h == 0 || rows > 16) {
                            es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                            kq::mac_p32(acc[h * 2], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d, s.template select<8, 1>(h * 16));
                            if (rows > h * 16 + 8)
                                kq::mac_p32(acc[h * 2 + 1], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d, s.template select<8, 1>(h * 16 + 8));
                        }
                    }
                });
            } else {
                Acc t[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                es::simd<float, 16> dsum = 0.0f;
                const auto add = [&](int i, const es::simd<int8_t, 512>& w, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                    if (i & 1) d = -d;
                    dsum += d;
                    #pragma unroll
                    for (int h = 0; h < MT / 2; ++h) {
                        if (h == 0 || rows > 16) {
                            es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                            kq::mac(t[h * 2], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                            if (rows > h * 16 + 8) kq::mac(t[h * 2 + 1], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                        }
                    }
                };
                if constexpr (Q::TYPE == GGML_Q8_0_P) {
                    const Tiles tl = tiles(p, a.K, p.n);
                    es::simd<uint32_t, 64> dv = scales<4>(tl, b * 8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) add(i, codes(tl, b * 8 + i), scale_of<64>(dv, i));
                } else {
                    Q::template tile<0>(kq::tile_at<Q>(p.w, a.K, p.n, b), add);
                }
                kq::close_block<MT>(acc, t, dsum, s);
            }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const uint32_t o = uint32_t(id) * PART + uint32_t(i) * 512u;
            es::slm_block_store<float, 64>(o, es::simd<float, 64>(acc[i].template select<64, 1>(0)), al);
            es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(acc[i].template select<64, 1>(64)), al);
        }
    }
    template <int WK, int C>
    ESIMD_INLINE void store(const Plane& p, int tk, int part, int m0, int rows) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int row = tk; row < rows; row += WK) {
            es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(part) * PART + uint32_t(row) * 64u, al);
            #pragma unroll
            for (int k = 1; k < WK; ++k) v += es::slm_block_load<float, 16>(uint32_t(k * C + part) * PART + uint32_t(row) * 64u, al);
            es::block_store<float, 16>(p.y + size_t(m0 + row) * p.N + p.n, v, al);
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), g = int(it.get_group(1)), ga = a.e3 / (16 * CA);
        const int m0 = int(it.get_group(0)) * ROWS, rows = a.M - m0 < ROWS ? a.M - m0 : ROWS;
        const bool first = g < ga;
        const int c = first ? CA : CB, tk = id / c, part = id - tk * c;
        const Plane p = kq::plane(a, first ? (g * CA + part) * 16 : a.e3 + ((g - ga) * CB + part) * 16);
        if (first) sums<A, WKA>(p, id, tk, m0, rows);
        else sums<B, WKB>(p, id, tk, m0, rows);
        es::barrier();
        if (first) store<WKA, CA>(p, tk, part, m0, rows);
        else store<WKB, CB>(p, tk, part, m0, rows);
    }
};
// a: the matrices of A and, in the fourth place, that of B.
template <class Kr>
inline void submit_mixed(sycl::queue& q, const Args& a) {
    const size_t groups = size_t(a.e3 / (16 * Kr::CA) + a.n3 / (16 * Kr::CB)), gm = size_t(a.M + Kr::ROWS - 1) / Kr::ROWS;
    prof_emit(q.parallel_for(sycl::nd_range<2>({gm, groups * Kr::kLocal}, {1, size_t(Kr::kLocal)}), Kr{{}, a}));
}

// Many rows. A thread owns 32 rows x 16 columns, a work-group 32 WM rows x 32 columns. The codes and FP32 scales of KC K go
// through SLM once per work-group, in three buffers with a split barrier; the loading threads rotate.
template <int WM>
struct Q8TeamKernel : Props {
    static constexpr int MT = 4, WN = 2, WG = WM * WN, ROWS = 32 * WM, COLS = 16 * WN, NB = 3, kLocal = WG;
    static constexpr int KC = WM >= 8 ? 256 : 128, KB = KC / 32, UNITS = WN * (KC / 64);
    static constexpr uint32_t DOFF = WN * KB * 512, BUF = DOFF + WN * KB * 64, SLM = NB * BUF;
    static_assert(WM >= 2 && SLM <= 64 * 1024 && WG <= 64);
    Args a;

    ESIMD_INLINE void stage(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % WN, j = u / WN * 2;   // blocks j and j + 1 of the step
            const Tiles tl = tiles(p, a.K, p.n + c * 16);
            es::simd<uint32_t, 16> dv = scales<1>(tl, step * KB + j);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                es::simd<int8_t, 512> w = codes(tl, step * KB + j + i);
                const uint32_t o = uint32_t((j + i) * WN + c);
                es::slm_block_store<int8_t, 256>(buf + o * 512u, es::simd<int8_t, 256>(w.template select<256, 1>(0)), al);
                es::slm_block_store<int8_t, 256>(buf + o * 512u + 256u, es::simd<int8_t, 256>(w.template select<256, 1>(256)), al);
                es::slm_block_store<float, 16>(buf + DOFF + o * 64u, scale_of<16>(dv, i), al);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), ln = id % WN, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + id / WN * 32;
        const Plane p = kq::plane(a, int(it.get_group(1)) * COLS);
        const bool live = m0 < M;   // the others still load and meet every barrier
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

        const int steps = a.K / KC;
        stage(p, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < steps) stage(p, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                Acc t[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                es::simd<float, 16> dsum = 0.0f;
                #pragma unroll 1
                for (int j = 0; j < KB; j += 2) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t o = uint32_t((j + h) * WN + ln);
                        es::simd<uint32_t, 256> x = esx::lsc_load_2d<uint32_t, 8, 32, 1, false, false>(   // rows from M on read as zero
                            reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * (KC / 4) + (j + h) * 8, m0);
                        es::simd<int8_t, 512> w;
                        w.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, al);
                        w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, al);
                        es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + o * 64u, al);
                        if (h) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int i = 0; i < MT; ++i)
                            kq::mac(t[i], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(i * 256), d);
                    }
                }
                kq::close_block<MT>(acc, t, dsum, es::block_load<float, 32>(a.scale + size_t(b * KC / 256) * a.pad + m0, al));
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int i = 0; i < MT; ++i) i8fast::store_rows(p.y, p.N, M, m0 + i * 8, p.n + ln * 16, acc[i]);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launchers with the contracts of kq::try_exact and kq::try_int8, for in-order queues. False: nothing was submitted.
// ---------------------------------------------------------------------------------------------------------------------
inline bool mats_ok(const Mats& m, int K, int M) noexcept {
    if (m.type != GGML_Q8_0_P || m.count < 1 || m.count > 4 || K < 1024 || K % 256 || K > kq::kMaxK || M < 1 || M > kq::kMaxRows) return false;
    size_t total_n = 0;
    for (int i = 0; i < m.count; ++i) {
        if (!m.w[i] || !m.y[i] || ((uintptr_t(m.w[i]) | uintptr_t(m.y[i])) & 63u) || m.n[i] < 16 || m.n[i] % 16) return false;
        total_n += size_t(m.n[i]);
    }
    return total_n <= size_t(std::numeric_limits<int>::max());
}

template <class Kr>   // work-groups of kLocal threads and kCols columns
inline void submit_cols(sycl::queue& q, const Args& a, int width) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(width / Kr::kCols) * Kr::kLocal, Kr::kLocal), Kr{{}, a}));
}
// Columns per thread. A row has the same bits with each.
inline constexpr int wide_cols(int width, int MR) noexcept {
    if (MR <= 2 && width >= 6656) return 4;
    if (MR <= 4 && width <= 4096) return 1;
    return 2;
}
inline constexpr int narrow_cols(int, int MR) noexcept { return MR > 8 ? 1 : 2; }

// B70_MUSE_Q8P_SIMTXMX_FAST (default 1): SimtXmxQ80Fast where it won on cold DRAM (test_muse_2s_q8p_simtxmx_gpu.cpp). 0: wide_cols() columns
// on SimtXmxQ80, as in Wave-2R. B70_MUSE_Q8P_SIMTXMX_AHEAD (default 1): SimtXmxQ80Col16 for 9 .. 16 rows and SimtXmxQ80M8 for 6 .. 8 rows;
// B70_MUSE_Q8P_SIMTXMX_M8=0 rolls only 6 .. 8 rows back to Fast. FAST=0 or AHEAD=0 turns both Col16 and M8 off.
// The bits are the same. Read once, as gqa16_q8_slm_v2_enabled(): getenv races with a setenv elsewhere (undefined behavior), and
// exact_pass_rows() and submit_wide_rows() must agree, or 9 .. 15 rows would reach a kernel of 16. So a setenv after the first use has no
// effect: a test passes `fast` and `ahead` to submit_wide_rows(), or takes a process per setting.
inline bool q8p_simtxmx_fast() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_Q8P_SIMTXMX_FAST");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline bool q8p_simtxmx_ahead() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_Q8P_SIMTXMX_AHEAD");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline bool q8p_simtxmx_m8() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_Q8P_SIMTXMX_M8");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
struct WidePick {
    int R;
    bool fast, past_l2, x2d;
};
// Few rows are bound by DRAM: more columns per thread then make fewer streams, and a 2D load has little to gather. 16 rows are bound by
// the ALUs and by the loads of x.
inline constexpr WidePick wide_pick(int width, int K, int MR) noexcept {
    if (MR > 8) return {1, true, true, true};
    if (MR > 4) return {2, true, true, false};
    const bool four = width >= 8192 || K > 6656;
    if (MR > 2) return four ? WidePick{4, true, false, false} : WidePick{2, true, true, false};
    if (width < 6656) return {wide_cols(width, MR), false, false, false};
    return {4, true, !four && K <= 4096, false};
}
// a.M == MR rows, 6 .. 8 with MR == 8 and SimtXmxQ80M8, or 9 .. 16 with MR == 16 and SimtXmxQ80Col16 (the switches on and no force_cols).
// force_cols: that many columns in the configuration before Wave-2S. fast, ahead, m8: the switches above, for tests to set.
template <int MR>
inline void submit_wide_rows(sycl::queue& q, const Args& a, int width, int force_cols, bool fast, bool ahead = q8p_simtxmx_ahead(),
                             bool m8 = q8p_simtxmx_m8()) {
    if (fast && !force_cols) {
        const WidePick p = wide_pick(width, a.K, MR);
        if constexpr (MR == 8)
            if (ahead && m8) return submit_cols<SimtXmxQ80M8>(q, a, width);
        if constexpr (MR == 16)   // Col16 covers 9..16 with MR=16; M8 has its own exact-MR guard above
            if (ahead) return submit_cols<SimtXmxQ80Col16<MR>>(q, a, width);
        if constexpr (MR > 8) {
            return submit_cols<SimtXmxQ80Fast<MR, 1, Hint::stream_l2, true>>(q, a, width);
        } else if constexpr (MR > 4) {
            return submit_cols<SimtXmxQ80Fast<MR, 2, Hint::stream_l2, false>>(q, a, width);
        } else if (p.fast) {
            if constexpr (MR > 2) {
                if (p.R == 2) return submit_cols<SimtXmxQ80Fast<MR, 2, Hint::stream_l2, false>>(q, a, width);
            } else {
                if (p.past_l2) return submit_cols<SimtXmxQ80Fast<MR, 4, Hint::stream_l2, false>>(q, a, width);
            }
            return submit_cols<SimtXmxQ80Fast<MR, 4, Hint::none, false>>(q, a, width);
        }
    }
    const int R = force_cols ? force_cols : wide_cols(width, MR);
    if constexpr (MR <= 4)
        if (R == 4) return submit_cols<SimtXmxQ80<MR, 4>>(q, a, width);
    if (R >= 2) return submit_cols<SimtXmxQ80<MR, 2>>(q, a, width);
    submit_cols<SimtXmxQ80<MR, 1>>(q, a, width);
}

inline int exact_pass_rows(int remaining, int family, int force_cols) {
    if (family == 0 && !force_cols && q8p_simtxmx_fast() && q8p_simtxmx_ahead() && remaining >= 9) return std::min(16, remaining);
    return remaining >= 16 ? 16 : std::min(8, remaining);
}

#ifndef B70_MUSE_KQ_NO_EXACT
template <class F>
inline void with_exact_rows(int rows, F&& f) {
    if (rows == 16) f(std::integral_constant<int, 16>{});
    else with_rows_1to8(rows, f);
}
inline void wide_rows(sycl::queue& q, const Args& a, int width, int rows, int force_cols) {
    if (rows >= 6 && rows <= 8 && !force_cols && q8p_simtxmx_fast() && q8p_simtxmx_ahead() && q8p_simtxmx_m8())
        return submit_wide_rows<8>(q, a, width, 0, true, true, true);
    if (rows > 8 && rows < 16) {
        if (force_cols || !q8p_simtxmx_fast() || !q8p_simtxmx_ahead()) throw std::logic_error("Muse Q8P: dynamic exact rows");
        return submit_wide_rows<16>(q, a, width, 0, true, true);
    }
    with_exact_rows(rows, [&](auto mr) { submit_wide_rows<decltype(mr)::value>(q, a, width, force_cols, q8p_simtxmx_fast()); });
}
template <int WG_SG>
inline void narrow_rows(sycl::queue& q, const Args& a, int width, int rows, int force_cols) {
    with_exact_rows(rows, [&](auto mr) {
        constexpr int MR = decltype(mr)::value;
        const int R = force_cols ? force_cols : narrow_cols(width, MR);
        if constexpr (MR <= 4)
            if (R == 4) return submit_cols<SimtQ80PKpar<MR, WG_SG, 4>>(q, a, width);
        if constexpr (MR <= 8)
            if (R >= 2) return submit_cols<SimtQ80PKpar<MR, WG_SG, 2>>(q, a, width);
        submit_cols<SimtQ80PKpar<MR, WG_SG, 1>>(q, a, width);
    });
}

// y = x . W^T with the bits of launch_gemm on the raw Q8_0 rows. long_rows: launch_gemm would take its XMX kernels, that is from 8
// rows on outside a VerifyScope and with B70_XMX_PREFILL. options are for those rows only, and change no bit.
[[nodiscard]] inline bool try_exact(sycl::queue& q, const Mats& mats, const float* x, int K, int M, bool long_rows, int force_cols = 0,
                                    const exact_team::ExactOptions& options = {}) {
    if (!q.is_in_order() || !x || (uintptr_t(x) & 63u) || !mats_ok(mats, K, M)) return false;
    const i8fast::Span xs{x, i8fast::row_floats(M, K)};
    if (!i8fast::spans_ok({xs}, 0)) return false;
    const auto overlaps = [](const i8fast::Span& a, const i8fast::Span& b) noexcept {
        return uintptr_t(a.p) < uintptr_t(b.p) + b.n && uintptr_t(b.p) < uintptr_t(a.p) + a.n;
    };
    for (int i = 0; i < mats.count; ++i) {
        if (mats.n[i] <= 256 && K <= 2048) return false;   // raw and planar dispatch differ on these shapes
        if (!i8fast::spans_ok({{mats.w[i], weight_bytes(mats.n[i], K)}}, 0)) return false;
    }
    for (int i = 0; i < mats.count; ++i) {
        const i8fast::Span yi{mats.y[i], i8fast::row_floats(M, mats.n[i])};
        if (!i8fast::spans_ok({yi, xs}, 2)) return false;
        for (int j = 0; j < mats.count; ++j) {
            if (i < j && overlaps(yi, {mats.y[j], i8fast::row_floats(M, mats.n[j])})) return false;
            if (overlaps(yi, {mats.w[j], weight_bytes(mats.n[j], K)})) return false;
        }
    }
    if (long_rows && M >= 8) {
        if (verify_mode_on() || drafter_mode_on()) return false;   // launch_gemm has other rules there
        const int width = mats.width();
        bool ksplit = false;
        for (int i = 0; i < mats.count; ++i) ksplit = ksplit || exact_team::gemm_ksplit_shape(GGML_Q8_0_P, mats.n[i], K, M);
        // Same short-chunk crossover as kq::try_exact: fall through to try_gemm_on_planes/launch_gemm below 32 rows (65 for wide).
        if (options.team && !ksplit && M >= (width > 16384 ? 65 : 32)) {
            // variant=0 Q8_0_P team always uses MT=2; matching Mpad avoids a second split_x on odd 16-row buckets (e.g. M=33..48).
            const kq::ExactPlanes planes(q, x, K, M, exact_team::pad_rows(M, 2), false, options);
            const auto a = kq::team_args(mats, planes);
            if (exact_team::q8p_team_ok(a)) {
                planes.ready(q);
                sycl::event ev;
                if (exact_team::try_launch_q8p(q, a, 0, &ev)) {
                    prof_emit(ev);
                    return true;
                }
            }
        }
        for (int i = 0; i < mats.count; ++i) {
            if (kq::try_gemm_on_planes(q, GGML_Q8_0_P, mats.w[i], x, mats.y[i], mats.n[i], K, M, options)) continue;
            if (options.tag) options.tag->clear();   // launch_gemm splits x into the same scratch
            launch_gemm(q, GGML_Q8_0_P, mats.w[i], x, mats.y[i], mats.n[i], K, M, nullptr, false, false, false, std::nullopt,
                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
        }
        return true;
    }
    // As launch_gemm: N <= 512 goes to its K-parallel kernel, unless B70_XMX_PREFILL=0 brings a long prompt chunk here.
    static const int kpar_most = std::max(7, env_int("B70_SIMD_WIDE_MAX", 32));
    const bool kpar = dispatch_m(M) <= kpar_most;
    for (int family = 0; family < 3; ++family) {
        Mats part{.type = mats.type};
        for (int i = 0; i < mats.count; ++i)
            if (family == (!kpar || mats.n[i] > 512 ? 0 : mats.n[i] > 128 ? 1 : 2)) part.add(mats.w[i], mats.y[i], mats.n[i]);
        for (int m0 = 0; part.count && m0 < M;) {
            const int rows = exact_pass_rows(M - m0, family, force_cols), width = part.width();
            Args a = kq::args(part, K, rows);
            a.X = x + size_t(m0) * K;
            if (family == 0) wide_rows(q, a, width, rows, force_cols);
            else if (family == 1) narrow_rows<8>(q, a, width, rows, force_cols);
            else narrow_rows<16>(q, a, width, rows, force_cols);
            for (int i = 0; i < part.count; ++i) part.y[i] += size_t(rows) * part.n[i];
            m0 += rows;
        }
    }
    return true;
}

#endif   // B70_MUSE_KQ_NO_EXACT

// Threads that split the K of 16 columns on rows with a scale per 32 K, measured as for kq::project_p32: four, but for Q, K, V and the
// attention gate in one launch (8704 columns) two up to 16 rows and three up to 32.
inline constexpr int kP32Ks = 4;
template <int MT> inline constexpr int kP32WideKs = MT == 2 ? 2 : 3;
// Note: q8p excludes vocab heads (`head_` uses matrix(), not projection()), so width >= 65536 does not reach here.
inline void project_p32(sycl::queue& q, const Args& a, int width) {
    const auto go = [&]<int MT>() {
        if (kq::wide_norm(width, a.K)) kq::submit<Q8SplitKernel<kP32WideKs<MT>, 1, Hint::none, true, MT>>(q, a, width);
        else kq::submit<Q8SplitKernel<kP32Ks, 1, Hint::none, true, MT>>(q, a, width);
    };
    if (a.M <= 16) go.template operator()<2>();
    else go.template operator()<4>();
}
// Threads that split the K of 16 columns on rows with a scale per 256 K (row bits are invariant for a fixed WK).
// qkv+gate (8704 x 6656) takes 2 (verified live on qkv_gate: 5.991 -> 5.887 ms); wo (K <= 4096) takes 1 (cold-DRAM sweep_wo in
// test_muse_2h_mixed_qkv_hybrid_kv_gpu.cpp: WK=1 64.6 us / 448.6 GB/s vs WK=4 66.3 us / 437.0 GB/s, +2.6%); qkv and down take 4.
inline constexpr int split_ks(int width, int K) noexcept { return kq::wide_norm(width, K) ? 2 : K <= 4096 ? 1 : 4; }

// Up to 16 rows (test_muse_2j_down_qkv_sweep_gpu.cpp, three runs), each 1 (default) | 0:
//   B70_MUSE_Q8P_QKV_KS1    Q, K, V without the gate take 1 thread per tile of columns, not 4: 65.8 -> 62.6 us (520 GB/s). The 26 tiles of 256 K
//                           do not divide by 4. Another WK adds up in another order: relL2 1e-7, not the same bits
//   B70_MUSE_Q8P_WO_AHEAD   `wo` prefetches, two threads per work-group: 58.3 -> 55.7 us (520 GB/s), the same bits. On Q, K, V a prefetch costs 25%
struct FewRows {
    bool qkv_ks1, wo_ahead;
};
inline constexpr FewRows kFewRows{true, true};
inline FewRows parse_few_rows() {
    return {env_flag("B70_MUSE_Q8P_QKV_KS1", kFewRows.qkv_ks1), env_flag("B70_MUSE_Q8P_WO_AHEAD", kFewRows.wo_ahead)};
}
inline const FewRows& few_rows_env() {
    static const FewRows on = parse_few_rows();
    return on;
}

// Narrow Q8_0_P matrices (wk / wk+wv, width <= 512) with K > 4096: 26 superblocks split exactly over 13 (2 per thread, SLM 13 KiB) or
// 26 (1 per thread, SLM 26 KiB) threads per 16-column tile with AHEAD=true prefetch. Row reduction order is fixed for a given WK
// (not the bits of WK=1: FP32 partial sums add in another order; Balanced / Speed only).
inline constexpr bool narrow_wk_shape(int width, int K, int M, int narrow_wk) noexcept {
    return (narrow_wk == 13 || narrow_wk == 26) && M >= 1 && M <= 16 && width > 0 && width <= 512 && (width % 16) == 0 &&
           K > 4096 && (K % 256) == 0 && ((K / 256) % narrow_wk) == 0;
}

inline void int8_rows(sycl::queue& q, const Args& a, int width, int force_ks = 0, int narrow_wk = 0) {
    if (!force_ks && narrow_wk_shape(width, a.K, a.M, narrow_wk)) {
        if (narrow_wk == 13) return kq::submit<Q8SplitKernel<13, 1, Hint::none, false, 2, 1, true>>(q, a, width);
        return kq::submit<Q8SplitKernel<26, 1, Hint::none, false, 2, 1, true>>(q, a, width);
    }
    const bool m32 = kq::m32_split(a.M);   // a thread holds all 17 .. 32 rows when K is split (WK >= 2)
    if (a.M <= 16 && !force_ks) {
        if (a.K <= 4096 && a.K >= 2048 && (a.n0 | a.n1 | a.n2 | a.n3) % 32 == 0 && few_rows_env().wo_ahead)
            return kq::submit<Q8SplitKernel<1, 1, Hint::none, false, 2, 2, true>>(q, a, width);
        if (a.K > 4096 && a.K <= 8192 && !kq::wide_norm(width, a.K) && few_rows_env().qkv_ks1)
            return kq::submit<Q8SplitKernel<1, 1>>(q, a, width);
    }
    // Wave-2Y: three threads for Q, K, V alone (4608 columns). The standalone gate (4096) keeps its four until it is measured on Q8_0_P.
    if (!force_ks && width == 4608 && kq::m32_few_columns(width, a.K, a.M)) return kq::submit<Q8SplitKernel<kq::kM32Q8Ks, 2>>(q, a, width);
    // Wave-2X cold-DRAM ABBA: at MT=4, only wide_norm WK>=2 (qkv_gate Q8_0_P: x1.06-1.08) beat WM=2.
    // WK=1 (qkv_ks1/wo_ahead) regressed 20-27%; !wide_norm WK=2/4 regressed 1-6% on Q8+Q6.
    const auto split = [&]<int WK>() {
        if (a.M <= 16) kq::submit<Q8SplitKernel<WK, 1>>(q, a, width);
        else if (m32 && WK >= 2 && kq::wide_norm(width, a.K)) kq::submit<Q8SplitKernel<WK, 1, Hint::none, false, 4>>(q, a, width);
        else kq::submit<Q8SplitKernel<WK, 2>>(q, a, width);
    };
    if (a.M <= kq::kSplitRows) {
        switch (force_ks ? force_ks : split_ks(width, a.K)) {
            case 1: return split.template operator()<1>();
            case 2: return split.template operator()<2>();
            case 4: return split.template operator()<4>();
            default: return split.template operator()<8>();
        }
    }
    if (a.M <= 128) kq::submit<Q8TeamKernel<4>>(q, a, width);
    else if (a.M <= 256) kq::submit<Q8TeamKernel<8>>(q, a, width);
    else kq::submit<Q8TeamKernel<16>>(q, a, width);
}

// The outputs against each other, the weights and the rounded rows.
inline bool spans_apart(const Mats& mats, const i8fast::Span& room, int K, int M) noexcept {
    const auto overlaps = [](const i8fast::Span& a, const i8fast::Span& b) noexcept {
        return uintptr_t(a.p) < uintptr_t(b.p) + b.n && uintptr_t(b.p) < uintptr_t(a.p) + a.n;
    };
    for (int j = 0; j < mats.count; ++j)
        if (!i8fast::spans_ok({{mats.w[j], weight_bytes(mats.n[j], K)}}, 0)) return false;
    for (int i = 0; i < mats.count; ++i) {
        const i8fast::Span yi{mats.y[i], i8fast::row_floats(M, mats.n[i])};
        if (!i8fast::spans_ok({yi, room}, 2)) return false;
        for (int j = 0; j < mats.count; ++j) {
            if (i < j && overlaps(yi, {mats.y[j], i8fast::row_floats(M, mats.n[j])})) return false;
            if (overlaps(yi, {mats.w[j], weight_bytes(mats.n[j], K)})) return false;
            if (i == 0 && overlaps(room, {mats.w[j], weight_bytes(mats.n[j], K)})) return false;
        }
        if (M > kq::kSplitRows && mats.n[i] % 32) return false;   // two column tiles per work-group
    }
    return true;
}
// Whether try_int8() takes this call on an in-order queue. x is not looked at with `same`. p32_in: as in kq::int8_ok.
inline bool int8_ok(const Mats& mats, const float* x, const void* scratch, size_t cap, int K, int M, bool same, bool p32_in = false) noexcept {
    if (!(p32_in ? kq::p32_shape_ok(M, K) : kq::int8_shape_ok(M, K))) return false;
    const size_t need = p32_in ? kq::p32_scratch_bytes(M, K) : kq::scratch_bytes(M, K);
    if (cap < need || !mats_ok(mats, K, M)) return false;
    const i8fast::Span room{scratch, need};
    return (same ? i8fast::spans_ok({room}, 0) : i8fast::spans_ok({room, {x, i8fast::row_floats(M, K)}}, 1)) && spans_apart(mats, room, K, M);
}
// The same for try_int8_p32().
inline bool int8_p32_ok(const Mats& mats, const void* rows, size_t cap, int K, int M) noexcept {
    const size_t need = kq::p32_scratch_bytes(M, K);
    return need && cap >= need && mats_ok(mats, K, M) && i8fast::spans_ok({{rows, need}}, 0) && spans_apart(mats, {rows, need}, K, M);
}

// y[i] = x . W[i]^T. x and every output must not overlap the scratch, which holds kq::scratch_bytes(M, K), or kq::p32_scratch_bytes(M, K)
// with p32_in. same: it still holds the rounded rows of this x in that layout, from here or from kq::try_int8, and x is not read.
// force_ks: only for scales per 256 K.
// narrow_wk: B70_MUSE_Q8P_NARROW_WK (read by the caller in muse_glimmer_graph.hpp; 0 = legacy int8_rows(), 13 or 26 for narrow_wk_shape()).
// Never affects p32_in or force_ks; `same` reuse of the already-rounded rows in scratch is unchanged.
[[nodiscard]] inline bool try_int8(sycl::queue& q, const Mats& mats, const float* x, void* scratch, size_t cap, int K, int M, bool same,
                                   int force_ks = 0, bool p32_in = false, int narrow_wk = 0) {
    if (!q.is_in_order() || (p32_in && force_ks) || !q8p::int8_ok(mats, x, scratch, cap, K, M, same, p32_in)) return false;
    if (!same) {
        if (p32_in) kq::launch_quant_p32(q, x, scratch, M, K);
        else kq::launch_quant(q, x, scratch, M, K);
    }
    Args a = kq::args(mats, K, M);
    a.x = static_cast<const int8_t*>(scratch);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
    a.pad = kq::pad32(M);
    if (p32_in) project_p32(q, a, mats.width());
    else int8_rows(q, a, mats.width(), force_ks, narrow_wk);
    return true;
}

// Threads that split the K of 16 columns in MixedSplitKernel, for each side. False: a pair of types without such a launch. Measured on
// Q, K, V (4608 columns) and the attention gate (4096), test_muse_2h_mixed_qkv_hybrid_kv_gpu.cpp, stage sweep_qkv (cold DRAM):
//   Q8_0_P + Q6_K: separate 121.4 us vs best fused WK=4:3 123.1 us (0.986x) -> disabled
//   Q8_0_P + Q5_K: separate 114.9 us vs best fused WK=4:3 116.4 us (0.987x) -> disabled
//   Q6_K   + Q5_K: separate  94.8 us vs      fused WK=3:3  92.3 us (1.028x) -> enabled
struct MixedKs {
    int a = 0, b = 0;
    constexpr explicit operator bool() const noexcept { return a != 0; }
    constexpr int threads() const noexcept { return std::lcm(a, b); }   // of a work-group
};
inline constexpr MixedKs mixed_ks(uint32_t a, uint32_t b) noexcept {
    if (a == GGML_Q6_K && b == GGML_Q5_K) return {3, 3};
    return {};
}
// The most rows of try_mixed_int8().
inline int mixed_rows() { return kq::m32_split_env() ? kq::kSplitRows : 16; }
// Whether try_mixed_int8() takes one to three matrices of one type and one of another. x is not looked at with `same`.
inline bool mixed_qkv_ok(const sycl::queue& q, const Mats& ma, const Mats& mb, const float* x, const void* scratch, size_t cap, int K, int M,
                         bool same) {
    const MixedKs ks = mixed_ks(ma.type, mb.type);
    if (!q.is_in_order() || !ks || ma.count < 1 || ma.count > 3 || mb.count != 1 || M < 2 || M > mixed_rows()) return false;
    if (K < 256 || K % 256 || K > kq::kMaxK || cap < kq::scratch_bytes(M, K)) return false;
    const auto side_ok = [&](const Mats& m) { return m.type == GGML_Q8_0_P ? q8p::mats_ok(m, K, M) : kq::mats_ok(m, K, M, false); };
    if (!side_ok(ma) || !side_ok(mb) || ma.n[3] != 0) return false;
    int64_t wa = 0, wb = 0;
    for (int j = 0; j < ma.count; ++j) wa += ma.n[j];
    for (int j = 0; j < mb.count; ++j) wb += mb.n[j];
    if (wa <= 0 || wb <= 0 || wa > std::numeric_limits<int>::max() - wb) return false;
    if (wa % (16 * (ks.threads() / ks.a)) || wb % (16 * (ks.threads() / ks.b))) return false;   // whole work-groups
    i8fast::Span s[10];   // written: the outputs and the rounded rows. Then the weights and x
    for (auto& v : s) v = {scratch, 0};
    const auto put = [&](int i, const Mats& m, int j) {
        s[i] = {m.y[j], i8fast::row_floats(M, m.n[j])};
        s[5 + i] = {m.w[j], m.type == GGML_Q8_0_P ? weight_bytes(m.n[j], K) : kq::weight_bytes(m.type, m.n[j], K)};
    };
    for (int j = 0; j < ma.count; ++j) put(j, ma, j);
    put(3, mb, 0);
    s[4] = {scratch, kq::scratch_bytes(M, K)};
    if (!same) s[9] = {x, i8fast::row_floats(M, K)};
    return i8fast::spans_ok(s, 5);
}
// y = x . W^T for all of them in one launch. x, scratch, cap and same as in try_int8(). False: nothing was submitted.
[[nodiscard]] inline bool try_mixed_int8(sycl::queue& q, const Mats& ma, const Mats& mb, const float* x, void* scratch, size_t cap, int K, int M,
                                         bool same) {
    if (!mixed_qkv_ok(q, ma, mb, x, scratch, cap, K, M, same)) return false;
    const auto go = [&]<class A, class B>() {
        constexpr MixedKs ks = mixed_ks(A::TYPE, B::TYPE);
        if constexpr (!bool(ks)) {
            return false;
        } else {
            if (!same) kq::launch_quant(q, x, scratch, M, K);
            Args a = kq::args(ma, K, M);   // e3 = the columns of ma, whose fourth place is free
            a.w3 = mb.w[0], a.y3 = mb.y[0], a.n3 = mb.n[0];
            a.x = static_cast<const int8_t*>(scratch);
            a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
            a.pad = kq::pad32(M);
            if (kq::m32_split(M)) submit_mixed<MixedSplitKernel<A, B, ks.a, ks.b, 4>>(q, a);
            else submit_mixed<MixedSplitKernel<A, B, ks.a, ks.b>>(q, a);
            return true;
        }
    };
    if (ma.type == GGML_Q6_K && mb.type == GGML_Q5_K) return go.template operator()<kq::Q6, kq::Q5>();
    if (ma.type == GGML_Q8_0_P && mb.type == GGML_Q6_K) return go.template operator()<Q80, kq::Q6>();
    if (ma.type == GGML_Q8_0_P && mb.type == GGML_Q5_K) return go.template operator()<Q80, kq::Q5>();
    return false;
}

// As kq::try_int8_p32.
[[nodiscard]] inline bool try_int8_p32(sycl::queue& q, const Mats& mats, const void* rows, size_t cap, int K, int M) {
    if (!q.is_in_order() || !q8p::int8_p32_ok(mats, rows, cap, K, M)) return false;
    Args a = kq::args(mats, K, M);
    a.x = static_cast<const int8_t*>(rows);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
    a.pad = kq::pad32(M);
    project_p32(q, a, mats.width());
    return true;
}

} // namespace b70::muse::q8p
#endif
