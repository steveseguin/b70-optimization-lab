#pragma once
// Wave-28B: dense Q8_0_P projections of DeepSeek-V4.1 (Balanced / Speed, M >= 17) as s8 x s8 -> s32 DPAS.
//
// The weights stay the planar GGML_Q8_0_P bytes: [N, K] int8, then [N, K / 32] FP16 scales. A transposed 2D load of a
// K = 32 block is already the VNNI operand. The activations are rounded to 8 bits with one scale per row (per row and
// group for wo_a), in scratch the graph already owns.
//
// Each block has its own d. The DPAS starts from the bits of 1.5 * 2^23, so its s32 result read as FP32 is
// 1.5 * 2^23 + sum, exact for |sum| <= 32 * 127 * 128 < 2^22, and no conversion is needed (the qwen4_q8p Wave-26M
// trick). The rows hold odd K blocks negated and those blocks are added with -d; the constants nearly cancel along K
// and the rest is subtracted at the end.
//
// Lossy against the FP16 kernels, so only non-verify Balanced / Speed steps may use it. B70_DSV41_Q8P_INT8_XMX=0
// restores the FP16 path everywhere. Work-group shapes that fill a hardware wave (Wave-28M) do not help here: the weight
// reads are the limit, unlike in deepseek41_q6k5k_int8_fast.hpp. The *_wins gates hold the Card-4 cold-DRAM ABBA result per shape.
#include "deepseek41_unsloth_bal_decode.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace b70::dsv41_q8p_int8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace bal = ::b70::dsv41_unsloth_bal;
using hf = sycl::half;
using Props = bal::detail::Props;

inline constexpr int kMinRows = 17;
inline constexpr int kBias = 0x4b400000;                // 12582912.0f = 1.5 * 2^23
inline constexpr uint32_t kHalfMaxBits = 0x477fe000u;   // 65504.0f

inline size_t pad32(int M) noexcept { return (size_t(M) + 31) / 32 * 32; }
// Bytes of the int8 rows [M, G K] and the FP32 scales [G, pad32(M)] behind them.
inline size_t rows_bytes(int M, int K, int G = 1) noexcept { return size_t(M) * K * G + pad32(M) * G * 4; }
inline bool al64(const void* p) noexcept { return p && (uintptr_t(p) & 63u) == 0; }

// One rounded activation matrix. K * G is a multiple of 64, so the scales stay aligned.
struct Rows {
    int8_t* x = nullptr;
    float* scale = nullptr;
};
inline Rows rows_at(void* base, int M, int K, int G = 1) noexcept {
    auto* x = static_cast<int8_t*>(base);
    return {x, reinterpret_cast<float*>(x + size_t(M) * K * G)};
}

template <int N>
ESIMD_INLINE es::simd<hf, N> to_half(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {   // clamps, keeps NaN
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu;
    const es::simd<uint32_t, N> top = (u & 0x80000000u) | kHalfMaxBits;
    u.merge(top, (a > kHalfMaxBits) & (a <= 0x7f800000u));
    const es::simd<float, N> c = u.template bit_cast_view<float>();
    return es::simd<hf, N>(c);
}

// Wave-29M: the rotated query (RAW) keeps the plain conversion of the MLA kernels that used to do it (+-Inf past 65504).
template <bool RAW, int N>
ESIMD_INLINE es::simd<hf, N> half_out(const es::simd<float, N>& v) SYCL_ESIMD_FUNCTION {
    if constexpr (RAW) return es::simd<hf, N>(v);
    else return to_half<N>(v);
}

// ---------------------------------------------------------------------------------------------------------------------
// Activations -> int8 rows. +-Inf and values beyond 65504 count as 65504, a row with a NaN gets the scale NaN, a row
// below 1e-30 becomes zero.
// ---------------------------------------------------------------------------------------------------------------------
template <class S>
struct FromRows {
    using T = S;
    const T* x;
    ESIMD_INLINE es::simd<T, 128> load(size_t o) const SYCL_ESIMD_FUNCTION {
        return es::block_load<T, 128>(x + o, es::properties{es::alignment<64>});
    }
};

// Wave-28V: rows of MXFP8 file bytes (GGUF type 43), blocks of one E8M0 scale and 32 E4M3FN codes in 33 bytes. raw is
// 4-byte aligned, o a multiple of 128 and K of 256. The FP32 bits are those of dsv41_engram::mxfp8_dequant_row. Every
// product is exact (4 significant bits), so integer arithmetic gives them whatever the FTZ mode: the smallest is 2^-136.
struct FromMxfp8 {
    using T = float;
    static constexpr int kBlock = 33, kGroup = 4 * kBlock;   // bytes per 32 and per 128 elements
    const uint8_t* raw;
    ESIMD_INLINE es::simd<float, 128> load(size_t o) const SYCL_ESIMD_FUNCTION {
        const auto* p = reinterpret_cast<const uint32_t*>(raw + o / 128 * kGroup);   // 132 bytes: always whole dwords
        constexpr auto al = es::properties{es::alignment<4>};
        es::simd<uint32_t, 33> v;
        v.template select<32, 1>(0) = es::block_load<uint32_t, 32>(p, al);
        v.template select<1, 1>(32) = es::block_load<uint32_t, 1>(p + 32, al);
        auto bytes = v.template bit_cast_view<uint8_t>();
        es::simd<uint32_t, 128> out;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t e = uint8_t(bytes[b * kBlock]);
            const es::simd<uint32_t, 32> q = es::simd<uint8_t, 32>(bytes.template select<32, 1>(b * kBlock + 1));
            const es::simd<uint32_t, 32> mag = q & 0x7fu, sign = (q & 0x80u) << 24;
            // Codes below 8 are man * 2^-9: normalized through a normal FP32 number.
            es::simd<uint32_t, 32> t = (mag << 20) + (120u << 23);
            es::simd<float, 32> f = es::simd<float, 32>(mag) * 0x1p-9f;
            t.merge(f.template bit_cast_view<uint32_t>(), mag < 8u);
            // t * 2^(e - 127): a new exponent, a shifted subnormal, or Inf.
            const es::simd<int32_t, 32> x = es::simd<int32_t, 32>(t >> 23) + (int32_t(e) - 127);
            // The unsigned minimum is the Inf case. One more masked merge for it, or a branch on e, crashes ocloc
            // (IGC 2.43.9).
            es::simd<uint32_t, 32> r = es::min<uint32_t>(es::simd<uint32_t, 32>(t + ((e - 127u) << 23)),
                                                         es::simd<uint32_t, 32>(0x7f800000u));
            const es::simd<uint32_t, 32> sub = ((t & 0x7fffffu) | 0x800000u) >> es::simd<uint32_t, 32>((1 - x) & 31);
            r.merge(sub, x <= 0);
            r.merge(0u, mag == 0u);
            r |= sign;
            r.merge(0x7fc00000u, es::simd_mask<32>(e == 255u));
            r.merge(sign | 0x7fc00000u, mag == 0x7fu);   // last: the CPU product keeps the code's NaN
            out.template select<32, 1>(b * 32) = r;
        }
        return out.template bit_cast_view<float>();
    }
};

// dst [M, K] FP32 = the decoded rows raw [M, K / 128 * 132]. K / 256 threads per row, disjoint buffers.
struct Mxfp8Kernel : Props {
    FromMxfp8 src;
    float* y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t o = it.get_global_linear_id() * 256;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const es::simd<float, 128> v = src.load(o + size_t(i) * 128);
            es::block_store<float, 128>(y + o + size_t(i) * 128, v, al);
        }
    }
};
inline void launch_mxfp8_to_f32(sycl::queue& q, const uint8_t* raw, float* dst, int M, int K) {
    if (!q.is_in_order() || !raw || !dst || M <= 0 || K < 256 || (K & 255) || (uintptr_t(raw) & 3u) || !al64(dst))
        throw std::invalid_argument("launch_mxfp8_to_f32: invalid queue, shape, pointer, or alignment");
    const size_t rows = size_t(M), cols = size_t(K);
    if (cols / 128 > SIZE_MAX / 132 || rows > SIZE_MAX / ((cols / 128) * 132) ||
        cols > SIZE_MAX / sizeof(float) || rows > SIZE_MAX / (cols * sizeof(float)))
        throw std::invalid_argument("launch_mxfp8_to_f32: byte size overflow");
    const size_t raw_bytes = rows * (cols / 128) * 132;
    const size_t dst_bytes = rows * cols * sizeof(float);
    const uintptr_t r0 = uintptr_t(raw), d0 = uintptr_t(dst);
    if (raw_bytes > UINTPTR_MAX - r0 || dst_bytes > UINTPTR_MAX - d0 || !(r0 + raw_bytes <= d0 || d0 + dst_bytes <= r0))
        throw std::invalid_argument("launch_mxfp8_to_f32: address overflow or overlapping buffers");
    const size_t wg = cols / 256;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(wg * rows, wg), Mxfp8Kernel{{}, {raw}, dst}));
}

// A work-group owns one row of one group; its K / CH threads share the maximum through SLM.
template <class Src, int CH>
struct QuantKernel : Props {
    using T = typename Src::T;
    using U = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    static constexpr int B = 128;
    static constexpr U kAbs = U(~U(0)) >> 1, kInf = sizeof(T) == 2 ? U(0x7c00u) : U(0x7f800000u);
    Src src;
    int8_t* y;
    float* scale;
    int K, G, M, mp;   // mp = pad32(M)
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<128>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int row = int(it.get_group(0)), t = int(it.get_local_id(0)), n = K / CH;
        const size_t o = size_t(row) * K + size_t(t) * CH;
        es::simd<T, CH> h;
        es::simd<U, B> a = U(0);   // the largest |x| as bits: NaN > Inf > every number
        #pragma unroll
        for (int k = 0; k < CH; k += B) {
            es::simd<T, B> v = src.load(o + k);
            h.template select<B, 1>(k) = v;
            const es::simd<U, B> u = v.template bit_cast_view<U>();
            a = es::max<U>(a, es::simd<U, B>(u & kAbs));
        }
        uint32_t top = es::hmax<U>(a);
        if (n > 1) {
            es::slm_block_store<uint32_t, 1>(uint32_t(t) * 4u, es::simd<uint32_t, 1>(top),
                                             es::properties{es::alignment<4>});
            es::barrier();
            const es::simd<uint32_t, 16> all = es::slm_block_load<uint32_t, 16>(0, al);
            #pragma unroll 1
            for (int i = 0; i < n; ++i) top = std::max(top, uint32_t(all[i]));
        }
        const bool nan = top > uint32_t(kInf);
        float mag;
        if constexpr (sizeof(T) == 2) mag = float(sycl::bit_cast<hf>(uint16_t(std::min(top, 0x7bffu))));
        else mag = sycl::bit_cast<float>(std::min(top, kHalfMaxBits));
        const bool zero = nan || mag < 1e-30f;
        const float inv = zero ? 0.0f : 127.0f / mag;
        if (t == 0)
            scale[size_t(row % G) * mp + row / G] = nan ? sycl::bit_cast<float>(0x7fc00000u)
                                                        : zero ? 0.0f : mag * (1.0f / 127.0f);
        // The last 32-row tile of a ragged M loads all 32 scales: the last row of every group clears the padding.
        if (t == 0 && row / G == M - 1) {
            #pragma unroll 1
            for (int m = M; m < mp; ++m) scale[size_t(row % G) * mp + m] = 0.0f;
        }
        es::simd<float, B> mul = inv;
        mul.template select<32, 1>(32) = -inv;
        mul.template select<32, 1>(96) = -inv;
        #pragma unroll
        for (int k = 0; k < CH; k += B) {
            es::simd<int8_t, B> b = int8_t(0);
            if (!zero) {
                const es::simd<float, B> r = es::rnde<float>(es::simd<float, B>(h.template select<B, 1>(k)) * mul);
                b = es::simd<int8_t, B>(es::simd<float, B>(es::min(es::max(r, -127.0f), 127.0f)));
            }
            es::block_store<int8_t, B>(y + o + k, b, al);
        }
    }
};

template <class Src>
inline void launch_quant(sycl::queue& q, const Src& src, const Rows& r, int M, int K, int G = 1) {
    const auto go = [&]<int CH>() {
        const size_t wg = size_t(K / CH);
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(wg * M * G, wg),
                                        QuantKernel<Src, CH>{{}, src, r.x, r.scale, K, G, M, int(pad32(M))}));
    };
    if constexpr (sizeof(typename Src::T) == 2) {
        if (K % 2048 == 0) return go.template operator()<2048>();
    }
    if (K % 512 == 0) go.template operator()<512>();
    else go.template operator()<256>();
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------------------------------------------------
// Two planes on one X (columns [0, N0) -> W0 / Y0, then W1 / Y1; N1 = 0 for one plane), or G planes of N0 columns back
// to back, each with its own K columns of X, N0 columns of Y and row of scales. cs: forward RoPE table of the last 64
// dims of every 512-column head. zero is always 0: see dsv41_unsloth_bal::detail::rope16.
template <class T>
struct Args {
    const uint8_t *W0, *W1;
    const int8_t* X;
    const float* scale;
    T *Y0, *Y1;
    const float* cs;
    int N0, N1, K, M, G;
    uint32_t zero;
};
template <class T>
struct Plane {
    const uint32_t *w, *d;
    const uint32_t* x;
    const float* scale;
    T* y;
    unsigned ww, dw, nh, xw, mh, xp;
    int N, n0, yp;
};
template <class T>
ESIMD_INLINE Plane<T> plane(const Args<T>& a, int col) SYCL_ESIMD_FUNCTION {   // col: first column of the work-group
    Plane<T> p;
    const int g = a.G > 1 ? col / a.N0 : 0;
    const bool second = a.G == 1 && col >= a.N0;
    p.N = second ? a.N1 : a.N0;
    p.n0 = second ? col - a.N0 : col - g * a.N0;
    const uint8_t* w = (second ? a.W1 : a.W0) + size_t(g) * (size_t(a.N0) * a.K / 32 * 34);
    p.w = reinterpret_cast<const uint32_t*>(w);
    p.d = reinterpret_cast<const uint32_t*>(w + size_t(p.N) * a.K);
    p.x = reinterpret_cast<const uint32_t*>(a.X + size_t(g) * a.K);
    p.scale = a.scale + size_t(g) * ((a.M + 31) / 32 * 32);
    p.y = (second ? a.Y1 : a.Y0) + size_t(g) * a.N0;
    p.yp = p.N * a.G;
    p.ww = unsigned(a.K) - 1u;
    p.dw = unsigned(a.K / 16) - 1u;
    p.nh = unsigned(p.N) - 1u;
    p.xw = unsigned(a.K) - 1u;
    p.xp = unsigned(a.K * a.G) - 1u;
    p.mh = unsigned(a.M) - 1u;
    return p;
}

// d of the K = 32 blocks 2 p and 2 p + 1 of 16 columns from n.
template <class T>
ESIMD_INLINE es::simd<float, 32> load_d2(const Plane<T>& p, int pair, int n) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> v = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(p.d, p.dw, p.nh, p.dw, pair, n);
    auto h = v.template bit_cast_view<hf>();
    es::simd<float, 32> d;
    d.template select<16, 1>(0) = es::simd<float, 16>(es::simd<hf, 16>(h.template select<16, 2>(0)));
    d.template select<16, 1>(16) = es::simd<float, 16>(es::simd<hf, 16>(h.template select<16, 2>(1)));
    return d;
}

// acc += d * (bias + dpas). d is negative for odd blocks.
ESIMD_INLINE void mac(es::simd<float, 128>& acc, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w,
                      const es::simd<int8_t, 256>& a, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, a);
    es::simd<float, 128> f = s.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(f.template select<16, 1>(r * 16), d,
                                                                 acc.template select<16, 1>(r * 16));
}

// 8 x C tile at (row m, column n) of an [M, pitch] matrix; rows from M on are not written.
template <class T, int C>
ESIMD_INLINE void store_tile(const Plane<T>& p, int M, int m, int n, es::simd<T, 8 * C> v) SYCL_ESIMD_FUNCTION {
    if (m + 8 <= M) {
        const unsigned w = unsigned(p.N * sizeof(T)) - 1u, pitch = unsigned(p.yp * sizeof(T)) - 1u;
        esx::lsc_store_2d<T, C, 8>(p.y, w, p.mh, pitch, n, m, v);
        return;
    }
    #pragma unroll 1
    for (int r = 0; r < 8; ++r)
        if (m + r < M)
            es::block_store<T, C>(p.y + size_t(m + r) * p.yp + n, es::simd<T, C>(v.template select<C, 1>(r * C)));
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-28S (B70_DSV41_WOAB_V2): the cat rows between wo_a and wo_b, rounded in the epilogue of wo_a. A wo_a work-group
// holds whole 32-K blocks of wo_b, so every (row, block) has its own scale and no thread needs the maximum of the row.
// Tile (32 rows, 32 K) = int8 [32][32], then 32 FP32 scales, at (row / 32 * 256 + K / 32) * kCatTile. The rows of the last
// tile from M on are written too. The scales keep 22 significant bits, so that s * kBias is exact and mac_cat takes the
// bias off exactly (one mad): blocks need no alternating sign here.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kCatK = 8192, kCatTile = 32 * 32 + 32 * 4, kCatBlocks = kCatK / 32;
inline size_t cat_bytes(int M) noexcept { return pad32(M) * kCatBlocks * (kCatTile / 32); }
template <class P>
ESIMD_INLINE P* cat_tile(P* base, int m0, int block) SYCL_ESIMD_FUNCTION {
    static_assert(sizeof(P) == 1);
    return base + size_t(m0 / 32 * kCatBlocks + block) * kCatTile;
}
// R rows of 32 columns -> int8 rows and their scales, with the rules of QuantKernel (+-Inf was clamped by to_half).
template <int R>
ESIMD_INLINE void round_cat(const es::simd<hf, R * 32>& v, es::simd<int8_t, R * 32>& x,
                            es::simd<float, R>& scale) SYCL_ESIMD_FUNCTION {
    es::simd<hf, R * 32> h = v;
    es::simd<uint16_t, R * 32> u = h.template bit_cast_view<uint16_t>() & uint16_t(0x7fff);
    es::simd<uint16_t, R> top;
    #pragma unroll
    for (int r = 0; r < R; ++r) top[r] = es::hmax<uint16_t>(es::simd<uint16_t, 32>(u.template select<32, 1>(r * 32)));
    es::simd<uint16_t, R> fin = es::min<uint16_t>(top, es::simd<uint16_t, R>(uint16_t(0x7bff)));
    es::simd<float, R> mag = es::simd<hf, R>(fin.template bit_cast_view<hf>());
    const es::simd_mask<R> nan = top > uint16_t(0x7c00), none = nan | (mag < 1e-30f);
    mag.merge(1.0f, none);
    es::simd<float, R> inv = 127.0f / mag, s = mag * (1.0f / 127.0f);
    es::simd<uint32_t, R> sb = s.template bit_cast_view<uint32_t>() & 0xfffffffcu;
    sb.merge(0u, none);
    sb.merge(0x7fc00000u, nan);
    scale = sb.template bit_cast_view<float>();
    inv.merge(0.0f, none);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (none[r]) {
            x.template select<32, 1>(r * 32) = int8_t(0);
            continue;
        }
        const es::simd<float, 32> f = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(h.template select<32, 1>(r * 32)) * float(inv[r])));
        x.template select<32, 1>(r * 32) = es::simd<int8_t, 32>(es::simd<float, 32>(es::min(es::max(f, -127.0f), 127.0f)));
    }
}
// acc += d * s[row] * dpas.
ESIMD_INLINE void mac_cat(es::simd<float, 128>& acc, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w,
                          const es::simd<int8_t, 256>& a, const es::simd<float, 16>& d,
                          const es::simd<float, 8>& s, const es::simd<float, 8>& off) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, a);
    es::simd<float, 128> f = i.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const es::simd<float, 16> g = esx::fma<float, 16>(f.template select<16, 1>(r * 16), s.template replicate_w<16, 1>(r), off.template replicate_w<16, 1>(r));
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(g, d, acc.template select<16, 1>(r * 16));
    }
}

inline constexpr int rope_tile(int n) { return (n / 16) % (bal::kHeadDim / 16) - (bal::kHeadDim - bal::kRopeDim) / 16; }

// Many rows. A thread owns 32 rows x 16 columns, a work-group 32 WM rows x 16 WN columns. Its threads share the weights
// and the FP32 d of 256 columns of K through SLM, in three buffers with a split barrier: a thread only waits when a
// neighbour is a whole step behind. FP16 results: two threads swap tiles through SLM, so that every store covers whole
// cache lines.
template <int WM, int WN, class T, bool ROPE = false>
struct TeamKernel : Props {
    static constexpr bool HALF = !std::is_same_v<T, float>;
    static_assert(!HALF || WN == 2);
    static constexpr int kWM = WM, kWN = WN, MT = 4, WG = WM * WN, ROWS = 32 * WM, COLS = 16 * WN, NB = 3;
    // At most 2 KB of SLM per thread, so that every hardware thread of an Xe core can be resident.
    static constexpr int KC = WM < 4 ? 64 : (WM >= 8 ? 256 : 128) / (HALF && WM < 16 ? 2 : 1);
    static constexpr uint32_t DOFF = COLS * KC, BUF = DOFF + WN * (KC / 32) * 64;
    static constexpr uint32_t SWAP = NB * BUF, SLM = SWAP + (HALF ? WG * MT * 256 : 0);
    static_assert(SLM <= 2048 * WG && WG <= 64);
    Args<T> a;

    ESIMD_INLINE void stage(const Plane<T>& p, int t, int k0, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = t; u < WN * (KC / 64); u += WG) {
            const int c = u % WN, kp = u / WN, n = p.n0 + c * 16;
            es::simd<float, 32> d = load_d2(p, k0 / 64 + kp, n);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t i = uint32_t((kp * 2 + h) * WN + c);
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    p.w, p.ww, p.nh, p.ww, k0 / 4 + (kp * 2 + h) * 8, n);
                es::slm_block_store<uint32_t, 64>(buf + i * 512u, w.template select<64, 1>(0), al);
                es::slm_block_store<uint32_t, 64>(buf + i * 512u + 256u, w.template select<64, 1>(64), al);
                es::slm_block_store<float, 16>(buf + DOFF + i * 64u, d.template select<16, 1>(h * 16), al);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lm = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = lm * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + lm * 32;
        const Plane<T> p = plane(a, int(it.get_group(1)) * COLS);
        const int n0 = p.n0 + ln * 16;
        const bool live = m0 < M;   // the others still stage and meet every barrier

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        es::simd<float, 16> dsum = 0.0f;
        const es::simd<int32_t, 128> bias = kBias;

        const int blocks = a.K / KC;
        stage(p, t, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < blocks) stage(p, t, (b + 1) * KC, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 64; ++j) {
                    es::simd<uint32_t, 128> x[MT];   // [K, K + 32][8 rows][32]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        x[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 2, false, false>(
                            p.x, p.xw, p.mh, p.xp, (b * KC + j * 64) / 4, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t i = uint32_t((j * 2 + h) * WN + ln);
                        es::simd<int8_t, 512> w;
                        w.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(buf + i * 512u, al);
                        w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + i * 512u + 256u, al);
                        es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + i * 64u, al);
                        if (h) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi)
                            mac(acc[mi], bias, w, x[mi].template bit_cast_view<int8_t>().template select<256, 1>(h * 256), d);
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (live) {
            const es::simd<float, 32> s = es::block_load<float, 32>(p.scale + m0);
            const es::simd<float, 16> neg = -sycl::bit_cast<float>(kBias);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int m = m0 + mi * 8;
                es::simd<float, 128> y;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    y.template select<16, 1>(r * 16) =
                        esx::fma<float, 16>(dsum, neg, acc[mi].template select<16, 1>(r * 16)) * float(s[mi * 8 + r]);
                if constexpr (ROPE) {
                    const int rt = rope_tile(n0);
                    if (rt >= 0) {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            if (m + r < M)
                                y.template select<16, 1>(r * 16) = bal::detail::rope16(
                                    y.template select<16, 1>(r * 16), a.cs + size_t(m + r) * bal::kCsPitch, rt, a.zero);
                    }
                }
                if constexpr (HALF)
                    es::slm_block_store<hf, 128>(SWAP + uint32_t((lm * MT + mi) * 2 + ln) * 256u, half_out<ROPE, 128>(y), al);
                else store_tile<T, 16>(p, M, m, n0, y);
            }
        }
        if constexpr (HALF) {
            es::barrier();
            if (live) {
                #pragma unroll
                for (int i = 0; i < MT / 2; ++i) {
                    const int mi = ln * (MT / 2) + i;
                    const uint32_t o = SWAP + uint32_t(lm * MT + mi) * 512u;
                    es::simd<hf, 128> l = es::slm_block_load<hf, 128>(o, al), r = es::slm_block_load<hf, 128>(o + 256u, al);
                    es::simd<hf, 256> v;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v.template select<16, 1>(j * 32)      = l.template select<16, 1>(j * 16);
                        v.template select<16, 1>(j * 32 + 16) = r.template select<16, 1>(j * 16);
                    }
                    store_tile<hf, 32>(p, M, m0 + mi * 8, p.n0, v);
                }
            }
        }
    }
};

// Wave-29D (B70_DSV41_TEAM_PIPE_FAST): the sums of TeamKernel in the same order, so equal bits, with 32 rows x 32 columns per
// thread instead of 32 x 16: a DPAS then needs 256 B of loads, not 384 B. The registers are full: X comes 32 K at a time and
// two DPAS are in flight. Half as many threads, so it only wins where TeamKernel leaves its threads idle or waiting on loads.
// On a B70 that is 129 .. 256 rows for wo_b and the shared experts, and most widths of wo_a, whose FP16 rows are whole cache
// lines here and need no exchange. Lost against TeamKernel: DPAS before their FMAs at 16 columns (0.95-1.03x), 64 rows x 16
// columns, X through SLM, two buffers with a full barrier, wider or lower groups, weight and activation prefetch.
//
// F reads the weights: plane(args, column), and unit(plane, K, column, k, put) with put(block & 3, w, d) for every 32-K
// block of the F::UK K x 16 columns at k.
struct Q8Tiles {
    static constexpr int UK = 64;
    template <class T>
    ESIMD_INLINE static Plane<T> plane(const Args<T>& a, int col) SYCL_ESIMD_FUNCTION { return dsv41_q8p_int8::plane(a, col); }
    template <class T, class P>
    ESIMD_INLINE static void unit(const Plane<T>& p, int, int n, int k, P&& put) SYCL_ESIMD_FUNCTION {
        es::simd<float, 32> d = load_d2(p, k / 64, n);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(p.w, p.ww, p.nh, p.ww, k / 4 + h * 8, n);
            es::simd<int8_t, 512> b = w.template bit_cast_view<int8_t>();
            put((k / 32 + h) & 3, b, es::simd<float, 16>(d.template select<16, 1>(h * 16)));
        }
    }
};
template <class F, int WM, int WN, int KC, class T>
struct WideTileKernel : Props {
    static constexpr bool HALF = !std::is_same_v<T, float>;
    static constexpr int kWM = WM, kWN = WN, WG = WM * WN, ROWS = 32 * WM, COLS = 32 * WN, MT = 4, NT = 2, NB = 3;
    static constexpr int CT = NT * WN, KB = KC / 32, UNITS = CT * (KC / F::UK);
    static constexpr uint32_t DOFF = CT * KB * 512, BUF = DOFF + CT * KB * 64, SLM = NB * BUF;
    static_assert(KC >= 128 && KC % 128 == 0 && KC <= 256 && F::UK % 32 == 0 && KC % F::UK == 0 && WG <= 64 && SLM <= 64 * 1024);
    Args<T> a;

    ESIMD_INLINE void stage(const Plane<T>& p, int t, int b, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + b * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % CT, k = b * KC + u / CT * F::UK;
            F::unit(p, a.K, p.n0 + c * 16, k, [&](int i, es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
                const uint32_t o = uint32_t(((k / 32) % KB / 4 * 4 + i) * CT + c);
                es::slm_block_store<int8_t, 256>(buf + o * 512u, w.template select<256, 1>(0), al);
                es::slm_block_store<int8_t, 256>(buf + o * 512u + 256u, w.template select<256, 1>(256), al);
                es::slm_block_store<float, 16>(buf + DOFF + o * 64u, d, al);
            });
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lm = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = lm * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + lm * 32;
        const Plane<T> p = F::plane(a, int(it.get_group(1)) * COLS);
        const int n0 = p.n0 + ln * 32;
        const bool live = m0 < M;   // the others still stage and meet every barrier

        es::simd<float, 128> acc[NT][MT];
        es::simd<float, 16> dsum[NT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            dsum[c] = 0.0f;
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[c][i] = 0.0f;
        }
        const es::simd<int32_t, 128> bias = kBias;

        const int blocks = a.K / KC;
        stage(p, t, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // The buffers and the split barrier of TeamKernel.
            if (b + 1 < blocks) stage(p, t, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KB; j += 2) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 256> x = esx::lsc_load_2d<uint32_t, 8, 32, 1, false, false>(   // rows from M on read as zero
                            p.x, p.xw, p.mh, p.xp, (b * KC + (j + h) * 32) / 4, m0);
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t i = uint32_t((j + h) * CT + ln * NT + c);
                            es::simd<int8_t, 512> w;
                            w.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(buf + i * 512u, al);
                            w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + i * 512u + 256u, al);
                            es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + i * 64u, al);
                            if (h) d = -d;
                            dsum[c] += d;
                            #pragma unroll
                            for (int mi = 0; mi < MT; mi += 2) {
                                es::simd<int32_t, 128> s[2];
                                #pragma unroll
                                for (int e = 0; e < 2; ++e)
                                    s[e] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                        bias, w, es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>().template select<256, 1>((mi + e) * 256)));
                                #pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    auto f = s[e].template bit_cast_view<float>();
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                        acc[c][mi + e].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            f.template select<16, 1>(r * 16), d, acc[c][mi + e].template select<16, 1>(r * 16));
                                }
                            }
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        const es::simd<float, 32> s = es::block_load<float, 32>(p.scale + m0, al);
        const es::simd<float, 16> neg = -sycl::bit_cast<float>(kBias);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int m = m0 + mi * 8;
            es::simd<T, HALF ? 256 : 8> v;
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                auto& y = acc[c][mi];
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    y.template select<16, 1>(r * 16) =
                        esx::fma<float, 16>(dsum[c], neg, y.template select<16, 1>(r * 16)) * float(s[mi * 8 + r]);
                if constexpr (HALF) {
                    es::simd<hf, 128> z = to_half<128>(y);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) v.template select<16, 1>(r * 32 + c * 16) = z.template select<16, 1>(r * 16);
                } else store_tile<T, 16>(p, M, m, n0 + c * 16, y);
            }
            if constexpr (HALF) store_tile<hf, 32>(p, M, m, n0, v);
        }
    }
};

// B70_DSV41_TEAM_PIPE_FAST: WideTileKernel where it was measured faster. Only the string "0" turns it off. Writable in code, so
// that tests can compare both.
inline bool& team_pipe() noexcept {
    static bool on = [] {
        const char* e = std::getenv("B70_DSV41_TEAM_PIPE_FAST");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

// Few rows. A work-group owns 32 rows x 16 WN columns; WK threads per 16 columns split K in pairs of blocks, read their
// own weights, and add up through SLM.
template <int WK, int WN, class T, bool ROPE = false, bool CAT = false>
struct SplitKernel : Props {
    static constexpr int kWM = WK, kWN = WN, MT = 4, WG = WK * WN, ROWS = 32, COLS = 16 * WN;
    static_assert((std::is_same_v<T, float> || WN == 2) && !(CAT && ROPE));
    static constexpr uint32_t SLM = uint32_t(WG) * MT * 512u;
    static_assert(SLM <= 128 * 1024 && WG <= 64);
    static constexpr bool CAT_IN = CAT && std::is_same_v<T, float>;   // CAT: wo_a writes, wo_b reads cat tiles
    Args<T> a;

    ESIMD_INLINE void cat_block(int m0, int block, int live, es::simd<float, 128> (&acc)[MT], const es::simd<int32_t, 128>& bias,
                                const es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int8_t* c = cat_tile(a.X, m0, block);
        es::simd<float, 32> s = es::block_load<float, 32>(reinterpret_cast<const float*>(c + 1024), al);
        es::simd<float, 32> off = s * -sycl::bit_cast<float>(kBias);
        es::simd<int8_t, 256> x[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            if (mi < live) x[mi] = es::block_load<int8_t, 256>(c + mi * 256, al);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            if (mi < live) mac_cat(acc[mi], bias, w, x[mi], d, s.template select<8, 1>(mi * 8), off.template select<8, 1>(mi * 8));
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int tk = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = tk * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS;
        const Plane<T> p = plane(a, int(it.get_group(1)) * COLS);
        const int n0 = p.n0 + ln * 16;

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        es::simd<float, 16> dsum = 0.0f;
        const es::simd<int32_t, 128> bias = kBias;
        const int live = M - m0 > 24 ? 4 : (M - m0 + 7) / 8;
        #pragma unroll 1
        for (int kp = tk; kp < a.K / 64; kp += WK) {
            es::simd<float, 32> d2 = load_d2(p, kp, n0);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<uint32_t, 128> wu = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    p.w, p.ww, p.nh, p.ww, kp * 16 + h * 8, n0);
                if constexpr (CAT_IN) {
                    cat_block(m0, kp * 2 + h, live, acc, bias, wu.template bit_cast_view<int8_t>(), d2.template select<16, 1>(h * 16));
                    continue;
                }
                es::simd<uint32_t, 64> x[MT];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi)
                    if (mi < live)
                        x[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(
                            p.x, p.xw, p.mh, p.xp, kp * 16 + h * 8, m0 + mi * 8);
                es::simd<float, 16> d = d2.template select<16, 1>(h * 16);
                if (h) d = -d;
                dsum += d;
                const es::simd<int8_t, 512> w = wu.template bit_cast_view<int8_t>();
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi)
                    if (mi < live) mac(acc[mi], bias, w, x[mi].template bit_cast_view<int8_t>(), d);
            }
        }
        const es::simd<float, 16> off = dsum * -sycl::bit_cast<float>(kBias);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi].template select<16, 1>(r * 16) += off;
            const uint32_t o = uint32_t((t * MT + mi) * 512);
            es::slm_block_store<float, 64>(o, acc[mi].template select<64, 1>(0), al);
            es::slm_block_store<float, 64>(o + 256u, acc[mi].template select<64, 1>(64), al);
        }
        es::barrier();
        // Row by row; every store is one whole cache line: 16 FP32 or 32 FP16 columns.
        const int rows = M - m0 < 32 ? M - m0 : 32;
        const auto sum = [&](int m, int c) SYCL_ESIMD_FUNCTION {
            es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(c * MT * 512 + m * 64), al);
            #pragma unroll
            for (int k = 1; k < WK; ++k)
                v += es::slm_block_load<float, 16>(uint32_t((k * WN + c) * MT * 512 + m * 64), al);
            if constexpr (CAT_IN) return v;
            else return es::simd<float, 16>(v * float(es::block_load<float, 1>(p.scale + m0 + m)[0]));
        };
        if constexpr (std::is_same_v<T, float>) {
            #pragma unroll 1
            for (int m = tk; m < rows; m += WK) {
                es::simd<float, 16> v = sum(m, ln);
                if constexpr (ROPE) {
                    const int rt = rope_tile(n0);
                    if (rt >= 0) v = bal::detail::rope16(v, a.cs + size_t(m0 + m) * bal::kCsPitch, rt, a.zero);
                }
                es::block_store<float, 16>(p.y + size_t(m0 + m) * p.yp + n0, v, al);
            }
        } else if constexpr (CAT) {
            // 32 / WG whole rows per thread: whole cache lines again.
            constexpr int R = 32 / WG;
            static_assert(R >= 2 && R * WG == 32);
            int8_t* const ct = cat_tile(reinterpret_cast<int8_t*>(a.Y0), m0, int(it.get_group(1)));
            es::simd<hf, R * 32> v;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<float, 32> f;
                f.template select<16, 1>(0) = sum(t * R + r, 0);
                f.template select<16, 1>(16) = sum(t * R + r, 1);
                v.template select<32, 1>(r * 32) = to_half<32>(f);
            }
            es::simd<int8_t, R * 32> x;
            es::simd<float, R> s;
            round_cat<R>(v, x, s);
            es::block_store<int8_t, R * 32>(ct + t * R * 32, x, al);
            es::block_store<float, R>(reinterpret_cast<float*>(ct + 1024) + t * R, s, es::properties{es::alignment<R * 4>});
        } else {
            #pragma unroll 1
            for (int m = t; m < rows; m += WG) {
                es::simd<float, 32> v;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    es::simd<float, 16> y = sum(m, c);
                    if constexpr (ROPE) {
                        const int rt = rope_tile(p.n0 + c * 16);
                        if (rt >= 0) y = bal::detail::rope16(y, a.cs + size_t(m0 + m) * bal::kCsPitch, rt, a.zero);
                    }
                    v.template select<16, 1>(c * 16) = y;
                }
                es::block_store<hf, 32>(p.y + size_t(m0 + m) * p.yp + p.n0, half_out<ROPE, 32>(v), al);
            }
        }
    }
};

// Wave-29B, 17..32 rows, cold DRAM, relL2 the same in every arm: WK against the splits below. wo_b on cat tiles 4 -> 5 / 6 / 8:
// 0.95-0.97x / 0.98-1.00x / 0.93x. dual_qkv 8 -> 10 / 16: 1.02x up to 24 rows and 1.035x at 28 and 32 / 0.97x. wqb_rope 4 -> 2:
// 0.94-0.97x. More resident threads do not help, the weight reads are the limit. No shape reaches the 1.03x bar at every width,
// so B70_DSV41_Q8P_WK_V2 has nothing to select. A split that wins must set this and take the flag: it moves the last bits.
inline constexpr bool kWkV2 = false;

template <class Kr, class T>
inline void submit(sycl::queue& q, const Args<T>& a) {
    const size_t gn = size_t(a.G > 1 ? a.N0 * a.G : a.N0 + a.N1) / Kr::COLS, gm = (size_t(a.M) + Kr::ROWS - 1) / Kr::ROWS;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({gm * Kr::kWM, gn * Kr::kWN}, {Kr::kWM, Kr::kWN}), Kr{{}, a}));
}

// ---------------------------------------------------------------------------------------------------------------------
// Launchers for the DeepSeek-V4.1 shapes. Card 4, cold DRAM, quantization included, two passes. Geometry by rows:
// split K up to 32, then teams of 4 / 8 / 16 row tiles up to 128 / 256 / more. Weights are planar Q8_0_P, scratch is
// 64-byte aligned and holds rows_bytes(M, K, G); it overlaps neither the inputs nor the outputs.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kEmbd = 5120, kFf = 2304, kQLora = 1280, kKv = 512, kQDim = 32768, kOCat = 8192;
inline constexpr int kOLora = 1024, kOIn = 4096, kOGroups = 8;

inline bool rows_ok(int M) noexcept { return M >= kMinRows && M <= (1 << 20); }
// 17..32 rows tie the FP16 kernel (0.98-1.05x) and 64 rows lose (0.88x).
inline bool wo_a_wins(int M) noexcept { return rows_ok(M) && ((M > 32 && M < 64) || M >= 96); }
inline constexpr bool wo_a_tile_wins(int M) noexcept { return M > 32 && (M <= 192 || M > 256); }   // 1.03-1.18x; 0.96-1.01x between

// Where WideTileKernel replaces TeamKernel for wo_b and gate / up of the shared experts, all formats. Card 4, cold DRAM, with the
// quantization: 1.05-1.19x here, 0.62-0.96x at every other width.
inline constexpr bool wide_tile_wins(int M) noexcept { return M > 128 && M <= 256; }
template <class F>
inline bool try_wide_tile(sycl::queue& q, const Args<float>& a) {
    if (!team_pipe() || !wide_tile_wins(a.M)) return false;
    submit<WideTileKernel<F, 8, 1, 128, float>>(q, a);
    return true;
}

template <bool ROPE>
inline void gemm(sycl::queue& q, const Args<float>& a) {
    if constexpr (!ROPE)
        if (try_wide_tile<Q8Tiles>(q, a)) return;
    if (a.M <= 32) submit<SplitKernel<4, 1, float, ROPE>>(q, a);
    else if (a.M <= 128) submit<TeamKernel<4, 2, float, ROPE>>(q, a);
    else if (a.M <= 256) submit<TeamKernel<8, 2, float, ROPE>>(q, a);
    else submit<TeamKernel<16, 2, float, ROPE>>(q, a);
}

template <class... P>
inline bool io_ok(const sycl::queue& q, int M, const P*... p) { return q.is_in_order() && rows_ok(M) && (al64(p) && ...); }

struct Span { const void* p; size_t n; };
// Every span is 64-byte aligned; the first `out` ones are written and overlap no other span.
template <size_t C>
inline bool io_ok(const sycl::queue& q, const Span (&s)[C], size_t out) {
    if (!q.is_in_order()) return false;
    for (const auto& v : s)
        if (!v.p || (uintptr_t(v.p) & 63u) || v.n > UINTPTR_MAX - uintptr_t(v.p)) return false;
    for (size_t i = 0; i < out; ++i)
        for (size_t j = 0; j < C; ++j)
            if (i != j && uintptr_t(s[i].p) < uintptr_t(s[j].p) + s[j].n && uintptr_t(s[j].p) < uintptr_t(s[i].p) + s[i].n)
                return false;
    return true;
}

// Wave-28M: wo_a of a 17..32-row wide step on rows the MLA already rounded (dsv41_mla_fast::woa_rows); y [M, 8192] FP16.
// The K split is 1.09-1.12x over the 8 x 2 team, which leaves 7 of 8 rows of threads idle here. Wave-34 / 35: 33..128 rows, on
// the kernels of try_wo_a.
[[nodiscard]] inline bool try_wo_a_prequant(sycl::queue& q, const uint8_t* W, const Rows& r, hf* y, int M) {
    if (!rows_ok(M) || M > 128) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kOCat * 2}, {r.x, m * kOIn * kOGroups}, {r.scale, pad32(M) * kOGroups * 4},
                   {W, size_t(kOCat) * kOIn / 32 * 34}}, 1)) return false;
    const Args<hf> a{W, nullptr, r.x, r.scale, y, nullptr, nullptr, kOLora, 0, kOIn, M, kOGroups, 0u};
    if (M <= 32) submit<SplitKernel<4, 2, hf>>(q, a);
    else if (team_pipe()) submit<WideTileKernel<Q8Tiles, 4, 2, 128, hf>>(q, a);
    else submit<TeamKernel<8, 2, hf>>(q, a);
    return true;
}

// y [M, 8192] FP16 = eight groups of x [M, 32768] FP16. scratch: rows_bytes(M, 4096, 8).
[[nodiscard]] inline bool try_wo_a(sycl::queue& q, const uint8_t* W, const hf* x, void* scratch, hf* y, int M) {
    if (!wo_a_wins(M) || !io_ok(q, M, W, x, scratch, y)) return false;
    const Rows r = rows_at(scratch, M, kOIn, kOGroups);
    launch_quant(q, FromRows<hf>{x}, r, M, kOIn, kOGroups);
    const Args<hf> a{W, nullptr, r.x, r.scale, y, nullptr, nullptr, kOLora, 0, kOIn, M, kOGroups, 0u};
    if (team_pipe() && wo_a_tile_wins(M)) {
        if (M <= 128) submit<WideTileKernel<Q8Tiles, 4, 2, 128, hf>>(q, a);
        else if (M <= 256) submit<WideTileKernel<Q8Tiles, 8, 2, 128, hf>>(q, a);
        else submit<WideTileKernel<Q8Tiles, 16, 2, 128, hf>>(q, a);
    } else if (M <= 256) submit<TeamKernel<8, 2, hf>>(q, a);
    else submit<TeamKernel<16, 2, hf>>(q, a);
    return true;
}

// y [M, 5120] = x [M, 8192] FP16 . W^T. scratch: rows_bytes(M, 8192).
[[nodiscard]] inline bool try_wo_b(sycl::queue& q, const uint8_t* W, const hf* x, void* scratch, float* y, int M) {
    if (!io_ok(q, M, W, x, scratch, y)) return false;
    const Rows r = rows_at(scratch, M, kOCat);
    launch_quant(q, FromRows<hf>{x}, r, M, kOCat);
    gemm<false>(q, {W, nullptr, r.x, r.scale, y, nullptr, nullptr, kEmbd, 0, kOCat, M, 1, 0u});
    return true;
}

// Wave-28S: y [M, 5120] = wo_b . wo_a on attention rows r that are already rounded, without FP16 cat rows in between.
// cat: cat_bytes(M). False: nothing was submitted. Only for the split kernels: in the teams above 32 rows the second
// multiply per row of mac_cat costs more than the QuantKernel launch it saves (0.75-0.8x at 96..512 rows).
inline bool wo_ab_wins(int M) noexcept { return rows_ok(M) && M <= 32; }
[[nodiscard]] inline bool try_wo_ab_prequant(sycl::queue& q, const uint8_t* Wa, const uint8_t* Wb, const Rows& r, void* cat,
                                             float* y, int M) {
    if (!wo_ab_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kEmbd * 4}, {cat, cat_bytes(M)}, {r.x, m * kQDim}, {r.scale, pad32(M) * kOGroups * 4},
                   {Wa, size_t(kOCat) * kOIn / 32 * 34}, {Wb, size_t(kEmbd) * kOCat / 32 * 34}}, 2)) return false;
    submit<SplitKernel<4, 2, hf, false, true>>(
        q, Args<hf>{Wa, nullptr, r.x, r.scale, static_cast<hf*>(cat), nullptr, nullptr, kOLora, 0, kOIn, M, kOGroups, 0u});
    submit<SplitKernel<4, 1, float, false, true>>(
        q, Args<float>{Wb, nullptr, static_cast<const int8_t*>(cat), nullptr, y, nullptr, nullptr, kEmbd, 0, kOCat, M, 1, 0u});
    return true;
}

// Wave-29J, B70_DSV41_DUAL_QKV_M256: teams of 8 row tiles for 129..256 rows, where half of the 16-row-tile team has no rows.
// Both stage 256 K and add blocks in K order, so the bits match. Also read by dsv41_q6k5k_int8. Off by default, only the
// string "1" turns it on: cold DRAM on Card 4 gave 0.98-1.00x (Q8_0_P) and 0.95-0.97x (Q6_K; 0.98-1.01x when 128 K are folded
// per thread). Writable in code, so that tests can compare both.
inline bool& dual_qkv_m256() noexcept {
    static bool on = [] {
        const char* e = std::getenv("B70_DSV41_DUAL_QKV_M256");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

inline void dual_qkv_gemm(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r, float* yq, float* ykv, int M) {
    const Args<float> a{Wq, Wkv, r.x, r.scale, yq, ykv, nullptr, kQLora, kKv, kEmbd, M, 1, 0u};
    // Only 56 column pairs: K stays split up to 128 rows.
    if (M <= 32) submit<SplitKernel<8, 1, float>>(q, a);
    else if (M <= 128) submit<SplitKernel<4, 1, float>>(q, a);
    else if (M <= 256 && dual_qkv_m256()) submit<TeamKernel<8, 2, float>>(q, a);
    else submit<TeamKernel<16, 2, float>>(q, a);
}
// yq [M, 1280] and ykv [M, 512] from one x [M, 5120]. scratch: rows_bytes(M, 5120).
[[nodiscard]] inline bool try_dual_qkv(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const float* x, void* scratch,
                                       float* yq, float* ykv, int M) {
    if (!io_ok(q, M, Wq, Wkv, x, scratch, yq, ykv)) return false;
    const Rows r = rows_at(scratch, M, kEmbd);
    launch_quant(q, FromRows<float>{x}, r, M, kEmbd);
    dual_qkv_gemm(q, Wq, Wkv, r, yq, ykv, M);
    return true;
}
// Wave-29A: the same on rows that dsv41_hc_fast::SliceNormMix<true> has rounded. can_*: checked before that launch.
[[nodiscard]] inline bool can_dual_qkv_prequant(const sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r,
                                                const float* yq, const float* ykv, int M) {
    if (!rows_ok(M)) return false;
    const size_t m = size_t(M);
    return io_ok(q, {{yq, m * kQLora * 4}, {ykv, m * kKv * 4}, {r.x, m * kEmbd}, {r.scale, pad32(M) * 4},
                     {Wq, size_t(kQLora) * kEmbd / 32 * 34}, {Wkv, size_t(kKv) * kEmbd / 32 * 34}}, 2);
}
[[nodiscard]] inline bool try_dual_qkv_prequant(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r,
                                                float* yq, float* ykv, int M) {
    if (!can_dual_qkv_prequant(q, Wq, Wkv, r, yq, ykv, M)) return false;
    dual_qkv_gemm(q, Wq, Wkv, r, yq, ykv, M);
    return true;
}

// Wave-29M (B70_DSV41_MLA_Q_HF): the widths at which wq_b may leave FP16 rows. The bits are those of the FP32 rows after the
// es::simd<hf> conversion of the MLA; it is the caller's job to have an MLA kernel that reads them. Card 4, cold DRAM, wq_b + MLA
// (from 256 rows on also without the block sums): 1.02x at 17 .. 32 rows, 1.10-1.12x at 256 .. 512. 33 .. 255 rows: not measured.
inline constexpr bool wqb_hf_wins(int M) noexcept { return M >= 256 || (M >= kMinRows && M <= 32); }
template <class T>
inline void wqb_rope_gemm(sycl::queue& q, const uint8_t* W, const Rows& r, T* y, const float* cs, int M) {
    const Args<T> a{W, nullptr, r.x, r.scale, y, nullptr, cs, kQDim, 0, kQLora, M, 1, 0u};
    if constexpr (std::is_same_v<T, float>) gemm<true>(q, a);
    else if (M <= 32) submit<SplitKernel<4, 2, hf, true>>(q, a);
    else if (M <= 256) submit<TeamKernel<8, 2, hf, true>>(q, a);
    else submit<TeamKernel<16, 2, hf, true>>(q, a);
}
// y [M, 32768] = x [M, 1280] FP16 . W^T, then forward RoPE of the last 64 dims of every head from cs [M, 64], which the
// caller has filled (dsv41_unsloth_bal::try_launch_rope_cs_table). scratch: rows_bytes(M, 1280). T: float, or half where
// wqb_hf_wins(M).
template <class T>
[[nodiscard]] inline bool try_wqb_rope(sycl::queue& q, const uint8_t* W, const hf* x, void* scratch, T* y,
                                       const float* cs, int M) {
    if (!rows_ok(M) || (!std::is_same_v<T, float> && !wqb_hf_wins(M))) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kQDim * sizeof(T)}, {scratch, rows_bytes(M, kQLora)}, {x, m * kQLora * 2},
                   {cs, m * bal::kCsPitch * 4}, {W, size_t(kQDim) * kQLora / 32 * 34}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kQLora);
    launch_quant(q, FromRows<hf>{x}, r, M, kQLora);
    wqb_rope_gemm(q, W, r, y, cs, M);
    return true;
}

// Wave-28X: norm + RoPE table + wq_b against the separate quantization, Q8_0_P and Q6_K: 1.01-1.05x (Q6_K 1.09-1.10x at
// 33 and 48 rows) below 256 rows, 0.99-1.01x from there on.
inline bool qa_norm_i8_wins(int M) noexcept { return rows_ok(M) && M < 256; }
// The GEMM of try_wqb_rope on rows that launch_dsv41_qa_kv_norm_rope has rounded. can_*: the caller checks
// before it submits the norm, since the FP16 qr is then missing.
template <class T>
[[nodiscard]] inline bool can_wqb_rope_prequant(const sycl::queue& q, const uint8_t* W, const Rows& r, const T* y,
                                                const float* cs, int M) {
    if (!rows_ok(M) || (!std::is_same_v<T, float> && !wqb_hf_wins(M))) return false;
    const size_t m = size_t(M);
    return io_ok(q, {{y, m * kQDim * sizeof(T)}, {r.x, m * kQLora}, {r.scale, pad32(M) * 4}, {cs, m * bal::kCsPitch * 4},
                     {W, size_t(kQDim) * kQLora / 32 * 34}}, 1);
}
template <class T>
[[nodiscard]] inline bool try_wqb_rope_prequant(sycl::queue& q, const uint8_t* W, const Rows& r, T* y, const float* cs,
                                                int M) {
    if (!can_wqb_rope_prequant(q, W, r, y, cs, M)) return false;
    wqb_rope_gemm(q, W, r, y, cs, M);
    return true;
}

// ffn_gate_shexp and ffn_up_shexp: g and u [M, 2304] from one x [M, 5120]. scratch: rows_bytes(M, 5120). ffn_down_shexp
// stays FP16: the SwiGLU rows are heavy-tailed, and 8 bits for them take the block from 1.3% to 2.6% relative L2.
[[nodiscard]] inline bool try_shexp_gate_up(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* x,
                                            void* scratch, float* g, float* u, int M) {
    if (!io_ok(q, M, Wg, Wu, x, scratch, g, u)) return false;
    const Rows r = rows_at(scratch, M, kEmbd);
    launch_quant(q, FromRows<float>{x}, r, M, kEmbd);
    gemm<false>(q, {Wg, Wu, r.x, r.scale, g, u, nullptr, kFf, kFf, kEmbd, M, 1, 0u});
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-29L (B70_DSV41_DUAL_SH_FUSE): ffn_gate_shexp, ffn_up_shexp and the clamped SwiGLU in one launch, FP16 rows out. A work-group
// owns 32 columns of both planes, so every store covers whole cache lines, X is read once for two DPAS, and the
// 2 x [M, 2304] FP32 round trip is gone. The sums keep the order of the separate kernels and the SwiGLU is
// dsv41_fast::SwiGluClampF16Kernel's, bit for bit.
// Card-4 cold-DRAM ABBA, quantization and SwiGLU included, against the separate launches: Q8_0_P 1.08-1.11x at 33 .. 128 rows
// and 1.04-1.10x at 129 .. 256. Not faster, so not here: Q5_K at any width (0.49-1.01x, folding needs the threads), Q8_0_P above
// 256 rows (0.80-0.99x) and at 17 .. 32 rows (1.00-1.01x; the weight reads are the limit), weights past L1. A 2-way K split was
// 1.03-1.04x at 17 .. 32 and 1.13x at 33 .. 64 rows, but it adds up in another order, so the bits change.
// ---------------------------------------------------------------------------------------------------------------------
struct DualShArgs {
    Args<float> a;   // W0 = gate, W1 = up; Y0 and Y1 are not used
    hf* y;           // [M, N0]
    float limit;
};
// sycl::exp of the SPMD kernels, bit for bit (es::exp is not): dsv41_f32_fast::exp_spmd.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_spmd(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u), ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(0.0f, x < -105.0f);
    r.merge(sycl::bit_cast<float>(0x7f800000u), x > 105.0f);
    return r;
}
template <int N>
ESIMD_INLINE es::simd<float, N> swiglu(es::simd<float, N> g, es::simd<float, N> u, float limit) SYCL_ESIMD_FUNCTION {
    g = es::min<float>(g, es::simd<float, N>(limit));
    u = es::max<float>(es::simd<float, N>(-limit), es::simd<float, N>(es::min<float>(u, es::simd<float, N>(limit))));
    const es::simd<float, N> den = exp_spmd<N>(es::simd<float, N>(-g)) + 1.0f;
    return es::simd<float, N>(es::div_ieee(g, den)) * u;
}
template <int N>
ESIMD_INLINE es::simd<hf, N> act_half(const es::simd<float, N>& v) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> c = es::min<float>(es::simd<float, N>(es::max<float>(v, es::simd<float, N>(-65504.0f))), es::simd<float, N>(65504.0f));
    return es::simd<hf, N>(c);
}
// PackF16SumKernel's tree over one 32-column block of unrounded values.
ESIMD_INLINE float block_sum(es::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> a = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    es::simd<float, 8> b = a.template select<8, 2>(0) + a.template select<8, 2>(1);
    es::simd<float, 4> c = b.template select<4, 2>(0) + b.template select<4, 2>(1);
    es::simd<float, 2> d = c.template select<2, 2>(0) + c.template select<2, 2>(1);
    return float(d[0]) + float(d[1]);
}

// Many rows: WideTileKernel (NP = 2: a thread owns 32 rows x 16 columns of both planes) or TeamKernel (NP = 1: of one plane).
// Tile c = plane * 2 + column pair half. After the last step the staging buffers are reused to join the columns.
template <class F, int WM, int NP, int KC>
struct DualShTeamKernel : Props {
    static constexpr int WN = 4 / NP, WG = WM * WN, ROWS = 32 * WM, MT = 4, NB = 3, CT = 4, KB = KC / 32, UNITS = CT * (KC / F::UK);
    static constexpr int kWM = WM, kWN = WN;
    static constexpr uint32_t DOFF = CT * KB * 512, BUF = DOFF + CT * KB * 64;
    static constexpr uint32_t JOIN = uint32_t(WG) * MT * 512, SLM = NB * BUF > JOIN ? NB * BUF : JOIN;
    static_assert((NP == 1 || NP == 2) && KC >= F::UK && KC % 64 == 0 && WG <= 64 && SLM <= 2048 * WG);
    DualShArgs s;

    ESIMD_INLINE void stage(const Plane<float> (&p)[2], int t, int b, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + b * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % CT, k = b * KC + u / CT * F::UK;
            const auto put = [&](int i, es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
                const uint32_t o = uint32_t((u / CT * (F::UK / 32) + (i & (F::UK / 32 - 1))) * CT + c);
                es::slm_block_store<int8_t, 256>(buf + o * 512u, w.template select<256, 1>(0), al);
                es::slm_block_store<int8_t, 256>(buf + o * 512u + 256u, w.template select<256, 1>(256), al);
                es::slm_block_store<float, 16>(buf + DOFF + o * 64u, d, al);
            };
            Plane<float> pl = p[0];
            if (c >= 2) pl.w = p[1].w, pl.d = p[1].d;
            F::unit(pl, s.a.K, pl.n0 + (c & 1) * 16, k, put);
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const Args<float>& a = s.a;
        const int lm = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = lm * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + lm * 32, col = int(it.get_group(1)) * 32;
        const Plane<float> pl[2] = {F::plane(a, col), F::plane(a, a.N0 + col)};
        const Plane<float>& p = pl[0];
        const bool live = m0 < M;

        es::simd<float, 128> acc[NP][MT];
        es::simd<float, 16> dsum[NP];
        #pragma unroll
        for (int c = 0; c < NP; ++c) {
            dsum[c] = 0.0f;
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[c][i] = 0.0f;
        }
        const es::simd<int32_t, 128> bias = kBias;
        const int blocks = a.K / KC;
        stage(pl, t, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            if (b + 1 < blocks) stage(pl, t, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KB; j += 2) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 256> x = esx::lsc_load_2d<uint32_t, 8, 32, 1, false, false>(   // rows from M on read as zero
                            p.x, p.xw, p.mh, p.xp, (b * KC + (j + h) * 32) / 4, m0);
                        #pragma unroll
                        for (int c = 0; c < NP; ++c) {
                            const uint32_t i = uint32_t((j + h) * CT + c * 2 + ln);
                            es::simd<int8_t, 512> w;
                            w.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(buf + i * 512u, al);
                            w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + i * 512u + 256u, al);
                            es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + i * 64u, al);
                            if (h) d = -d;
                            dsum[c] += d;
                            #pragma unroll
                            for (int mi = 0; mi < MT; mi += 2) {
                                es::simd<int32_t, 128> v[2];
                                #pragma unroll
                                for (int e = 0; e < 2; ++e)
                                    v[e] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                        bias, w, es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>().template select<256, 1>((mi + e) * 256)));
                                #pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    auto f = v[e].template bit_cast_view<float>();
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                        acc[c][mi + e].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            f.template select<16, 1>(r * 16), d, acc[c][mi + e].template select<16, 1>(r * 16));
                                }
                            }
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        es::barrier();   // everybody has read the last weights
        const auto at = [&](int mi, int c) SYCL_ESIMD_FUNCTION { return uint32_t((lm * MT + mi) * WN + c) * 512u; };
        if (live) {
            es::simd<float, 32> sc = es::block_load<float, 32>(p.scale + m0, al);
            const es::simd<float, 16> neg = -sycl::bit_cast<float>(kBias);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                #pragma unroll
                for (int c = 0; c < NP; ++c)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        acc[c][mi].template select<16, 1>(r * 16) =
                            esx::fma<float, 16>(dsum[c], neg, acc[c][mi].template select<16, 1>(r * 16)) * float(sc[mi * 8 + r]);
                es::simd<float, 128> v = acc[0][mi];
                if constexpr (NP == 2) v = swiglu<128>(acc[0][mi], acc[1][mi], s.limit);
                es::slm_block_store<float, 64>(at(mi, ln), v.template select<64, 1>(0), al);
                es::slm_block_store<float, 64>(at(mi, ln) + 256u, v.template select<64, 1>(64), al);
            }
        }
        es::barrier();
        if (!live) return;
        const auto get = [&](int mi, int c) SYCL_ESIMD_FUNCTION {
            es::simd<float, 128> v;
            v.template select<64, 1>(0) = es::slm_block_load<float, 64>(at(mi, c), al);
            v.template select<64, 1>(64) = es::slm_block_load<float, 64>(at(mi, c) + 256u, al);
            return v;
        };
        #pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int mi = ln * NP + i, m = m0 + mi * 8;
            if (m >= M) return;
            es::simd<float, 128> v[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                v[c] = get(mi, c);
                if constexpr (NP == 1) v[c] = swiglu<128>(v[c], get(mi, 2 + c), s.limit);
            }
            es::simd<hf, 256> o;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                es::simd<hf, 128> z = act_half<128>(v[c]);
                #pragma unroll
                for (int r = 0; r < 8; ++r) o.template select<16, 1>(r * 32 + c * 16) = z.template select<16, 1>(r * 16);
            }
            if (m + 8 <= M) {
                const unsigned w = unsigned(a.N0 * 2) - 1u;
                esx::lsc_store_2d<hf, 32, 8>(s.y, w, unsigned(M) - 1u, w, col, m, o);
            } else {
                #pragma unroll 1
                for (int r = 0; r < M - m; ++r)
                    es::block_store<hf, 32>(s.y + size_t(m + r) * a.N0 + col, es::simd<hf, 32>(o.template select<32, 1>(r * 32)), al);
            }
        }
    }
};

template <class Kr>
inline void submit_dual_sh(sycl::queue& q, const DualShArgs& s) {
    const size_t gn = size_t(s.a.N0) / 32, gm = (size_t(s.a.M) + Kr::ROWS - 1) / Kr::ROWS;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({gm * Kr::kWM, gn * Kr::kWN}, {Kr::kWM, Kr::kWN}), Kr{{}, s}));
}
// The unfused SwiGLU, 256 elements per thread: dsv41_fast::SwiGluClampF16Kernel, or PackF16SumKernel<true> with sx. The same bits.
struct SwiGluF16Kernel : Props {
    const float *g, *u;
    hf* y;
    float* sx;
    float limit;
    uint32_t zero;   // always 0
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t o = it.get_global_linear_id() * 256;
        es::simd<float, 8> sum;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            es::simd<float, 128> v = swiglu<128>(es::block_load<float, 128>(g + o + i * 128, al), es::block_load<float, 128>(u + o + i * 128, al), limit);
            es::block_store<hf, 128>(y + o + i * 128, act_half<128>(v), al);
            if (sx) {
                v.template bit_cast_view<uint32_t>() ^= zero;   // or the products are contracted into the first sums
                #pragma unroll
                for (int b = 0; b < 4; ++b) sum[i * 4 + b] = block_sum(v.template select<32, 1>(b * 32));
            }
        }
        if (sx) es::block_store<float, 8>(sx + o / 32, sum, es::properties{es::alignment<4>});
    }
};

inline constexpr bool dual_sh_wins(int M) noexcept { return M > 32 && M <= 256; }
inline constexpr bool swiglu_f16_wins(int M) noexcept { return M >= 96; }   // 1.02-1.05x, a tie or 0.98x below

// y [M, 2304] FP16 = the clamped SwiGLU of the Q8_0_P ffn_gate_shexp and ffn_up_shexp over x [M, 5120], the bits of
// try_shexp_gate_up + launch_dsv41_swiglu_clamp_f16. scratch: rows_bytes(M, 5120), disjoint from y.
[[nodiscard]] inline bool try_dual_sh(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* x, void* scratch,
                                      hf* y, float limit, int M) {
    if (!dual_sh_wins(M) || !(limit > 0 && limit <= std::numeric_limits<float>::max())) return false;
    const size_t m = size_t(M), w = size_t(kFf) * kEmbd / 32 * 34;
    if (!io_ok(q, {{y, m * kFf * 2}, {scratch, rows_bytes(M, kEmbd)}, {x, m * kEmbd * 4}, {Wg, w}, {Wu, w}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kEmbd);
    launch_quant(q, FromRows<float>{x}, r, M, kEmbd);
    const DualShArgs s{{Wg, Wu, r.x, r.scale, nullptr, nullptr, nullptr, kFf, kFf, kEmbd, M, 1, 0u}, y, limit};
    if (M <= 128) submit_dual_sh<DualShTeamKernel<Q8Tiles, 4, 1, 128>>(q, s);
    else submit_dual_sh<DualShTeamKernel<Q8Tiles, 8, 2, 128>>(q, s);
    return true;
}
// y [M, 2304] FP16 from separate FP32 gate and up rows; sx (may be null) [M, 72] gets the sums of launch_swiglu_clamp_f16_sum.
[[nodiscard]] inline bool try_swiglu_f16(sycl::queue& q, const float* g, const float* u, hf* y, float* sx, float limit, int M) {
    if (!rows_ok(M) || !swiglu_f16_wins(M) || !(limit > 0 && limit <= std::numeric_limits<float>::max())) return false;
    const size_t n = size_t(M) * kFf;
    if (!(sx ? io_ok(q, {{y, n * 2}, {sx, n / 32 * 4}, {g, n * 4}, {u, n * 4}}, 2) : io_ok(q, {{y, n * 2}, {g, n * 4}, {u, n * 4}}, 1)))
        return false;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(n / 256, 1), SwiGluF16Kernel{{}, g, u, y, sx, limit, 0u}));
    return true;
}

} // namespace b70::dsv41_q8p_int8
#endif
