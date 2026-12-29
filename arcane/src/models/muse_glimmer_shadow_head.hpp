#pragma once
// Wave-2AV: the shadow head of muse_glimmer_kq_int8.hpp for heads that are not Q5_K, with 16 to 64 candidates per row (Df2ShadowArgs::out_k).
//
//   ShadowSrc::iq4xs_perm   IQ4_XS in the tiles of kernels/registry/xetile16_v0.hpp
//   ShadowSrc::q4k_vnni     uniform Q4_K in PackedUniformQ4KTile16x256
//
// Here are only the two readers of the weights: one for the build (ShadowFrom..), one for the exact scores of the chosen bands (..Head). The
// shadow, the scan of it, the selection, the top-k and the merge are those of Q5_K. Drafts only: the target never reads any of this.
#include "muse_glimmer_kq_int8.hpp"

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "kernels/registry/xetile16_v0.hpp"

#include <cstddef>
#include <cstdint>

namespace b70::muse::shadow {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xt16 = ::b70::kernels::registry::xetile16_v0;
using hf = sycl::half;
using kq::Acc, kq::Shadow, kq::ShadowSrc, kq::Df2ShadowArgs, kq::words;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;

// Dwords of a tile of IQ4_XS, field * 16 + row: 32 fields of codes, 4 for each 32 K, their low nibbles K 0 .. 15 and the high ones 16 .. 31;
// one field with the low four bits of the eight scales. Then 16 FP16 d and 16 halfwords with the high two bits. w = d (scale - 32) value.
inline constexpr int kIq4Words = 544, kIq4Low = 512, kIq4D = 528, kIq4High = 536;
static_assert(GGML_IQ4_XS == xt16::kGgmlIq4Xs && xt16::tile_dw(GGML_IQ4_XS) == size_t(kIq4Words) && xt16::dword_fields(GGML_IQ4_XS) == 33);
static_assert(xt16::raw_field(GGML_IQ4_XS, 0) == 4 && xt16::raw_field(GGML_IQ4_XS, 31) == 66 && xt16::raw_field(GGML_IQ4_XS, 32) == 2);
static_assert(xt16::raw_pos(GGML_IQ4_XS, size_t(kIq4D) * 2 + 3).row == 3 && xt16::raw_pos(GGML_IQ4_XS, size_t(kIq4D) * 2 + 3).field == 0);
static_assert(xt16::raw_pos(GGML_IQ4_XS, size_t(kIq4High) * 2 + 3).row == 3 && xt16::raw_pos(GGML_IQ4_XS, size_t(kIq4High) * 2 + 3).field == 1);
static_assert(kq::shadow_weight_bytes(ShadowSrc::iq4xs_perm, 16, 256) == size_t(kIq4Words) * 4);

// The 16 values of IQ4_NL, all of them int8, from constants in the code: neither global memory nor SLM.
ESIMD_INLINE es::simd<int8_t, 16> iq4_values() SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 4> v;
    v[0] = 0xBFAD9881u, v[1] = 0xF6EADDCFu, v[2] = 0x26190D01u, v[3] = 0x71594535u;
    return v.template bit_cast_view<int8_t>();
}
struct Iq4Scales {
    U16 low, high;
    F16 d;
    template <int L1C>
    ESIMD_INLINE void load(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 32> h = words<32, L1C>(t + kIq4Low);
        low = h.template select<16, 1>(0);
        es::simd<uint32_t, 8> dv = h.template select<8, 1>(kIq4D - kIq4Low), hv = h.template select<8, 1>(kIq4High - kIq4Low);
        d = es::simd<hf, 16>(dv.template bit_cast_view<hf>());
        high = es::simd<uint16_t, 16>(hv.template bit_cast_view<uint16_t>());
    }
    ESIMD_INLINE F16 of(int block) const SYCL_ESIMD_FUNCTION {   // exact: 11 bits by 6
        const U16 s = ((low >> uint32_t(4 * block)) & 15u) | (((high >> uint32_t(2 * block)) & 3u) << 4u);
        return d * F16(es::simd<int32_t, 16>(es::simd<int32_t, 16>(s) - 32));
    }
};

// Weights for ShadowBuildKernel, as ShadowFromQ5.
struct FromIq4xs {
    static constexpr int WORDS = kIq4Words;
    const uint32_t* t;
    Iq4Scales scales;
    F16 values;
    ESIMD_INLINE explicit FromIq4xs(const uint32_t* tile) SYCL_ESIMD_FUNCTION : t(tile) {
        scales.template load<0>(tile);
        values = iq4_values();
    }
    template <class F, class E>
    ESIMD_INLINE void half_of(int half, F&& f, E&& end) const SYCL_ESIMD_FUNCTION {
        F16 lut = values;
        #pragma unroll 1
        for (int block = half * 4; block < half * 4 + 4; ++block) {
            es::simd<uint32_t, 64> q = words<64>(t + block * 64);
            const F16 ds = scales.of(block);
            #pragma unroll 1
            for (int k4 = 0; k4 < 8; ++k4) {
                const U16 u = q.template select<16, 1>(k4 % 4 * 16);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const es::simd<uint16_t, 16> code = U16((u >> uint32_t(k * 8 + k4 / 4 * 4)) & 15u);
                    f(block % 2, k4, k, F16(F16(lut.iselect(code)) * ds));
                }
            }
            end(block);
        }
    }
};
// w = fma(q, d, neg_min), neg_min = -dmin * m and d with its scale code already.
struct FromVnniQ4k {
    static constexpr int WORDS = q4k_muse_vnni::kTileBytes / 4;
    const uint32_t* t;
    F16 d, neg_min;
    ESIMD_INLINE explicit FromVnniQ4k(const uint32_t* tile) SYCL_ESIMD_FUNCTION : t(tile) {
        es::simd<uint32_t, 32> h = words<32>(tile);
        d = h.template bit_cast_view<float>().template select<16, 1>(0);
        neg_min = h.template bit_cast_view<float>().template select<16, 1>(16);
    }
    template <class F, class E>
    ESIMD_INLINE void half_of(int half, F&& f, E&& end) const SYCL_ESIMD_FUNCTION {
        #pragma unroll 1
        for (int grp = half * 2; grp < half * 2 + 2; ++grp) {   // 64 K: the low nibbles of 32 bytes, then the high ones
            es::simd<uint32_t, 128> w = q4k_muse_vnni::load_q_grp_2d<false>(reinterpret_cast<const q4k_muse_vnni::PackedUniformQ4KTile16x256*>(t), grp);
            #pragma unroll 1
            for (int odd = 0; odd < 2; ++odd) {
                #pragma unroll 1
                for (int k4 = 0; k4 < 8; ++k4) {
                    const U16 u = w.template select<16, 1>(k4 * 16);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        f(odd, k4, k, F16(esx::fma<float, 16>(F16(U16((u >> uint32_t(k * 8 + odd * 4)) & 15u)), d, neg_min)));
                }
                end(grp * 2 + odd);
            }
        }
    }
};
static_assert(kq::shadow_weight_bytes(ShadowSrc::q4k_vnni, 16, 256) == size_t(FromVnniQ4k::WORDS) * 4);

// IQ4_NL codes to values, four bytes a dword: a tree of selects over the bits of the code. Indexing registers with the codes compiles to one move
// per value, 7 times slower than all the rest of the kernel.
template <int N>
ESIMD_INLINE es::simd<uint32_t, N> mux(es::simd<uint32_t, N> zero, es::simd<uint32_t, N> one, es::simd<uint32_t, N> bit) SYCL_ESIMD_FUNCTION {
    return es::bfn<(es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z)>(zero, one, bit);
}
inline constexpr uint32_t iq4_dword(int code) noexcept {
    constexpr int8_t v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return uint32_t(uint8_t(v[code])) * 0x01010101u;
}
template <int N>
ESIMD_INLINE es::simd<uint32_t, N> iq4_bytes(es::simd<uint32_t, N> codes) SYCL_ESIMD_FUNCTION {
    using V = es::simd<uint32_t, N>;
    const auto bit = [&](int i) SYCL_ESIMD_FUNCTION { const V b = (codes >> uint32_t(i)) & 0x01010101u; return V((b << 8u) - b); };   // 0 or 255 in every byte
    const V a = bit(0), b = bit(1), c = bit(2), d = bit(3);
    const auto two = [&](int i) SYCL_ESIMD_FUNCTION { return V((a & (iq4_dword(i) ^ iq4_dword(i + 1))) ^ iq4_dword(i)); };
    const auto four = [&](int i) SYCL_ESIMD_FUNCTION { return mux<N>(two(i), two(i + 2), b); };
    const auto eight = [&](int i) SYCL_ESIMD_FUNCTION { return mux<N>(four(i), four(i + 4), c); };
    return mux<N>(eight(0), eight(8), d);
}
// The tile of the next 256 K into L1 only. A thread waits for its loads one after the other, and there are fewer threads than the card has.
template <int WORDS>
ESIMD_INLINE void prefetch_tile(const uint32_t* t) SYCL_ESIMD_FUNCTION {
    constexpr auto hint = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::uncached>};
    #pragma unroll
    for (int i = 0; i + 64 <= WORDS; i += 64) es::prefetch<uint32_t, 64>(t + i, hint);
    es::prefetch<uint32_t, 32>(t + WORDS - 32, hint);
}

// The formats of the exact scores, for Df2HeadTopKPartKernel: acc += s W x over 256 K. IQ4_XS: the values are int8 as they are, with a scale
// per row and 32 K. The int32 sums become FP32 before they are scaled, so nothing of the bias of kq::mac() is left in the rounding.
struct Iq4xsHead {
    static constexpr int WORDS = kIq4Words;
    static constexpr bool OWN_BLOCK = true;
    template <int L1C>
    ESIMD_INLINE static void block(Acc (&acc)[2], const uint32_t* t, const int8_t* x, int K, int M, int b, es::simd<float, 16> s) SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(K) - 1u, height = unsigned(M) - 1u;
        const bool two = M > 8;
        if ((b + 1) * 256 < K) prefetch_tile<WORDS>(t + WORDS);
        Iq4Scales scales;
        scales.template load<L1C>(t);
        Acc t0 = 0.0f, t1 = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            es::simd<uint32_t, 64> q = words<64, L1C>(t + i * 64);
            es::simd<uint32_t, 128> v;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v.template select<32, 1>(j * 32) = iq4_bytes<32>(es::simd<uint32_t, 32>((q.template select<32, 1>(j % 2 * 32) >> uint32_t(j / 2 * 4)) & 0x0F0F0F0Fu));
            es::simd<uint32_t, 128> xv = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(reinterpret_cast<const uint32_t*>(x), width, height, width, b * 64 + i * 8, 0);
            F16 d = scales.of(i);
            if (i & 1) d = -d;   // launch_quant() leaves x negated there
            const es::simd<int8_t, 512> w = v.template bit_cast_view<int8_t>();
            add(t0, w, xv.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
            if (two) add(t1, w, xv.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[0].template select<16, 1>(r * 16) = esx::fma<float, 16>(F16(t0.template select<16, 1>(r * 16)), F16(float(s[r])), F16(acc[0].template select<16, 1>(r * 16)));
            if (two) acc[1].template select<16, 1>(r * 16) = esx::fma<float, 16>(F16(t1.template select<16, 1>(r * 16)), F16(float(s[r + 8])), F16(acc[1].template select<16, 1>(r * 16)));
        }
    }
    ESIMD_INLINE static void add(Acc& t, const es::simd<int8_t, 512>& w, const es::simd<int8_t, 256>& x, const F16& d) SYCL_ESIMD_FUNCTION {
        es::simd<int32_t, 128> dot = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(es::simd<int32_t, 128>(0), w, x);
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            t.template select<16, 1>(r * 16) = esx::fma<float, 16>(F16(es::simd<int32_t, 16>(dot.template select<16, 1>(r * 16))), d, F16(t.template select<16, 1>(r * 16)));
    }
};
// Uniform Q4_K: s (d dot(q, x) + neg_min sum(x)), both sums exact in int32 over 256 K. The sums of the scan cannot serve: launch_quant() stores
// x negated in every odd 32 K, and they add it up as it is stored. Here q and the ones of these blocks are negated too.
struct VnniQ4kHead {
    static constexpr int WORDS = FromVnniQ4k::WORDS;
    static constexpr bool OWN_BLOCK = true;
    static_assert(256 * 15 * 127 < (1 << 24));   // and so in FP32
    template <int L1C>
    ESIMD_INLINE static void block(Acc (&acc)[2], const uint32_t* t, const int8_t* x, int K, int M, int b, es::simd<float, 16> s) SYCL_ESIMD_FUNCTION {
        static_assert(L1C == kq::kPastL2);
        const unsigned width = unsigned(K) - 1u, height = unsigned(M) - 1u;
        const bool two = M > 8;
        if ((b + 1) * 256 < K) prefetch_tile<WORDS>(t + WORDS);
        es::simd<uint32_t, 32> h = words<32, L1C>(t);
        const F16 d = h.template bit_cast_view<float>().template select<16, 1>(0), neg_min = h.template bit_cast_view<float>().template select<16, 1>(16);
        es::simd<int32_t, 128> dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
        #pragma unroll 1
        for (int grp = 0; grp < 4; ++grp) {
            const es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esx::cache_hint::streaming, esx::cache_hint::uncached>(
                t + 32, 127u, 15u, 127u, grp * 8, 0);
            #pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                es::simd<uint32_t, 128> q = (w >> uint32_t(odd * 4)) & 0x0F0F0F0Fu;
                if (odd) q = (0x80808080u - q) ^ 0x80808080u;   // -q in every byte
                es::simd<uint32_t, 128> xv = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(
                    reinterpret_cast<const uint32_t*>(x), width, height, width, b * 64 + (grp * 2 + odd) * 8, 0);
                const es::simd<int8_t, 512> one = int8_t(odd ? -1 : 1), v = q.template bit_cast_view<int8_t>();
                add(dot0, sum0, v, one, xv.template bit_cast_view<int8_t>().template select<256, 1>(0));
                if (two) add(dot1, sum1, v, one, xv.template bit_cast_view<int8_t>().template select<256, 1>(256));
            }
        }
        close(acc[0], dot0, sum0, d, neg_min, s.template select<8, 1>(0));
        if (two) close(acc[1], dot1, sum1, d, neg_min, s.template select<8, 1>(8));
    }
    ESIMD_INLINE static void add(es::simd<int32_t, 128>& dot, es::simd<int32_t, 128>& sum, const es::simd<int8_t, 512>& v, const es::simd<int8_t, 512>& one,
                                 const es::simd<int8_t, 256>& x) SYCL_ESIMD_FUNCTION {
        dot = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(dot, v, x);
        sum = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(sum, one, x);
    }
    ESIMD_INLINE static void close(Acc& acc, es::simd<int32_t, 128>& dot, es::simd<int32_t, 128>& sum, const F16& d, const F16& neg_min,
                                   const es::simd<float, 8>& s) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const F16 low = F16(es::simd<int32_t, 16>(sum.template select<16, 1>(r * 16))) * neg_min;
            const F16 v = esx::fma<float, 16>(F16(es::simd<int32_t, 16>(dot.template select<16, 1>(r * 16))), d, low);
            acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(v, F16(float(s[r])), acc.template select<16, 1>(r * 16));
        }
    }
};

// As kq::build_shadow_from_q5k(). False: nothing was submitted.
[[nodiscard]] inline bool build_shadow_from_iq4xs(sycl::queue& q, Shadow mode, const uint8_t* w, int N, int K, uint8_t* shadow) {
    return kq::build_shadow<FromIq4xs>(q, mode, w, N, K, shadow);
}
[[nodiscard]] inline bool build_shadow_from_vnni_q4k(sycl::queue& q, Shadow mode, const uint8_t* w, int N, int K, uint8_t* shadow) {
    return kq::build_shadow<FromVnniQ4k>(q, mode, w, N, K, shadow);
}
// As kq::try_df2_shadow_head_topk(). False also where a.src is another format.
[[nodiscard]] inline bool try_df2_shadow_iq4xs_head_topk(sycl::queue& q, const Df2ShadowArgs& a) {
    return kq::try_df2_shadow_topk<Iq4xsHead>(q, a, ShadowSrc::iq4xs_perm);
}
[[nodiscard]] inline bool try_df2_shadow_vnni_q4k_head_topk(sycl::queue& q, const Df2ShadowArgs& a) {
    return kq::try_df2_shadow_topk<VnniQ4kHead>(q, a, ShadowSrc::q4k_vnni);
}
// By the format of the head.
[[nodiscard]] inline bool build_shadow(sycl::queue& q, ShadowSrc src, Shadow mode, const uint8_t* w, int N, int K, uint8_t* shadow) {
    switch (src) {
        case ShadowSrc::q5k_kq:     return kq::build_shadow_from_q5k(q, mode, w, N, K, shadow);
        case ShadowSrc::iq4xs_perm: return build_shadow_from_iq4xs(q, mode, w, N, K, shadow);
        case ShadowSrc::q4k_vnni:   return build_shadow_from_vnni_q4k(q, mode, w, N, K, shadow);
    }
    return false;
}
[[nodiscard]] inline bool try_head_topk(sycl::queue& q, const Df2ShadowArgs& a) {
    switch (a.src) {
        case ShadowSrc::q5k_kq:     return kq::try_df2_shadow_head_topk(q, a);
        case ShadowSrc::iq4xs_perm: return try_df2_shadow_iq4xs_head_topk(q, a);
        case ShadowSrc::q4k_vnni:   return try_df2_shadow_vnni_q4k_head_topk(q, a);
    }
    return false;
}
inline constexpr const char* src_name(ShadowSrc s) noexcept {
    return s == ShadowSrc::q5k_kq ? "Q5_K" : s == ShadowSrc::iq4xs_perm ? "IQ4_XS" : "Q4_K-VNNI";
}

} // namespace b70::muse::shadow
#endif
