// SPDX-License-Identifier: MIT-0
#pragma once
// Wave-75M3B: raw-layout, SLM-staged dense prefill teams for Q4_K and Q6_K on Xe2 (Qwen 3.5 family, MiniCPM-o 5.5).
// Wave-75M3C: the same team for the load-time planar Q6_K_P.
// Wave-75M5K: expert-major routed MoE FFN on the same raw rows (namespace moe_pf at the end of the file).
//
// One launch projects up to four matrices of one type that read the same x. The weights stay in their GGUF rows
// (Q4_K: 144 B, Q6_K: 210 B per 256 columns) or, for Q6_K_P, in the four planes of repack_kquant_dev_weight(): with nb = K / 256
// and b_tot = N * nb blocks, ql at 0 (128 B per block), qh at b_tot * 128 (64 B), scales at b_tot * 192 (16 B), d at b_tot * 208
// (2 B), each in the order row * nb + block. The threads of a work-group unpack each piece once into BF16 VNNI tiles in SLM
// (three buffers and a split barrier, the team of muse_glimmer_exact_team.hpp), and all of them read the tiles from there.
//
// Arithmetic, two planes: bit for bit XmxExactGemmKernel<type, MT, NSG, false, false> of xe2_gemv.hpp, for each output:
//   Q4_K, per 32 columns:  c = dpas(hi, k 0..15), dpas(lo, k 0..15), dpas(hi, k 16..31), dpas(lo, k 16..31), from zero
//                          tot = fma(d_sub, c, fma(-dm_sub, sx, tot))
//   Q6_K, per 16 columns:  c = dpas(hi), dpas(lo), from zero;  tot = fma(d * scale, c, tot)
//                          pieces in the order (half, is, l, nibble), columns half * 128 + (l + 2 * nibble) * 32 + is * 16
//   Q6_K_P: as Q6_K. Only the loads differ.
// One plane (lossy, never for Lossless): the same without the lo DPAS. sx still holds the FP32 sums of the unsplit x.
//
// P and sx have the layout of launch_xmx_split_x<2>: P[plane][Mpad][K] and sx[K / 32][Mpad]. One plane reads P[0] alone, which
// launch_hi_plane_split() writes. launch_xmx_split_x<1> does NOT fit: it writes FP16, not BF16.
//
// This file does not depend on xe2_gemv.hpp and reads no environment variable: the caller passes a DensePrefillTeamPlan.
// Kernels: six teams (three types x planes), each grf_size<128>, sub_group_size<1>, at most 27 KiB SLM; and the SIMT split.

#if !defined(B70_SHARED_HOST_ONLY) || __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
namespace sycl {
class queue;
class event;
class half;
namespace ext::oneapi { class bfloat16; }
} // namespace sycl
#endif
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

#include "loaders/ggml_types.hpp"

namespace b70::qwen35::dense_pf {

struct DensePrefillTeamPlan {
    bool enabled = true;
    bool one_plane = false;   // hi plane only: Balanced / Speed
    int min_m = 32;
};

struct RawTeamArgs {
    const void *w0 = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    float *y0 = nullptr, *y1 = nullptr, *y2 = nullptr, *y3 = nullptr;
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    int K = 0, M = 0, Mpad = 0;
    bool add_to_y = false;
    const sycl::ext::oneapi::bfloat16* P = nullptr;   // [2][Mpad][K]; one plane: [1][Mpad][K]
    const float* sx = nullptr;                        // [K / 32][Mpad], Q4_K only
};

// ---- Host checks -----------------------------------------------------------------------------------------------------------
inline constexpr int kMaxSurfaceBytes = 1 << 24;   // width and pitch of a 2D block message
inline constexpr int kBandRows = 256;              // rows per launch, so that the planes of a band stay in L2

inline bool aligned_ptr(const void* p, uintptr_t alignment) noexcept {
    return p && (reinterpret_cast<uintptr_t>(p) & (alignment - 1u)) == 0;
}
inline constexpr bool team_type(int wtype) noexcept {
    return wtype == int(GGML_Q4_K) || wtype == int(GGML_Q6_K) || wtype == int(GGML_Q6_K_P);
}
inline constexpr int64_t raw_row_bytes(int wtype, int K) noexcept {
    return int64_t(K / 256) * (wtype == int(GGML_Q4_K) ? 144 : 210);
}
// Q4_K and Q6_K matrix bases must be dword-aligned (GGUF tensors are 32B-aligned).
// Inside a Q6_K matrix, 210 B blocks can land on 2 mod 4 on odd rows; ql/qh stay within bytes [0, 207],
// while scales [192, 207] and d [208, 209] use 2-byte VS=1 gathers so no load ever reads before start or past byte 209.
// Q6_K_P: N is a multiple of 16, so with a 64B-aligned base all four planes start on a cache line.
inline constexpr uintptr_t raw_weight_alignment(int wtype) noexcept { return wtype == int(GGML_Q6_K_P) ? 64u : 4u; }

inline bool matrix_ok(const void* w, const float* y, int n, uintptr_t wa) noexcept {
    return n >= 16 && n % 16 == 0 && n <= kMaxSurfaceBytes / 4 && aligned_ptr(w, wa) && aligned_ptr(y, 64);
}
inline constexpr int64_t team_width(const RawTeamArgs& a) noexcept {
    return int64_t(a.n0) + a.n1 + a.n2 + a.n3;
}
inline bool raw_team_ok(int wtype, const RawTeamArgs& a, bool one_plane = false) noexcept {
    if (!team_type(wtype)) return false;
    if (a.K < 256 || a.K % 256 != 0 || a.K > kMaxSurfaceBytes / 2 || raw_row_bytes(wtype, a.K) > kMaxSurfaceBytes) return false;
    if (a.M < 1 || a.Mpad < a.M || a.Mpad % 16 != 0 || a.Mpad > kMaxSurfaceBytes) return false;
    const int64_t planes = one_plane ? 1 : 2;
    if (int64_t(a.Mpad) * a.K > std::numeric_limits<int64_t>::max() / (planes * 2)) return false;
    if (!aligned_ptr(a.P, 64)) return false;
    if (wtype == int(GGML_Q4_K) && !aligned_ptr(a.sx, 16)) return false;
    if ((a.n1 == 0 && (a.n2 != 0 || a.n3 != 0)) || (a.n2 == 0 && a.n3 != 0)) return false;   // a compact prefix
    const uintptr_t wa = raw_weight_alignment(wtype);
    if (!matrix_ok(a.w0, a.y0, a.n0, wa)) return false;
    if (a.n1 != 0 && !matrix_ok(a.w1, a.y1, a.n1, wa)) return false;
    if (a.n2 != 0 && !matrix_ok(a.w2, a.y2, a.n2, wa)) return false;
    if (a.n3 != 0 && !matrix_ok(a.w3, a.y3, a.n3, wa)) return false;
    if (wtype == int(GGML_Q6_K_P)) {
        const size_t nb = size_t(a.K / 256);
        const int ns[4] = {a.n0, a.n1, a.n2, a.n3};
        for (const int n : ns)
            if (size_t(n) > std::numeric_limits<size_t>::max() / 210u / nb) return false;   // byte offsets of the planes
        // The 32-bit gather offsets of 16 rows of scales (implied by the row limit above).
        if (uint64_t(nb) * 16u * 15u + 8u > std::numeric_limits<uint32_t>::max()) return false;
    }
    return team_width(a) <= std::numeric_limits<int>::max() - 32;
}
inline bool raw_team_ok(int wtype, const RawTeamArgs& a, const DensePrefillTeamPlan& plan) noexcept {
    return plan.enabled && a.M >= plan.min_m && raw_team_ok(wtype, a, plan.one_plane);
}
// Threads per group. Half of a team would have no rows below these limits, and fewer than one group per Xe-core idles cores.
inline constexpr int team_threads(int64_t width, int rows) noexcept {
    const int64_t cols = (width + 31) / 32, tiles = (int64_t(rows) + 15) / 16;
    int wm = 16;
    while (wm > 4 && (tiles <= wm / 2 || cols * ((tiles + wm - 1) / wm) < 32)) wm /= 2;
    return wm;
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using Acc = es::simd<float, 128>;
using F16 = es::simd<float, 16>;
using U16 = es::simd<uint32_t, 16>;
using U64 = es::simd<uint32_t, 64>;
using U128 = es::simd<uint32_t, 128>;

// MT * 8 = 16 rows and NT * 16 = 32 columns per thread. The two columns of a thread may belong to different matrices.
template <uint32_t WT, bool ONE_PLANE>
struct RawTeamKernel {
    static_assert(WT == GGML_Q4_K || WT == GGML_Q6_K || WT == GGML_Q6_K_P);
    static constexpr int MT = 2, NT = 2, ROWS = MT * 8, COLS = NT * 16;
    static constexpr int KC = ONE_PLANE ? 128 : 64;   // columns of K per buffer: about the same DPAS count between barriers
    static constexpr int NB = 3, KB = KC / 32, KG = KC / 64, UNITS = NT * KG;
    static constexpr uint32_t DOFF = uint32_t(NT * KB * 1024);
    static constexpr uint32_t D1OFF = DOFF + uint32_t(NT * KB * 64);
    static constexpr uint32_t BUF = DOFF + uint32_t(NT * KB * 128);
    static constexpr uint32_t SLM = NB * BUF;
    static_assert(UNITS <= 4 && SLM <= 64 * 1024);   // the smallest team has 4 threads: at most one unit per thread and step

    RawTeamArgs a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    struct Column {
        const uint8_t* w;
        float* y;
        int N, n;
    };
    ESIMD_INLINE Column column_at(int col) const SYCL_ESIMD_FUNCTION {
        const int e1 = a.n0, e2 = e1 + a.n1, e3 = e2 + a.n2;
        if (col < e1) return {static_cast<const uint8_t*>(a.w0), a.y0, a.n0, col};
        if (col < e2) return {static_cast<const uint8_t*>(a.w1), a.y1, a.n1, col - e1};
        if (col < e3) return {static_cast<const uint8_t*>(a.w2), a.y2, a.n2, col - e2};
        return {static_cast<const uint8_t*>(a.w3), a.y3, a.n3, col - e3};
    }

    // Codes [dword 0..3][16 columns], four per dword, as the BF16 VNNI tile of 16 rows of K.
    template <class T>
    ESIMD_INLINE static es::simd<bf16, 256> pack_bf16(U64 u) SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, 256> out;
        auto b = u.template bit_cast_view<T>();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                F16 f = es::simd<T, 16>(b.template select<16, 4>(g * 64 + j));
                out.template select<16, 2>((g * 2 + j / 2) * 32 + j % 2) =
                    f.template bit_cast_view<uint16_t>().template select<16, 2>(1);
            }
        }
        return out.template bit_cast_view<bf16>();
    }
    ESIMD_INLINE static F16 half_to_float(U16 bits) SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, 16> h = bits;
        return F16(h.template bit_cast_view<sycl::half>());
    }

    // DW dwords at p in each of 16 raw rows, as [dword][row]. A 2D surface has to start on a cache line.
    template <int DW>
    ESIMD_INLINE static es::simd<uint32_t, DW * 16> load_rows(const uint8_t* p, unsigned pitch) SYCL_ESIMD_FUNCTION {
        const uintptr_t at = reinterpret_cast<uintptr_t>(p);
        return esx::lsc_load_2d<uint32_t, DW, 16, 1, true, false, es::cache_hint::cached, es::cache_hint::cached>(
            reinterpret_cast<const uint32_t*>(at & ~uintptr_t(63)), 127u, 15u, pitch - 1u, int((at & 63u) / 4u), 0);
    }

    // 16 B at p, inside one cache line, in each of 16 rows of a 64B-aligned plane whose pitch is a multiple of 64 B, as
    // [dword][row]. The surface is that one line wide, so nothing past it is read, also when a row is one line (qh at K = 256).
    ESIMD_INLINE static U64 load_line16(const uint8_t* p, unsigned pitch) SYCL_ESIMD_FUNCTION {
        const uintptr_t at = reinterpret_cast<uintptr_t>(p);
        return esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false, es::cache_hint::cached, es::cache_hint::cached>(
            reinterpret_cast<const uint32_t*>(at & ~uintptr_t(63)), 63u, 15u, pitch - 1u, int((at & 63u) / 4u), 0);
    }

    ESIMD_INLINE void put(uint32_t buf, int on, int h, es::simd<bf16, 256> w) const SYCL_ESIMD_FUNCTION {
        es::slm_block_store<bf16, 256>(buf + uint32_t(on) * 1024u + uint32_t(h) * 512u, w, es::properties{es::alignment<64>});
    }
    ESIMD_INLINE static void put_d(uint32_t at, F16 v) SYCL_ESIMD_FUNCTION {
        es::slm_block_store<float, 16>(at, v, es::properties{es::alignment<64>});
    }

    // 64 columns of K: the two nibbles of 32 B, with d_sub and -dm_sub of each.
    ESIMD_INLINE void stage_q4(const Column& p, int c, int g, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const unsigned pitch = unsigned(a.K / 256) * 144u;
        const int k64 = step * KG + g, grp = k64 & 3;
        const uint8_t* const blk = p.w + size_t(p.n) * pitch + size_t(k64 >> 2) * 144u;
        U64 hdr = load_rows<4>(blk, pitch);
        es::simd<uint32_t, 128> codes = load_rows<8>(blk + 16 + grp * 32, pitch);
        const U16 h0 = hdr.template select<16, 1>(0), s0 = hdr.template select<16, 1>(16);
        const U16 s1 = hdr.template select<16, 1>(32), s2 = hdr.template select<16, 1>(48);
        const F16 d = half_to_float(h0 & 0xFFFFu), dmin = half_to_float(h0 >> 16u);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sh = uint32_t((grp & 1) * 16 + sub * 8);
            U16 sc, mn;
            if (grp < 2) {
                sc = (s0 >> sh) & 63u;
                mn = (s1 >> sh) & 63u;
            } else {
                const U16 b = (s2 >> sh) & 0xFFu;
                sc = (b & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
                mn = (b >> 4u) | (((s1 >> sh) & 0xC0u) >> 2u);
            }
            const F16 d_sub = d * F16(sc), dm_sub = dmin * F16(mn);
            const int on = (g * 2 + sub) * NT + c;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const U64 q = (U64(codes.template select<64, 1>(h * 64)) >> uint32_t(sub * 4)) & 0x0F0F0F0Fu;
                put(buf, on, h, pack_bf16<uint8_t>(q));
            }
            put_d(buf + DOFF + uint32_t(on) * 64u, d_sub);
            put_d(buf + D1OFF + uint32_t(on) * 64u, -dm_sub);
        }
    }

    // 16 B of each of 16 rows at offset + sh / 8, from whole dwords inside the 210 B block.
    ESIMD_INLINE static U64 load16(const uint32_t* base, U16 offset, U16 sh) SYCL_ESIMD_FUNCTION {
        constexpr auto cached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        es::simd<uint32_t, 128> v = es::gather<uint32_t, 128, 8>(base, offset, cached);
        U64 out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) out.template select<16, 1>(j * 16) = join(v.template select<16, 1>(j * 16), v.template select<16, 1>(j * 16 + 16), sh);
        return out;
    }
    ESIMD_INLINE static U16 join(U16 lo, U16 hi, U16 sh) SYCL_ESIMD_FUNCTION {   // sh is 0 or 16
        return (lo >> sh) | ((hi << 1u) << (31u - sh));
    }

    // 64 columns of K: pieces (half, is, l, nibble) with half and is fixed, d * scale of each.
    // Matrix bases are 4B-aligned; ql/qh dword gathers stay in [0, 207] (and >= matrix start even for phase=2 rows).
    // scales [192, 207] and d [208, 209] use 2-byte VS=1 gathers so no load ever reads past byte 209.
    ESIMD_INLINE void stage_q6(const Column& p, int c, int g, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto cached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const uint32_t pitch = uint32_t(a.K / 256) * 210u;
        const int k64 = step * KG + g, half = (k64 >> 1) & 1, is = k64 & 1;
        const uintptr_t blk = reinterpret_cast<uintptr_t>(p.w + size_t(p.n) * pitch + size_t(k64 >> 2) * 210u);
        const auto* const base = reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3));
        const auto* const base16 = reinterpret_cast<const uint16_t*>(blk);
        const U16 off_b = U16(0u, 1u) * pitch;
        const U16 first = off_b + uint32_t(blk & 3u);
        const U16 phase = first & 2u, at = first - phase, sh = phase * 8u;

        const U16 sb = off_b + uint32_t(192 + half * 8);
        const U16 sw0 = es::gather<uint16_t, 16>(base16, U16(sb + 0u), cached);
        const U16 sw1 = es::gather<uint16_t, 16>(base16, U16(sb + 2u), cached);
        const U16 sw2 = es::gather<uint16_t, 16>(base16, U16(sb + 4u), cached);
        const U16 sw3 = es::gather<uint16_t, 16>(base16, U16(sb + 6u), cached);
        const U16 sc_lo = sw0 | (sw1 << 16u);
        const U16 sc_hi = sw2 | (sw3 << 16u);
        const F16 d = half_to_float(U16(es::gather<uint16_t, 16>(base16, U16(off_b + 208u), cached)));
        const U64 qh = load16(base, at + uint32_t(128 + half * 32 + is * 16), sh);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const U64 ql = load16(base, at + uint32_t(half * 64 + l * 32 + is * 16), sh);
            const int on = (g * 2 + l) * NT + c;
            #pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                const U16 sc = nib == 0 ? sc_lo : sc_hi;
                const es::simd<int32_t, 16> up = sc << uint32_t(24 - 8 * (l * 2 + is));
                const F16 ds = d * F16(es::simd<int32_t, 16>(up >> 24));
                const U64 q = ((ql >> uint32_t(nib * 4)) & 0x0F0F0F0Fu) |
                              (((qh >> uint32_t((l + nib * 2) * 2)) & 0x03030303u) << 4u);
                put(buf, on, nib, pack_bf16<int8_t>(((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u));   // q - 32
                put_d(buf + DOFF + uint32_t(on * 2 + nib) * 64u, ds);
            }
        }
    }

    // stage_q6 from the planes of Q6_K_P. Every load stays inside its own row's blocks: ql and qh in one cache line, the scales
    // in the 8 B of this half (a row of them can be under 64 B, too narrow for a 2D surface), d in its 2 B.
    ESIMD_INLINE void stage_q6_planar(const Column& p, int c, int g, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto cached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const size_t nb = size_t(a.K / 256), b_tot = size_t(p.N) * nb;
        const int k64 = step * KG + g, half = (k64 >> 1) & 1, is = k64 & 1;
        const size_t bid0 = size_t(p.n) * nb + size_t(k64 >> 2);
        const uint8_t* const ql_blk = p.w + bid0 * 128u;
        const uint8_t* const qh_blk = p.w + b_tot * 128u + bid0 * 64u;
        const auto* const sc_half = reinterpret_cast<const uint32_t*>(p.w + b_tot * 192u + bid0 * 16u + size_t(half * 8));
        const auto* const d_blk = reinterpret_cast<const uint16_t*>(p.w + b_tot * 208u + bid0 * 2u);

        const U16 row(0u, 1u);
        const U16 off_sc = row * (uint32_t(nb) * 16u), off_d = row * (uint32_t(nb) * 2u);
        const U16 sc_lo = es::gather<uint32_t, 16>(sc_half, off_sc, cached);
        const U16 sc_hi = es::gather<uint32_t, 16>(sc_half, U16(off_sc + 4u), cached);
        const F16 d = half_to_float(U16(es::gather<uint16_t, 16>(d_blk, off_d, cached)));
        const U64 qh = load_line16(qh_blk + half * 32 + is * 16, unsigned(nb) * 64u);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const U64 ql = load_line16(ql_blk + half * 64 + l * 32 + is * 16, unsigned(nb) * 128u);
            const int on = (g * 2 + l) * NT + c;
            #pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                const U16 sc = nib == 0 ? sc_lo : sc_hi;
                const es::simd<int32_t, 16> up = sc << uint32_t(24 - 8 * (l * 2 + is));
                const F16 ds = d * F16(es::simd<int32_t, 16>(up >> 24));
                const U64 q = ((ql >> uint32_t(nib * 4)) & 0x0F0F0F0Fu) |
                              (((qh >> uint32_t((l + nib * 2) * 2)) & 0x03030303u) << 4u);
                put(buf, on, nib, pack_bf16<int8_t>(((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u));   // q - 32
                put_d(buf + DOFF + uint32_t(on * 2 + nib) * 64u, ds);
            }
        }
    }

    ESIMD_INLINE void stage(int col0, int width, int t, int wg, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const int u = (t + step * UNITS) & (wg - 1);
        if (u >= UNITS) return;
        const int c = u % NT, g = u / NT;
        const int c_col = col0 + c * 16 < width - 16 ? col0 + c * 16 : width - 16;
        const Column p = column_at(c_col);   // past an odd width: any valid column, not stored
        if constexpr (WT == GGML_Q4_K) stage_q4(p, c, g, step, buf);
        else if constexpr (WT == GGML_Q6_K_P) stage_q6_planar(p, c, g, step, buf);
        else stage_q6(p, c, g, step, buf);
    }

    template <int NBL>
    ESIMD_INLINE es::simd<uint32_t, 64 * NBL> load_x(int m, int k, int part) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) * 2u - 1u, height = unsigned((a.M + 15) & ~15) - 1u;
        const auto* const p = reinterpret_cast<const uint32_t*>(a.P + size_t(part) * size_t(a.Mpad) * size_t(a.K));
        return esx::lsc_load_2d<uint32_t, 8, 8, NBL, false, false>(p, width, height, width, k / 2, m);
    }
    ESIMD_INLINE static Acc mac(Acc c, es::simd<bf16, 256> w, U64 x) SYCL_ESIMD_FUNCTION {
        return xmx::dpas<8, 8, float, float, bf16, bf16>(c, w, es::simd<bf16, 128>(x.template bit_cast_view<bf16>()));
    }
    ESIMD_INLINE static es::simd<bf16, 256> slm_w(uint32_t buf, int on, int h) SYCL_ESIMD_FUNCTION {
        return es::slm_block_load<bf16, 256>(buf + uint32_t(on) * 1024u + uint32_t(h) * 512u, es::properties{es::alignment<64>});
    }
    ESIMD_INLINE static F16 slm_d(uint32_t at) SYCL_ESIMD_FUNCTION {
        return es::slm_block_load<float, 16>(at, es::properties{es::alignment<64>});
    }

    ESIMD_INLINE void consume_q4(Acc (&tot)[MT * NT], int m0, int step, int j, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const int k = (step * KB + j) * 32;
        es::simd<bf16, 256> w0[NT], w1[NT];
        F16 d[NT], dm[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            w0[nt] = slm_w(buf, j * NT + nt, 0);
            w1[nt] = slm_w(buf, j * NT + nt, 1);
            d[nt] = slm_d(buf + DOFF + uint32_t(j * NT + nt) * 64u);
            dm[nt] = slm_d(buf + D1OFF + uint32_t(j * NT + nt) * 64u);
        }
        const es::simd<float, ROWS> s = es::block_load<float, ROWS>(
            a.sx + size_t(step * KB + j) * size_t(a.Mpad) + m0, es::properties{es::alignment<16>});
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            Acc c[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) c[nt] = 0.0f;
            es::simd<uint32_t, 128> hi = load_x<2>(m0 + i * 8, k, 0);
            if constexpr (ONE_PLANE) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w0[nt], hi.template select<64, 1>(0));
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w1[nt], hi.template select<64, 1>(64));
            } else {
                es::simd<uint32_t, 128> lo = load_x<2>(m0 + i * 8, k, 1);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w0[nt], hi.template select<64, 1>(0));
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w0[nt], lo.template select<64, 1>(0));
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w1[nt], hi.template select<64, 1>(64));
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w1[nt], lo.template select<64, 1>(64));
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const F16 v = esx::fma<float, 16>(dm[nt], F16(float(s[i * 8 + r])),
                                                      tot[i * NT + nt].template select<16, 1>(r * 16));
                    tot[i * NT + nt].template select<16, 1>(r * 16) =
                        esx::fma<float, 16>(d[nt], c[nt].template select<16, 1>(r * 16), v);
                }
        }
    }

    ESIMD_INLINE void consume_q6(Acc (&tot)[MT * NT], int m0, int step, int j, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const int k32 = step * KB + j;   // two pieces: (half, is, l) is k32 % 8, then the nibble
        const int k = (k32 >> 3) * 256 + ((k32 >> 2) & 1) * 128 + (k32 & 1) * 32 + ((k32 >> 1) & 1) * 16;
        #pragma unroll
        for (int nib = 0; nib < 2; ++nib) {
            es::simd<bf16, 256> w[NT];
            F16 ds[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w[nt] = slm_w(buf, j * NT + nt, nib);
                ds[nt] = slm_d(buf + DOFF + uint32_t((j * NT + nt) * 2 + nib) * 64u);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                Acc c[NT];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) c[nt] = 0.0f;
                #pragma unroll
                for (int part = 0; part < (ONE_PLANE ? 1 : 2); ++part) {
                    const U64 x = load_x<1>(m0 + i * 8, k + nib * 64, part);
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w[nt], x);
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                            ds[nt], c[nt].template select<16, 1>(r * 16), tot[i * NT + nt].template select<16, 1>(r * 16));
            }
        }
    }

    ESIMD_INLINE void store_rows(const Column& p, int m, Acc v) const SYCL_ESIMD_FUNCTION {
        if (m + 8 <= a.M) {
            const unsigned width = unsigned(p.N) * 4u - 1u, height = unsigned(a.M) - 1u;
            if (a.add_to_y) v = esx::lsc_load_2d<float, 16, 8>(p.y, width, height, width, p.n, m) + (v + 0.0f);
            esx::lsc_store_2d<float, 16, 8>(p.y, width, height, width, p.n, m, v);
            return;
        }
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m + r < a.M) {
                float* const y = p.y + size_t(m + r) * size_t(p.N) + p.n;
                F16 row = v.template select<16, 1>(r * 16) + 0.0f;
                if (a.add_to_y) row = es::block_load<float, 16>(y, al) + row;
                es::block_store<float, 16>(y, row, al);
            }
        }
    }

    // ESIMD flushes denormals by default and SIMT code does not (e.g. Q6_K final product 2^-14 * 2^-114 = 2^-128).
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), wg = int(it.get_local_range(1));   // wg is 4, 8 or 16
        const int m0 = (int(it.get_group(1)) * wg + id) * ROWS;
        const int col0 = int(it.get_group(0)) * COLS, width = a.n0 + a.n1 + a.n2 + a.n3;
        const bool live = m0 < a.M;
        Acc tot[MT * NT];
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) tot[i] = 0.0f;

        const int steps = a.K / KC;
        stage(col0, width, id, wg, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps) stage(col0, width, id, wg, step + 1, uint32_t((step + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            if (live) {
                const uint32_t buf = uint32_t(step % NB) * BUF;
                #pragma unroll 1
                for (int j = 0; j < KB; ++j) {
                    if constexpr (WT == GGML_Q4_K) consume_q4(tot, m0, step, j, buf);
                    else consume_q6(tot, m0, step, j, buf);
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = col0 + nt * 16;
            if (col < width) {
                const Column p = column_at(col);
                #pragma unroll
                for (int i = 0; i < MT; ++i) store_rows(p, m0 + i * 8, tot[i * NT + nt]);
            }
        }
    }
};

#endif // !B70_XE_LPG && !B70_SHARED_HOST_ONLY

// Gets the event of every launch (b70::prof_emit has this type). Null: nobody.
using EventSink = sycl::event (*)(sycl::event);

// Plane 0 of launch_xmx_split_x<2> and the same row sums, without plane 1. P: [Mpad][K], sx: [K / 32][Mpad] or null.
// Needs M <= Mpad and K % 32 == 0; the rows from M on are zero.
inline void launch_hi_plane_split(sycl::queue& q, const float* x, sycl::ext::oneapi::bfloat16* P, float* sx,
                                  int M, int Mpad, int K, EventSink sink = nullptr) {
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    constexpr size_t SG = 16, WG = 16 * SG;
    const size_t n_blk = size_t(K / 32), total = size_t(Mpad) * n_blk;
    const sycl::event ev = q.parallel_for(
        sycl::nd_range<1>((total * SG + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const size_t id = it.get_group(0) * (WG / SG) + size_t(sg.get_group_linear_id());
            if (id >= total) return;
            const size_t lane = size_t(sg.get_local_linear_id()), m = id / n_blk, b = id % n_blk;
            const size_t off = m * size_t(K) + b * 32 + lane;
            float v0 = 0.0f, v1 = 0.0f;
            if (m < size_t(M)) v0 = x[off], v1 = x[off + 16];
            P[off] = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(bf_rn(v0));
            P[off + 16] = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(bf_rn(v1));
            if (sx) {
                const float sum = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) sx[b * size_t(Mpad) + m] = sum;
            }
        });
    if (sink) sink(ev);
#else
    (void)q, (void)x, (void)P, (void)sx, (void)M, (void)Mpad, (void)K, (void)sink;
#endif
}

// y_i = (add_to_y ? y_i : 0) + x * w_i^T for every active matrix, one launch per 256 rows. False: nothing was submitted.
[[nodiscard]] inline bool try_launch_raw_team(sycl::queue& q, int wtype, const RawTeamArgs& a,
                                              const DensePrefillTeamPlan& plan = {}, EventSink sink = nullptr) {
    if (!raw_team_ok(wtype, a, plan)) return false;
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    if (!q.is_in_order()) return false;
    const int64_t width = team_width(a);
    auto submit = [&]<uint32_t WT, bool ONE_PLANE>(const RawTeamArgs& b) {
        const size_t wg = size_t(team_threads(width, b.M));
        const size_t rows = wg * size_t(RawTeamKernel<WT, ONE_PLANE>::ROWS), groups_m = (size_t(b.M) + rows - 1) / rows;
        const sycl::event ev = q.parallel_for(
            sycl::nd_range<2>({size_t((width + 31) / 32), groups_m * wg}, {1, wg}), RawTeamKernel<WT, ONE_PLANE>{b});
        if (sink) sink(ev);
    };
    for (int m0 = 0; m0 < a.M; m0 += kBandRows) {
        RawTeamArgs b = a;   // Mpad stays: it is the stride of the planes and of sx
        b.M = std::min(kBandRows, a.M - m0);
        b.P = a.P + size_t(m0) * size_t(a.K);
        if (a.sx) b.sx = a.sx + m0;
        b.y0 = a.y0 + size_t(m0) * size_t(a.n0);
        if (a.n1) b.y1 = a.y1 + size_t(m0) * size_t(a.n1);
        if (a.n2) b.y2 = a.y2 + size_t(m0) * size_t(a.n2);
        if (a.n3) b.y3 = a.y3 + size_t(m0) * size_t(a.n3);
        if (wtype == int(GGML_Q4_K)) {
            if (plan.one_plane) submit.template operator()<GGML_Q4_K, true>(b);
            else submit.template operator()<GGML_Q4_K, false>(b);
        } else if (wtype == int(GGML_Q6_K_P)) {
            if (plan.one_plane) submit.template operator()<GGML_Q6_K_P, true>(b);
            else submit.template operator()<GGML_Q6_K_P, false>(b);
        } else {
            if (plan.one_plane) submit.template operator()<GGML_Q6_K, true>(b);
            else submit.template operator()<GGML_Q6_K, false>(b);
        }
    }
    return true;
#else
    (void)q, (void)sink;
    return false;
#endif
}

} // namespace b70::qwen35::dense_pf

// Wave-75M5K: expert-major routed FFN for raw Q4_K gate / up and Q4_K or Q6_K down experts.
//
// The (token, slot) pairs are sorted by expert and cut into items of at most 32 rows of one expert. A thread owns one item and
// 16 output columns: it unpacks each piece of its 16 weight rows into FP16 VNNI tiles in registers and runs all rows of the item
// against them. Nothing is staged in SLM and the K loop has no barrier, so every thread of an item works, also for one row.
//   plan -> gather X as FP16 -> gate + up + SwiGLU -> down -> weighted reduce, k = 0..top_k - 1 in order
//
// DPAS arithmetic: that of MoeGroupedXmxGateUpActKernel / MoeGroupedXmxGemmKernel (xe2_gemv.hpp), x in one FP16 part:
//   Q4_K, per 32 columns:  c = dpas(k 0..15), dpas(k 16..31), from zero;  tot = fma(d_sub, c, fma(-dm_sub, sx, tot))
//   Q6_K, per 16 columns:  c = dpas(), from zero;  tot = fma(d * scale, c, tot), pieces in the order (half, is, l, nibble).
//                          The grouped kernel adds them in the order (half, l, nibble, is): not the same FP32 rounding.
// SwiGLU uses exp_f32() below instead of sycl::exp. So: Balanced and Speed only.
namespace b70::qwen35::moe_pf {

using dense_pf::aligned_ptr;
using dense_pf::EventSink;
using dense_pf::kMaxSurfaceBytes;
using dense_pf::raw_row_bytes;

inline constexpr int kMoeEmGroupRows = 32;                      // rows of an item
inline constexpr int kMoeEmMaxExperts = 512;                    // SLM histogram of the plan kernel
inline constexpr int kMoeEmMaxPairs = kMaxSurfaceBytes - 32;    // Mpad rows of a 2D surface

// Rows of the pair planes: at least 32 zero rows after the last pair, so no block load of an item leaves the surface.
inline constexpr int moe_em_mpad(int total_pairs) noexcept { return ((total_pairs + 32 + 15) / 16) * 16; }
inline constexpr int moe_em_max_items(int total_pairs, int n_exp_local) noexcept {
    if (total_pairs <= 0 || n_exp_local <= 0) return 1;
    const int active = total_pairs < n_exp_local ? total_pairs : n_exp_local;
    const int bound = active + (total_pairs - active) / kMoeEmGroupRows;
    return bound > 1 ? bound : 1;
}

struct MoeEmArgs {
    uint32_t w_down_type = 0;            // GGML_Q4_K or GGML_Q6_K (gate/up are GGML_Q4_K)
    const uint8_t* W_gate = nullptr;     // [n_exp_local, FF_exp, E] Q4_K raw
    const uint8_t* W_up = nullptr;       // [n_exp_local, FF_exp, E] Q4_K raw
    const uint8_t* W_down = nullptr;     // [n_exp_local, E, FF_exp] Q4_K or Q6_K raw
    const float* X = nullptr;            // [M, E]
    const int32_t* exp_ids = nullptr;    // [M, top_k]
    const float* exp_wts = nullptr;      // [M, top_k]
    float* out = nullptr;                // [M, E]
    int M = 0, top_k = 0, FF_exp = 0, E = 0;
    bool add_to_out = false;
    int exp_lo = 0, exp_hi = 0;          // explicit range, 0 < exp_hi - exp_lo <= 512
    int32_t* d_num_items = nullptr;      // >= 2 ints ([0]=num_items, [1]=active_pairs)
    int32_t* d_item_exp = nullptr;       // >= max_items ints
    int32_t* d_item_start = nullptr;     // >= max_items ints
    int32_t* d_item_len = nullptr;       // >= max_items ints
    int32_t* d_sorted_tok = nullptr;     // >= total_pairs ints
    int32_t* d_slot_to_pos = nullptr;    // >= total_pairs ints
    float* d_work = nullptr;             // >= total_pairs * E floats
    sycl::half* d_p_in = nullptr;        // >= Mpad * E halves (disjoint from d_p_down)
    float* d_sx_in = nullptr;            // >= Mpad * (E / 32) floats (disjoint from d_sx_down)
    sycl::half* d_p_down = nullptr;      // >= Mpad * FF_exp halves (disjoint from d_p_in)
    float* d_sx_down = nullptr;          // >= Mpad * (FF_exp / 32) floats (required if down is Q4_K)
    int max_items = 0;
    int Mpad = 0;                        // >= total_pairs + 32, multiple of 16
};

inline bool disjoint(const void* p, uint64_t p_bytes, const void* q, uint64_t q_bytes) noexcept {
    const uint64_t a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(q);
    return a < b ? b - a >= p_bytes : a - b >= q_bytes;
}

inline bool moe_em_args_ok(const MoeEmArgs& a) noexcept {
    if (a.w_down_type != uint32_t(GGML_Q4_K) && a.w_down_type != uint32_t(GGML_Q6_K)) return false;
    if (a.M < 1 || a.top_k < 1 || a.FF_exp <= 0 || a.FF_exp % 256 != 0 || a.E < 256 || a.E % 256 != 0) return false;
    if (a.exp_lo < 0 || a.exp_hi <= a.exp_lo || a.exp_hi - a.exp_lo > kMoeEmMaxExperts) return false;
    const int64_t pairs = int64_t(a.M) * a.top_k;
    if (pairs > kMoeEmMaxPairs) return false;
    if (a.Mpad % 16 != 0 || a.Mpad < pairs + 32 || a.Mpad > kMaxSurfaceBytes) return false;
    if (a.max_items < moe_em_max_items(int(pairs), a.exp_hi - a.exp_lo)) return false;
    // Widths and pitches of the 2D surfaces: d_work (FP32), d_p_in and d_p_down (FP16), weight rows.
    if (a.E > kMaxSurfaceBytes / 4 || a.FF_exp > kMaxSurfaceBytes / 2) return false;
    if (raw_row_bytes(int(GGML_Q4_K), a.E) > kMaxSurfaceBytes ||
        raw_row_bytes(int(a.w_down_type), a.FF_exp) > kMaxSurfaceBytes) return false;
    // Global ranges fit int. With the limits above, no 64-bit product here or byte offset in a kernel can overflow.
    constexpr int64_t imax = std::numeric_limits<int>::max() - 256;
    if (int64_t(a.max_items) * (a.FF_exp / 16) > imax || int64_t(a.max_items) * (a.E / 16) > imax ||
        int64_t(a.Mpad) * (a.E / 32) * 16 > imax || int64_t(a.M) * a.E > imax) return false;

    const bool sums = a.w_down_type == uint32_t(GGML_Q4_K);
    if (!aligned_ptr(a.W_gate, 4) || !aligned_ptr(a.W_up, 4) || !aligned_ptr(a.W_down, 4)) return false;
    if (!aligned_ptr(a.X, 4) || !aligned_ptr(a.out, 4) || !aligned_ptr(a.exp_ids, 4) || !aligned_ptr(a.exp_wts, 4)) return false;
    if (!aligned_ptr(a.d_num_items, 4) || !aligned_ptr(a.d_item_exp, 4) || !aligned_ptr(a.d_item_start, 4) ||
        !aligned_ptr(a.d_item_len, 4) || !aligned_ptr(a.d_sorted_tok, 4) || !aligned_ptr(a.d_slot_to_pos, 4)) return false;
    if (!aligned_ptr(a.d_work, 64) || !aligned_ptr(a.d_p_in, 64) || !aligned_ptr(a.d_p_down, 64)) return false;
    if (!aligned_ptr(a.d_sx_in, 16) || ((sums || a.d_sx_down) && !aligned_ptr(a.d_sx_down, 16))) return false;
    const uint64_t pad = uint64_t(a.Mpad);
    if (!disjoint(a.d_p_in, pad * uint64_t(a.E) * 2u, a.d_p_down, pad * uint64_t(a.FF_exp) * 2u)) return false;
    return !a.d_sx_down || disjoint(a.d_sx_in, pad * uint64_t(a.E / 32) * 4u, a.d_sx_down, pad * uint64_t(a.FF_exp / 32) * 4u);
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)

namespace es = dense_pf::es;
namespace esx = dense_pf::esx;
namespace xmx = dense_pf::xmx;
using dense_pf::Acc;
using dense_pf::F16;
using dense_pf::U16;
using dense_pf::U64;
using dense_pf::U128;
using Raw = dense_pf::RawTeamKernel<GGML_Q4_K, true>;   // only its static loads
using HTile = es::simd<sycl::half, 256>;

inline constexpr float kHalfMax = 65504.0f;

// The pieces both kernels share. A thread has the 1 to MT * 8 rows of its item and COLS output columns.
struct Em {
    static constexpr int MT = 4, COLS = 16, THREADS = 16;
    static_assert(MT * 8 == kMoeEmGroupRows);

    // Codes [dword 0..3][16 columns], four per dword, as the FP16 VNNI tile of 16 rows of K (RawTeamKernel::pack_bf16).
    template <class T>
    ESIMD_INLINE static HTile pack_fp16(U64 u) SYCL_ESIMD_FUNCTION {
        HTile out;
        auto b = u.template bit_cast_view<T>();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const F16 f = es::simd<T, 16>(b.template select<16, 4>(g * 64 + j));
                out.template select<16, 2>((g * 2 + j / 2) * 32 + j % 2) = es::simd<sycl::half, 16>(f);   // exact
            }
        }
        return out;
    }

    // d_sub and dm_sub of the 32 columns (grp, sub) of a Q4_K block, for 16 rows. hdr: the first 16 B of each row's block.
    ESIMD_INLINE static void q4_scales(U64& hdr, int grp, int sub, F16& d_sub, F16& dm_sub) SYCL_ESIMD_FUNCTION {
        const U16 h0 = hdr.template select<16, 1>(0), s0 = hdr.template select<16, 1>(16), s1 = hdr.template select<16, 1>(32);
        const uint32_t sh = uint32_t((grp & 1) * 16 + sub * 8);
        U16 sc, mn;
        if (grp < 2) {
            sc = (s0 >> sh) & 63u;
            mn = (s1 >> sh) & 63u;
        } else {
            const U16 b = (U16(hdr.template select<16, 1>(48)) >> sh) & 0xFFu;
            sc = (b & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
            mn = (b >> 4u) | (((s1 >> sh) & 0xC0u) >> 2u);
        }
        d_sub = Raw::half_to_float(h0 & 0xFFFFu) * F16(sc);
        dm_sub = Raw::half_to_float(h0 >> 16u) * F16(mn);
    }

    // The 8 rows from m on, columns [k, k + 16 * NBL), of an FP16 [Mpad][K] plane.
    template <int NBL>
    ESIMD_INLINE static es::simd<uint32_t, 64 * NBL> load_x(const sycl::half* P, int K, int Mpad, int m, int k) SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(K) * 2u - 1u, height = unsigned(Mpad) - 1u;
        return esx::lsc_load_2d<uint32_t, 8, 8, NBL, false, false>(reinterpret_cast<const uint32_t*>(P), width, height, width,
                                                                   k / 2, m);
    }
    ESIMD_INLINE static Acc mac(Acc c, HTile w, U64 x) SYCL_ESIMD_FUNCTION {
        return xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
            c, w, es::simd<sycl::half, 128>(x.template bit_cast_view<sycl::half>()));
    }

    // 64 columns of K (group grp of the raw Q4_K block at `blk` of 16 rows) for ML * 8 rows: tot[i] of row block i.
    // x(sub, i) gives the 32 columns of x of row block i, s(sub, j) the row sums of rows [16 j, 16 j + 16).
    // The low nibbles of the 32 B go first. The high ones wait in 4 GRF, because 64 GRF of tot can be live around this.
    template <int ML, class X, class S>
    ESIMD_INLINE static void add_q4(Acc (&tot)[ML], const uint8_t* blk, unsigned pitch, U64& hdr, int grp, const X& x, const S& s)
        SYCL_ESIMD_FUNCTION {
        U64 rest;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            HTile w0, w1;
            if (sub == 0) {
                U128 codes = Raw::load_rows<8>(blk + 16 + grp * 32, pitch);
                const U64 q0 = codes.template select<64, 1>(0), q1 = codes.template select<64, 1>(64);
                rest = ((q0 >> 4u) & 0x0F0F0F0Fu) | (q1 & 0xF0F0F0F0u);
                w0 = pack_fp16<uint8_t>(q0 & 0x0F0F0F0Fu);
                w1 = pack_fp16<uint8_t>(q1 & 0x0F0F0F0Fu);
            } else {
                w0 = pack_fp16<uint8_t>(rest & 0x0F0F0F0Fu);
                w1 = pack_fp16<uint8_t>((rest >> 4u) & 0x0F0F0F0Fu);
            }
            F16 d, dm;
            q4_scales(hdr, grp, sub, d, dm);
            dm = -dm;
            #pragma unroll
            for (int i = 0; i < ML; ++i) {
                Acc c = 0.0f;
                {
                    U128 xi = x(sub, i);
                    c = mac(c, w0, xi.template select<64, 1>(0));
                    c = mac(c, w1, xi.template select<64, 1>(64));
                }
                const F16 sums = s(sub, i / 2);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const F16 v = esx::fma<float, 16>(dm, F16(float(sums[(i % 2) * 8 + r])), tot[i].template select<16, 1>(r * 16));
                    tot[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(d, c.template select<16, 1>(r * 16), v);
                }
            }
        }
    }

    // The same over the whole 256 columns of block b, with x from the plane P [Mpad][K] and its sums sx for every piece.
    template <int ML>
    ESIMD_INLINE static void add_q4_block(Acc (&tot)[ML], const uint8_t* rows, unsigned pitch, int b, const sycl::half* P,
                                          const float* sx, int K, int Mpad, int pos) SYCL_ESIMD_FUNCTION {
        const uint8_t* const blk = rows + size_t(b) * 144u;
        U64 hdr = Raw::load_rows<4>(blk, pitch);
        #pragma unroll 1
        for (int grp = 0; grp < 4; ++grp) {
            const int k32 = b * 8 + grp * 2;
            add_q4<ML>(
                tot, blk, pitch, hdr, grp,
                [&](int sub, int i) SYCL_ESIMD_FUNCTION { return load_x<2>(P, K, Mpad, pos + i * 8, (k32 + sub) * 32); },
                [&](int sub, int j) SYCL_ESIMD_FUNCTION { return load_sx(sx, Mpad, k32 + sub, pos + j * 16); });
        }
    }

    // 16 row sums from position pos on. An item starts at any position, so they are only 4B-aligned.
    ESIMD_INLINE static F16 load_sx(const float* sx, int Mpad, int b32, int pos) SYCL_ESIMD_FUNCTION {
        return es::block_load<float, 16>(sx + size_t(b32) * size_t(Mpad) + pos, es::properties{es::alignment<4>});
    }
};

// e^x, Cephes expf (about 2 ulp). es::exp() is exp2(x * log2e), whose rounded product costs tens of ulp at large |x|.
// x is clamped to [-104, 88]: g / (1 + e^88) already rounds to zero in FP16. Below FLT_MIN: 0.
ESIMD_INLINE F16 exp_f32(F16 x) SYCL_ESIMD_FUNCTION {
    x = es::min<float, 16>(es::max<float, 16>(x, -104.0f), 88.0f);
    const F16 n = es::rnde<float>(F16(x * 1.44269504088896341f));
    F16 r = x - n * 0.693359375f;
    r = r - n * (-2.12194440e-4f);
    F16 p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const F16 y = p * (r * r) + r + 1.0f;
    const es::simd<int, 16> ni = es::convert<int>(n);
    es::simd<int, 16> bits = (ni + 127) << 23;
    F16 res = y * bits.template bit_cast_view<float>();
    res.merge(F16(0.0f), ni < -126);
    return res;
}

// Gate, up and SwiGLU of one item and 16 of the FF_exp columns -> d_p_down (FP16) and, if asked for, its 32-column sums, which
// two threads share: the only use of SLM and the only barrier.
struct MoeEmGateUpSwigluQ4Kernel {
    MoeEmArgs a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    ESIMD_INLINE static F16 swiglu(F16 g, F16 u) SYCL_ESIMD_FUNCTION { return (g / (1.0f + exp_f32(-g))) * u; }
    ESIMD_INLINE static es::simd<sycl::half, 16> to_half(F16 v) SYCL_ESIMD_FUNCTION {
        v = es::max<float, 16>(es::min<float, 16>(v, kHalfMax), -kHalfMax);
        return es::simd<sycl::half, 16>(v);
    }

    // ML row blocks hold the n rows of the item, 8 * (ML - 1) < n <= 8 * ML.
    template <int ML>
    ESIMD_INLINE void run(const uint8_t* wg, const uint8_t* wu, int pos, int n, int col0, int tid) const SYCL_ESIMD_FUNCTION {
        const unsigned pitch = unsigned(a.E / 256) * 144u;
        Acc tg[ML], tu[ML];
        #pragma unroll
        for (int i = 0; i < ML; ++i) tg[i] = 0.0f, tu[i] = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < a.E / 256; ++b) {
            if constexpr (ML <= 2) {
                // 64 columns of x stay in registers for both matrices: 16 * ML GRF next to 16 * ML of accumulators.
                const uint8_t *const bg = wg + size_t(b) * 144u, *const bu = wu + size_t(b) * 144u;
                U64 hg = Raw::load_rows<4>(bg, pitch), hu = Raw::load_rows<4>(bu, pitch);
                #pragma unroll 1
                for (int grp = 0; grp < 4; ++grp) {
                    const int k32 = b * 8 + grp * 2;
                    U128 x[2 * ML];
                    F16 s[2];
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        #pragma unroll
                        for (int i = 0; i < ML; ++i)
                            x[sub * ML + i] = Em::load_x<2>(a.d_p_in, a.E, a.Mpad, pos + i * 8, (k32 + sub) * 32);
                        s[sub] = Em::load_sx(a.d_sx_in, a.Mpad, k32 + sub, pos);
                    }
                    const auto get_x = [&](int sub, int i) SYCL_ESIMD_FUNCTION { return x[sub * ML + i]; };
                    const auto get_s = [&](int sub, int) SYCL_ESIMD_FUNCTION { return s[sub]; };
                    Em::add_q4<ML>(tg, bg, pitch, hg, grp, get_x, get_s);
                    Em::add_q4<ML>(tu, bu, pitch, hu, grp, get_x, get_s);
                }
            } else {
                // Up to 64 GRF of accumulators: each matrix loads one row block of x at a time (L1 the second time). Two loops
                // over the groups, and not one, so that the compiler cannot merge the loads and keep all of x live.
                Em::add_q4_block<ML>(tg, wg, pitch, b, a.d_p_in, a.d_sx_in, a.E, a.Mpad, pos);
                Em::add_q4_block<ML>(tu, wu, pitch, b, a.d_p_in, a.d_sx_in, a.E, a.Mpad, pos);
            }
        }

        es::simd<float, 32> sums = 0.0f;
        #pragma unroll
        for (int i = 0; i < ML; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = i * 8 + r;
                if (m < n) {
                    const F16 v = swiglu(tg[i].template select<16, 1>(r * 16), tu[i].template select<16, 1>(r * 16));
                    es::block_store<sycl::half, 16>(a.d_p_down + size_t(pos + m) * size_t(a.FF_exp) + col0, to_half(v),
                                                    es::properties{es::alignment<32>});
                    sums.template select<1, 1>(m) = es::reduce<float>(v, std::plus<>{});
                }
            }
        if (!a.d_sx_down) return;   // the whole group
        es::slm_block_store<float, 32>(uint32_t(tid) * 128u, sums, es::properties{es::alignment<64>});
        es::barrier();
        if (tid & 1) return;
        sums += es::slm_block_load<float, 32>(uint32_t(tid + 1) * 128u, es::properties{es::alignment<64>});
        float* const y = a.d_sx_down + size_t(col0 / 32) * size_t(a.Mpad) + pos;
        const es::simd<int, 16> row(0, 1);
        #pragma unroll
        for (int j = 0; j < (ML + 1) / 2; ++j)
            es::scatter<float, 16>(y + j * 16, U16(0u, 4u), F16(sums.template select<16, 1>(j * 16)),
                                   es::simd_mask<16>(row < n - j * 16));
    }

    // ESIMD flushes denormals by default and SIMT code does not.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Em::THREADS * kMoeEmGroupRows * 4>();
        const int item = int(it.get_group(0)), tid = int(it.get_local_id(1));
        const int col0 = (int(it.get_group(1)) * Em::THREADS + tid) * Em::COLS;
        const int num_items = a.d_num_items[0];

        // The down kernel loads whole blocks of 8 rows, so nothing after the last pair may stay uninitialized.
        if (item == (num_items > 0 ? num_items - 1 : 0)) {
            #pragma unroll 1
            for (int pos = a.d_num_items[1]; pos < a.Mpad; ++pos) {
                es::block_store<sycl::half, 16>(a.d_p_down + size_t(pos) * size_t(a.FF_exp) + col0,
                                                es::simd<sycl::half, 16>(sycl::half(0.0f)), es::properties{es::alignment<32>});
                if (a.d_sx_down && (tid & 1) == 0) a.d_sx_down[size_t(col0 / 32) * size_t(a.Mpad) + size_t(pos)] = 0.0f;
            }
        }
        if (item >= num_items) return;   // the whole group, before any barrier

        const int n = a.d_item_len[item], pos = a.d_item_start[item];
        const size_t at = (size_t(a.d_item_exp[item]) * size_t(a.FF_exp) + size_t(col0)) * (size_t(a.E / 256) * 144u);
        const uint8_t *const wg = a.W_gate + at, *const wu = a.W_up + at;
        if (n > 24) run<4>(wg, wu, pos, n, col0, tid);
        else if (n > 16) run<3>(wg, wu, pos, n, col0, tid);
        else if (n > 8) run<2>(wg, wu, pos, n, col0, tid);
        else run<1>(wg, wu, pos, n, col0, tid);
    }
};

// Down projection of one item and 16 of the E columns: d_p_down -> d_work [pair][E]. No SLM and no barrier.
template <uint32_t WT>
struct MoeEmDownKernel {
    static_assert(WT == GGML_Q4_K || WT == GGML_Q6_K);

    MoeEmArgs a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    // The 256 columns of block b, in pieces of 16 in the order (half, is, l, nibble). Loads as RawTeamKernel::stage_q6: no load
    // starts before the matrix or passes byte 209 of a block.
    template <int ML>
    ESIMD_INLINE void add_q6_block(Acc (&tot)[ML], const uint8_t* rows, uint32_t pitch, int b, int pos) const SYCL_ESIMD_FUNCTION {
        constexpr auto cached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const uintptr_t blk = reinterpret_cast<uintptr_t>(rows + size_t(b) * 210u);
        const auto* const base = reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3));
        const auto* const base16 = reinterpret_cast<const uint16_t*>(blk);
        const U16 off_b = U16(0u, 1u) * pitch;
        const U16 first = off_b + uint32_t(blk & 3u);
        const U16 phase = first & 2u, at = first - phase, sh = phase * 8u;
        const F16 d = Raw::half_to_float(U16(es::gather<uint16_t, 16>(base16, U16(off_b + 208u), cached)));
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const U16 sb = off_b + uint32_t(192 + half * 8);
            const U16 sw0 = es::gather<uint16_t, 16>(base16, U16(sb + 0u), cached);
            const U16 sw1 = es::gather<uint16_t, 16>(base16, U16(sb + 2u), cached);
            const U16 sw2 = es::gather<uint16_t, 16>(base16, U16(sb + 4u), cached);
            const U16 sw3 = es::gather<uint16_t, 16>(base16, U16(sb + 6u), cached);
            const U16 sc_lo = sw0 | (sw1 << 16u);
            const U16 sc_hi = sw2 | (sw3 << 16u);
            #pragma unroll 1
            for (int is = 0; is < 2; ++is) {
                const U64 qh = Raw::load16(base, at + uint32_t(128 + half * 32 + is * 16), sh);
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const U64 ql = Raw::load16(base, at + uint32_t(half * 64 + l * 32 + is * 16), sh);
                    #pragma unroll
                    for (int nib = 0; nib < 2; ++nib) {
                        const U16 sc = nib == 0 ? sc_lo : sc_hi;
                        const es::simd<int32_t, 16> up = sc << uint32_t(24 - 8 * (l * 2 + is));
                        const F16 ds = d * F16(es::simd<int32_t, 16>(up >> 24));
                        const U64 q = ((ql >> uint32_t(nib * 4)) & 0x0F0F0F0Fu) |
                                      (((qh >> uint32_t((l + nib * 2) * 2)) & 0x03030303u) << 4u);
                        const HTile w = Em::pack_fp16<int8_t>(((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u);   // q - 32
                        const int k = b * 256 + half * 128 + (l + nib * 2) * 32 + is * 16;
                        #pragma unroll
                        for (int i = 0; i < ML; ++i) {
                            Acc c = Em::mac(Acc(0.0f), w, Em::load_x<1>(a.d_p_down, a.FF_exp, a.Mpad, pos + i * 8, k));
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                tot[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                    ds, c.template select<16, 1>(r * 16), tot[i].template select<16, 1>(r * 16));
                        }
                    }
                }
            }
        }
    }

    // ML row blocks hold the n rows of the item, 8 * (ML - 1) < n <= 8 * ML. Rows past the item belong to another expert: whole
    // blocks of 8 rows go out in one message, a ragged last one row by row.
    template <int ML>
    ESIMD_INLINE void run(const uint8_t* w, int pos, int n, int col0) const SYCL_ESIMD_FUNCTION {
        const unsigned pitch = unsigned(a.FF_exp / 256) * (WT == GGML_Q4_K ? 144u : 210u);
        Acc tot[ML];
        #pragma unroll
        for (int i = 0; i < ML; ++i) tot[i] = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < a.FF_exp / 256; ++b) {
            if constexpr (WT == GGML_Q4_K)
                Em::add_q4_block<ML>(tot, w, pitch, b, a.d_p_down, a.d_sx_down, a.FF_exp, a.Mpad, pos);
            else
                add_q6_block<ML>(tot, w, pitch, b, pos);
        }
        const unsigned width = unsigned(a.E) * 4u - 1u, height = unsigned(a.M * a.top_k) - 1u;
        #pragma unroll
        for (int i = 0; i < ML; ++i) {
            if (i + 1 < ML || n == ML * 8) {
                esx::lsc_store_2d<float, 16, 8>(a.d_work, width, height, width, col0, pos + i * 8, tot[i]);
            } else {
                #pragma unroll
                for (int r = 0; r < 7; ++r)
                    if (i * 8 + r < n)
                        es::block_store<float, 16>(a.d_work + size_t(pos + i * 8 + r) * size_t(a.E) + col0,
                                                   F16(tot[i].template select<16, 1>(r * 16)), es::properties{es::alignment<64>});
            }
        }
    }

    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int item = int(it.get_group(0));
        if (item >= a.d_num_items[0]) return;
        const int col0 = (int(it.get_group(1)) * Em::THREADS + int(it.get_local_id(1))) * Em::COLS;
        const int n = a.d_item_len[item], pos = a.d_item_start[item];
        const size_t pitch = size_t(a.FF_exp / 256) * (WT == GGML_Q4_K ? 144u : 210u);
        const uint8_t* const w = a.W_down + (size_t(a.d_item_exp[item]) * size_t(a.E) + size_t(col0)) * pitch;
        if (n > 24) run<4>(w, pos, n, col0);
        else if (n > 16) run<3>(w, pos, n, col0);
        else if (n > 8) run<2>(w, pos, n, col0);
        else run<1>(w, pos, n, col0);
    }
};

// ---- Launchers. The caller checked moe_em_args_ok(); each submits one kernel to an in-order queue. -------------------------

// Sorts the pairs by expert and cuts them into items (launch_moe_group_plan of xe2_gemv.hpp for an explicit expert range).
inline void launch_moe_group_plan_em(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    constexpr int WG = 256;
    const int total = a.M * a.top_k, top_k = a.top_k, lo = a.exp_lo, n_e = a.exp_hi - a.exp_lo;
    const int32_t* const ids = a.exp_ids;
    int32_t *const num = a.d_num_items, *const item_exp = a.d_item_exp, *const item_start = a.d_item_start;
    int32_t *const item_len = a.d_item_len, *const sorted_tok = a.d_sorted_tok, *const slot_to_pos = a.d_slot_to_pos;
    const sycl::event ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> counts(kMoeEmMaxExperts, h), offsets(kMoeEmMaxExperts, h);
        sycl::local_accessor<int32_t, 1> item_offs(kMoeEmMaxExperts, h), cursor(kMoeEmMaxExperts, h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            using Atomic = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                            sycl::access::address_space::local_space>;
            constexpr int rows = kMoeEmGroupRows;
            const int tid = int(it.get_local_id(0));
            for (int e = tid; e < n_e; e += WG) counts[e] = 0;
            sycl::group_barrier(it.get_group());
            for (int s = tid; s < total; s += WG) {
                const int64_t le = int64_t(ids[s]) - lo;
                if (le >= 0 && le < n_e) Atomic(counts[size_t(le)]).fetch_add(1);
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int pos = 0, items = 0;
                for (int e = 0; e < n_e; ++e) {
                    offsets[e] = cursor[e] = pos;
                    item_offs[e] = items;
                    pos += counts[e];
                    items += (counts[e] + rows - 1) / rows;
                }
                num[0] = items;
                num[1] = pos;
            }
            sycl::group_barrier(it.get_group());
            for (int e = tid; e < n_e; e += WG) {
                const int c = counts[e];
                for (int t = 0; t * rows < c; ++t) {
                    const int i = item_offs[e] + t, left = c - t * rows;
                    item_exp[i] = e;
                    item_start[i] = offsets[e] + t * rows;
                    item_len[i] = left < rows ? left : rows;
                }
            }
            for (int s = tid; s < total; s += WG) {
                const int64_t le = int64_t(ids[s]) - lo;
                int pos = -1;
                if (le >= 0 && le < n_e) {
                    pos = Atomic(cursor[size_t(le)]).fetch_add(1);
                    sorted_tok[pos] = s / top_k;
                }
                slot_to_pos[s] = pos;
            }
        });
    });
    if (sink) sink(ev);
}

// X of every pair in plan order as FP16, and its FP32 sums of 32 columns (launch_xmx_split_x_gathered<1>). Zero up to Mpad.
inline void launch_moe_gather_split_f16(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    constexpr size_t SG = 16, WG = 16 * SG;
    const size_t K = size_t(a.E), n_blk = K / 32, Mpad = size_t(a.Mpad), total = Mpad * n_blk;
    const float* const X = a.X;
    const int32_t *const tok = a.d_sorted_tok, *const num = a.d_num_items;
    sycl::half* const P = a.d_p_in;
    float* const sx = a.d_sx_in;
    const sycl::event ev = q.parallel_for(
        sycl::nd_range<1>((total * SG + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const size_t id = it.get_group(0) * (WG / SG) + size_t(sg.get_group_linear_id());
            if (id >= total) return;
            const size_t lane = size_t(sg.get_local_linear_id()), pos = id / n_blk, b = id % n_blk;
            float v0 = 0.0f, v1 = 0.0f;
            if (pos < size_t(num[1])) {
                const float* const x = X + size_t(tok[pos]) * K + b * 32 + lane;
                v0 = x[0], v1 = x[16];
            }
            const size_t off = pos * K + b * 32 + lane;
            P[off] = static_cast<sycl::half>(sycl::clamp(v0, -kHalfMax, kHalfMax));
            P[off + 16] = static_cast<sycl::half>(sycl::clamp(v1, -kHalfMax, kHalfMax));
            const float sum = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
            if (lane == 0) sx[b * Mpad + pos] = sum;
        });
    if (sink) sink(ev);
}

inline void launch_moe_em_gate_up_swiglu_q4(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    constexpr size_t WG = size_t(Em::THREADS);
    const sycl::event ev = q.parallel_for(
        sycl::nd_range<2>({size_t(a.max_items), size_t(a.FF_exp / Em::COLS)}, {1, WG}), MoeEmGateUpSwigluQ4Kernel{a});
    if (sink) sink(ev);
}

inline void launch_moe_em_down(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    constexpr size_t WG = size_t(Em::THREADS);
    const sycl::nd_range<2> range({size_t(a.max_items), size_t(a.E / Em::COLS)}, {1, WG});
    const sycl::event ev = a.w_down_type == uint32_t(GGML_Q4_K) ? q.parallel_for(range, MoeEmDownKernel<GGML_Q4_K>{a})
                                                                : q.parallel_for(range, MoeEmDownKernel<GGML_Q6_K>{a});
    if (sink) sink(ev);
}

// out[m] = (add_to_out ? out[m] : 0) + sum of wts[m][k] * work[pair (m, k)], k ascending and without atomics, so the order in
// which the plan kernel placed the rows of an expert does not matter (launch_moe_weighted_reduce of xe2_gemv.hpp).
inline void launch_moe_em_weighted_reduce(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    constexpr size_t WG = 256;
    const size_t E = size_t(a.E), total = size_t(a.M) * E;
    const int top_k = a.top_k;
    const bool add = a.add_to_out;
    const float *const work = a.d_work, *const wts = a.exp_wts;
    const int32_t* const slot_to_pos = a.d_slot_to_pos;
    float* const out = a.out;
    auto submit = [&]<int W>() {   // W columns per work-item
        const size_t cols = E / W, items = total / W;
        return q.parallel_for(sycl::nd_range<1>((items + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) {
            using sycl::access::address_space;
            using sycl::access::decorated;
            const size_t idx = it.get_global_id(0);
            if (idx >= items) return;
            const size_t base = idx / cols * size_t(top_k), col = idx % cols * W;
            sycl::vec<float, W> sum(0.0f);
            for (int k = 0; k < top_k; ++k) {
                const int pos = slot_to_pos[base + size_t(k)];
                if (pos < 0) continue;
                const float wt = wts[base + size_t(k)];
                sycl::vec<float, W> v;
                v.load(0, sycl::address_space_cast<address_space::global_space, decorated::no>(work + size_t(pos) * E + col));
                #pragma unroll
                for (int i = 0; i < W; ++i) sum[i] = ::b70::mac(sum[i], wt, v[i]);
            }
            const auto y = sycl::address_space_cast<address_space::global_space, decorated::no>(out + idx * W);
            if (add) {
                sycl::vec<float, W> cur;
                cur.load(0, y);
                sum = cur + sum;
            }
            sum.store(0, y);
        });
    };
    const sycl::event ev = aligned_ptr(out, 16) ? submit.template operator()<4>() : submit.template operator()<1>();
    if (sink) sink(ev);
}

#endif // !B70_XE_LPG && !B70_SHARED_HOST_ONLY

// The routed FFN of M rows: out = (add_to_out ? out : 0) + sum over the top_k experts in [exp_lo, exp_hi) of
// wt * down(silu(gate x) * up x). False: nothing was submitted.
[[nodiscard]] inline bool try_launch_moe_em_ffn(sycl::queue& q, const MoeEmArgs& a, EventSink sink = nullptr) {
    if (!moe_em_args_ok(a)) return false;
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    if (!q.is_in_order()) return false;
    launch_moe_group_plan_em(q, a, sink);
    launch_moe_gather_split_f16(q, a, sink);
    launch_moe_em_gate_up_swiglu_q4(q, a, sink);
    launch_moe_em_down(q, a, sink);
    launch_moe_em_weighted_reduce(q, a, sink);
    return true;
#else
    (void)q, (void)sink;
    return false;
#endif
}

} // namespace b70::qwen35::moe_pf
