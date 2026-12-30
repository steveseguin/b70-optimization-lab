// SPDX-License-Identifier: MIT-0
#pragma once
// Wave-75M3B: raw-layout, SLM-staged dense prefill teams for Q4_K and Q6_K on Xe2 (Qwen 3.5 family, MiniCPM-o 5.5).
// Wave-75M3C: the same team for the load-time planar Q6_K_P.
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
