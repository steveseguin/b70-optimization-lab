#pragma once
// Wave-22H Track A: Lean 32-bit I-quant LUT decode/verify kernels for DeepSeek-V4.1 (<= 36 routed hits).
// XSlm=false (direct global activation loads, zero K-loop barriers, 0 B spill/ptmb) promoted strictly
// per (wtype, pass, max_group_len) where Card-4 two-process cold-DRAM ABBA clears >= 1.05x vs Wave-22G.
// -DB70_SHARED_HOST_ONLY exposes only the SYCL-free policy helpers.
// Wave-22L Track A: the same lean XSlm=false kernels for GGML_IQ1_S (50 B) and GGML_IQ1_M (56 B), using a
// 4 KiB packed 2-bit IQ1 grid in SLM (value+1 per weight; exact for the {-1,0,1} grid) staged from the
// DeviceLut uint64 table. Promoted per (wtype, pass, max_cnt) only where Card-4 two-process cold-DRAM
// ABBA min clears >= 1.05x vs Wave-21M mr. B70_DSV41_LOSSLESS_HITS_DEC_W22L=0 sends IQ1_S/IQ1_M back to
// Wave-21M mr; the Wave-22H table (supported_format/cell_promoted) is unchanged either way.
// Wave-22M Track A: R=4 rows/SG screening of the four Wave-22H formats plus their unpromoted buckets.
// w22m_cell_promoted/w22m_cell_rows_per_sg replace the Wave-22H table when B70_DSV41_LOSSLESS_HITS_DEC_W22M
// is on (default): new cells clear Card-4 two-process cold-DRAM ABBA min >= 1.05x vs Wave-21M mr, R=2 -> R=4
// upgrades clear min >= 1.05x vs the Wave-22H R=2 kernel (M=6) with no M=4 regression. W22M=0 restores the
// exact Wave-22H cells and R values; the Wave-22L IQ1 table is untouched either way.
#ifdef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#else
#include "deepseek41_moe_hits.hpp"
#endif

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace b70::dsv41_lossless_hits_dec {

enum class Pass { gate_up, down };

inline bool env_enabled() noexcept {
    const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_DEC_OPT");
    return !v || std::strcmp(v, "0") != 0;
}

inline constexpr bool supported_format(uint32_t wtype) noexcept {
    return wtype == GGML_IQ2_XXS || wtype == GGML_IQ2_XS || wtype == GGML_IQ2_S || wtype == GGML_IQ3_XXS;
}

inline constexpr bool cell_promoted(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (max_cnt < 1 || max_cnt > 4) return false;
    const bool gu = (pass == Pass::gate_up);
    switch (wtype) {
        case GGML_IQ2_S:   return true;  // gate_up 1..4, down 1..4 (8 cells)
        case GGML_IQ2_XXS: return gu ? (max_cnt >= 2) : true;  // gate_up 2..4, down 1..4 (7 cells)
        case GGML_IQ3_XXS: return gu ? (max_cnt != 2) : (max_cnt == 1);  // gate_up {1,3,4}, down {1} (4 cells)
        case GGML_IQ2_XS:  return max_cnt == 4;  // gate_up {4}, down {4}; buckets 1..3 use Wave-21M mr (2 cells)
        default:           return false;
    }
}

inline constexpr int cell_rows_per_sg(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (!cell_promoted(wtype, pass, max_cnt)) return 0;
    if (pass == Pass::down && max_cnt == 1 &&
        (wtype == GGML_IQ2_S || wtype == GGML_IQ2_XXS || wtype == GGML_IQ3_XXS))
        return 4;
    return 2;
}

// ---- Wave-22L: IQ1_S / IQ1_M ----
inline bool w22l_env_enabled() noexcept {
    const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_DEC_W22L");
    return !v || std::strcmp(v, "0") != 0;
}

inline constexpr bool w22l_supported_format(uint32_t wtype) noexcept {
    return wtype == GGML_IQ1_S || wtype == GGML_IQ1_M;
}

// Card-4 two-process cold-DRAM ABBA vs Wave-21M mr (M=6, 36 hits, 843/945 MiB ring), min of 2 processes, best R:
//   IQ1_S gate_up b1 R2 1.0984 | b2 R4 1.3011 | b3 R4 1.3967 | b4 R4 1.7839
//   IQ1_S down    b1 -- 0.9792 (R4; R2 0.8114) | b2 R4 1.4696 | b3 R4 1.7184 | b4 R4 2.1118
//   IQ1_M gate_up b1 R4 1.2313 | b2 R4 1.3820 | b3 R4 1.4238 | b4 R4 2.0337
//   IQ1_M down    b1 -- 1.0488 (R4; R2 0.8881) | b2 R4 1.3919 | b3 R4 1.6372 | b4 R4 2.1615
// Down b=1 stays on Wave-21M mr for both formats (14 promoted cells).
inline constexpr bool w22l_cell_promoted(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (max_cnt < 1 || max_cnt > 4 || !w22l_supported_format(wtype)) return false;
    return pass == Pass::gate_up || max_cnt >= 2;
}

inline constexpr int w22l_cell_rows_per_sg(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (!w22l_cell_promoted(wtype, pass, max_cnt)) return 0;
    return (wtype == GGML_IQ1_S && pass == Pass::gate_up && max_cnt == 1) ? 2 : 4;
}

inline constexpr bool any_cell_promoted(uint32_t wtype, Pass pass, int max_cnt, bool w22l) noexcept {
    return cell_promoted(wtype, pass, max_cnt) || (w22l && w22l_cell_promoted(wtype, pass, max_cnt));
}

inline constexpr int any_cell_rows_per_sg(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    return w22l_supported_format(wtype) ? w22l_cell_rows_per_sg(wtype, pass, max_cnt)
                                        : cell_rows_per_sg(wtype, pass, max_cnt);
}

inline constexpr bool launch_format(uint32_t wtype, bool w22l) noexcept {
    return supported_format(wtype) || (w22l && w22l_supported_format(wtype));
}

// ---- Wave-22M: R=4 upgrades + new buckets for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS ----
inline bool w22m_env_enabled() noexcept {
    const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_DEC_W22M");
    return !v || std::strcmp(v, "0") != 0;
}

// Card-4 two-process cold-DRAM ABBA (M=6, 36 hits, 1113-1653 MiB ring), min of 2 processes.
// New cells (best R vs Wave-21M mr; >= 1.05x promoted):
//   IQ2_XS  gate_up b1 R4 1.182 | b2 R4 1.203 | b3 R4 1.225     down b2 R4 1.146 | b3 R4 1.250
//   IQ3_XXS gate_up b2 R4 1.094 (R2 1.070)                     down b3 R4 1.089 | b4 R4 1.133
//   not promoted: IQ2_XS down b1 (R4 1.027, R2 0.917), IQ3_XXS down b2 (R4 1.043, R2 0.995),
//                 IQ2_XXS gate_up b1 (R2 1.045, R4 1.014)
// R=2 -> R=4 upgrades (R4 vs Wave-22H R2, M=6 / M=4; >= 1.05x and M=4 >= 1.00x):
//   IQ2_S down b2 1.146/1.142 | b3 1.148/1.151 | b4 1.176/1.175
//   IQ2_XXS down b2 1.078/1.075 | b3 1.092/1.094 | b4 1.159/1.157     IQ2_XS down b4 1.264/1.262
//   kept R2 (R4/R2 at M=6): IQ2_S gate_up b1..4 0.984-1.021, IQ2_XXS gate_up b2..4 1.006-1.030,
//   IQ3_XXS gate_up b1/b3/b4 1.021/0.997/0.991, IQ2_XS gate_up b4 1.039; IQ2_S/IQ3_XXS gate_up b4 R4 spill.
inline constexpr bool w22m_cell_promoted(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (max_cnt < 1 || max_cnt > 4) return false;
    const bool gu = (pass == Pass::gate_up);
    switch (wtype) {
        case GGML_IQ2_S:   return true;                              // gate_up 1..4, down 1..4 (8 cells)
        case GGML_IQ2_XXS: return gu ? (max_cnt >= 2) : true;        // gate_up 2..4, down 1..4 (7 cells)
        case GGML_IQ3_XXS: return gu ? true : (max_cnt != 2);        // gate_up 1..4, down {1,3,4} (7 cells)
        case GGML_IQ2_XS:  return gu ? true : (max_cnt >= 2);        // gate_up 1..4, down 2..4 (7 cells)
        default:           return false;
    }
}

inline constexpr int w22m_cell_rows_per_sg(uint32_t wtype, Pass pass, int max_cnt) noexcept {
    if (!w22m_cell_promoted(wtype, pass, max_cnt)) return 0;
    if (pass == Pass::down) return 4;
    if (wtype == GGML_IQ2_XS) return max_cnt <= 3 ? 4 : 2;
    if (wtype == GGML_IQ3_XXS) return max_cnt == 2 ? 4 : 2;
    return 2;
}

// Full policy with explicit Wave-22L / Wave-22M switches (the 4-argument forms above stay Wave-22H + 22L).
inline constexpr bool any_cell_promoted(uint32_t wtype, Pass pass, int max_cnt, bool w22l, bool w22m) noexcept {
    if (w22l_supported_format(wtype)) return w22l && w22l_cell_promoted(wtype, pass, max_cnt);
    return w22m ? w22m_cell_promoted(wtype, pass, max_cnt) : cell_promoted(wtype, pass, max_cnt);
}

inline constexpr int any_cell_rows_per_sg(uint32_t wtype, Pass pass, int max_cnt, bool w22m) noexcept {
    if (w22l_supported_format(wtype)) return w22l_cell_rows_per_sg(wtype, pass, max_cnt);
    return w22m ? w22m_cell_rows_per_sg(wtype, pass, max_cnt) : cell_rows_per_sg(wtype, pass, max_cnt);
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace detail {

using namespace b70::dsv41_hits_detail;
using b70::dsv41_graph_detail::HitKernelProperties;
using b70::iquant_detail::DeviceLut;

[[gnu::always_inline]] inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

[[gnu::always_inline]] inline uint32_t ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

[[gnu::always_inline]] inline uint32_t ksign(uint32_t i) {
    return i | ((sycl::popcount(i) & 1u) << 7);
}

// Exact signed grid value matching iquant_detail::visit_block_g bit-for-bit under RNE.
[[gnu::always_inline]] inline float sgv(uint32_t word, int byte, uint32_t signs, int bit) {
    const int g = int((word >> (8 * byte)) & 255u);
    return static_cast<float>(((signs >> bit) & 1u) ? -g : g);
}

template<uint32_t T> struct Grid { using W = uint32_t; static constexpr int N = 0; };
template<> struct Grid<GGML_IQ2_XXS> { using W = uint32_t; static constexpr int N = 512; };
template<> struct Grid<GGML_IQ2_XS>  { using W = uint32_t; static constexpr int N = 1024; };
template<> struct Grid<GGML_IQ2_S>   { using W = uint32_t; static constexpr int N = 2048; };
template<> struct Grid<GGML_IQ3_XXS> { using W = uint32_t; static constexpr int N = 256; };
// Packed IQ1 grid: 2 bits per weight holding (value + 1), value in {-1, 0, 1}.
template<> struct Grid<GGML_IQ1_S>   { using W = uint16_t; static constexpr int N = 2048; };
template<> struct Grid<GGML_IQ1_M>   { using W = uint16_t; static constexpr int N = 2048; };

template<uint32_t T>
inline const uint8_t* grid_src_bytes(const DeviceLut* lut) {
    if constexpr (T == GGML_IQ2_XXS) return reinterpret_cast<const uint8_t*>(lut->iq2xxs);
    else if constexpr (T == GGML_IQ2_XS) return reinterpret_cast<const uint8_t*>(lut->iq2xs);
    else if constexpr (T == GGML_IQ2_S) return reinterpret_cast<const uint8_t*>(lut->iq2s);
    else return reinterpret_cast<const uint8_t*>(lut->iq3xxs);
}

// Same (k, w) sequence and weight bits as iquant_detail::visit_block_g<T, T != IQ2_S>.
template<uint32_t T, class GW, class Visit>
[[gnu::always_inline]] inline void visit(const uint8_t* blk, const GW* grid, int k0, int lane, Visit&& vfn) {
    const int ib = lane >> 1;
    const int lbase = (lane & 1) * 2;
    const int kb = k0 + ib * 32;
    if constexpr (T == GGML_IQ2_XXS) {
        const float d = iquant_detail::half_float(uint16_t(ld16(blk)));
        const uint32_t qv = ld32(blk + 2 + ib * 8);
        const uint32_t sv = ld32(blk + 6 + ib * 8);
        const float db = d * (0.5f + static_cast<float>(sv >> 28)) * 0.25f;
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t gi = (qv >> (8 * l)) & 255u;
            const uint32_t g0 = grid[2 * gi], g1 = grid[2 * gi + 1];
            const uint32_t s = ksign((sv >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                vfn(kb + l * 8 + j, db * sgv(j < 4 ? g0 : g1, j & 3, s, j));
        }
    } else if constexpr (T == GGML_IQ2_XS) {
        const float d = iquant_detail::half_float(uint16_t(ld16(blk)));
        const uint32_t sc = blk[66 + ib];
        const uint32_t q2 = ld32(blk + 2 + ib * 8 + lbase * 2);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t qv = (q2 >> (16 * ll)) & 0xFFFFu;
            const uint32_t gi = qv & 511u;
            const uint32_t g0 = grid[2 * gi], g1 = grid[2 * gi + 1];
            const uint32_t s = ksign(qv >> 9);
            const uint32_t sn = (l & 2) ? (sc >> 4) : (sc & 15u);
            const float db = d * (0.5f + static_cast<float>(sn)) * 0.25f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                vfn(kb + l * 8 + j, db * sgv(j < 4 ? g0 : g1, j & 3, s, j));
        }
    } else if constexpr (T == GGML_IQ2_S) {
        const float d = iquant_detail::half_float(uint16_t(ld16(blk)));
        const uint32_t sc = blk[74 + ib], qh = blk[66 + ib];
        const uint32_t q2 = ld16(blk + 2 + ib * 4 + lbase);
        const uint32_t s2 = ld16(blk + 34 + ib * 4 + lbase);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t gi = ((q2 >> (8 * ll)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t g0 = grid[2 * gi], g1 = grid[2 * gi + 1];
            const uint32_t s = (s2 >> (8 * ll)) & 255u;
            const uint32_t sn = (l & 2) ? (sc >> 4) : (sc & 15u);
            const float db = d * (0.5f + static_cast<float>(sn)) * 0.25f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                vfn(kb + l * 8 + j, db * sgv(j < 4 ? g0 : g1, j & 3, s, j));
        }
    } else if constexpr (T == GGML_IQ3_XXS) {
        const float d = iquant_detail::half_float(uint16_t(ld16(blk)));
        const uint32_t sv = ld32(blk + 66 + ib * 4);
        const float db = d * (0.5f + static_cast<float>(sv >> 28)) * 0.5f;
        const uint32_t q4 = ld32(blk + 2 + ib * 8 + 2 * lbase);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t g1 = grid[(q4 >> (16 * ll)) & 255u];
            const uint32_t g2 = grid[(q4 >> (16 * ll + 8)) & 255u];
            const uint32_t s = ksign((sv >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vfn(kb + l * 8 + j, db * sgv(g1, j, s, j));
                vfn(kb + l * 8 + 4 + j, db * sgv(g2, j, s, j + 4));
            }
        }
    } else if constexpr (T == GGML_IQ1_S) {
        // iquant_detail::visit_block_g<IQ1_S>: dl * (float(int8 grid) + delta), dl = d * (2*s + 1).
        const uint32_t qh = ld16(blk + 34 + 2 * ib);
        const float dl = iquant_detail::half_float(uint16_t(ld16(blk))) *
                         static_cast<float>(2 * int((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t q2 = ld16(blk + 2 + 4 * ib + lbase);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t idx = ((q2 >> (8 * ll)) & 255u) | (((qh >> (3 * l)) & 7u) << 8);
            const uint32_t packed = grid[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                vfn(kb + l * 8 + j, dl * (static_cast<float>(int((packed >> (2 * j)) & 3u) - 1) + delta));
        }
    } else if constexpr (T == GGML_IQ1_M) {
        // iquant_detail::visit_block_g<IQ1_M>: f16 super-scale from bytes 48..55 top nibbles, 3-bit sub-scales.
        const uint32_t sc0 = ld16(blk + 48), sc1 = ld16(blk + 50), sc2 = ld16(blk + 52), sc3 = ld16(blk + 54);
        const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                     ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = iquant_detail::half_float(dbits);
        const uint32_t sc = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const int shift = 6 * (ib & 1) + 3 * (lbase >> 1);
        const float dl = d * static_cast<float>(2 * int((sc >> shift) & 7u) + 1);
        const uint32_t qh = blk[32 + ib * 2 + (lbase >> 1)];
        const uint32_t q2 = ld16(blk + ib * 4 + lbase);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t idx = ((q2 >> (8 * ll)) & 255u) | (ll ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u));
            const float delta = ((ll ? (qh & 0x80u) : (qh & 0x08u)) != 0) ? -0.125f : 0.125f;
            const uint32_t packed = grid[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                vfn(kb + l * 8 + j, dl * (static_cast<float>(int((packed >> (2 * j)) & 3u) - 1) + delta));
        }
    }
}

template<uint32_t T>
struct Slm {
    typename Grid<T>::W grid[Grid<T>::N];
};

struct LayoutR {
    size_t rb, wgs_per_group, jobs;
    LayoutR(size_t row_bytes, int rows, int groups, int r)
        : rb(row_bytes),
          wgs_per_group(iquant_detail::ceil_div_sz(iquant_detail::ceil_div_sz(size_t(rows), size_t(r)),
                                                   iquant_detail::WG_SG)),
          jobs(dsv41::moe_detail::product(size_t(groups),
                                          dsv41::moe_detail::product(wgs_per_group, iquant_detail::WG_SG))) {}
};

template<uint32_t T>
[[gnu::always_inline]] inline void stage_grid(sycl::nd_item<1> it, Slm<T>& slm, const DeviceLut* lut) {
    if constexpr (T == GGML_IQ1_S || T == GGML_IQ1_M) {
        for (int i = int(it.get_local_linear_id()); i < Grid<T>::N; i += int(iquant_detail::WG_SG * iquant_detail::SG)) {
            const uint64_t g = lut->iq1s[i];
            uint32_t packed = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                packed |= uint32_t(int(int8_t((g >> (8 * j)) & 255u)) + 1) << (2 * j);
            slm.grid[i] = uint16_t(packed);
        }
    } else {
        const uint8_t* src = grid_src_bytes<T>(lut);
        for (int i = int(it.get_local_linear_id()); i < Grid<T>::N; i += int(iquant_detail::WG_SG * iquant_detail::SG)) {
            uint32_t w;
            std::memcpy(&w, src + size_t(i) * sizeof(uint32_t), sizeof(uint32_t));
            slm.grid[i] = w;
        }
    }
    sycl::group_barrier(it.get_group());
}

} // namespace detail

template<uint32_t T, int MaxCnt, int R>
struct Dsv41LeanGateUpHitsKernel : dsv41_graph_detail::HitKernelProperties {
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    dsv41_hits_detail::Dsv41GateUpScalarPack36 spack;
    int FF, K;
    float clamp_limit;
    dsv41_lossless_hits_dec::detail::LayoutR layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        namespace dec = dsv41_lossless_hits_dec::detail;
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = row0 < FF;
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto token = [&](int i) { return X + size_t(spack.token_idx.get(i)) * K; };
        const auto store = [&](int slot_idx, int r, float ag, float au) {
            const float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>());
            if (lane == 0 && row0 + r < FF) {
                const int slot = int(spack.meta_slot.get(slot_idx) & 0x3Fu);
                const float gg = sycl::fmin(gv, clamp_limit);
                const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                act_out[size_t(slot) * FF + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        };

        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<dec::Slm<T>>(it.get_group());
        dec::stage_grid<T>(it, slm, lut);
        if (!active) return;

        const float* x0 = token(gs);
        const uint8_t* gb = W_gate + le * exp_bytes_gate;
        const uint8_t* ub = W_up + le * exp_bytes_up;
        auto row_ptr = [&](const uint8_t* base, int r) {
            return base + size_t(row0 + r < FF ? row0 + r : row0) * layout.rb;
        };
        if (MaxCnt == 1 || (uniform_cnt && cnt == 1)) {
            float ag[R] = {}, au[R] = {};
            for (int b = 0; b < K / 256; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const int k0 = b * 256;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    dec::visit<T>(row_ptr(gb, r) + off, slm.grid, k0, lane,
                                  [&](int k, float w) { ag[r] = mac(ag[r], w, x0[k]); });
                    dec::visit<T>(row_ptr(ub, r) + off, slm.grid, k0, lane,
                                  [&](int k, float w) { au[r] = mac(au[r], w, x0[k]); });
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) store(gs, r, ag[r], au[r]);
            return;
        }
        if constexpr (MaxCnt > 1) {
            auto run = [&]<int C>() {
                const float* xs[4] = {x0, (C >= 2 && cnt > 1) ? token(gs + 1) : x0,
                                      (C >= 3 && cnt > 2) ? token(gs + 2) : x0,
                                      (C >= 4 && cnt > 3) ? token(gs + 3) : x0};
                float ag[C][R] = {}, au[C][R] = {};
                for (int b = 0; b < K / 256; ++b) {
                    const int k0 = b * 256;
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        auto dot = [&](const uint8_t* blk, float (&acc)[C][R]) {
                            dec::visit<T>(blk, slm.grid, k0, lane, [&](int k, float w) {
                                #pragma unroll
                                for (int c = 0; c < C; ++c) acc[c][r] = mac(acc[c][r], w, xs[c][k]);
                            });
                        };
                        dot(row_ptr(gb, r) + off, ag);
                        dot(row_ptr(ub, r) + off, au);
                    }
                }
                #pragma unroll
                for (int c = 0; c < C; ++c)
                    if (cnt > c) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) store(gs + c, r, ag[c][r], au[c][r]);
                    }
            };
            if (uniform_cnt && cnt == 2) run.template operator()<2>();
            else if constexpr (MaxCnt >= 3) {
                if (uniform_cnt && cnt == 3) run.template operator()<3>();
                else run.template operator()<MaxCnt>();
            } else {
                run.template operator()<MaxCnt>();
            }
        }
    }
};

template<uint32_t T, int MaxCnt, int R>
struct Dsv41LeanDownHitsKernel : dsv41_graph_detail::HitKernelProperties {
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    dsv41_hits_detail::Dsv41DownScalarPack36 spack;
    int E, FF;
    dsv41_lossless_hits_dec::detail::LayoutR layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        namespace dec = dsv41_lossless_hits_dec::detail;
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = row0 < E;
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto activation = [&](int i) { return act_in + size_t(spack.meta_slot.get(i) & 0x3Fu) * FF; };
        const auto store = [&](int slot_idx, int r, float a) {
            const float dv = sycl::reduce_over_group(sg, a, sycl::plus<float>());
            if (lane == 0 && row0 + r < E)
                out[size_t(spack.out_slot.get(slot_idx)) * E + row0 + r] = dv * spack.weight.get(slot_idx);
        };

        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<dec::Slm<T>>(it.get_group());
        dec::stage_grid<T>(it, slm, lut);
        if (!active) return;

        const float* x0 = activation(gs);
        const uint8_t* db = W_down + le * exp_bytes_down;
        auto row_ptr = [&](int r) { return db + size_t(row0 + r < E ? row0 + r : row0) * layout.rb; };
        if (MaxCnt == 1 || (uniform_cnt && cnt == 1)) {
            float acc[R] = {};
            for (int b = 0; b < FF / 256; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const int k0 = b * 256;
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    dec::visit<T>(row_ptr(r) + off, slm.grid, k0, lane,
                                  [&](int k, float w) { acc[r] = mac(acc[r], w, x0[k]); });
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) store(gs, r, acc[r]);
            return;
        }
        if constexpr (MaxCnt > 1) {
            auto run = [&]<int C>() {
                const float* xs[4] = {x0, (C >= 2 && cnt > 1) ? activation(gs + 1) : x0,
                                      (C >= 3 && cnt > 2) ? activation(gs + 2) : x0,
                                      (C >= 4 && cnt > 3) ? activation(gs + 3) : x0};
                float acc[C][R] = {};
                for (int b = 0; b < FF / 256; ++b) {
                    const int k0 = b * 256;
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r)
                        dec::visit<T>(row_ptr(r) + off, slm.grid, k0, lane, [&](int k, float w) {
                            #pragma unroll
                            for (int c = 0; c < C; ++c) acc[c][r] = mac(acc[c][r], w, xs[c][k]);
                        });
                }
                #pragma unroll
                for (int c = 0; c < C; ++c)
                    if (cnt > c) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) store(gs + c, r, acc[c][r]);
                    }
            };
            if (uniform_cnt && cnt == 2) run.template operator()<2>();
            else if constexpr (MaxCnt >= 3) {
                if (uniform_cnt && cnt == 3) run.template operator()<3>();
                else run.template operator()<MaxCnt>();
            } else {
                run.template operator()<MaxCnt>();
            }
        }
    }
};

namespace detail {

template<uint32_t T, int MaxCnt, int R>
inline void launch_gate_up_kernel(
    sycl::queue& q, const uint8_t* W_gate, size_t exp_bytes_gate, const uint8_t* W_up, size_t exp_bytes_up,
    const float* X, float* act_out, const Dsv41GateUpScalarPack36& spack, int n_groups, size_t rb, int FF, int K,
    float clamp_limit, const DeviceLut* lut, bool uniform_cnt) {
    const LayoutR layout(rb, FF, n_groups, R);
    iquant_detail::launch_nd(q, layout.jobs, Dsv41LeanGateUpHitsKernel<T, MaxCnt, R>{
        {}, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X, act_out, spack, FF, K, clamp_limit, layout, lut,
        uniform_cnt});
}

template<uint32_t T, int MaxCnt, int R>
inline void launch_down_kernel(
    sycl::queue& q, const uint8_t* W_down, size_t exp_bytes_down, const float* act_in, float* out,
    const Dsv41DownScalarPack36& spack, int n_groups, size_t rb, int E, int FF, const DeviceLut* lut,
    bool uniform_cnt) {
    const LayoutR layout(rb, E, n_groups, R);
    iquant_detail::launch_nd(q, layout.jobs, Dsv41LeanDownHitsKernel<T, MaxCnt, R>{
        {}, W_down, exp_bytes_down, act_in, out, spack, E, FF, layout, lut, uniform_cnt});
}

template<uint32_t T>
inline constexpr bool type_cell_on(Pass pass, int max_cnt, bool w22m) noexcept {
    return any_cell_promoted(T, pass, max_cnt, true, w22m);
}

// Instantiates only the (pass P) kernel R of the Wave-22H/22L cell (W22M=0) and of the Wave-22M cell (W22M=1).
template<uint32_t T, int MaxCnt, Pass P, class Launch>
inline bool launch_cell(bool w22m, Launch&& launch) {
    (void)launch;
    if (w22m) {
        if constexpr (type_cell_on<T>(P, MaxCnt, true)) {
            launch.template operator()<any_cell_rows_per_sg(T, P, MaxCnt, true)>();
            return true;
        } else {
            return false;
        }
    }
    if constexpr (type_cell_on<T>(P, MaxCnt, false)) {
        launch.template operator()<any_cell_rows_per_sg(T, P, MaxCnt, false)>();
        return true;
    } else {
        return false;
    }
}

template<uint32_t T, int MaxCnt>
inline bool launch_gate_up_cell(
    sycl::queue& q, const uint8_t* W_gate, size_t exp_bytes_gate, const uint8_t* W_up, size_t exp_bytes_up,
    const float* X, float* act_out, const Dsv41GateUpScalarPack36& spack, int n_groups, size_t rb, int FF, int K,
    float clamp_limit, const DeviceLut* lut, bool uniform_cnt, bool w22m) {
    return launch_cell<T, MaxCnt, Pass::gate_up>(w22m, [&]<int R>() {
        launch_gate_up_kernel<T, MaxCnt, R>(q, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X, act_out, spack,
                                            n_groups, rb, FF, K, clamp_limit, lut, uniform_cnt);
    });
}

template<uint32_t T, int MaxCnt>
inline bool launch_down_cell(
    sycl::queue& q, const uint8_t* W_down, size_t exp_bytes_down, const float* act_in, float* out,
    const Dsv41DownScalarPack36& spack, int n_groups, size_t rb, int E, int FF, const DeviceLut* lut,
    bool uniform_cnt, bool w22m) {
    return launch_cell<T, MaxCnt, Pass::down>(w22m, [&]<int R>() {
        launch_down_kernel<T, MaxCnt, R>(q, W_down, exp_bytes_down, act_in, out, spack, n_groups, rb, E, FF, lut,
                                         uniform_cnt);
    });
}

template<class Fn>
inline bool dispatch_promoted_max_cnt(int max_group_len, Fn fn) {
    if (max_group_len <= 1) return fn.template operator()<1>();
    if (max_group_len == 2) return fn.template operator()<2>();
    if (max_group_len == 3) return fn.template operator()<3>();
    if (max_group_len == 4) return fn.template operator()<4>();
    return false;
}

template<class Fn>
inline bool dispatch_promoted_type(uint32_t wtype, Fn fn) {
    switch (wtype) {
        case GGML_IQ2_XXS: return fn.template operator()<GGML_IQ2_XXS>();
        case GGML_IQ2_XS:  return fn.template operator()<GGML_IQ2_XS>();
        case GGML_IQ2_S:   return fn.template operator()<GGML_IQ2_S>();
        case GGML_IQ3_XXS: return fn.template operator()<GGML_IQ3_XXS>();
        case GGML_IQ1_S:   return fn.template operator()<GGML_IQ1_S>();
        case GGML_IQ1_M:   return fn.template operator()<GGML_IQ1_M>();
        default:           return false;
    }
}

} // namespace detail

inline bool try_launch_gate_up_clamp_policy(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const Dsv41HitPack36& pack, int n_hits, int M, int n_local_experts, int FF, int K, float clamp_limit,
    bool group_hits, bool uniform_cnt, bool w22l, bool w22m) {
    using namespace dsv41_hits_detail;
    if (!launch_format(wtype, w22l)) return false;
    if (!dsv41::moe_detail::positive(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed SwiGLU clamp");
    const size_t rb = validate(q, wtype, X, act_out, pack, n_hits, n_local_experts, FF, K, M, true);
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    if (!any_cell_promoted(wtype, Pass::gate_up, gpack.max_group_len, w22l, w22m)) return false;
    const auto spack = make_gate_up_scalar_pack(gpack, n_hits);
    check_bank(W_gate, exp_bytes_gate, n_local_experts, rb, act_out, n_hits, FF);
    check_bank(W_up, exp_bytes_up, n_local_experts, rb, act_out, n_hits, FF);
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("DSV41 I-quant LUT allocation failed");
    return detail::dispatch_promoted_type(wtype, [&]<uint32_t T>() {
        return detail::dispatch_promoted_max_cnt(gpack.max_group_len, [&]<int MaxCnt>() {
            return detail::launch_gate_up_cell<T, MaxCnt>(
                q, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X, act_out, spack, gpack.n_groups, rb, FF, K,
                clamp_limit, lut, uniform_cnt, w22m);
        });
    });
}

inline bool try_launch_gate_up_clamp(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const Dsv41HitPack36& pack, int n_hits, int M, int n_local_experts, int FF, int K, float clamp_limit,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled()) {
    return try_launch_gate_up_clamp_policy(q, wtype, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X, act_out, pack,
                                           n_hits, M, n_local_experts, FF, K, clamp_limit, group_hits, uniform_cnt,
                                           w22l_env_enabled(), w22m_env_enabled());
}

inline bool try_launch_down_scale_policy(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const Dsv41HitPack36& pack, int n_hits, int n_local_experts, int E, int FF,
    bool group_hits, bool uniform_cnt, const uint16_t* out_slots, int out_rows, bool w22l, bool w22m) {
    using namespace dsv41_hits_detail;
    if (!launch_format(wtype, w22l)) return false;
    const size_t rb = validate(q, wtype, act_in, out, pack, n_hits, n_local_experts, E, FF, n_hits, false);
    const int effective_out_rows = out_slots ? out_rows : n_hits;
    if (effective_out_rows < n_hits)
        throw std::invalid_argument("DSV41 invalid routed down output row extent");
    if (out_slots) {
        for (int j = 0; j < n_hits; ++j) {
            const uint16_t slot = out_slots[j];
            if (int(slot) >= effective_out_rows)
                throw std::invalid_argument("DSV41 routed down out_slot out of range");
            for (int k = 0; k < j; ++k) {
                if (out_slots[k] == slot)
                    throw std::invalid_argument("DSV41 routed down duplicate out_slot");
            }
        }
        if (effective_out_rows > n_hits) {
            dsv41::moe_detail::disjoint(out, dsv41::moe_detail::product(effective_out_rows, E),
                                        act_in, dsv41::moe_detail::product(n_hits, FF));
        }
    }
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    if (!any_cell_promoted(wtype, Pass::down, gpack.max_group_len, w22l, w22m)) return false;
    const auto spack = make_down_scalar_pack(gpack, n_hits, out_slots);
    check_bank(W_down, exp_bytes_down, n_local_experts, rb, out, effective_out_rows, E);
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("DSV41 I-quant LUT allocation failed");
    return detail::dispatch_promoted_type(wtype, [&]<uint32_t T>() {
        return detail::dispatch_promoted_max_cnt(gpack.max_group_len, [&]<int MaxCnt>() {
            return detail::launch_down_cell<T, MaxCnt>(
                q, W_down, exp_bytes_down, act_in, out, spack, gpack.n_groups, rb, E, FF, lut, uniform_cnt, w22m);
        });
    });
}

inline bool try_launch_down_scale(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const Dsv41HitPack36& pack, int n_hits, int n_local_experts, int E, int FF,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled(),
    const uint16_t* out_slots = nullptr, int out_rows = 0) {
    return try_launch_down_scale_policy(q, wtype, W_down, exp_bytes_down, act_in, out, pack, n_hits, n_local_experts,
                                        E, FF, group_hits, uniform_cnt, out_slots, out_rows, w22l_env_enabled(),
                                        w22m_env_enabled());
}

#elif !defined(B70_SHARED_HOST_ONLY)

inline bool try_launch_gate_up_clamp(
    sycl::queue&, uint32_t, const uint8_t*, size_t, const uint8_t*, size_t, const float*, float*,
    const Dsv41HitPack36&, int, int, int, int, int, float,
    bool = dsv41_group_expert_hits_enabled(), bool = dsv41_hits_uniform_cnt_enabled()) {
    return false;
}

inline bool try_launch_down_scale(
    sycl::queue&, uint32_t, const uint8_t*, size_t, const float*, float*,
    const Dsv41HitPack36&, int, int, int, int,
    bool = dsv41_group_expert_hits_enabled(), bool = dsv41_hits_uniform_cnt_enabled(),
    const uint16_t* = nullptr, int = 0) {
    return false;
}

#endif

} // namespace b70::dsv41_lossless_hits_dec
