#pragma once
// b70-engine/src/models/inkling2_dflash2.hpp — native DFlash-2 drafter for Inkling-2-Mini (namespace b70::ink_df2).
//
// Clean-room drafter over the shared Xe2 kernels; nothing here comes from experiments/own-xpu-runtime/inkling2/:
//   - Q8_0 projections: block rows (8) through inkling_ops::dense_detail::compact_rows on the compact one-row operand
//     (XMX, FP32 inputs split once in three BF16 parts); prompt-sized context injections through
//     inkling_ops::dense_detail::attention<GGML_Q8_0, 8> on weights packed here in the 16 x 16 tile layout of
//     inkling_ops::pack_dense (that packer stops at K = 4096; the feature projection fc has K = 9216).
//   - Block attention: df2_attn::launch<G = 4, CAUSAL = false> (anchor + 7 mask slots over the 2,048-key window plus the
//     whole block).
//   - Draft head: the target's Q6 output rows of a token shortlist, re-laid per request as a compact Q6_K operand
//     (same codes and scales), through compact_rows, then top-16, the bilinear selector and the greedy lattice walk.
// Draft-only arithmetic: the target's check decides every emitted token, so these bits move acceptance, never the output.
//
// Geometry (GGUF arch "dflash", validated at load): 5 layers, E 2304, F 6912, 32 query / 8 KV heads of 128, block 8,
// SWA 2048 on every layer (ring 4096), grouped dynamic convolution (2 taps, 16 channels per group) before and after the
// attention and the FFN, selector rank 256 / top 16, AfterCorrection softcap 30, mask token 200056, target taps: the
// streams entering applications 5, 23, 41 and the final normed rows.
//
// Kernel rules: grf_size<128>, SG16, no private arrays indexed at run time.

#include "device.hpp"
#include "gguf.hpp"
#include "xe2_df2_attn.hpp"
#include "xe2_inkling_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

typedef unsigned int b70df_uint4 __attribute__((ext_vector_type(4)));
typedef unsigned short b70df_ushort2 __attribute__((ext_vector_type(2)));
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL b70nv_float8 intel_sub_group_f16_f16_matrix_mad_k16(b70nv_short8 a, b70nv_int8 b, b70nv_float8 acc);
#endif

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif

namespace b70::ink_df2 {

inline constexpr int E = 2304, F = 6912, HQ = 32, HKV = 8, HD = 128, G = HQ / HKV, B = 8, NL = 5;
inline constexpr int QD = HQ * HD, KVD = HKV * HD, WIN = 2048, RING = 4096;
inline constexpr int CONV_K = 2, CONV_G = 16, NGROUPS = E / CONV_G, CPROJ = 2 * CONV_K * NGROUPS;
inline constexpr int R = 256, TOPK = 16, FCAT = 4 * E, MAX_DRAFT = B - 1;
inline constexpr int VOCAB = 200058, VOCAB_PAD = 201024, MASK_ID = 200056, TAIL_IDS = 199990;
inline constexpr int HEAD_WORDS = E / 32 * 7;   // packed Q6 words per output row
inline constexpr float EPS = 1.0e-6f, THETA = 10000.0f, SOFTCAP = 30.0f;
inline constexpr int SG = 16, TOPK_AG = 32, TOPK_WG = 256, SCORE_R_TILE = 256, NORM_WG = 256;
inline constexpr int ATTN_NCH_CAP = 32;
inline constexpr int PROMPT_IDS_CAP = 8192;     // shortlist room for prompt tokens outside the frequency list
static_assert(R == SCORE_R_TILE && E % NORM_WG == 0 && TOPK == SG, "ink_df2: kernel geometry");

#define INK_DF2_PROPS                                                                         \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                        \
        return sycl::ext::oneapi::experimental::properties{                                  \
            sycl::ext::intel::experimental::grf_size<128>,                                    \
            sycl::ext::oneapi::experimental::sub_group_size<SG>};                            \
    }

namespace detail {

inline bool finite(float x) noexcept { return (sycl::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u; }

// Top-k order: finite beats non-finite, then larger value, then smaller id (a strict total order on distinct ids).
struct Cand {
    float val;
    int32_t id;
};
inline Cand make_cand(float v, int32_t id) noexcept { return Cand{finite(v) ? v : -INFINITY, id}; }
inline Cand sentinel() noexcept { return Cand{-INFINITY, std::numeric_limits<int32_t>::max()}; }
inline bool better(const Cand& a, const Cand& b) noexcept {
    const bool af = finite(a.val), bf = finite(b.val);
    if (af != bf) return af;
    if (!af) return a.id < b.id;
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}
inline Cand sg_select(const sycl::sub_group& sg, const Cand& c, uint32_t lane) noexcept {
    return Cand{sycl::select_from_group(sg, c.val, lane), sycl::select_from_group(sg, c.id, lane)};
}
inline Cand sg_xor(const sycl::sub_group& sg, const Cand& c, uint32_t mask) noexcept {
    return Cand{sycl::permute_group_by_xor(sg, c.val, mask), sycl::permute_group_by_xor(sg, c.id, mask)};
}
inline Cand sg_sort16(const sycl::sub_group& sg, Cand cur, int ln, bool ascending) noexcept {
#pragma unroll
    for (int k = 2; k <= TOPK; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const Cand other = sg_xor(sg, cur, static_cast<uint32_t>(j));
            const bool dir_desc = ((ln & k) == 0) ? !ascending : ascending;
            const bool keep_better = (ln < (ln ^ j)) == dir_desc;
            const bool cur_better = better(cur, other);
            cur = (keep_better ? cur_better : !cur_better) ? cur : other;
        }
    }
    return cur;
}
// Merge sorted-descending acc with inc (unsorted, or already sorted descending) into the top 16, sorted descending.
inline Cand sg_merge16(const sycl::sub_group& sg, Cand acc, Cand inc, int ln, bool inc_desc) noexcept {
    inc = inc_desc ? sg_select(sg, inc, static_cast<uint32_t>(TOPK - 1 - ln)) : sg_sort16(sg, inc, ln, true);
    if (better(inc, acc)) acc = inc;
#pragma unroll
    for (int stride = TOPK >> 1; stride > 0; stride >>= 1) {
        const Cand other = sg_xor(sg, acc, static_cast<uint32_t>(stride));
        const bool acc_better = better(acc, other);
        acc = (((ln & stride) == 0) ? acc_better : !acc_better) ? acc : other;
    }
    return acc;
}
inline float q8_at(const uint8_t* base, int row, int col, int cols) noexcept {
    const uint8_t* blk = base + (static_cast<size_t>(row) * static_cast<size_t>(cols / 32) + static_cast<size_t>(col / 32)) * 34;
    const uint16_t bits = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
    return static_cast<float>(static_cast<int8_t>(blk[2 + col % 32])) * static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}
// Work-group sum of NORM_WG lanes (one row): sub-group sums through SLM, then a fixed-order fold.
inline float wg_sum(sycl::nd_item<1> it, float v, float* slm) {
    const auto sg = it.get_sub_group();
    const float part = sycl::reduce_over_group(sg, v, sycl::plus<float>());
    if (sg.get_local_linear_id() == 0) slm[sg.get_group_linear_id()] = part;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < NORM_WG / SG; ++i) tot += slm[i];
    return tot;
}
// Per-head RMSNorm over HD (one work-group of HD lanes) and NeoX RoPE (pairs j, j + 64) at pos.
inline float head_norm_rope(sycl::nd_item<1> it, float xv, const float* wn, const float* inv_freq, int pos, float* slm) {
    const auto sg = it.get_sub_group();
    const int dd = static_cast<int>(it.get_local_id(0));
    const float part = sycl::reduce_over_group(sg, xv * xv, sycl::plus<float>());
    if (sg.get_local_linear_id() == 0) slm[sg.get_group_linear_id()] = part;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < HD / SG; ++i) tot += slm[i];
    const float xn = xv * (1.0f / sycl::sqrt(tot / static_cast<float>(HD) + EPS)) * wn[dd];
    slm[HD / SG + dd] = xn;
    sycl::group_barrier(it.get_group());
    const int j = dd & (HD / 2 - 1);
    const float fr = static_cast<float>(pos) * inv_freq[j];
    const float c = sycl::cos(fr), sn = sycl::sin(fr);
    const float a = slm[HD / SG + j], b = slm[HD / SG + j + HD / 2];
    return (dd < HD / 2) ? (a * c - b * sn) : (a * sn + b * c);
}

// ---- packed Q4 draft weights -----------------------------------------------------------------------------------
// Lossy only inside the proposal model. Each 16-row x 32-input tile is 288 B: four code dwords per lane, then
// sixteen FP16 scales. Quantization matches the frozen drafter's LS_MSE policy; the target never reads these weights.
inline uint16_t q4_f16_bits(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return uint16_t(sign | 0x7e00u | ((a >> 13) & 0x3ffu));
    if (a >= 0x477ff000u) return uint16_t(sign | 0x7c00u);
    if (a >= 0x38800000u) {
        const uint32_t e = a - 0x38000000u;
        return uint16_t(sign | ((e + 0x0fffu + ((e >> 13) & 1u)) >> 13));
    }
    if (a <= 0x33000000u) return uint16_t(sign);
    const uint32_t e = a >> 23, sh = 126u - e, m = 0x00800000u | (a & 0x007fffffu);
    uint32_t v = m >> sh;
    const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (v & 1u))) ++v;
    return uint16_t(sign | v);
}
inline float q4_f16_float(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (!e) return sycl::bit_cast<float>(s | sycl::bit_cast<uint32_t>(float(m) * 0x1p-24f));
    if (e == 31u) return sycl::bit_cast<float>(s | (m ? 0x7fc00000u | (m << 13) : 0x7f800000u));
    return sycl::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}
inline float q4_scale(float x) {
    if (!std::isfinite(x)) return 0.0f;
    return std::min(8188.0f, std::max(-8188.0f, x));
}
inline void q4_quantize_block(const float w[32], uint8_t q16[16], uint16_t& d_bits) {
    float amax = 0.0f, max_signed = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = std::isfinite(w[i]) ? w[i] : 0.0f, a = std::fabs(v);
        if (a > amax) { amax = a; max_signed = v; }
    }
    if (amax == 0.0f) {
        d_bits = 0;
        for (int i = 0; i < 16; ++i) q16[i] = 0x88u;
        return;
    }
    auto encode = [&](float scale, uint8_t q[32]) {
        const float inv = (std::isfinite(scale) && scale != 0.0f) ? 1.0f / scale : 0.0f;
        double err = 0.0;
        for (int i = 0; i < 32; ++i) {
            const float x = std::isfinite(w[i]) ? w[i] : 0.0f, v = x * inv;
            int qi = 8;
            if (!std::isfinite(v)) qi = v < 0.0f ? 0 : 15;
            else if (v <= -8.0f) qi = 0;
            else if (v >= 7.0f) qi = 15;
            else qi = std::min(15, std::max(0, int(std::lrintf(v)) + 8));
            q[i] = uint8_t(qi);
            const double diff = double(x) - double(qi - 8) * double(scale);
            err += diff * diff;
        }
        return err;
    };
    uint16_t best_db = 0;
    uint8_t best_q[32];
    std::fill_n(best_q, 32, uint8_t(8));
    double best_err = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double x = std::isfinite(w[i]) ? double(w[i]) : 0.0;
        best_err += x * x;
    }
    const float seeds[3] = {q4_scale(max_signed / -8.0f), q4_scale(amax / 7.5f), q4_scale(-amax / 7.5f)};
    for (float seed : seeds) {
        float sc = q4_f16_float(q4_f16_bits(seed));
        if (!std::isfinite(sc) || sc == 0.0f) continue;
        uint8_t qtmp[32];
        for (int it = 0; it < 2; ++it) {
            const double err = encode(sc, qtmp);
            if (std::isfinite(err) && err < best_err) {
                best_err = err; best_db = q4_f16_bits(sc); std::memcpy(best_q, qtmp, 32);
            }
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 32; ++i) {
                const double q = int(qtmp[i]) - 8, x = std::isfinite(w[i]) ? double(w[i]) : 0.0;
                num += x * q; den += q * q;
            }
            if (den <= 0.0 || !std::isfinite(num)) break;
            const uint16_t next_db = q4_f16_bits(q4_scale(float(num / den)));
            const float next = q4_f16_float(next_db);
            if (!std::isfinite(next) || next == 0.0f || next == sc) break;
            sc = next;
        }
        const double err = encode(sc, qtmp);
        if (std::isfinite(err) && err < best_err) {
            best_err = err; best_db = q4_f16_bits(sc); std::memcpy(best_q, qtmp, 32);
        }
    }
    d_bits = best_db;
    for (int i = 0; i < 16; ++i) q16[i] = uint8_t((best_q[2 * i] & 15u) | ((best_q[2 * i + 1] & 15u) << 4));
}
inline void q4_pack_q8(const uint8_t* raw, int rows, int cols, uint8_t* dst, bool planar = false) {
    const int kb = cols / 32;
    for (int nt = 0; nt < rows / 16; ++nt)
        for (int b = 0; b < kb; ++b) {
            // Same 288 bytes per block in both layouts. ESIMD streams all codes of
            // a 16-row tile contiguously, then indexes its separate plane of scales.
            uint8_t* row = dst + size_t(nt) * kb * 288;
            uint8_t* tile = row + size_t(b) * (planar ? 256 : 288);
            uint8_t* scales = planar ? row + size_t(kb) * 256 + b * 32 : tile + 256;
            for (int ln = 0; ln < 16; ++ln) {
                const uint8_t* blk = raw + (size_t(nt * 16 + ln) * kb + b) * 34;
                uint16_t d8_bits;
                std::memcpy(&d8_bits, blk, 2);
                const float d8 = q4_f16_float(d8_bits);
                float w[32];
                for (int i = 0; i < 32; ++i) w[i] = float(int8_t(blk[2 + i])) * d8;
                uint8_t q16[16]; uint16_t d4;
                q4_quantize_block(w, q16, d4);
                for (int s = 0; s < 2; ++s)
                    for (int g = 0; g < 2; ++g)
                        for (int j = 0; j < 4; ++j) tile[s * 128 + g * 64 + ln * 4 + j] = q16[s * 8 + g * 4 + j];
                std::memcpy(scales + 2 * ln, &d4, 2);
            }
        }
}

// ---- kernels ---------------------------------------------------------------------------------------------------

// Block input rows: row 0 = RMSNorm(token_embd[anchor]) * w, rows 1..7 the same for the mask token.
struct EmbedNormK {
    const uint8_t* table;   // GGUF Q8_0 rows [vocab][E]
    const float* w;
    float* x;               // [B][E]
    int32_t anchor;
    sycl::local_accessor<float, 1> slm;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int id = row == 0 ? anchor : MASK_ID;
        float v[E / NORM_WG];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            v[i] = q8_at(table, id, li + i * NORM_WG, E);
            ss = sycl::fma(v[i], v[i], ss);
        }
        const float inv = 1.0f / sycl::sqrt(wg_sum(it, ss, &slm[0]) / static_cast<float>(E) + EPS);
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            const int c = li + i * NORM_WG;
            x[static_cast<size_t>(row) * E + c] = v[i] * inv * w[c];
        }
    }
};

// y[r] = RMSNorm(x[r]) * w (rows of E; in place allowed). Optionally emits FP16 rows to half_x.
struct RmsNormK {
    const float* x;
    const float* w;
    float* y;
    uint16_t* half_x;
    sycl::local_accessor<float, 1> slm;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t row = it.get_group(0);
        const int li = static_cast<int>(it.get_local_id(0));
        const float* xr = x + row * E;
        float v[E / NORM_WG];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            v[i] = xr[li + i * NORM_WG];
            ss = sycl::fma(v[i], v[i], ss);
        }
        const float inv = 1.0f / sycl::sqrt(wg_sum(it, ss, &slm[0]) / static_cast<float>(E) + EPS);
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            const int c = li + i * NORM_WG;
            const float value = v[i] * inv * w[c];
            y[row * E + c] = value;
            if (half_x) half_x[row * E + c] = sycl::bit_cast<uint16_t>(sycl::half(value));
        }
    }
};

// Dynamic grouped convolution along the block (2 taps, zero before slot 0): w = base[side][tap][c] + dyn[t][side][tap][c / 16];
// out[t][c] = sum_tap w * in[t - tap][c], or out += that (add). When !add, out may be nullptr if half_x is set.
struct ConvK {
    const float* in;     // [B][E]
    const float* dyn;    // [B][CPROJ]
    const float* base;   // [2][CONV_K][E]
    float* out;          // [B][E]
    uint16_t* half_x;    // optional [B][E] FP16 output when !add
    int side;
    int add;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int t = static_cast<int>(idx / E), c = static_cast<int>(idx % E);
        const float* bs = base + static_cast<size_t>(side) * CONV_K * E;
        const float* dr = dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(side) * CONV_K * NGROUPS;
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < CONV_K; ++tap) {
            const float w = bs[static_cast<size_t>(tap) * E + c] + dr[tap * NGROUPS + c / CONV_G];
            const float xv = t >= tap ? in[static_cast<size_t>(t - tap) * E + c] : 0.0f;
            acc = tap == 0 ? w * xv : acc + w * xv;
        }
        if (add) {
            out[idx] = out[idx] + acc;
        } else {
            if (out) out[idx] = acc;
            if (half_x) half_x[idx] = sycl::bit_cast<uint16_t>(sycl::half(acc));
        }
    }
};

// Fused side-1 dynamic conv + residual add into x[t][c], followed by RMSNorm over x_new[t] in registers
// (0-ULP bit-exact with ConvK(side=1, add=1) + RmsNormK / RmsPartsK; zero global reread of x).
// When WRITE_PARTS is true (final layer), updates x for all B rows, then for draft rows t in [1, out_rows]
// writes y[t - 1], exact BF16 ProjectionSplit planes into parts, and zero-pads rows [out_rows, B).
template <bool WRITE_PARTS>
struct ConvResNormK {
    const float* ao;       // [B][E]
    const float* dyn;      // [B][CPROJ]
    const float* base;     // [2][CONV_K][E] (side 1 used)
    float* x;              // [B][E] residual, updated in place
    const float* nw;       // [E]
    float* y;              // [B][E] (!WRITE_PARTS) or y + E (WRITE_PARTS)
    uint16_t* half_x;      // optional [B][E] FP16 output (!WRITE_PARTS && !q8_mode)
    uint16_t* parts;       // ProjectionSplit output (when WRITE_PARTS)
    int out_rows;          // n (1..MAX_DRAFT) when WRITE_PARTS
    sycl::local_accessor<float, 1> slm;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float* bs = base + static_cast<size_t>(1) * CONV_K * E;
        const float* dr = dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(1) * CONV_K * NGROUPS;
        float* xr = x + static_cast<size_t>(t) * E;
        float v[E / NORM_WG];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            const int c = li + i * NORM_WG;
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < CONV_K; ++tap) {
                const float w_tap = bs[static_cast<size_t>(tap) * E + c] + dr[tap * NGROUPS + c / CONV_G];
                const float xv = t >= tap ? ao[static_cast<size_t>(t - tap) * E + c] : 0.0f;
                acc = tap == 0 ? w_tap * xv : acc + w_tap * xv;
            }
            const float x_new = xr[c] + acc;
            xr[c] = x_new;
            v[i] = x_new;
            ss = sycl::fma(x_new, x_new, ss);
        }
        if constexpr (WRITE_PARTS) {
            if (t < 1 || t > out_rows) return;
        }
        const float inv = 1.0f / sycl::sqrt(wg_sum(it, ss, &slm[0]) / static_cast<float>(E) + EPS);
        const int out_row = WRITE_PARTS ? (t - 1) : t;
        float* yr = y + static_cast<size_t>(out_row) * E;
#pragma unroll
        for (int i = 0; i < E / NORM_WG; ++i) {
            const int c = li + i * NORM_WG;
            const float value = v[i] * inv * nw[c];
            yr[c] = value;
            if constexpr (WRITE_PARTS) {
                uint16_t a, b, d;
                nvfp4::detail::split3(value, a, b, d);
                uint16_t* out = parts + static_cast<size_t>(c / 16) * 384 + static_cast<size_t>(out_row) * 16 + (c & 15);
                out[0] = a; out[128] = b; out[256] = d;
            } else if (half_x) {
                half_x[static_cast<size_t>(t) * E + c] = sycl::bit_cast<uint16_t>(sycl::half(value));
            }
        }
        if constexpr (WRITE_PARTS) {
            for (int pad = out_rows + out_row; pad < B; pad += out_rows) {
#pragma unroll
                for (int i = 0; i < E / NORM_WG; ++i) {
                    const int c = li + i * NORM_WG;
                    uint16_t* out = parts + static_cast<size_t>(c / 16) * 384 + static_cast<size_t>(pad) * 16 + (c & 15);
                    out[0] = 0; out[128] = 0; out[256] = 0;
                }
            }
        }
    }
};

// In place: per-head RMSNorm + RoPE of q [B][QD] and k [B][KVD] at P0 + slot (grid B * (HQ + HKV) groups of HD).
struct QkNormRopeK {
    float* q;
    float* k;
    const float* qn;
    const float* kn;
    const float* inv_freq;
    int P0;
    sycl::local_accessor<float, 1> slm;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int dd = static_cast<int>(it.get_local_id(0));
        const int t = gi / (HQ + HKV), hh = gi % (HQ + HKV);
        const bool isq = hh < HQ;
        float* p = isq ? q + static_cast<size_t>(t) * QD + static_cast<size_t>(hh) * HD
                       : k + static_cast<size_t>(t) * KVD + static_cast<size_t>(hh - HQ) * HD;
        const float o = head_norm_rope(it, p[dd], isq ? qn : kn, inv_freq, P0 + t, &slm[0]);
        p[dd] = o;
    }
};

// act = silu(gate) * up, [rows][F]. Optionally emits FP16 rows to half_x.
struct SiluMulK {
    const float* gate;
    const float* up;
    float* act;
    uint16_t* half_x;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        const float g = gate[i];
        const float v = (g / (1.0f + sycl::exp(-g))) * up[i];
        if (act) act[i] = v;
        if (half_x) half_x[i] = sycl::bit_cast<uint16_t>(sycl::half(v));
    }
};

// Context rows: K = RMSNorm + RoPE at p0 + t, V as is; FP16 into ring slot (p0 + t) & (RING - 1). Grid n * HKV groups of HD.
struct CtxKvK {
    const float* k;   // [n][KVD]
    const float* v;
    const float* kn;
    const float* inv_freq;
    sycl::half* K;    // [RING][KVD]
    sycl::half* V;
    int p0;
    sycl::local_accessor<float, 1> slm;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int t = gi / HKV, h = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));
        const size_t src = static_cast<size_t>(t) * KVD + static_cast<size_t>(h) * HD + dd;
        const float ko = head_norm_rope(it, k[src], kn, inv_freq, p0 + t, &slm[0]);
        const size_t o = static_cast<size_t>((p0 + t) & (RING - 1)) * KVD + static_cast<size_t>(h) * HD + dd;
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(v[src]);
    }
};

// Shortlist head in the compact Q6_K operand of inkling_ops::pack_projection_decode (per 16 rows x 256 columns: 840
// words) from the target's packed head rows (inkling_ops::pack_head: per row and 32 columns c, words lo[4], hi[2] and
// hdr = d | scale(2c) << 16 | scale(2c + 1) << 24 at (c / 8) * 56 + c % 8 + 8 i). Row i of the operand = vocabulary
// row ids[i]. The same 6-bit codes, scales and d: a re-layout only. Item (tile, group, lane, quad of 16-column steps).
struct GatherCompactQ6K {
    const uint32_t* src;
    const int32_t* ids;
    uint32_t* dst;
    size_t tile0 = 0;   // first 16-row destination tile of this launch (D18 dirty runs; 0 for a full gather)
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_linear_id();
        constexpr int GROUPS = E / 256;
        const int l = static_cast<int>(gid % 16), s4 = static_cast<int>(gid / 16 % 4);
        const int g = static_cast<int>(gid / 64 % GROUPS);
        const size_t tile = tile0 + gid / (64 * GROUPS);
        const int32_t raw_id = ids[tile * 16 + static_cast<size_t>(l)];
        const size_t safe_id = (raw_id >= 0 && raw_id < VOCAB) ? static_cast<size_t>(raw_id) : 0;
        const uint32_t* row = src + safe_id * HEAD_WORDS + g * 56;
        uint32_t* wp = dst + (tile * GROUPS + static_cast<size_t>(g)) * 840;
        uint32_t scales = 0;
        for (int s = 4 * s4; s < 4 * s4 + 4; ++s) {
            const int c = s / 2, half = s % 2;
            wp[s * 48 + l] = row[(2 * half) * 8 + c];
            wp[s * 48 + 16 + l] = row[(2 * half + 1) * 8 + c];
            wp[s * 48 + 32 + l] = row[(4 + half) * 8 + c];
            scales |= ((row[48 + c] >> (16 + 8 * half)) & 255u) << (8 * (s % 4));
        }
        wp[768 + s4 * 16 + l] = scales;
        const auto sg = it.get_sub_group();
        const uint32_t d_lo = row[48] & 65535u;
        const uint32_t d_hi = sycl::shift_group_left(sg, d_lo, 1);
        if (s4 == 0 && (l & 1) == 0) wp[832 + (l >> 1)] = d_lo | (d_hi << 16);
    }
};

// Top-16 stage 1: work-group (r, a) reduces chunk a of row r over columns [0, Vs).
// When USE_HMAP=false (single-region), hmap is strictly increasing, so column order gives token-ID tie-break.
// When USE_HMAP=true (two-region #271 layout), tie-breaking uses true hmap[c] token IDs from the first reduction
// and padding slots (hmap[c] < 0) emit sentinel() so padding can never enter candidates.
template <bool USE_HMAP = false>
struct TopK1K {
    static constexpr int NSG = TOPK_WG / SG;
    const float* logits;
    float* sv;
    int32_t* si;
    int Vs, ld, span;
    const int32_t* hmap;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / TOPK_AG, a = g % TOPK_AG;
        const int sgi = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
        const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        const int lo = a * span, hi = sycl::min(Vs, lo + span);
        Cand acc = sentinel();
        for (int c0 = lo + sgi * SG; c0 < hi; c0 += TOPK_WG) {
            const int c = c0 + ln;
            Cand inc = sentinel();
            if constexpr (USE_HMAP) {
                const int32_t tid = c < hi ? hmap[c] : -1;
                if (tid >= 0) inc = make_cand(row[c], tid);
            } else {
                if (c < hi) inc = make_cand(row[c], c);
            }
            const Cand thr = sg_select(sg, acc, TOPK - 1);
            if (sycl::any_of_group(sg, better(inc, thr))) acc = sg_merge16(sg, acc, inc, ln, false);
        }
        sm_v[sgi * TOPK + ln] = acc.val;
        sm_i[sgi * TOPK + ln] = acc.id;
        sycl::group_barrier(it.get_group());
        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                acc = sg_merge16(sg, acc, Cand{sm_v[(sgi + half) * TOPK + ln], sm_i[(sgi + half) * TOPK + ln]}, ln, true);
                sm_v[sgi * TOPK + ln] = acc.val;
                sm_i[sgi * TOPK + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }
        if (sgi == 0) {
            sv[static_cast<size_t>(g) * TOPK + ln] = acc.val;
            si[static_cast<size_t>(g) * TOPK + ln] = acc.id;
        }
    }
};

// Top-16 stage 2: merge row r's TOPK_AG lists, translating column indices to token IDs when USE_HMAP=false.
template <bool USE_HMAP = false>
struct TopK2K {
    static constexpr int NSG = TOPK_WG / SG;
    static_assert(2 * NSG == TOPK_AG, "TopK2K: one sub-group merges two lists");
    const float* sv;
    const int32_t* si;
    const int32_t* hmap;
    int32_t* cand;
    float* unary;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
        const size_t o0 = static_cast<size_t>(r) * TOPK_AG * TOPK + static_cast<size_t>(2 * sgi) * TOPK + ln;
        Cand acc{sv[o0], si[o0]};
        acc = sg_merge16(sg, acc, Cand{sv[o0 + TOPK], si[o0 + TOPK]}, ln, true);
        sm_v[sgi * TOPK + ln] = acc.val;
        sm_i[sgi * TOPK + ln] = acc.id;
        sycl::group_barrier(it.get_group());
        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                acc = sg_merge16(sg, acc, Cand{sm_v[(sgi + half) * TOPK + ln], sm_i[(sgi + half) * TOPK + ln]}, ln, true);
                sm_v[sgi * TOPK + ln] = acc.val;
                sm_i[sgi * TOPK + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }
        if (sgi == 0) {
            const int32_t sid = USE_HMAP ? acc.id : (acc.id == sentinel().id ? acc.id : hmap[acc.id]);
            cand[static_cast<size_t>(r) * TOPK + ln] = sid;
            unary[static_cast<size_t>(r) * TOPK + ln] = acc.val;
        }
    }
};

// score[s][p][k] = softcap(unary[s][k] + sum_r prev[pred_p][r] * gate[s][r] * next[cand_k][r]) (ascending r; pred of
// step 0 = the anchor). Non-finite or out-of-codebook -> -inf. One work-group of 16 SG16s per step (sub-group = p).
struct ScoreK {
    static constexpr int WG = TOPK * SG;
    const float* gate;     // [n][R]
    const int32_t* cand;   // [n][TOPK]
    const float* unary;
    const uint8_t* prev;   // Q8_0 [ncb][R]
    const uint8_t* next;
    float* scores;         // [n][TOPK][TOPK]
    int ncb;
    int32_t anchor;
    sycl::local_accessor<float, 1> pred_s;   // [TOPK][SCORE_R_TILE]
    sycl::local_accessor<float, 1> succ_s;   // [SCORE_R_TILE][TOPK + 1] (padded against SLM bank conflicts)
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int p = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
        const float* gs = gate + static_cast<size_t>(s) * R;
        float acc = 0.0f;
        for (int r0 = 0; r0 < R; r0 += SCORE_R_TILE) {
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int pp = idx / SCORE_R_TILE, rr = idx % SCORE_R_TILE;
                const int32_t pid = s == 0 ? anchor : cand[static_cast<size_t>(s - 1) * TOPK + pp];
                const float pr = (pid >= 0 && pid < ncb) ? q8_at(prev, pid, r0 + rr, R) : 0.0f;
                pred_s[pp * SCORE_R_TILE + rr] = pr * gs[r0 + rr];
            }
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int kk = idx / SCORE_R_TILE, rr = idx % SCORE_R_TILE;
                const int32_t sid = cand[static_cast<size_t>(s) * TOPK + kk];
                succ_s[rr * (TOPK + 1) + kk] = (sid >= 0 && sid < ncb) ? q8_at(next, sid, r0 + rr, R) : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            for (int rr = 0; rr < SCORE_R_TILE; ++rr) acc = acc + pred_s[p * SCORE_R_TILE + rr] * succ_s[rr * (TOPK + 1) + ln];
        }
        const int32_t pid = s == 0 ? anchor : cand[static_cast<size_t>(s - 1) * TOPK + p];
        const int32_t sid = cand[static_cast<size_t>(s) * TOPK + ln];
        const float u = unary[static_cast<size_t>(s) * TOPK + ln];
        float out = -INFINITY;
        if (pid >= 0 && pid < ncb && sid >= 0 && sid < ncb && finite(u) && finite(acc)) {
            const float sum = u + acc;
            out = finite(sum) ? SOFTCAP * sycl::tanh(sum / SOFTCAP) : -INFINITY;
        }
        scores[(static_cast<size_t>(s) * TOPK + p) * TOPK + ln] = out;
    }
};

// Convert one shared FP32 input to an eight-slot FP16 buffer once per projection group.
struct Q4InputK {
    const float* x;
    uint16_t* y;
    int m, cols;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const int r = int(i / size_t(cols));
        y[i] = r < m ? sycl::bit_cast<uint16_t>(sycl::half(x[i])) : uint16_t(0);
    }
};

inline b70df_uint4 q4_load_codes(const uint32_t* p) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<b70df_uint4>(mp.get_decorated());
#else
    b70df_uint4 r;
    for (int i = 0; i < 4; ++i) r[i] = p[i * SG];
    return r;
#endif
}
inline b70nv_int8 q4_decode_step(uint32_t w0, uint32_t w1, float d) {
    const uint32_t ws[2] = {w0, w1};
    b70nv_int8 b;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t byte = (ws[i] >> (8 * k)) & 0xffu;
            const float q0 = float(int(byte & 15u) - 8), q1 = float(int(byte >> 4) - 8);
            const sycl::vec<sycl::half, 2> p(sycl::half(q0 * d), sycl::half(q1 * d));
            b[4 * i + k] = int(sycl::bit_cast<uint32_t>(p));
        }
    return b;
}
inline b70nv_float8 q4_dpas(b70nv_short8 a, b70nv_int8 b, b70nv_float8 c) {
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

struct Q4GemmJob {
    const uint32_t* W = nullptr;
    float* Y = nullptr;
    int rows = 0;
    int end = 0;
};
struct Q4GemmJobs {
    Q4GemmJob j[4]{};
};

// One output tile per 128-item work-group; eight K partitions reduce in ascending order. All canonical draft shapes
// have K % 256 == 0. Inputs are zero-padded to eight rows, so n = 1..8 uses the same DPAS tile.
// Up to 4 projections sharing the same FP16 input X and width K can be batched in one launch.
struct Q4GemmK {
    Q4GemmJobs jobs;
    const uint16_t* X;  // [8][K]
    int K, KB, kbs, out_slots;
    sycl::local_accessor<float, 1> red;
    INK_DF2_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int group = int(it.get_group(0));
        Q4GemmJob job = jobs.j[0];
        int begin = 0;
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (group >= jobs.j[i - 1].end) {
                begin = jobs.j[i - 1].end;
                job = jobs.j[i];
            }
        }
        const int nt = group - begin;
        const int sgi = int(sg.get_group_linear_id()), ln = int(sg.get_local_linear_id());
        const int li = int(it.get_local_id(0)), b0 = sgi * kbs;
        const uint32_t* wt = job.W + (size_t(nt) * KB + b0) * 72;
        b70df_uint4 cur = q4_load_codes(wt);
        float d = float(sycl::bit_cast<sycl::half>(uint16_t((wt[64 + (ln >> 1)] >> (16 * (ln & 1))) & 0xffffu)));
        b70nv_float8 acc(0.0f);
#pragma unroll 1
        for (int b = 0; b < kbs; ++b) {
            const int bb = b + 1 < kbs ? b + 1 : b;
            const uint32_t* nx = wt + size_t(bb) * 72;
            const b70df_uint4 next = q4_load_codes(nx);
            const uint16_t next_db = uint16_t((nx[64 + (ln >> 1)] >> (16 * (ln & 1))) & 0xffffu);
            b70nv_short8 a0, a1;
            const int kc = 32 * (b0 + b);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#ifdef __SYCL_DEVICE_ONLY__
                const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::yes>(X + size_t(t) * K + kc);
                const b70df_ushort2 v = __spirv_SubgroupBlockReadINTEL<b70df_ushort2>(mp.get_decorated());
                a0[t] = short(v[0]); a1[t] = short(v[1]);
#else
                a0[t] = short(X[size_t(t) * K + kc + ln]);
                a1[t] = short(X[size_t(t) * K + kc + 16 + ln]);
#endif
            }
            acc = q4_dpas(a0, q4_decode_step(cur[0], cur[1], d), acc);
            acc = q4_dpas(a1, q4_decode_step(cur[2], cur[3], d), acc);
            cur = next; d = float(sycl::bit_cast<sycl::half>(next_db));
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) red[sgi * 128 + t * 16 + ln] = acc[t];
        it.barrier(sycl::access::fence_space::local_space);
        const int t = li / 16, row = nt * 16 + (li & 15);
        if (t < out_slots) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) v = v + red[k * 128 + li];
            job.Y[size_t(t) * job.rows + row] = v;
        }
    }
};

}  // namespace detail

#ifndef B70_XE_LPG
}  // namespace b70::ink_df2
#include "inkling2_df2_fast.hpp"
namespace b70::ink_df2 {
#endif

// Greedy lattice walk: step s takes the best finite candidate after the previous choice (predecessor index 0 at step 0;
// strict > keeps the lowest index on ties); its probability is 1 / sum_k exp(score_k - best). Stops at an empty step.
inline int walk_lattice(const int32_t* cand, const float* scores, int n, int32_t* out, float* probs) {
    int pred = 0, n_out = 0;
    for (int s = 0; s < n; ++s) {
        const int32_t* ids = cand + static_cast<size_t>(s) * TOPK;
        const float* row = scores + (static_cast<size_t>(s) * TOPK + pred) * TOPK;
        int best = -1;
        float bv = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < TOPK; ++k) {
            if (ids[k] < 0 || ids[k] >= VOCAB || !std::isfinite(row[k])) continue;
            if (best < 0 || row[k] > bv) { best = k; bv = row[k]; }
        }
        if (best < 0) break;
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k)
            if (ids[k] >= 0 && ids[k] < VOCAB && std::isfinite(row[k])) sum += std::exp(row[k] - bv);
        out[n_out] = ids[best];
        probs[n_out] = (sum > 0.0f && std::isfinite(sum)) ? 1.0f / sum : 0.0f;
        ++n_out;
        pred = best;
    }
    return n_out;
}

// The first PROMPT_IDS_CAP distinct in-vocabulary ids of ids[0, n) outside base_ids, returned in ascending id order.
inline std::vector<int32_t> shortlist_extra_ids(const std::vector<int32_t>& base_ids, const int32_t* ids, size_t n) {
    std::vector<int32_t> extra;
    extra.reserve(std::min<size_t>(n, PROMPT_IDS_CAP));
    std::vector<uint8_t> seen(VOCAB, 0);
    for (int32_t v : base_ids) seen[static_cast<size_t>(v)] = 1;
    for (size_t i = 0; i < n && extra.size() < static_cast<size_t>(PROMPT_IDS_CAP); ++i) {
        const int32_t v = ids[i];
        if (v >= 0 && v < VOCAB && !seen[static_cast<size_t>(v)]) { seen[static_cast<size_t>(v)] = 1; extra.push_back(v); }
    }
    std::sort(extra.begin(), extra.end());
    return extra;
}

// The draft shortlist of a request: the frequency-list ids (base_ids: ascending, unique, in [0, VOCAB)) and the first
// PROMPT_IDS_CAP distinct in-vocabulary ids of ids[0, n) outside them, in ascending id order.
inline std::vector<int32_t> shortlist_ids(const std::vector<int32_t>& base_ids, const int32_t* ids, size_t n) {
    std::vector<int32_t> extra;
    extra.reserve(std::min<size_t>(n, PROMPT_IDS_CAP));
    std::vector<uint8_t> seen(VOCAB, 0);
    for (int32_t v : base_ids) seen[static_cast<size_t>(v)] = 1;
    for (size_t i = 0; i < n && extra.size() < static_cast<size_t>(PROMPT_IDS_CAP); ++i) {
        const int32_t v = ids[i];
        if (v >= 0 && v < VOCAB && !seen[static_cast<size_t>(v)]) { seen[static_cast<size_t>(v)] = 1; extra.push_back(v); }
    }
    std::vector<int32_t> hs;
    hs.reserve(base_ids.size() + extra.size());
    for (int32_t v = 0; v < VOCAB; ++v)
        if (seen[static_cast<size_t>(v)]) hs.push_back(v);
    return hs;
}

// #134 D18: which 16-row destination tiles of the compact head operand to regather. GatherCompactQ6K writes tile t
// from the padded ids [16t, 16t + 16) only, at an offset that does not depend on the map's length, so a tile whose
// ordered ids are unchanged already holds the right bytes. The device holds old_ids padded to old_vh rows with its last
// id (old_ids empty: nothing usable); the new map is `padded` (a multiple of 16 rows). Fills `runs` with ascending,
// disjoint [first, end) tile ranges covering every tile whose ids differ or that the old map did not hold; runs at most
// `gap` clean tiles apart are merged and more than `max_runs` runs collapse into one span (a clean tile inside a run
// is rewritten with identical bytes: the gather is a pure copy of the same head rows). Tiles past the new map are not
// read and are left alone. Returns the number of tiles the runs cover.
struct TileRun {
    int first = 0, end = 0;
};
inline int dirty_tile_runs(const std::vector<int32_t>& old_ids, int old_vh, const std::vector<int32_t>& padded,
                           std::vector<TileRun>& runs, int gap = 32, int max_runs = 8) {
    if (padded.size() % 16 != 0 || gap < 0 || max_runs < 1 || old_vh < 0 || old_vh % 16 != 0 ||
        (!old_ids.empty() && static_cast<size_t>(old_vh) < old_ids.size()))
        throw std::invalid_argument("ink_df2::dirty_tile_runs geometry");
    runs.clear();
    const int nt = static_cast<int>(padded.size() / 16);
    const int ot = old_ids.empty() ? 0 : old_vh / 16;
    const auto old_at = [&](size_t i) { return i < old_ids.size() ? old_ids[i] : old_ids.back(); };
    for (int t = 0; t < nt; ++t) {
        bool dirty = t >= ot;
        for (size_t r = static_cast<size_t>(t) * 16; !dirty && r < static_cast<size_t>(t + 1) * 16; ++r)
            dirty = padded[r] != old_at(r);
        if (!dirty) continue;
        if (!runs.empty() && t - runs.back().end <= gap) runs.back().end = t + 1;
        else runs.push_back({t, t + 1});
    }
    if (static_cast<int>(runs.size()) > max_runs) runs = {TileRun{runs.front().first, runs.back().end}};
    int tiles = 0;
    for (const TileRun& r : runs) tiles += r.end - r.first;
    return tiles;
}

// What the drafter reads from the target (device pointers, owned by the target graph).
struct Target {
    const uint8_t* token_embd = nullptr;       // GGUF Q8_0 rows [VOCAB_PAD][E]
    const float* token_embd_norm = nullptr;    // [E]
    const uint32_t* head = nullptr;            // packed Q6 output rows (inkling_ops::pack_head) [VOCAB_PAD]
};
// Device allocation through the target's budget (keeps its card reserve).
using Alloc = std::function<void*(size_t bytes)>;

class Drafter {
public:
    Drafter(const std::string& path, sycl::queue& queue, const Target& target, int max_rows, const Alloc& alloc,
            const std::string& vocab_list)
        : q(queue), tg(target), cap_rows(max_rows), dev_alloc(alloc) {
        if (!q.is_in_order())
            throw std::invalid_argument("ink_df2: queue must be in-order");
        if (!tg.token_embd || !tg.token_embd_norm || !tg.head || max_rows < B)
            throw std::invalid_argument("ink_df2: target views / rows");
        GGUFFile gg(path);
        validate(gg);
        load(gg);
        load_vocab_list(vocab_list);
        alloc_scratch();
        q.wait_and_throw();
    }

    // Context rows of positions pos0 .. pos0 + n - 1 from the target taps [n][4][E]. The first `skip` rows, and rows a
    // later draft can never read (more than a window before the newest), are not computed.
    void inject(const float* taps, int pos0, int n, int skip = 0) {
        if (pos0 < 0 || n < 0 || n > cap_rows || skip < 0 ||
            static_cast<int64_t>(pos0) + n > static_cast<int64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("ink_df2::inject rows");
        const int end_pos = pos0 + n;
        skip = std::max(skip, n - WIN);
        if (skip >= n) {
            next_pos = end_pos;
            valid_from = end_pos;
            valid_to = end_pos;
            return;
        }
        const int write_pos0 = pos0 + skip;
        if (write_pos0 > valid_to || valid_from > valid_to) valid_from = write_pos0;
        taps += static_cast<size_t>(skip) * FCAT;
        pos0 = write_pos0;
        n -= skip;
#ifndef B70_XE_LPG
        if (inject_fast(taps, pos0, n)) {
            next_pos = valid_to = end_pos;
            return;
        }
#endif
        mm(fc, taps, n, inp);
        rms(inp, enc_norm, inp, n);
        for (int l = 0; l < NL; ++l) {
            const Layer& L = layers[l];
            if (n <= 8) mm_jobs({job(L.wk, inp, kc), job(L.wv, inp, vc)}, E, n, false);
            else { mm(L.wk, inp, n, kc); mm(L.wv, inp, n, vc); }
            submit_hd(static_cast<size_t>(n) * HKV, [&](sycl::handler& h, sycl::nd_range<1> nr) {
                sycl::local_accessor<float, 1> slm(HD / SG + HD, h);
                h.parallel_for(nr, detail::CtxKvK{kc, vc, L.k_norm, inv_freq, L.K, L.V, pos0, slm});
            });
        }
        next_pos = end_pos;
        valid_to = end_pos;
    }

    // The draft shortlist: the frequency list, the request's tokens, and the last ids of the vocabulary.
    void prepare(const int32_t* ids, size_t n) {
        const bool use_split = fixed_freq_prefix_enabled() &&
                               !base_ids.empty() &&
                               base_ids.size() < static_cast<size_t>(VOCAB);
        last_prep = {};
        if (!use_split) {
            std::vector<int32_t> hs = shortlist_ids(base_ids, ids, n);
            if (Vs != 0 && !layout_is_split && hs == shortlist) { last_prep.reused = true; return; }
            const int next_vs = static_cast<int>(hs.size());
            const int next_vh = (next_vs + 63) / 64 * 64;
            std::vector<int32_t> padded = hs;
            padded.resize(static_cast<size_t>(next_vh), padded.back());
            // D18 (B70_INK_D18, default 1): with a complete map on the device (Vs != 0: the last prepare finished), regather
            // only the tiles whose padded ids changed; otherwise (first use, a failed prepare, B70_INK_D18=0) all of them.
            std::vector<TileRun> runs;
            last_prep.total_tiles = next_vh / 16;
            if (Vs != 0 && !layout_is_split && repack_dirty_tiles())
                last_prep.gathered_tiles = dirty_tile_runs(shortlist, Vh, padded, runs);
            else { runs.push_back({0, next_vh / 16}); last_prep.gathered_tiles = next_vh / 16; }
            // The upload and gather can modify the device buffers before a wait fails.
            // Do not reuse the old host shortlist until both buffers are rebuilt.
            Vs = Vh = Vs_scan = 0;
            layout_is_split = false;
            prefix_ready = false;
            tail_valid = false;
            cur_extras.clear();
            dev_tail_padded.clear();
            q.memcpy(hmap, padded.data(), padded.size() * sizeof(int32_t));
            q.wait_and_throw();   // a queue wait: rank queues may discard events
            for (const TileRun& r : runs)
                prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(r.end - r.first) * (E / 256) * 64, 64),
                                         detail::GatherCompactQ6K{tg.head, hmap, hsub, static_cast<size_t>(r.first)}));
            q.wait_and_throw();
            last_prep.launches = static_cast<int>(runs.size());
            shortlist = std::move(hs);
            Vs = next_vs;
            Vh = next_vh;
            Vs_scan = next_vs;
            return;
        }
        // #271: Two-region shortlist layout: fixed 64-row aligned frequency-list prefix + sorted extra tail.
        std::vector<int32_t> extra_sorted = shortlist_extra_ids(base_ids, ids, n);
        const int base_vs = static_cast<int>(base_ids.size());
        const int extra_vs = static_cast<int>(extra_sorted.size());
        const int extra_vh = (extra_vs + 63) / 64 * 64;
        const int next_vs = base_vs + extra_vs;
        const int next_vh = base_vh + extra_vh;
        const int next_scan = extra_vs > 0 ? (base_vh + extra_vs) : base_vs;
        std::vector<int32_t> tail_padded = extra_sorted;
        tail_padded.resize(static_cast<size_t>(extra_vh), -1);
        last_prep.total_tiles = next_vh / 16;
        if (!prefix_ready || !layout_is_split) {
            std::vector<int32_t> full_map(static_cast<size_t>(next_vh), -1);
            std::copy(base_ids.begin(), base_ids.end(), full_map.begin());
            if (extra_vs > 0) std::copy(extra_sorted.begin(), extra_sorted.end(), full_map.begin() + base_vh);
            Vs = Vh = Vs_scan = 0;
            layout_is_split = true;
            prefix_ready = false;
            tail_valid = false;
            shortlist.clear();
            cur_extras.clear();
            dev_tail_padded.clear();
            q.memcpy(hmap, full_map.data(), full_map.size() * sizeof(int32_t));
            q.wait_and_throw();
            prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(next_vh / 16) * (E / 256) * 64, 64),
                                     detail::GatherCompactQ6K{tg.head, hmap, hsub, 0}));
            q.wait_and_throw();
            prefix_ready = true;
            tail_valid = true;
            dev_tail_padded = std::move(tail_padded);
            cur_extras = std::move(extra_sorted);
            Vs = next_vs;
            Vh = next_vh;
            Vs_scan = next_scan;
            last_prep.gathered_tiles = next_vh / 16;
            last_prep.launches = 1;
            return;
        }
        if (tail_valid && extra_sorted == cur_extras) {
            last_prep.reused = true;
            return;
        }
        if (extra_vs == 0) {
            // Keep dev_tail_padded intact because device tail rows were not overwritten.
            cur_extras.clear();
            tail_valid = true;
            Vs = base_vs;
            Vh = base_vh;
            Vs_scan = base_vs;
            last_prep.gathered_tiles = 0;
            last_prep.launches = 0;
            return;
        }
        std::vector<TileRun> runs;
        int gathered = 0;
        if (repack_dirty_tiles() && tail_valid && !dev_tail_padded.empty())
            gathered = dirty_tile_runs(dev_tail_padded, static_cast<int>(dev_tail_padded.size()), tail_padded, runs);
        else {
            runs.push_back({0, extra_vh / 16});
            gathered = extra_vh / 16;
        }
        Vs = Vh = Vs_scan = 0;
        tail_valid = false;
        if (!runs.empty()) {
            // Clear dev_tail_padded before modifying device tail so partial failures trigger full tail regather.
            dev_tail_padded.clear();
            q.memcpy(hmap + base_vh, tail_padded.data(), tail_padded.size() * sizeof(int32_t));
            q.wait_and_throw();
            for (const TileRun& r : runs)
                prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(r.end - r.first) * (E / 256) * 64, 64),
                                         detail::GatherCompactQ6K{tg.head, hmap, hsub, static_cast<size_t>(base_vh / 16) + r.first}));
            q.wait_and_throw();
            dev_tail_padded = std::move(tail_padded);
        } else {
            dev_tail_padded = std::move(tail_padded);
        }
        cur_extras = std::move(extra_sorted);
        tail_valid = true;
        Vs = next_vs;
        Vh = next_vh;
        Vs_scan = next_scan;
        last_prep.gathered_tiles = gathered;
        last_prep.launches = static_cast<int>(runs.size());
    }
    // What the last prepare() did: reused the device map, or regathered gathered_tiles of total_tiles 16-row tiles
    // in `launches` gathers.
    struct PrepareStats {
        bool reused = false;
        int gathered_tiles = 0, total_tiles = 0, launches = 0;
    };
    const PrepareStats& last_prepare() const { return last_prep; }

    void reset() { next_pos = 0; valid_from = 0; valid_to = 0; }
    int injected_to() const { return next_pos; }
    int shortlist_size() const { return Vs; }

    // Up to n (1..7) guesses for positions P0 + 1 .. P0 + n after the anchor token at P0; probabilities in probs.
    int draft(int P0, int32_t anchor, int n, int32_t* out, float* probs) {
        if (n < 1 || n > MAX_DRAFT || anchor < 0 || anchor >= VOCAB || P0 < 0 || P0 != next_pos || !Vs ||
            static_cast<int64_t>(P0) + MAX_DRAFT > static_cast<int64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("ink_df2::draft arguments");
        const int lo = std::max(0, P0 - (WIN - 1));
        if (lo < P0 && (valid_from > lo || valid_to < P0))
            throw std::logic_error("ink_df2::draft context KV window not initialized");
        submit_rows(B, [&](sycl::handler& h, sycl::nd_range<1> nr) {
            sycl::local_accessor<float, 1> slm(NORM_WG / SG, h);
            h.parallel_for(nr, detail::EmbedNormK{tg.token_embd, tg.token_embd_norm, x, anchor, slm});
        });
        const int nctx = P0 - lo, nk = nctx + B;
        const df2_attn::Plan plan = df2_attn::plan_for(nk, ATTN_NCH_CAP);
        ProfAccum* acc = prof_sub_sink().acc;
        {
            ScopedProfSink s_l0(acc, "drafter_norm_conv");
            rms(x, layers[0].attn_norm, hh, B, q4_half());
        }
        for (int l = 0; l < NL; ++l) {
            const Layer& L = layers[l];
            ScopedProfSink s0(acc, "drafter_norm_conv");
            conv_projection(L.attn_cproj);
            conv0(hh, L.attn_base, q8_mode ? xc : nullptr, q4_half());
            ScopedProfSink s1(acc, "drafter_qkv");
#ifndef B70_XE_LPG
            if (planar_q4)
                fast::launch<fast::Kind::Qkv>(q, {L.wq.plane, L.wk.plane, L.wv.plane, half_x, nullptr, qb, kb, vb, nullptr});
            else
#endif
                mm_jobs({job(L.wq, xc, qb), job(L.wk, xc, kb), job(L.wv, xc, vb)}, E, B, true, true);
            ScopedProfSink s2(acc, "drafter_attention");
            submit_hd(static_cast<size_t>(B) * (HQ + HKV), [&](sycl::handler& h, sycl::nd_range<1> nr) {
                sycl::local_accessor<float, 1> slm(HD / SG + HD, h);
                h.parallel_for(nr, detail::QkNormRopeK{qb, kb, L.q_norm, L.k_norm, inv_freq, P0, slm});
            });
            df2_attn::Geom geo{};
            geo.q = qb; geo.q_ld = QD; geo.kb = kb; geo.vb = vb; geo.kv_ld = KVD;
            geo.K = L.K; geo.V = L.V; geo.kd = KVD; geo.km = RING - 1;
            geo.P0 = P0; geo.win = WIN; geo.lo = lo; geo.nctx = nctx; geo.nk = nk;
            geo.nr = B * G; geo.nch_ld = ATTN_NCH_CAP; geo.scale = 1.0f / std::sqrt(static_cast<float>(HD));
            geo.pO = pO; geo.pM = pM; geo.pL = pL; geo.out = ah; geo.out_ld = QD;
#ifndef B70_XE_LPG
            if (!fast::attention(q, geo, plan))
#endif
            {
                sycl::event ev_span, ev_comb;
                const int launches = df2_attn::launch<G, false>(q, geo, plan, HKV, B * G, &ev_span, &ev_comb);
                prof_emit(ev_span);
                if (launches > 1) prof_emit(ev_comb);
            }
            ScopedProfSink s3(acc, "drafter_wo");
#ifndef B70_XE_LPG
            if (planar_q4)
                fast::launch<fast::Kind::Out>(q, {L.wo.plane, nullptr, nullptr, nullptr, ah, ao, nullptr, nullptr, nullptr});
            else
#endif
                mm(L.wo, ah, B, ao);
            ScopedProfSink s4(acc, "drafter_norm_conv");
            conv_res_norm(ao, L.attn_base, L.ffn_norm, hh, q4_half());
            conv_projection(L.ffn_cproj);
            // Fused SiLU writes half_x for down. Feed it from the idle parts
            // buffer so no work-group overwrites another group's input.
            conv0(hh, L.ffn_base, q8_mode ? xc : nullptr, planar_q4 ? parts : q4_half());
            ScopedProfSink s5(acc, "drafter_gate_up");
#ifndef B70_XE_LPG
            if (planar_q4) {
                fast::launch<fast::Kind::GateUp>(q, {L.gate.plane, L.up.plane, nullptr, parts, nullptr,
                                                     nullptr, nullptr, nullptr, half_x});
            } else
#endif
            {
                mm_jobs({job(L.gate, xc, gt), job(L.up, xc, up)}, E, B, true, true);
                prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(B) * F, 256),
                                         detail::SiluMulK{gt, up, q8_mode ? gt : nullptr, q4_half()}));
            }
            ScopedProfSink s6(acc, "drafter_down");
            mm(L.down, gt, B, ao, true);
            if (l + 1 < NL) {
                ScopedProfSink s7(acc, "drafter_norm_conv");
                conv_res_norm(ao, L.ffn_base, layers[l + 1].attn_norm, hh, q4_half());
            } else {
                ScopedProfSink s7(acc, "drafter_head");
                conv_res_norm_parts(ao, L.ffn_base, out_norm, y + E, parts, n);
            }
        }
        ScopedProfSink s8(acc, "drafter_head");
        const float* yd = y + E;   // slots 1..n
        {   // ConvResNormK<true> already split the shared head/selector input.
            inkling_ops::ProjectionList projections{};
            projections.jobs[0] = {nullptr, yd, parts, logits, GGML_Q6_K, Vh, nullptr, hsub};
            projections.jobs[1] = {sel_hidden.p, yd, parts, gate, GGML_Q8_0, sel_hidden.rows, nullptr,
                                   sel_hidden.compact};
            projections.n = 2;
            inkling_ops::dense_detail::compact_rows(q, projections, n, E, true);
        }
        ScopedProfSink s9(acc, "drafter_select");
        {
            const int scan_n = layout_is_split ? Vs_scan : Vs;
            const int span = 1 + (scan_n - 1) / TOPK_AG;
            if (layout_is_split) {
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sv(detail::TopK1K<true>::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> si(detail::TopK1K<true>::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TOPK_AG * TOPK_WG, TOPK_WG),
                                   detail::TopK1K<true>{logits, tk_v, tk_i, scan_n, Vh, span, hmap, sv, si});
                }));
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sv(detail::TopK2K<true>::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> si(detail::TopK2K<true>::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TOPK_WG, TOPK_WG),
                                   detail::TopK2K<true>{tk_v, tk_i, hmap, cand, unary, sv, si});
                }));
            } else {
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sv(detail::TopK1K<false>::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> si(detail::TopK1K<false>::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TOPK_AG * TOPK_WG, TOPK_WG),
                                   detail::TopK1K<false>{logits, tk_v, tk_i, Vs, Vh, span, nullptr, sv, si});
                }));
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sv(detail::TopK2K<false>::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> si(detail::TopK2K<false>::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TOPK_WG, TOPK_WG),
                                   detail::TopK2K<false>{tk_v, tk_i, hmap, cand, unary, sv, si});
                }));
            }
        }
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ps(TOPK * SCORE_R_TILE, h);
            sycl::local_accessor<float, 1> ss(SCORE_R_TILE * (TOPK + 1), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * detail::ScoreK::WG, detail::ScoreK::WG),
                           detail::ScoreK{gate, cand, unary, sel_prev, sel_next, scores, sel_vocab, anchor, ps, ss});
        }));
        // The rank queue discards events: wait on the queue, and drain it before the host buffers can go away.
        try {
            q.memcpy(h_cand.data(), cand, sizeof(int32_t) * static_cast<size_t>(n) * TOPK);
            q.memcpy(h_scores.data(), scores, sizeof(float) * static_cast<size_t>(n) * TOPK * TOPK);
            q.wait_and_throw();
        } catch (...) {
            q.wait();
            throw;
        }
        return walk_lattice(h_cand.data(), h_scores.data(), n, out, probs);
    }

private:
    // Q8_0 projection: the compact one-row operand (inkling_ops::pack_projection_decode) for up to 8 rows, and the
    // 16 x 16 XMX tiles (packed) for prompt-sized injections when kept.
    struct QMat {
        const uint32_t* compact = nullptr;
        const uint8_t* p = nullptr;
        int rows = 0, cols = 0;
        const uint32_t* q4 = nullptr;  // draft-only 288 B / 16 x 32 tiles
        const uint32_t* plane = nullptr;  // same codes and scales, ESIMD layout
    };
    struct Layer {
        const float *attn_norm = nullptr, *attn_base = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *ffn_norm = nullptr, *ffn_base = nullptr;
        QMat attn_cproj, wq, wk, wv, wo, ffn_cproj, gate, up, down;
        sycl::half *K = nullptr, *V = nullptr;
    };

    sycl::queue& q;
    Target tg;
    int cap_rows;
    Alloc dev_alloc;
    const bool q8_mode = [] {
        const char* v = std::getenv("INK_DF2_Q8");
        return v && std::string(v) == "1";
    }();
    // Bind packing and dispatch together for the lifetime of the drafter.
#ifndef B70_XE_LPG
    const bool planar_q4 = !q8_mode && fast::enabled(q);
#else
    static constexpr bool planar_q4 = false;
#endif
    Layer layers[NL];
    QMat fc, sel_hidden;
    const float *enc_norm = nullptr, *out_norm = nullptr, *inv_freq = nullptr;
    const uint8_t *sel_prev = nullptr, *sel_next = nullptr;
    int sel_vocab = 0;
    std::vector<int32_t> base_ids, shortlist, cur_extras, dev_tail_padded;
    int base_vh = 0;
    int Vs = 0, Vh = 0, Vs_scan = 0;
    bool layout_is_split = false, prefix_ready = false, tail_valid = false;
    PrepareStats last_prep;
    static bool repack_dirty_tiles() {
        static const bool on = [] {
            const char* v = std::getenv("B70_INK_D18");
            return !(v && std::string(v) == "0");
        }();
        return on;
    }
    // Default-on (Wave-18B / #271, 5.72x warm / 4.25x canon shortlist prep speedup):
    // fixed 64-row-aligned frequency prefix + dirty-tile sorted extra tail.
    static bool fixed_freq_prefix_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("B70_INK_FIXED_FREQ_PREFIX");
            return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0));
        }();
        return on;
    }
    int32_t* hmap = nullptr;
    uint32_t* hsub = nullptr;
    int next_pos = 0, valid_from = 0, valid_to = 0;
    // scratch
    float *x = nullptr, *hh = nullptr, *xc = nullptr, *dyn = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr;
    float *ah = nullptr, *ao = nullptr, *gt = nullptr, *up = nullptr, *y = nullptr;
    float *pO = nullptr, *pM = nullptr, *pL = nullptr;
    float *inp = nullptr, *kc = nullptr, *vc = nullptr;
    float *logits = nullptr, *tk_v = nullptr, *unary = nullptr, *gate = nullptr, *scores = nullptr;
    int32_t *tk_i = nullptr, *cand = nullptr;
    // Split input planes (ProjectionSplit layout) of up to B rows of the widest split input: the context rows' FCAT
    // (8-row injections), the down projection's F, wo's QD and the E-wide ones.
    static constexpr int PARTS_COLS = FCAT;
    static_assert(PARTS_COLS >= F && PARTS_COLS >= QD && PARTS_COLS >= E, "ink_df2: parts narrower than an input");
    uint16_t* parts = nullptr;
    uint16_t* half_x = nullptr;
    std::vector<int32_t> h_cand = std::vector<int32_t>(static_cast<size_t>(MAX_DRAFT) * TOPK);
    std::vector<float> h_scores = std::vector<float>(static_cast<size_t>(MAX_DRAFT) * TOPK * TOPK);

    template <class T> T* dalloc(size_t count) { return static_cast<T*>(dev_alloc(count * sizeof(T))); }

    // 2D reads require a 64-byte base. Keep the allocator's original pointer
    // in its ownership list, and align within the allocation even for subarenas.
    template<class T> T* projection_alloc(size_t count) {
        if (!planar_q4) return dalloc<T>(count);
        size_t bytes = count * sizeof(T) + 63;
        void* raw = dev_alloc(bytes);
        if (!raw || !std::align(64, count * sizeof(T), raw, bytes)) throw std::bad_alloc();
        return static_cast<T*>(raw);
    }

#ifndef B70_XE_LPG
    bool inject_fast(const float* taps, int pos, int m) {
        if (!fast::enabled(q) || m < 1 || m > B || m > cap_rows || pos < 0 ||
            pos > std::numeric_limits<int>::max() - m || fc.rows != E || fc.cols != FCAT ||
            !fast::aligned(taps) || !fast::aligned(fc.compact) || !fast::aligned(inp) ||
            !fast::aligned(enc_norm) || !fast::aligned(inv_freq) || !fast::aligned(parts) ||
            !fast::aligned(gt) || !fast::aligned(up)) return false;
        fast::Context ctx{};
        for (int l = 0; l < NL; ++l) {
            const Layer& L = layers[l];
            if (L.wk.rows != KVD || L.wv.rows != KVD || L.wk.cols != E || L.wv.cols != E ||
                !fast::aligned(L.wk.compact) || !fast::aligned(L.wv.compact) || !fast::aligned(L.k_norm) ||
                !fast::aligned(L.K) || !fast::aligned(L.V)) return false;
            ctx.w[2 * l] = L.wk.compact;
            ctx.w[2 * l + 1] = L.wv.compact;
            ctx.norm[l] = L.k_norm;
            ctx.k[l] = L.K;
            ctx.v[l] = L.V;
        }
        // gt and up are idle during injection. Each holds NL * B * KVD floats.
        fast::project<true>(q, taps, &fc.compact, parts, inp, nullptr, m);
        rms(inp, enc_norm, inp, m);
        fast::project<false>(q, inp, ctx.w, parts, gt, up, m);
        fast::store(q, ctx, inv_freq, gt, up, pos, m);
        return true;
    }
#endif

    void conv_projection(const QMat& w) {
#ifndef B70_XE_LPG
        if (planar_q4) {
            fast::launch<fast::Kind::Conv>(q, {w.plane, nullptr, nullptr, half_x, nullptr, dyn, nullptr, nullptr, nullptr});
            return;
        }
#endif
        mm(w, hh, B, dyn, true);
    }

    template <class Fn> void submit_rows(size_t rows, Fn&& fn) {
        prof_emit(q.submit([&](sycl::handler& h) { fn(h, sycl::nd_range<1>(rows * NORM_WG, NORM_WG)); }));
    }
    template <class Fn> void submit_hd(size_t groups, Fn&& fn) {
        prof_emit(q.submit([&](sycl::handler& h) { fn(h, sycl::nd_range<1>(groups * HD, HD)); }));
    }
    uint16_t* q4_half() const { return q8_mode ? nullptr : half_x; }
    void rms(const float* in, const float* w, float* out, int rows, uint16_t* half_out = nullptr) {
        submit_rows(static_cast<size_t>(rows), [&](sycl::handler& h, sycl::nd_range<1> nr) {
            sycl::local_accessor<float, 1> slm(NORM_WG / SG, h);
            h.parallel_for(nr, detail::RmsNormK{in, w, out, half_out, slm});
        });
    }
    void conv0(const float* in, const float* base, float* out, uint16_t* half_out) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(B) * E, 256),
                                 detail::ConvK{in, dyn, base, out, half_out, 0, 0}));
    }
    void conv_res_norm(const float* in, const float* base, const float* nw, float* out, uint16_t* half_out) {
        submit_rows(B, [&](sycl::handler& h, sycl::nd_range<1> nr) {
            sycl::local_accessor<float, 1> slm(NORM_WG / SG, h);
            h.parallel_for(nr, detail::ConvResNormK<false>{in, dyn, base, x, nw, out, half_out, nullptr, 0, slm});
        });
    }
    void conv_res_norm_parts(const float* in, const float* base, const float* nw, float* out, uint16_t* dst_parts,
                             int rows) {
        submit_rows(B, [&](sycl::handler& h, sycl::nd_range<1> nr) {
            sycl::local_accessor<float, 1> slm(NORM_WG / SG, h);
            h.parallel_for(nr, detail::ConvResNormK<true>{in, dyn, base, x, nw, out, nullptr, dst_parts, rows, slm});
        });
    }
    struct QJob {
        const QMat* w;
        const float* in;
        float* out;
    };
    static QJob job(const QMat& w, const float* in, float* out) { return QJob{&w, in, out}; }
    // One launch for up to 8 Q8 projections of the same input width, or a shared FP16 conversion plus batched Q4 DPAS tiles.
    void mm_jobs(std::initializer_list<QJob> list, int cols, int m, bool draft_q4 = true, bool input_ready = false) {
        bool use_q4 = draft_q4;
        for (const auto& j : list) use_q4 = use_q4 && j.w->q4 != nullptr;
        if (use_q4) {
            if (cols > PARTS_COLS || cols % 256 || m < 1 || m > B) throw std::logic_error("ink_df2: Q4 input shape");
            if (!input_ready) {
                prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(B) * cols, 256),
                                         detail::Q4InputK{list.begin()->in, half_x, m, cols}));
            }
            const int kb = cols / 32;
            const auto* it = list.begin();
            const int total = static_cast<int>(list.size());
            for (int off = 0; off < total; off += 4) {
                const int cnt = std::min(4, total - off);
                detail::Q4GemmJobs jobs{};
                int end = 0;
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        const auto& j = it[off + i];
                        end += j.w->rows / 16;
                        jobs.j[i] = {j.w->q4, j.out, j.w->rows, end};
                    } else {
                        jobs.j[i].end = end;
                    }
                }
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> red(8 * 128, h);
                    h.parallel_for(sycl::nd_range<1>(size_t(end) * 128, 128),
                                   detail::Q4GemmK{jobs, half_x, cols, kb, kb / 8, m, red});
                }));
            }
            return;
        }
        inkling_ops::ProjectionList jobs{};
        for (const auto& qj : list) {
            if (!qj.w->compact) throw std::logic_error("ink_df2: missing Q8 projection operand");
            inkling_ops::ProjectionJob j{};
            j.weight = qj.w->p; j.x = qj.in; j.y = qj.out; j.type = GGML_Q8_0;
            j.rows = qj.w->rows; j.compact = qj.w->compact;
            jobs.jobs[jobs.n++] = j;
        }
        const bool split = m == B;   // one split of the shared input, then block reads in the projection
        if (split) {
            if (cols > PARTS_COLS) throw std::logic_error("ink_df2: split input wider than the parts buffer");
            inkling_ops::split_projection_input(q, jobs.jobs[0].x, parts, m, cols);
            for (int i = 0; i < jobs.n; ++i) jobs.jobs[i].parts = parts;
        }
        inkling_ops::dense_detail::compact_rows(q, jobs, m, cols, split);
    }
    void mm(const QMat& w, const float* in, int m, float* out, bool input_ready = false) {
        if (m <= 8) { mm_jobs({job(w, in, out)}, w.cols, m, true, input_ready); return; }
        if (!w.p) throw std::logic_error("ink_df2: no prompt operand for this projection");
        for (int r = 0; r < m; r += 512) {   // AttentionProjection<8>: groups of 8 rows read the tiles from L2
            const int n = std::min(512, m - r);
            inkling_ops::dense_detail::attention<GGML_Q8_0, 8>(q, w.p, w.rows, w.cols, in + static_cast<size_t>(r) * w.cols,
                                                                n, out + static_cast<size_t>(r) * w.rows);
        }
    }

    static void validate(const GGUFFile& gg) {
        auto fail = [](const std::string& why) { throw std::runtime_error("ink_df2: " + why); };
        if (gg.cfg.arch != "dflash" || !gg.find("selector_hidden.weight")) fail("not a DFlash-2 GGUF");
        auto integer = [&](const std::string& key, int64_t want) {
            const auto it = gg.meta_i.find(key);
            if (it == gg.meta_i.end() || it->second != want) fail("metadata " + key);
        };
        auto real = [&](const std::string& key, double want) {
            const auto it = gg.meta_f.find(key);
            if (it == gg.meta_f.end() || static_cast<float>(it->second) != static_cast<float>(want)) fail("metadata " + key);
        };
        integer("dflash.block_count", NL); integer("dflash.embedding_length", E); integer("dflash.feed_forward_length", F);
        integer("dflash.attention.head_count", HQ); integer("dflash.attention.head_count_kv", HKV);
        integer("dflash.attention.key_length", HD); integer("dflash.attention.value_length", HD);
        integer("dflash.attention.sliding_window", WIN); integer("dflash.block_size", B);
        integer("dflash.conv_kernel_size", CONV_K); integer("dflash.conv_group_size", CONV_G);
        integer("dflash.selector_rank", R); integer("dflash.selector_top_k", TOPK);
        integer("dflash.attention.causal", 0); integer("tokenizer.ggml.mask_token_id", MASK_ID);
        real("dflash.rope.freq_base", THETA); real("dflash.attention.layer_norm_rms_epsilon", EPS);
        real("dflash.final_logit_softcapping", SOFTCAP);
        const auto tl = gg.meta_ia.find("dflash.target_layers");
        if (tl == gg.meta_ia.end() || (tl->second != std::vector<int64_t>{6, 24, 42, 49} &&
                                       tl->second != std::vector<int64_t>{5, 23, 41, 48}))
            fail("target layers must be the taps {5, 23, 41, final}");
        if (const auto sw = gg.meta_ia.find("dflash.attention.sliding_window_pattern"); sw != gg.meta_ia.end())
            for (int64_t v : sw->second)
                if (!v) fail("every layer must use the sliding window");
        auto shape = [&](const std::string& name, uint32_t type, int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            const auto& t = gg.require(name);
            if (t.type != type || static_cast<int64_t>(t.ne[0]) != ne0 || static_cast<int64_t>(t.ne[1]) != ne1 ||
                static_cast<int64_t>(t.ne[2]) != ne2 || t.ne[3] != 1)
                fail("tensor " + name);
        };
        shape("fc.weight", GGML_Q8_0, FCAT, E);
        shape("enc.output_norm.weight", GGML_F32, E, 1);
        shape("output_norm.weight", GGML_F32, E, 1);
        shape("selector_hidden.weight", GGML_Q8_0, E, R);
        const auto& prev = gg.require("selector_predecessor.weight");
        if (prev.type != GGML_Q8_0 || prev.ne[0] != R || prev.ne[1] < static_cast<uint64_t>(VOCAB) ||
            prev.ne[1] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            prev.ne[2] != 1 || prev.ne[3] != 1)
            fail("selector codebooks");
        shape("selector_successor.weight", GGML_Q8_0, R, static_cast<int64_t>(prev.ne[1]));
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            shape(p + "attn_norm.weight", GGML_F32, E, 1);
            shape(p + "attn_conv_base", GGML_F32, E, CONV_K, 2);
            shape(p + "attn_conv_proj.weight", GGML_Q8_0, E, CPROJ);
            shape(p + "attn_q.weight", GGML_Q8_0, E, QD);
            shape(p + "attn_k.weight", GGML_Q8_0, E, KVD);
            shape(p + "attn_v.weight", GGML_Q8_0, E, KVD);
            shape(p + "attn_q_norm.weight", GGML_F32, HD, 1);
            shape(p + "attn_k_norm.weight", GGML_F32, HD, 1);
            shape(p + "attn_output.weight", GGML_Q8_0, QD, E);
            shape(p + "ffn_norm.weight", GGML_F32, E, 1);
            shape(p + "ffn_conv_base", GGML_F32, E, CONV_K, 2);
            shape(p + "ffn_conv_proj.weight", GGML_Q8_0, E, CPROJ);
            shape(p + "ffn_gate.weight", GGML_Q8_0, E, F);
            shape(p + "ffn_up.weight", GGML_Q8_0, E, F);
            shape(p + "ffn_down.weight", GGML_Q8_0, F, E);
        }
    }

    // Build the draft operand (Q4 by default, Q8 with INK_DF2_Q8=1) and, for injection matrices, the Q8 compact
    // and 16 x 16 prompt operands. Source pages are released only after every requested representation exists.
    QMat upload_q8(const GGUFFile& gg, const std::string& name, bool prompt = false, bool quantize = true) {
        const auto& t = gg.require(name);
        const int cols = static_cast<int>(t.ne[0]), rows = static_cast<int>(t.ne[1]);
        if (cols % 256 || rows % 16 || !inkling_ops::dense_detail::compact_rows_width(cols))
            throw std::runtime_error("ink_df2: projection shape " + name);
        QMat out{nullptr, nullptr, rows, cols, nullptr};
        const bool make_q4 = quantize && !q8_mode;
        if (make_q4) {
            std::vector<uint8_t> packed(size_t(rows / 16) * (cols / 32) * 288);
            // validate() has checked every tensor against the fixed B=8 geometry.
            // Down retains Q4GemmK and its original interleaved layout.
            const bool planar = planar_q4 && cols != F;
            detail::q4_pack_q8(t.host_ptr, rows, cols, packed.data(), planar);
            uint32_t* d = planar ? projection_alloc<uint32_t>(packed.size() / 4) : dalloc<uint32_t>(packed.size() / 4);
            q.memcpy(d, packed.data(), packed.size());
            q.wait_and_throw();   // a queue wait: rank queues may discard events
            if (planar) out.plane = d;
            else out.q4 = d;
        }
        if (q8_mode || prompt || !make_q4) {
            std::vector<uint32_t> words(inkling_ops::projection_decode_bytes(GGML_Q8_0, rows, cols) / 4);
            inkling_ops::pack_projection_decode(GGML_Q8_0, rows, cols, t.host_ptr, words.data());
            uint32_t* d = dalloc<uint32_t>(words.size());
            q.memcpy(d, words.data(), words.size() * 4);
            q.wait_and_throw();   // a queue wait: rank queues may discard events
            out.compact = d;
        }
        if (!prompt) {
            if (t.file_ptr) t.file_ptr->release_pages(t.host_ptr, t.nbytes);
            return out;
        }
        const size_t steps = static_cast<size_t>(cols / 16), tile = 320;
        std::vector<uint8_t> packed(static_cast<size_t>(rows / 16) * steps * tile, 0);
        const size_t stride = static_cast<size_t>(cols / 32) * 34;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = t.host_ptr + static_cast<size_t>(r) * stride;
            uint8_t* dst = packed.data() + static_cast<size_t>(r / 16) * steps * tile;
            const int lane = r % 16;
            for (int k = 0; k < cols; k += 16, dst += tile) {
                const uint8_t* b = row + 34 * static_cast<size_t>(k / 32);
                const float scale = inkling_ops::dense_detail::half_at(b);
                for (int j = 0; j < 4; ++j) std::memcpy(dst + (j * 16 + lane) * 4, b + 2 + k % 32 + 4 * j, 4);
                std::memcpy(dst + 256 + lane * 4, &scale, 4);
            }
        }
        if (t.file_ptr) t.file_ptr->release_pages(t.host_ptr, t.nbytes);
        uint8_t* p = dalloc<uint8_t>(packed.size());
        q.memcpy(p, packed.data(), packed.size());
        q.wait_and_throw();   // a queue wait: rank queues may discard events
        out.p = p;
        return out;
    }
    const uint8_t* upload_raw(const GGUFFile& gg, const std::string& name) {
        const auto& t = gg.require(name);
        uint8_t* p = dalloc<uint8_t>(t.nbytes);
        q.memcpy(p, t.host_ptr, t.nbytes);
        q.wait_and_throw();   // a queue wait: rank queues may discard events
        if (t.file_ptr) t.file_ptr->release_pages(t.host_ptr, t.nbytes);
        return p;
    }
    const float* upload_f32(const GGUFFile& gg, const std::string& name) {
        return reinterpret_cast<const float*>(upload_raw(gg, name));
    }

    void load(const GGUFFile& gg) {
        fc = upload_q8(gg, "fc.weight", true, false);
        sel_hidden = upload_q8(gg, "selector_hidden.weight", false, false);
        enc_norm = upload_f32(gg, "enc.output_norm.weight");
        out_norm = upload_f32(gg, "output_norm.weight");
        sel_prev = upload_raw(gg, "selector_predecessor.weight");
        sel_next = upload_raw(gg, "selector_successor.weight");
        sel_vocab = static_cast<int>(gg.require("selector_predecessor.weight").ne[1]);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            Layer& L = layers[l];
            L.attn_norm = upload_f32(gg, p + "attn_norm.weight");
            L.attn_base = upload_f32(gg, p + "attn_conv_base");
            L.q_norm = upload_f32(gg, p + "attn_q_norm.weight");
            L.k_norm = upload_f32(gg, p + "attn_k_norm.weight");
            L.ffn_norm = upload_f32(gg, p + "ffn_norm.weight");
            L.ffn_base = upload_f32(gg, p + "ffn_conv_base");
            L.attn_cproj = upload_q8(gg, p + "attn_conv_proj.weight");
            L.wq = upload_q8(gg, p + "attn_q.weight");
            L.wk = upload_q8(gg, p + "attn_k.weight", true);
            L.wv = upload_q8(gg, p + "attn_v.weight", true);
            L.wo = upload_q8(gg, p + "attn_output.weight");
            L.ffn_cproj = upload_q8(gg, p + "ffn_conv_proj.weight");
            L.gate = upload_q8(gg, p + "ffn_gate.weight");
            L.up = upload_q8(gg, p + "ffn_up.weight");
            L.down = upload_q8(gg, p + "ffn_down.weight");
            L.K = dalloc<sycl::half>(static_cast<size_t>(RING) * KVD);
            L.V = dalloc<sycl::half>(static_cast<size_t>(RING) * KVD);
        }
        std::vector<float> fr(HD / 2);
        for (int j = 0; j < HD / 2; ++j)
            fr[static_cast<size_t>(j)] = static_cast<float>(std::pow(static_cast<double>(THETA), -2.0 * j / HD));
        float* f = dalloc<float>(fr.size());
        q.memcpy(f, fr.data(), fr.size() * sizeof(float));
        q.wait_and_throw();   // a queue wait: rank queues may discard events
        inv_freq = f;
    }

    // One token id per line (an optional count after it is ignored); empty path = the whole vocabulary.
    void load_vocab_list(const std::string& path) {
        std::vector<uint8_t> in(VOCAB, 0);
        if (path.empty()) {
            std::fill(in.begin(), in.end(), 1);
        } else {
            std::ifstream f(path);
            if (!f) throw std::runtime_error("ink_df2: cannot read the vocabulary list " + path);
            for (std::string line; std::getline(f, line);) {
                char* end = nullptr;
                const long v = std::strtol(line.c_str(), &end, 10);
                if (end != line.c_str() && v >= 0 && v < VOCAB) in[static_cast<size_t>(v)] = 1;
            }
        }
        for (int v = TAIL_IDS; v < VOCAB; ++v) in[static_cast<size_t>(v)] = 1;
        for (int v = 0; v < VOCAB; ++v)
            if (in[static_cast<size_t>(v)]) base_ids.push_back(v);
        base_vh = ((static_cast<int>(base_ids.size()) + 63) / 64) * 64;
        const size_t max_extra = std::min<size_t>(PROMPT_IDS_CAP, VOCAB - base_ids.size());
        const size_t cap_h = static_cast<size_t>(base_vh) + ((max_extra + 63) / 64) * 64;
        hmap = dalloc<int32_t>(cap_h);
        hsub = dalloc<uint32_t>(cap_h * HEAD_WORDS);
        logits_cap = cap_h;
    }
    size_t logits_cap = 0;

    void alloc_scratch() {
        auto f = [&](size_t n) { return dalloc<float>(n); };
        x = f(static_cast<size_t>(B) * E); hh = f(static_cast<size_t>(B) * E); xc = f(static_cast<size_t>(B) * E);
        dyn = f(static_cast<size_t>(B) * CPROJ);
        qb = f(static_cast<size_t>(B) * QD); kb = f(static_cast<size_t>(B) * KVD); vb = f(static_cast<size_t>(B) * KVD);
        ah = projection_alloc<float>(static_cast<size_t>(B) * QD); ao = f(static_cast<size_t>(B) * E);
        gt = f(static_cast<size_t>(B) * F); up = f(static_cast<size_t>(B) * F); y = f(static_cast<size_t>(B) * E);
        pO = f(static_cast<size_t>(HKV) * B * G * ATTN_NCH_CAP * HD);
        pM = f(static_cast<size_t>(HKV) * B * G * ATTN_NCH_CAP);
        pL = f(static_cast<size_t>(HKV) * B * G * ATTN_NCH_CAP);
        inp = f(static_cast<size_t>(cap_rows) * E);
        kc = f(static_cast<size_t>(cap_rows) * KVD); vc = f(static_cast<size_t>(cap_rows) * KVD);
        logits = f(static_cast<size_t>(MAX_DRAFT) * logits_cap);
        tk_v = f(static_cast<size_t>(MAX_DRAFT) * TOPK_AG * TOPK);
        tk_i = dalloc<int32_t>(static_cast<size_t>(MAX_DRAFT) * TOPK_AG * TOPK);
        cand = dalloc<int32_t>(static_cast<size_t>(MAX_DRAFT) * TOPK);
        unary = f(static_cast<size_t>(MAX_DRAFT) * TOPK);
        gate = f(static_cast<size_t>(MAX_DRAFT) * R);
        scores = f(static_cast<size_t>(MAX_DRAFT) * TOPK * TOPK);
        parts = projection_alloc<uint16_t>(inkling_ops::projection_part_cells(B, PARTS_COLS));
        if (!q8_mode) half_x = projection_alloc<uint16_t>(static_cast<size_t>(B) * PARTS_COLS);
    }
};

#undef INK_DF2_PROPS

}  // namespace b70::ink_df2

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
