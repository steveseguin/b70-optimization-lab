#pragma once
// attn_prep_win_m18.hpp: Win #62C-1 — Fused Single-Sequence Causal SWA Prep + Window Attention for M = 1..8
// (namespace ink::apwm18).
//
// Fuses incumbent single-sequence causal SWA `attn_prep` (ApoDcNoPrivK / ApoRtNoPrivK / fz::attn_prep) and
// `attn_win` (AttnWinNormK / fz::attn_win_fused_short) into a single zero-private-memory, zero-spill SYCL launch:
//
//   Grid: (ntok, nkvh, CS) work-groups; WG = 512 (nk_max <= 512, 32 SGs) or WG = 1024 (nk_max <= 1024, 64 SGs).
//   Template: AttnPrepWinM18K<WG, PE_OUT, KEEP_STATES, CS>
//     - WG in {512, 1024}, CS in {1, 2}, PE_OUT in {false, true}, KEEP_STATES in {false, true}
//     - Target hardware: Intel BMG / Arc Pro B70 (grf_size<128>, sub_group_size<16>, 0 B priv, 0 B spill)
//
// Phase breakdown per WG (t in [0, ntok), kvh in [0, nkvh), cs in [0, CS)):
//   - Phase 0 (Cooperative Parallel Fused Prep across 8 chunks of P0_T = WG/8 threads):
//     * WG=1024 -> 8 chunks x 128 threads (8 SGs/row, 1 elem/thread — full 8x MLP matching ApoDcNoPrivK)
//     * WG=512  -> 8 chunks x 64 threads  (4 SGs/row, 2 elems/thread — 4x MLP, 1 pass for M=1..2)
//     * Jobs: 3 Q heads -> SLM qs[3][128] (eliminates global Q write + read);
//             (t+1) causal 4-tap K conv + clip for u in [0..t] -> aliased SLM kh[u][128] (inside part[]);
//             (t+1) causal 4-tap V conv + RMS for u in [0..t]  -> SLM vh[u][128];
//             3 R heads (3 SGs) -> aliased SLM rv[3][16] (inside part[], exact sg_sum0 + 7x tot += 0.0f;
//               eliminates global Rc write and the entire tab[ntok][nh][ext] write + read!).
//     * Only (u == t && cs == 0) commits global Kc[(pos0+t)&km], Vc[c * vld + ((pos0+t)&km)], and
//       st_out (t == ntok-1) / st_tok[t] (KEEP_STATES && t < ntok-1).
//   - SLM budget kept strictly < 32 KiB across all geometries (even WG=1024, CS=1, M=8: 30,488 B) by
//     aliasing Phase 0..2-only rv[48] & kh[ntok*128] inside part[] (dead until Phase 7) and Phase 0
//     reduction scratch inside S[] (dead until Phase 2).
//   - Zero cross-WG RAW hazard:
//     * Keys j < pos0 are read from prior-step global Kc / Vc (guaranteed disjoint from [pos0, pos0+ntok-1] slots).
//     * Keys j >= pos0 (u = j - pos0 in [0..t]) are read exclusively from this WG's SLM kh[u] / vh[u].
//   - Phase 2: scores with hoisted `all_of_group(sg, use_global_k)` pure HV16 fast path (31/32 or 63/64 SGs)
//              + compact `#pragma nounroll` fallback for the 1 SG overlapping [pos0, p], followed by converged
//              register-shuffled 16-term mac rel_bias against SLM rv (3 SLM reads instead of 48) + per-SG maxima.
//   - Phase 3..6: exact row max + sink, single-pass 128 lane-strided softmax exp + SG16 butterfly, ascending 8-part
//                 fold + sink exp + FP32 reciprocal, in-place normalize-once in SLM S (attn_win_norm_once).
//   - Phase 7: P.V reading pre-normalized S directly — HV16 vectorized global V loads for all whole blocks and
//              16-key chunks strictly below pos0; exact scalar fallback ONLY on partial edges or chunks
//              overlapping [pos0, p], reading SLM vh[j - pos0][c] when j >= pos0 and global Vc[j & km] when j < pos0.
//   - Phase 8: ascending block fold + sigmoid gate -> global att (+ optional PeOut / pe_store when PE_OUT == true).
//
// Bit-exactness contract (0-ULP in BOTH FMA and -DINK_NO_FMA; -fp-model=precise -ffp-contract=off):
//   Bit-identical outputs for att, optional PeOut, Kc, Vc, st_out, and optional st_tok against incumbent
//   (ApoDcNoPrivK / ApoRtNoPrivK / fz::attn_prep) + (AttnWinNormK / fz::attn_win_fused_short).

#include "live_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef INK_APWM18_HOST_ONLY
#include "bfsplit.hpp"
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::apwm18 {

inline constexpr int G = 3;
inline constexpr int GH = 3;
inline constexpr int HD = 128;
inline constexpr int SG_SIZE = 16;
inline constexpr int AW = 128;
inline constexpr int PVB = 128;
inline constexpr int NR = 16;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int WIN_MAX = 1024;
inline constexpr int WG_SHORT = 512;
inline constexpr int WG_LONG = 1024;
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 8;
inline constexpr int NKVH_MAX = 256;
inline constexpr int EXT_MAX = 65536;
inline constexpr int POS_INT_MARGIN = 2048;
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_F4 = 16;   // 4 x float (128-bit load)
inline constexpr size_t ALIGN_KV = 32;   // 16 x binary16 (HV16 load)
inline constexpr size_t ALIGN_PE = alignof(uint16_t);

#ifdef INK_APWM18_HOST_ONLY
using Half = uint16_t;
#else
using Half = sycl::half;
#endif

static_assert(sizeof(Half) == 2 && alignof(Half) == 2, "ink::apwm18::Half must be 2-byte sized and aligned");

constexpr bool wg_ok(int wg) noexcept { return wg == WG_SHORT || wg == WG_LONG; }
constexpr bool cs_ok(int cs) noexcept { return cs == 1 || cs == 2; }
constexpr int num_sgs(int wg) noexcept { return wg / SG_SIZE; }
constexpr int num_blocks_cap(int wg) noexcept { return wg / PVB + 1; }
constexpr int ch_per_split(int cs) noexcept { return HD / cs; }
constexpr int select_wg(int nk_max) noexcept { return nk_max <= WG_SHORT ? WG_SHORT : WG_LONG; }

constexpr int safe_pos_max() noexcept {
    return std::numeric_limits<int>::max() - POS_INT_MARGIN;
}

constexpr bool km_mask_ok(int km) noexcept {
    if (km < 15) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

// Total SLM bytes (kh and rv are aliased inside part[]; Phase 0 sums reuse S[]; only vh is extra).
constexpr size_t slm_bytes(int wg, int cs, int ntok) noexcept {
    const size_t f32_cnt = static_cast<size_t>(GH * HD) +
                           static_cast<size_t>(GH * wg) +
                           static_cast<size_t>(GH * num_blocks_cap(wg) * ch_per_split(cs)) +
                           static_cast<size_t>(GH * num_sgs(wg)) +
                           static_cast<size_t>(2 * GH);
    const size_t f16_cnt = static_cast<size_t>(ntok * HD);
    return f32_cnt * sizeof(float) + f16_cnt * sizeof(uint16_t);
}

static_assert(slm_bytes(WG_SHORT, 2, 1) == 12184, "ink::apwm18: WG=512 CS=2 M=1 SLM mismatch");
static_assert(slm_bytes(WG_SHORT, 1, 8) == 17816, "ink::apwm18: WG=512 CS=1 M=8 SLM mismatch");
static_assert(slm_bytes(WG_LONG, 2, 2) == 22040, "ink::apwm18: WG=1024 CS=2 M=2 SLM mismatch");
static_assert(slm_bytes(WG_LONG, 1, 8) == 30488 && slm_bytes(WG_LONG, 1, 8) < 32768,
              "ink::apwm18: WG=1024 CS=1 M=8 SLM must stay < 32 KiB");

// ---- Host validation & immutable Plan --------------------------------------------------------------------------

struct Input {
    // Prep inputs
    const float *Q = nullptr;
    const float *q_clip = nullptr;
    const float *Kr = nullptr;
    const float *Vr = nullptr;
    const float *k_conv = nullptr;
    const float *v_conv = nullptr;
    const float *st_in = nullptr;
    const float *R = nullptr;
    const float *rel_clip = nullptr;
    const float *rel_bias = nullptr;

    // Attention inputs
    const float *sink = nullptr;
    const float *gate = nullptr;

    // Persistent in-place / output buffers
    Half *Kc = nullptr;
    Half *Vc = nullptr;
    float *st_out = nullptr;
    float *st_tok = nullptr;
    size_t sst = 0;
    float *out = nullptr;
    PeOut pe{};

    // Geometry & hyperparams
    int pos0 = -1;
    int ntok = 0;
    int nh = 0;
    int nkvh = 0;
    int hd = 0;
    int nr = 0;
    int ext = 0;
    int win = 0;
    int vld = 0;
    int km = 0;
    int r_head_off = 0;
    int r_head_stride = 0;
    int cs = 1;
    bool skip = true;
    bool keep_states = false;

    float scale = 0.0f;
    float qk_clip = 0.0f;
    float rel_clip_thr = 0.0f;
    float eps = 0.0f;
    float kv_scale = 0.0f;

    // Explicit buffer capacities (element counts; default 0 = never silently valid)
    size_t q_floats = 0;
    size_t q_clip_floats = 0;
    size_t kr_floats = 0;
    size_t vr_floats = 0;
    size_t k_conv_floats = 0;
    size_t v_conv_floats = 0;
    size_t st_in_floats = 0;
    size_t st_out_floats = 0;
    size_t st_tok_floats = 0;
    size_t r_floats = 0;
    size_t rel_clip_floats = 0;
    size_t rel_bias_floats = 0;
    size_t sink_floats = 0;
    size_t gate_floats = 0;
    size_t kc_halves = 0;
    size_t vc_halves = 0;
    size_t out_floats = 0;
    size_t pe_halfwords = 0;
};

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::apwm18::Plan: ") + msg);
}

} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Input &in) {
        detail::require(cs_ok(in.cs), "cs must be 1 or 2");
        detail::require(in.hd == HD, "hd must be 128");
        detail::require(in.nr == NR, "nr must be 16");
        detail::require(in.nkvh >= 1 && in.nkvh <= NKVH_MAX, "nkvh out of range [1, 256]");
        detail::require(in.nh == in.nkvh * G, "nh must equal nkvh * 3");
        detail::require(in.ntok >= M_MIN && in.ntok <= M_MAX, "ntok out of range [1, 8]");
        detail::require(in.ext >= 1 && in.ext <= EXT_MAX, "ext out of range [1, 65536]");
        detail::require(in.win >= 1 && in.win <= WIN_MAX, "win out of range [1, 1024]");
        detail::require(in.pos0 >= 0, "pos0 must be non-negative");
        detail::require(km_mask_ok(in.km), "km must be (power-of-two - 1) >= 15");
        detail::require(in.vld >= SG_SIZE && (in.vld % SG_SIZE) == 0, "vld must be positive multiple of 16");
        detail::require(std::isfinite(in.scale), "scale must be finite");
        detail::require(std::isfinite(in.qk_clip) && in.qk_clip > 0.0f, "qk_clip must be finite and > 0");
        detail::require(std::isfinite(in.rel_clip_thr) && in.rel_clip_thr > 0.0f, "rel_clip_thr must be finite and > 0");
        detail::require(std::isfinite(in.eps) && in.eps >= 0.0f, "eps must be finite and >= 0");
        detail::require(std::isfinite(in.kv_scale) && in.kv_scale > 0.0f, "kv_scale must be finite and > 0");

        detail::require(in.r_head_off >= 0 && in.r_head_stride >= 0 &&
                            !(in.r_head_off > 0 && in.r_head_stride == 0),
                        "invalid r_head_off/stride");
        const int r_stride = in.r_head_stride > 0 ? in.r_head_stride : in.nh;
        detail::require(in.r_head_off <= r_stride && in.nh <= r_stride - in.r_head_off,
                        "r_head_off + nh exceeds r_head_stride");

        const int64_t p_last64 = static_cast<int64_t>(in.pos0) + static_cast<int64_t>(in.ntok - 1);
        detail::require(p_last64 <= static_cast<int64_t>(safe_pos_max()),
                        "pos0 + ntok - 1 exceeds safe int margin");
        const int p_last = static_cast<int>(p_last64);
        const int lo_min = std::max(0, in.pos0 - in.win + 1);
        const int lo_last = std::max(0, p_last - in.win + 1);
        const int nk_max = p_last - lo_last + 1;
        detail::require(nk_max >= 1 && nk_max <= WIN_MAX, "nk_max out of range [1, 1024]");
        const int wg = select_wg(nk_max);

        // Ring non-aliasing guarantee: no current-step slot in [pos0, p_last] may overwrite a live prior slot in [lo_min, pos0-1].
        const uint64_t span = static_cast<uint64_t>(p_last) - static_cast<uint64_t>(lo_min);
        detail::require(span <= static_cast<uint64_t>(static_cast<uint32_t>(in.km)),
                        "ring capacity smaller than live key span across batch");
        const uint64_t lo_slot = static_cast<uint64_t>(lo_min & in.km);
        const uint64_t hi_slot = static_cast<uint64_t>(p_last & in.km);
        const uint64_t max_slot =
            (span >= static_cast<uint64_t>(static_cast<uint32_t>(in.km)) || lo_slot > hi_slot)
                ? static_cast<uint64_t>(static_cast<uint32_t>(in.km))
                : hi_slot;
        const uint64_t need_slots64 = max_slot + 1u;
        detail::require(need_slots64 <= static_cast<uint64_t>(in.vld), "vld smaller than accessed slot extent");
        detail::require(need_slots64 <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()), "need_slots overflow");
        const size_t need_slots = static_cast<size_t>(need_slots64);

        // Pointer presence & alignment
        detail::require(in.Q != nullptr && detail::aligned_ok(in.Q, ALIGN_F32), "Q null or misaligned");
        detail::require(in.q_clip != nullptr && detail::aligned_ok(in.q_clip, ALIGN_F32), "q_clip null or misaligned");
        detail::require(in.Kr != nullptr && detail::aligned_ok(in.Kr, ALIGN_F32), "Kr null or misaligned");
        detail::require(in.Vr != nullptr && detail::aligned_ok(in.Vr, ALIGN_F32), "Vr null or misaligned");
        detail::require(in.k_conv != nullptr && detail::aligned_ok(in.k_conv, ALIGN_F4), "k_conv null or not 16B aligned");
        detail::require(in.v_conv != nullptr && detail::aligned_ok(in.v_conv, ALIGN_F4), "v_conv null or not 16B aligned");
        detail::require(in.st_in != nullptr && detail::aligned_ok(in.st_in, ALIGN_F32), "st_in null or misaligned");
        detail::require(in.st_out != nullptr && detail::aligned_ok(in.st_out, ALIGN_F32), "st_out null or misaligned");
        detail::require(in.R != nullptr && detail::aligned_ok(in.R, ALIGN_F32), "R null or misaligned");
        detail::require(in.rel_clip != nullptr && detail::aligned_ok(in.rel_clip, ALIGN_F32), "rel_clip null or misaligned");
        detail::require(in.rel_bias != nullptr && detail::aligned_ok(in.rel_bias, ALIGN_F4), "rel_bias null or not 16B aligned");
        detail::require(in.sink != nullptr && detail::aligned_ok(in.sink, ALIGN_F32), "sink null or misaligned");
        detail::require(in.gate != nullptr && detail::aligned_ok(in.gate, ALIGN_F32), "gate null or misaligned");
        detail::require(in.Kc != nullptr && detail::aligned_ok(in.Kc, ALIGN_KV), "Kc null or not 32B aligned");
        detail::require(in.Vc != nullptr && detail::aligned_ok(in.Vc, ALIGN_KV), "Vc null or not 32B aligned");
        detail::require(in.out != nullptr && detail::aligned_ok(in.out, ALIGN_F32), "out null or misaligned");

        const size_t kd = static_cast<size_t>(in.nkvh) * static_cast<size_t>(HD);
        const size_t kv_st_need = 2u * kd * static_cast<size_t>(CONV_ST);
        const bool use_st_tok = in.keep_states && in.ntok > 1;
        size_t st_tok_need = 0;
        if (use_st_tok) {
            detail::require(in.st_tok != nullptr && detail::aligned_ok(in.st_tok, ALIGN_F32), "st_tok null or misaligned");
            detail::require(in.sst >= kv_st_need, "sst smaller than KV conv state size");
            size_t tok_span = 0;
            detail::require(detail::mul_ok(static_cast<size_t>(in.ntok - 2), in.sst, tok_span) &&
                                tok_span <= std::numeric_limits<size_t>::max() - kv_st_need,
                            "st_tok extent overflow");
            st_tok_need = tok_span + kv_st_need;
            detail::require(in.st_tok_floats >= st_tok_need, "st_tok_floats insufficient");
        }

        // Element capacities & byte sizes
        size_t q_need = 0, qc_need = 0, kv_need = 0, cv_need = 0, r_need = 0, rc_need = 0, rb_need = 0;
        size_t sink_need = 0, kc_need = 0, vc_need = 0;
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), static_cast<size_t>(HD), q_need), "Q overflow");
        detail::require(detail::mul_ok(static_cast<size_t>(in.nh), static_cast<size_t>(HD), qc_need), "q_clip overflow");
        detail::require(detail::mul_ok(static_cast<size_t>(in.ntok), kd, kv_need), "Kr/Vr overflow");
        detail::require(detail::mul_ok(kd, static_cast<size_t>(CONV_W), cv_need), "conv weights overflow");
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(r_stride), static_cast<size_t>(NR), r_need), "R overflow");
        detail::require(detail::mul_ok(static_cast<size_t>(in.nh), static_cast<size_t>(NR), rc_need), "rel_clip overflow");
        const int live_dist_max = std::min(in.ext, nk_max);
        detail::require(detail::mul_ok(static_cast<size_t>(live_dist_max), static_cast<size_t>(NR), rb_need), "rel_bias overflow");
        detail::require(detail::mul_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), sink_need), "sink overflow");
        detail::require(detail::mul_ok(need_slots, kd, kc_need), "Kc overflow");
        detail::require(detail::mul_ok(kd, static_cast<size_t>(in.vld), vc_need), "Vc overflow");

        detail::require(in.q_floats >= q_need, "q_floats insufficient");
        detail::require(in.q_clip_floats >= qc_need, "q_clip_floats insufficient");
        detail::require(in.kr_floats >= kv_need, "kr_floats insufficient");
        detail::require(in.vr_floats >= kv_need, "vr_floats insufficient");
        detail::require(in.k_conv_floats >= cv_need, "k_conv_floats insufficient");
        detail::require(in.v_conv_floats >= cv_need, "v_conv_floats insufficient");
        detail::require(in.st_in_floats >= kv_st_need, "st_in_floats insufficient");
        detail::require(in.st_out_floats >= kv_st_need, "st_out_floats insufficient");
        detail::require(in.r_floats >= r_need, "r_floats insufficient");
        detail::require(in.rel_clip_floats >= rc_need, "rel_clip_floats insufficient");
        detail::require(in.rel_bias_floats >= rb_need, "rel_bias_floats insufficient");
        detail::require(in.sink_floats >= sink_need, "sink_floats insufficient");
        detail::require(in.gate_floats >= q_need, "gate_floats insufficient");
        detail::require(in.kc_halves >= kc_need, "kc_halves insufficient");
        detail::require(in.vc_halves >= vc_need, "vc_halves insufficient");
        detail::require(in.out_floats >= q_need, "out_floats insufficient");

        size_t pe_bytes = 0;
        if (in.pe.pe != nullptr) {
            detail::require(detail::aligned_ok(in.pe.pe, ALIGN_PE), "pe.pe misaligned");
            detail::require(in.pe.t0 == 0 && in.pe.m == in.ntok && pe_shape_ok(in.pe, in.ntok, in.nh * HD),
                            "PeOut shape invalid for single-sequence launch");
            size_t pe_need = 0;
            detail::require(detail::mul3_ok(3u, static_cast<size_t>(in.pe.cols), static_cast<size_t>(in.pe.mp), pe_need),
                            "PeOut element count overflow");
            detail::require(in.pe_halfwords >= pe_need, "pe_halfwords insufficient");
            detail::require(detail::mul_ok(pe_need, sizeof(uint16_t), pe_bytes), "PeOut byte overflow");
            detail::require(detail::range_ok(in.pe.pe, pe_bytes), "PeOut address range overflow");
        }

        auto bytes_of_f32 = [](size_t n) -> size_t {
            size_t b = 0;
            detail::require(detail::mul_ok(n, sizeof(float), b), "f32 byte overflow");
            return b;
        };
        auto bytes_of_f16 = [](size_t n) -> size_t {
            size_t b = 0;
            detail::require(detail::mul_ok(n, sizeof(Half), b), "f16 byte overflow");
            return b;
        };
        const size_t q_bytes = bytes_of_f32(q_need);
        const size_t kv_bytes = bytes_of_f32(kv_need);
        const size_t st_bytes = bytes_of_f32(kv_st_need);
        const size_t st_tok_bytes = use_st_tok ? bytes_of_f32(st_tok_need) : 0u;
        const size_t kc_bytes = bytes_of_f16(kc_need);
        const size_t vc_bytes = bytes_of_f16(vc_need);
        const size_t out_bytes = q_bytes;

        detail::require(detail::range_ok(in.Q, q_bytes), "Q range overflow");
        detail::require(detail::range_ok(in.Kr, kv_bytes), "Kr range overflow");
        detail::require(detail::range_ok(in.Vr, kv_bytes), "Vr range overflow");
        detail::require(detail::range_ok(in.st_in, st_bytes), "st_in range overflow");
        detail::require(detail::range_ok(in.st_out, st_bytes), "st_out range overflow");
        if (use_st_tok) detail::require(detail::range_ok(in.st_tok, st_tok_bytes), "st_tok range overflow");
        detail::require(detail::range_ok(in.Kc, kc_bytes), "Kc range overflow");
        detail::require(detail::range_ok(in.Vc, vc_bytes), "Vc range overflow");
        detail::require(detail::range_ok(in.out, out_bytes), "out range overflow");

        // Essential write/read disjointness checks
        detail::require(!detail::ranges_overlap(in.st_out, st_bytes, in.st_in, st_bytes), "st_out overlaps st_in");
        detail::require(!detail::ranges_overlap(in.Kc, kc_bytes, in.Vc, vc_bytes), "Kc overlaps Vc");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.Q, q_bytes), "out overlaps Q");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.gate, q_bytes), "out overlaps gate");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.Kc, kc_bytes), "out overlaps Kc");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.Vc, vc_bytes), "out overlaps Vc");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.st_out, st_bytes), "out overlaps st_out");
        if (use_st_tok) {
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_bytes, in.st_in, st_bytes), "st_tok overlaps st_in");
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_bytes, in.st_out, st_bytes), "st_tok overlaps st_out");
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_bytes, in.out, out_bytes), "st_tok overlaps out");
        }
        if (in.pe.pe != nullptr) {
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.out, out_bytes), "pe overlaps out");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.Q, q_bytes), "pe overlaps Q");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.Kc, kc_bytes), "pe overlaps Kc");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.Vc, vc_bytes), "pe overlaps Vc");
        }

        size_t total_wgs = 0, total_items = 0;
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nkvh),
                                        static_cast<size_t>(in.cs), total_wgs),
                        "work-group count overflow");
        detail::require(total_wgs <= static_cast<size_t>(std::numeric_limits<int>::max()), "total_wgs > INT_MAX");
        detail::require(detail::mul_ok(total_wgs, static_cast<size_t>(wg), total_items), "nd_range global size overflow");

        return Plan(in, wg, nk_max, r_stride, total_wgs);
    }

    const Input &in() const noexcept { return in_; }
    int wg() const noexcept { return wg_; }
    int nk_max() const noexcept { return nk_max_; }
    int r_stride() const noexcept { return r_stride_; }
    size_t total_wgs() const noexcept { return total_wgs_; }
    bool pe_enabled() const noexcept { return in_.pe.pe != nullptr; }
    bool keep_states_enabled() const noexcept { return in_.keep_states; }
    bool valid() const noexcept { return valid_; }

private:
    Input in_{};
    int wg_ = 0;
    int nk_max_ = 0;
    int r_stride_ = 0;
    size_t total_wgs_ = 0;
    bool valid_ = false;

    Plan(const Input &in, int wg, int nk_max, int r_stride, size_t total_wgs) noexcept
        : in_(in), wg_(wg), nk_max_(nk_max), r_stride_(r_stride), total_wgs_(total_wgs), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ============================================================================
// SYCL Device Kernel (grf_size<128>, sub_group_size<16>, 0 B priv, 0 B spill)
// ============================================================================

#ifndef INK_APWM18_HOST_ONLY

static_assert(SG_SIZE == ink::SG && AW == ink::ops::ATT_WG && PVB == ink::fz::PVB,
              "ink::apwm18 constant mismatch with runtime");

[[gnu::always_inline]] inline float sg_sum0(sycl::sub_group sg, float v) {
    return sycl::group_broadcast(sg, ink::sg_sum(sg, v), 0);
}

template <int WG, bool PE_OUT, bool KEEP_STATES, int CS>
struct AttnPrepWinM18K {
    static_assert(wg_ok(WG), "AttnPrepWinM18K: WG must be 512 or 1024");
    static_assert(cs_ok(CS), "AttnPrepWinM18K: CS must be 1 or 2");
    static constexpr int NS = num_sgs(WG);
    static constexpr int NB = num_blocks_cap(WG);
    static constexpr int CH = ch_per_split(CS);
    static constexpr int BI_STRIDE = WG / CH; // 4 (512,1), 8 (512,2 & 1024,1), 16 (1024,2)
    // Cooperative Phase 0 geometry: ALWAYS 8 parallel chunks (WG=1024 -> 128 thr/chunk, 1 elem/thr; WG=512 -> 64 thr/chunk, 2 elems/thr)
    static constexpr int P0_NCHUNKS = 8;
    static constexpr int P0_T = WG / P0_NCHUNKS;        // 64 (WG=512) or 128 (WG=1024)
    static constexpr int P0_SG = P0_T / SG_SIZE;        // 4  (WG=512) or 8   (WG=1024)
    static constexpr int P0_EL = HD / P0_T;             // 2  (WG=512) or 1   (WG=1024)
    // Aliased Phase 0..2 layout inside `part` (dead until Phase 7):
    //   part[0 .. 47]             -> rv[3][16] (48 floats)
    //   part[64 .. 64+ntok*64-1]  -> kh[ntok][128] halves (<= 512 floats, total 576 <= min part size 960)
    static constexpr int RV_F_OFF = 0;
    static constexpr int KH_F_OFF = 64;

    static_assert(P0_SG >= GH && P0_SG * P0_EL == 8 && GH * NB * CH >= KH_F_OFF + M_MAX * (HD / 2) &&
                      GH * WG >= P0_NCHUNKS * 8 && GH * AW <= WG && GH * HD <= WG && GH * CH <= WG && CH % SG_SIZE == 0,
                  "AttnPrepWinM18K: work-group geometry invariant failed");

    // Flat pointer & scalar fields (ZERO C-arrays, ZERO lambda captures)
    const float *Q;
    const float *q_clip;
    const float *Kr;
    const float *Vr;
    const float *k_conv;
    const float *v_conv;
    const float *st_in;
    float *st_out;
    float *st_tok;
    size_t sst;
    const float *R;
    const float *rel_clip;
    const float *rel_bias;
    const float *sink;
    const float *gate;
    sycl::half *Kc;
    sycl::half *Vc;
    float *out;
    PeOut pe;

    int pos0;
    int ntok;
    int nh;
    int nkvh;
    int ext;
    int win;
    int vld;
    int km;
    int r_head_off;
    int r_stride;
    bool skip;

    float scale;
    float qk_clip;
    float rel_clip_thr;
    float eps;
    float kv_scale;

    // SLM accessors (kh & rv aliased inside part[]; Phase 0 partial sums reuse S[])
    sycl::local_accessor<float, 1> qs;
    sycl::local_accessor<float, 1> S;
    sycl::local_accessor<float, 1> part;
    sycl::local_accessor<float, 1> red;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<sycl::half, 1> vh;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using HV16 = sycl::vec<sycl::half, 16>;
        auto sg = it.get_sub_group();
        const int gq = static_cast<int>(it.get_group(0));
        const int cs = gq % CS;
        const int grp = gq / CS;
        const int t = grp / nkvh;
        const int kvh = grp % nkvh;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int l = sgi * SG_SIZE + lane;

        const int p = pos0 + t;
        const int lo = sycl::max(0, p - win + 1);
        const int nk = p - lo + 1;
        const int kd = nkvh * HD;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(kvh) * G;

        sycl::half *Kcg = gptr(Kc);
        sycl::half *Vcg = gptr(Vc);
        const float *sinkg = gptr(sink);
        const float *gateg = gptr(gate);

        // Aliased SLM buffers inside part[] (live only in Phases 0..2; part[] written in Phase 7)
        float *rv_p = &part[RV_F_OFF];
        sycl::half *kh_p = reinterpret_cast<sycl::half *>(&part[KH_F_OFF]);

        // ---- Phase 0: Cooperative 8-chunk Fused Prep (WG=1024: 128 thr/row; WG=512: 64 thr/row) ----
        // Jobs: [0..2]=Q[0..2], [3..3+t]=K[0..t], [4+t..4+2t]=V[0..t], [5+2t]=R[0..2].
        // M=1 (6 jobs) and M=2 (8 jobs) finish in 1 single pass across all 8 chunks!
        {
            const int nkv = t + 1;
            const int njobs = GH + 2 * nkv + 1;
            const int cid = l / P0_T;
            const int csg = (l % P0_T) / SG_SIZE; // 0 .. P0_SG - 1
            const int npass = (njobs + P0_NCHUNKS - 1) / P0_NCHUNKS;
            for (int pass = 0; pass < npass; ++pass) {
                const int job = pass * P0_NCHUNKS + cid;
                float vv[P0_EL];
#pragma unroll
                for (int e = 0; e < P0_EL; ++e) vv[e] = 0.0f;
                int kind = 0; // 0=idle/R, 1=Q, 2=K, 3=V
                int idx = 0;
                if (job < GH) {
                    kind = 1;
                    idx = job;
                    const int hh = kvh * G + idx;
                    const float *qr = gptr(Q) + (row0 + static_cast<size_t>(idx)) * HD;
                    const float *qc = gptr(q_clip) + static_cast<size_t>(hh) * HD;
#pragma unroll
                    for (int e = 0; e < P0_EL; ++e) {
                        const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                        vv[e] = qr[cl] * qc[cl];
                    }
                } else if (job < GH + nkv) {
                    kind = 2;
                    idx = job - GH; // token u in [0..t]
                    const float *Krg = gptr(Kr);
                    const float *cv = gptr(k_conv);
                    const float *st_ing = gptr(st_in);
                    const bool write_global = (cs == 0 && idx == t);
                    float *dst_st = nullptr;
                    if (write_global) {
                        if (t == ntok - 1) {
                            dst_st = gptr(st_out);
                        } else if constexpr (KEEP_STATES) {
                            dst_st = gptr(st_tok) + static_cast<size_t>(t) * sst;
                        }
                    }
                    const int t0 = idx - 3;
                    const int t1 = idx - 2;
                    const int t2 = idx - 1;
#pragma unroll
                    for (int e = 0; e < P0_EL; ++e) {
                        const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                        const size_t c = static_cast<size_t>(kvh * HD + cl);
                        const float *stc = st_ing + c * 3u;
                        const float w0 = (t0 >= 0) ? Krg[static_cast<size_t>(t0) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t0];
                        const float w1 = (t1 >= 0) ? Krg[static_cast<size_t>(t1) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t1];
                        const float w2 = (t2 >= 0) ? Krg[static_cast<size_t>(t2) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t2];
                        const float w3 = Krg[static_cast<size_t>(idx) * static_cast<size_t>(kd) + c];
                        sycl::vec<float, 4> cw{};
                        std::memcpy(&cw, __builtin_assume_aligned(cv + c * 4u, ALIGN_F4), sizeof(cw));
                        float sm = 0.0f;
                        sm = mac(sm, w0, cw[0]);
                        sm = mac(sm, w1, cw[1]);
                        sm = mac(sm, w2, cw[2]);
                        sm = mac(sm, w3, cw[3]);
                        vv[e] = (w3 + sm) * kv_scale;
                        if (dst_st) {
                            dst_st[c * 3u + 0u] = w1;
                            dst_st[c * 3u + 1u] = w2;
                            dst_st[c * 3u + 2u] = w3;
                        }
                    }
                } else if (job < GH + 2 * nkv) {
                    kind = 3;
                    idx = job - GH - nkv; // token u in [0..t]
                    const float *Vrg = gptr(Vr);
                    const float *cv = gptr(v_conv);
                    const float *st_ing = gptr(st_in);
                    const bool write_global = (cs == 0 && idx == t);
                    float *dst_st = nullptr;
                    if (write_global) {
                        if (t == ntok - 1) {
                            dst_st = gptr(st_out);
                        } else if constexpr (KEEP_STATES) {
                            dst_st = gptr(st_tok) + static_cast<size_t>(t) * sst;
                        }
                    }
                    const int t0 = idx - 3;
                    const int t1 = idx - 2;
                    const int t2 = idx - 1;
#pragma unroll
                    for (int e = 0; e < P0_EL; ++e) {
                        const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                        const size_t c = static_cast<size_t>(kvh * HD + cl);
                        const size_t os = static_cast<size_t>(kd) + c;
                        const float *stc = st_ing + os * 3u;
                        const float w0 = (t0 >= 0) ? Vrg[static_cast<size_t>(t0) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t0];
                        const float w1 = (t1 >= 0) ? Vrg[static_cast<size_t>(t1) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t1];
                        const float w2 = (t2 >= 0) ? Vrg[static_cast<size_t>(t2) * static_cast<size_t>(kd) + c]
                                                   : stc[3 + t2];
                        const float w3 = Vrg[static_cast<size_t>(idx) * static_cast<size_t>(kd) + c];
                        sycl::vec<float, 4> cw{};
                        std::memcpy(&cw, __builtin_assume_aligned(cv + c * 4u, ALIGN_F4), sizeof(cw));
                        float sm = 0.0f;
                        sm = mac(sm, w0, cw[0]);
                        sm = mac(sm, w1, cw[1]);
                        sm = mac(sm, w2, cw[2]);
                        sm = mac(sm, w3, cw[3]);
                        vv[e] = (w3 + sm) * kv_scale;
                        if (dst_st) {
                            dst_st[os * 3u + 0u] = w1;
                            dst_st[os * 3u + 1u] = w2;
                            dst_st[os * 3u + 2u] = w3;
                        }
                    }
                } else if (job == GH + 2 * nkv) {
                    // R clip for all 3 heads on csg 0..2 (exact sg_sum0 + 7x tot += 0.0f)
                    if (csg < GH) {
                        const int g = csg;
                        const int hh = kvh * G + g;
                        const float *rrow = gptr(R) + (static_cast<size_t>(t) * static_cast<size_t>(r_stride) +
                                                       static_cast<size_t>(r_head_off + hh)) * NR;
                        const float v = rrow[lane] *
                                        gptr(rel_clip)[static_cast<size_t>(hh) * NR + static_cast<size_t>(lane)];
                        float tot = 0.0f;
                        tot += sg_sum0(sg, v * v);
#pragma unroll
                        for (int k = 1; k < 8; ++k) tot += 0.0f;
                        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                        const float f = sycl::clamp(rel_clip_thr / norm, 0.0f, 1.0f);
                        rv_p[g * NR + lane] = v * f;
                    }
                }

                if (kind >= 1 && kind <= 3) {
#pragma unroll
                    for (int e = 0; e < P0_EL; ++e) {
                        const float s = sg_sum(sg, vv[e] * vv[e]);
                        if (lane == 0) S[cid * 8 + csg + e * P0_SG] = s;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (kind >= 1 && kind <= 3) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) tot += S[cid * 8 + k];
                    if (kind == 1) {
                        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                        const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
#pragma unroll
                        for (int e = 0; e < P0_EL; ++e) {
                            const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                            qs[idx * HD + cl] = vv[e] * f;
                        }
                    } else if (kind == 2) {
                        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                        const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
                        const bool write_global = (cs == 0 && idx == t);
                        const int u_slot = (pos0 + idx) & km;
#pragma unroll
                        for (int e = 0; e < P0_EL; ++e) {
                            const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                            const sycl::half xh = sycl::half(vv[e] * f);
                            kh_p[idx * HD + cl] = xh;
                            if (write_global) {
                                Kcg[static_cast<size_t>(u_slot) * static_cast<size_t>(kd) +
                                    static_cast<size_t>(kvh * HD + cl)] = xh;
                            }
                        }
                    } else {
                        const float f = 1.0f / sycl::sqrt(tot / static_cast<float>(HD) + eps);
                        const bool write_global = (cs == 0 && idx == t);
                        const int u_slot = (pos0 + idx) & km;
#pragma unroll
                        for (int e = 0; e < P0_EL; ++e) {
                            const int cl = (csg + e * P0_SG) * SG_SIZE + lane;
                            const sycl::half xh = sycl::half(vv[e] * f);
                            vh[idx * HD + cl] = xh;
                            if (write_global) {
                                Vcg[static_cast<size_t>(kvh * HD + cl) * static_cast<size_t>(vld) +
                                    static_cast<size_t>(u_slot)] = xh;
                            }
                        }
                    }
                }
                if (pass + 1 < npass) it.barrier(sycl::access::fence_space::local_space);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 2: scores (hoisted all_of_group HV16 fast path) + converged register-shuffled rel_bias ----
        {
            const int j = lo + l;
            const bool ok = l < nk;
            float sc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
            if (!skip || sycl::any_of_group(sg, ok)) {
                const bool use_global_k = ok && (j < pos0);
                if (sycl::all_of_group(sg, use_global_k)) {
                    // Fast path (31/32 or 63/64 SGs): pure unbranched HV16 global K dot-product
                    const sycl::half *kr = Kcg +
                                           static_cast<size_t>(j & km) * static_cast<size_t>(kd) +
                                           static_cast<size_t>(kvh) * HD;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                        HV16 kk{};
                        std::memcpy(&kk, __builtin_assume_aligned(kr + d0, ALIGN_KV), sizeof(kk));
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float kf = static_cast<float>(kk[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                } else {
                    // Compact slow path (at most 1..2 SGs overlapping [pos0, p] or inactive tail)
                    const int k_pos = use_global_k ? j : lo;
                    const int ku = (ok && j >= pos0) ? (j - pos0) : 0;
                    const sycl::half *kr = Kcg +
                                           static_cast<size_t>(k_pos & km) * static_cast<size_t>(kd) +
                                           static_cast<size_t>(kvh) * HD;
#pragma nounroll
                    for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                        HV16 kk{};
                        if (use_global_k) {
                            std::memcpy(&kk, __builtin_assume_aligned(kr + d0, ALIGN_KV), sizeof(kk));
                        } else {
#pragma unroll
                            for (int u = 0; u < SG_SIZE; ++u) kk[u] = kh_p[ku * HD + d0 + u];
                        }
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float kf = static_cast<float>(kk[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                }
            }
            const int dist = p - j;
            float tb[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) tb[g] = 0.0f;
            const bool rel = ok && dist < ext;
            if (sycl::any_of_group(sg, rel)) {
                // Converged SG-uniform load of rv[g][0..15] (3 SLM reads total) + converged select_from_group
                float rvg[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) rvg[g] = rv_p[g * NR + lane];
                const int safe_dist = rel ? dist : 0;
                const float *br = gptr(rel_bias) + static_cast<size_t>(safe_dist) * NR;
#pragma unroll
                for (int i0 = 0; i0 < NR; i0 += 4) {
                    sycl::vec<float, 4> bv{};
                    std::memcpy(&bv, __builtin_assume_aligned(br + i0, ALIGN_F4), sizeof(bv));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float bi = bv[k];
#pragma unroll
                        for (int g = 0; g < GH; ++g) {
                            tb[g] = mac(tb[g], bi, sycl::select_from_group(sg, rvg[g], i0 + k));
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) {
                float v = sc[g] * scale;
                if (rel) v = v + tb[g];
                v = ok ? v : -INFINITY;
                S[g * WG + l] = v;
                const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 3: row maxima across NS sub-groups + sink ----
        if (l < GH) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sinkg[row0 + static_cast<size_t>(l)]);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 4: single-pass softmax exponentials + 128 lane-strided sums + SG16 butterfly ----
        if (l < GH * AW) {
            const int g = l / AW;
            const int a = l % AW;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = a; i < nk; i += AW) {
                const float e = sycl::exp(S[g * WG + i] - mx);
                S[g * WG + i] = e;
                acc += e;
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + a / SG_SIZE] = acc;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 5: ascending 8-part fold + sink exp + exact FP32 reciprocal ----
        if (l < GH) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG_SIZE; ++i) tt += red[l * NS + i];
            st[GH + l] = 1.0f / (tt + sycl::exp(sinkg[row0 + static_cast<size_t>(l)] - st[l]));
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 6: normalize each live head/key probability ONCE in-place in SLM S ----
        if (l < nk) {
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
#pragma unroll
            for (int g = 0; g < GH; ++g) S[g * WG + l] = S[g * WG + l] * iv[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 7: P.V reading pre-normalized S directly ----
        // HV16 vectorized global V loads for every block/16-key chunk strictly below pos0;
        // exact scalar fallback ONLY on partial edges or chunks overlapping [pos0, p] (reading SLM vh[j - pos0][c]).
        const int nb = p / PVB - lo / PVB + 1;
        const int lc_pv = l % CH;
        const int c_pv = cs * CH + lc_pv;
        const sycl::half *vr_pv = Vcg + static_cast<size_t>(kvh * HD + c_pv) * static_cast<size_t>(vld);
        for (int bi = l / CH; bi < nb; bi += BI_STRIDE) {
            const int kb = (lo / PVB + bi) * PVB;
            const int ja = sycl::max(lo, kb);
            const int jb = sycl::min(p, kb + PVB - 1);
            float acc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
            if (jb < pos0 && ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                for (int j0 = 0; j0 < PVB; j0 += SG_SIZE) {
                    HV16 vv{};
                    std::memcpy(&vv, __builtin_assume_aligned(vr_pv + ((kb + j0) & km), ALIGN_KV), sizeof(vv));
                    const int rel = (kb - lo) + j0 + lane;
                    float pv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const float vf = static_cast<float>(vv[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG_SIZE - 1); kb + j0 <= jb; j0 += SG_SIZE) {
                    const int g0 = kb + j0;
                    if (g0 >= ja && g0 + SG_SIZE - 1 <= jb && g0 + SG_SIZE - 1 < pos0) {
                        HV16 vv{};
                        std::memcpy(&vv, __builtin_assume_aligned(vr_pv + (g0 & km), ALIGN_KV), sizeof(vv));
                        const int rel = (g0 - lo) + lane;
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float vf = static_cast<float>(vv[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    } else {
                        for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG_SIZE - 1); ++j) {
                            const float vf = (j >= pos0)
                                                 ? static_cast<float>(vh[(j - pos0) * HD + c_pv])
                                                 : static_cast<float>(vr_pv[j & km]);
                            const int rel = j - lo;
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], S[g * WG + rel], vf);
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc_pv] = acc[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 8: ascending block fold + sigmoid gate + out store (+ optional PeOut store) ----
        if (l < GH * CH) {
            const int g = l / CH;
            const int lc = l % CH;
            const int c = cs * CH + lc;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + lc];
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(c);
            const float v = acc * (1.0f / (1.0f + sycl::exp(-gateg[i])));
            gptr(out)[i] = v;
            if constexpr (PE_OUT) {
                PeOut pg = pe;
                pg.pe = gptr(pe.pe);
                const int k = (kvh * G + g) * HD + c;
                pe_store(pg, t, k, v);
            }
        }
    }
};

template <int WG, bool PE_OUT, bool KEEP_STATES, int CS>
inline sycl::event launch_exact(sycl::queue &q, const Plan &plan, const sycl::event *dep = nullptr) {
    static_assert(wg_ok(WG), "ink::apwm18::launch_exact: WG must be 512 or 1024");
    static_assert(cs_ok(CS), "ink::apwm18::launch_exact: CS must be 1 or 2");
    detail::require(plan.valid(), "launch_exact: invalid plan");
    const Input &s = plan.in();
    detail::require(plan.wg() == WG, "launch_exact: plan.wg() mismatches template WG");
    detail::require(s.cs == CS, "launch_exact: plan.cs() mismatches template CS");
    detail::require(plan.pe_enabled() == PE_OUT, "launch_exact: plan.pe_enabled() mismatches template PE_OUT");
    detail::require(plan.keep_states_enabled() == KEEP_STATES,
                    "launch_exact: plan.keep_states_enabled() mismatches template KEEP_STATES");

    constexpr int NS = num_sgs(WG);
    constexpr int NB = num_blocks_cap(WG);
    constexpr int CH = ch_per_split(CS);
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WG), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        sycl::local_accessor<sycl::half, 1> vh(static_cast<size_t>(s.ntok) * HD, h);
        h.parallel_for(nr, AttnPrepWinM18K<WG, PE_OUT, KEEP_STATES, CS>{
                               s.Q, s.q_clip, s.Kr, s.Vr, s.k_conv, s.v_conv,
                               s.st_in, s.st_out, s.st_tok, s.sst,
                               s.R, s.rel_clip, s.rel_bias, s.sink, s.gate,
                               s.Kc, s.Vc, s.out, s.pe,
                               s.pos0, s.ntok, s.nh, s.nkvh, s.ext, s.win, s.vld, s.km,
                               s.r_head_off, plan.r_stride(), s.skip,
                               s.scale, s.qk_clip, s.rel_clip_thr, s.eps, s.kv_scale,
                               qs, S, part, red, st, vh});
    });
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan, const sycl::event *dep = nullptr) {
    detail::require(plan.valid(), "launch: invalid plan");
    const bool pe_on = plan.pe_enabled();
    const bool ks_on = plan.keep_states_enabled();
    const int cs = plan.in().cs;
    auto go_wg = [&]<int WG>() -> sycl::event {
        if (cs == 2) {
            if (!pe_on && !ks_on) return launch_exact<WG, false, false, 2>(q, plan, dep);
            if (!pe_on &&  ks_on) return launch_exact<WG, false, true,  2>(q, plan, dep);
            if ( pe_on && !ks_on) return launch_exact<WG, true,  false, 2>(q, plan, dep);
            return launch_exact<WG, true, true, 2>(q, plan, dep);
        } else {
            if (!pe_on && !ks_on) return launch_exact<WG, false, false, 1>(q, plan, dep);
            if (!pe_on &&  ks_on) return launch_exact<WG, false, true,  1>(q, plan, dep);
            if ( pe_on && !ks_on) return launch_exact<WG, true,  false, 1>(q, plan, dep);
            return launch_exact<WG, true, true, 1>(q, plan, dep);
        }
    };
    if (plan.wg() == WG_SHORT) return go_wg.template operator()<WG_SHORT>();
    return go_wg.template operator()<WG_LONG>();
}

#endif // INK_APWM18_HOST_ONLY

} // namespace ink::apwm18
