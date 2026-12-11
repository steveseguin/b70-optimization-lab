#pragma once
// dflash2_fast.hpp: Round 20 Win #38 — DFlash2 Kernel Speedups (Inkling-2-Mini-DFlash2 on Intel Arc Pro B70).
//
// Card 0 Tier-1 GPU Gate #14 verified winners (7/7 runtime & IGC .asm numGRF=128, 0 spills, 0 faults,
// cross-build FMA vs -DINK_NO_FMA exact bit match):
//   1. SelGateFast (df2_sel_gate 86.59 us -> 5.16 us, 16.77x, +81.4 us/round, 8/8 wins):
//      - Replaces scalar 1-thread-per-output SelectorGateK (14 WGs on 256 XVEs) with existing
//        register-fed FP16-DPAS `ink::dspreg::DspFfnRegK<8>` (N=256, K=2304, KS=8, 16 WGs = 128 SG16s,
//        kbs=9 tiles/SG, 4 KiB SLM, grf_size<128>, 0 spills) plus lightweight `CastPadF32ToH16K`.
//   2. AttnSpanFastK<CH, RH=8, USE_FMA> (short/medium ctx df2_attn: nk=64 109.9 -> 66.5 us [+43.2 us],
//      nk=256 142.1-158.5 -> 119.1 us [+23..39 us], 8/8 wins):
//      - Splits NR=32 rows/KV-head into NRH=4 row-quarters (RH=8 rows/WG, 8,288 B SLM) with
//        CH=32 (nk <= 128) and CH=64 (128 < nk <= 320), DK_SPLIT=128/CH sub-groups collaborating across
//        HD=128 (zero idle SGs, zero extra barriers), vectorized 16-byte `vec<half, 8>` K loads, branchless
//        P.V zero-masking (0 spills), and exact int64 SWA-2048 per-slot masking `(P0 + slot) - kp >= win`.
//      - Above nk > 320, incumbent RH=16 AttnSpanK<3> (320 < nk <= 768) and AttnSpanK<2> (nk > 768) win
//        because RH=8 doubles K/V read traffic once occupancy is already saturated.
//   3. DspFfnGateUpSiluK (df2_gate + df2_up + df2_silu 339.4 -> 309.9 us, 546.1 GB/s, +29.4 us/round, 8/8 wins):
//      - Splits 8 SG16s/WG into 4 SGs for gate (KS=4, kbs=18) + 4 SGs for up (KS=4, kbs=18) for the
//        same 16-row tile, fusing SiLU(g)*u -> FP16 gh in the single-barrier epilogue (4 KiB SLM, 0 spills).
//
// Host-only mode: define INK_DF2FAST_HOST_ONLY before including this header (no SYCL headers included).
// Zero macros are left defined by this header.

#ifdef INK_DF2FAST_HOST_ONLY
#ifndef INK_DSPREG_HOST_ONLY
#define INK_DSPREG_HOST_ONLY 1
#define INK_DF2FAST_TEMP_DSPREG_HOST_ONLY 1
#endif
#endif

#include "dspark_ffn_reg.hpp"

#ifdef INK_DF2FAST_TEMP_DSPREG_HOST_ONLY
#undef INK_DSPREG_HOST_ONLY
#undef INK_DF2FAST_TEMP_DSPREG_HOST_ONLY
#endif

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef INK_DF2FAST_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::df2fast {

// ---- Canonical Inkling-2-Mini-DFlash2 constants ----------------------------------------------------------------

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF_SIZE = 128;
inline constexpr int SLOTS = 8;      // B = 8 (1 anchor + 7 draft slots)
inline constexpr int HQ = 32;        // Query heads
inline constexpr int HKV = 8;        // KV heads
inline constexpr int HD = 128;       // Head dimension
inline constexpr int G_RATIO = HQ / HKV; // 4
inline constexpr int NR = SLOTS * G_RATIO; // 32 query rows per KV head
inline constexpr int WIN_DEFAULT = 2048;
inline constexpr int RING_DEFAULT = 4096;
inline constexpr int NCH_MAX = 1024;
inline constexpr int SEL_E = 2304;
inline constexpr int SEL_R = 256;
inline constexpr int FFN_F = 6912;

inline constexpr size_t ALIGN_F32 = 4;
inline constexpr size_t ALIGN_H16_VEC = 16; // Required for 16-byte vec<half, 8> K/V loads & dspreg X loads
inline constexpr size_t ALIGN_W = ink::dspreg::ALIGN_W; // 32

#ifdef INK_NO_FMA
inline constexpr bool DEFAULT_USE_FMA = false;
#else
inline constexpr bool DEFAULT_USE_FMA = true;
#endif

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
}

inline bool mul4_ok(size_t a, size_t b, size_t c, size_t d, size_t &out) noexcept {
    size_t abc = 0;
    return mul3_ok(a, b, c, abc) && mul_ok(abc, d, out);
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t x = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - x;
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

inline bool is_pow2(size_t v) noexcept { return v != 0 && (v & (v - 1u)) == 0; }

// Exact host-side FMA / non-FMA multiply-add helper matching device `USE_FMA` behavior.
template <bool USE_FMA>
inline float host_mac(float a, float b, float acc) noexcept {
    if constexpr (USE_FMA) {
        return std::fma(a, b, acc);
    } else {
        const float prod = a * b;
        return acc + prod;
    }
}

} // namespace detail

// ================================================================================================================
// TARGET 1: df2_sel_gate via ink::dspreg::DspFfnRegK<8> (N=256, K=2304, KS=8, 0 spills, 4 KiB SLM)
// ================================================================================================================

struct SelGateFastPlanInput {
    int n_draft = 0;                  // Active draft slots in [1, 8] (canonically 1..7)
    int E = 0;                        // Hidden size > 0, multiple of 32 (canonically 2304)
    int R = 0;                        // Selector rank > 0, multiple of 16 (canonically 256)
    int KS = 8;                       // K-split for dspreg (2 or 8; must divide E / 32)
    bool preconverted_h16 = false;    // If true, yh16 already holds [8][E] FP16 (rows >= n_draft zeroed)

    const uint8_t *W_repacked = nullptr; // Repacked 544 B/tile Q8_0 weights (32-byte aligned)
    size_t w_bytes = 0;

    const float *y_f32 = nullptr;     // Contiguous FP32 [n_draft][E] (required when !preconverted_h16)
    size_t y_f32_elems = 0;

    uint16_t *yh16 = nullptr;         // 16-byte aligned FP16 [8][E] (scratch when !preconverted_h16, input otherwise)
    size_t yh16_elems = 0;

    float *gate_out = nullptr;        // FP32 [8][R] output (rows 0..n_draft-1 are draft gates; rows n_draft..7 pad)
    size_t gate_out_elems = 0;
};

class SelGateFastPlan {
  public:
    SelGateFastPlan() = delete;
    SelGateFastPlan(const SelGateFastPlan &) = default;
    SelGateFastPlan(SelGateFastPlan &&) = default;
    SelGateFastPlan &operator=(const SelGateFastPlan &) = delete;
    SelGateFastPlan &operator=(SelGateFastPlan &&) = delete;

    static bool validate(const SelGateFastPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (in.n_draft < 1 || in.n_draft > SLOTS) return fail("n_draft must be in [1, 8]");
        if (in.E <= 0 || (in.E % ink::dspreg::TILE_K) != 0) return fail("E must be a positive multiple of 32");
        if (in.R <= 0 || (in.R % ink::dspreg::TILE_ROWS) != 0) return fail("R must be a positive multiple of 16");
        if (!ink::dspreg::ks_ok(in.KS)) return fail("KS must be 2 or 8");

        ink::dspreg::PlanInput di{};
        di.N = in.R;
        di.K = in.E;
        di.KS = in.KS;
        di.W = in.W_repacked;
        di.w_bytes = in.w_bytes;
        di.X = in.yh16;
        di.x_elems = in.yh16_elems;
        di.Y = in.gate_out;
        di.y_elems = in.gate_out_elems;
        const char *dsp_why = nullptr;
        if (!ink::dspreg::Plan::validate(di, &dsp_why)) {
            return fail(dsp_why ? dsp_why : "dspreg Plan validation failed");
        }

        size_t yh_cap_bytes = 0;
        if (!detail::mul_ok(in.yh16_elems, sizeof(uint16_t), yh_cap_bytes)) {
            return fail("yh16 byte size overflow");
        }
        size_t go_cap_bytes = 0;
        if (!detail::mul_ok(in.gate_out_elems, sizeof(float), go_cap_bytes)) {
            return fail("gate_out byte size overflow");
        }

        if (!in.preconverted_h16) {
            if (!in.y_f32) return fail("y_f32 is null when preconverted_h16 is false");
            if (!detail::aligned_ok(in.y_f32, ALIGN_F32)) return fail("y_f32 must be 4-byte aligned");
            size_t y_need = 0, y_cap_bytes = 0;
            if (!detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(in.E), y_need) ||
                !detail::mul_ok(in.y_f32_elems, sizeof(float), y_cap_bytes)) {
                return fail("y_f32 byte size overflow");
            }
            if (in.y_f32_elems < y_need) return fail("y_f32_elems smaller than n_draft * E");
            if (!detail::range_ok(in.y_f32, y_cap_bytes)) return fail("y_f32 extent overflows address space");
            if (detail::ranges_overlap(in.yh16, yh_cap_bytes, in.W_repacked, in.w_bytes)) {
                return fail("yh16 overlaps W_repacked");
            }
            if (detail::ranges_overlap(in.yh16, yh_cap_bytes, in.y_f32, y_cap_bytes)) {
                return fail("yh16 overlaps y_f32");
            }
            if (detail::ranges_overlap(in.gate_out, go_cap_bytes, in.y_f32, y_cap_bytes)) {
                return fail("gate_out overlaps y_f32");
            }
        }
        return true;
    }

    static SelGateFastPlan make(const SelGateFastPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2fast::SelGateFastPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        ink::dspreg::PlanInput di{};
        di.N = in.R;
        di.K = in.E;
        di.KS = in.KS;
        di.W = in.W_repacked;
        di.w_bytes = in.w_bytes;
        di.X = in.yh16;
        di.x_elems = in.yh16_elems;
        di.Y = in.gate_out;
        di.y_elems = in.gate_out_elems;
        return SelGateFastPlan(in, ink::dspreg::Plan::make(di));
    }

    int n_draft() const noexcept { return in_.n_draft; }
    int E() const noexcept { return in_.E; }
    int R() const noexcept { return in_.R; }
    int KS() const noexcept { return in_.KS; }
    bool preconverted_h16() const noexcept { return in_.preconverted_h16; }
    const uint8_t *W_repacked() const noexcept { return in_.W_repacked; }
    const float *y_f32() const noexcept { return in_.y_f32; }
    uint16_t *yh16() const noexcept { return in_.yh16; }
    float *gate_out() const noexcept { return in_.gate_out; }
    const ink::dspreg::Plan &dspreg_plan() const noexcept { return dsp_plan_; }

  private:
    SelGateFastPlan(const SelGateFastPlanInput &in, const ink::dspreg::Plan &dp) noexcept
        : in_(in), dsp_plan_(dp) {}
    SelGateFastPlanInput in_;
    ink::dspreg::Plan dsp_plan_;
};

// Exact host reference for Target 1 (cast + zero-pad to FP16, then ink::dspreg::run_host).
inline void sel_gate_fast_host(const SelGateFastPlan &plan) noexcept {
    if (!plan.preconverted_h16()) {
        const size_t active = static_cast<size_t>(plan.n_draft()) * static_cast<size_t>(plan.E());
        const size_t total = static_cast<size_t>(SLOTS) * static_cast<size_t>(plan.E());
        const float *src = plan.y_f32();
        uint16_t *dst = plan.yh16();
        for (size_t i = 0; i < active; ++i) {
            dst[i] = ink::dspreg::f32_to_f16_bits(src[i]);
        }
        for (size_t i = active; i < total; ++i) {
            dst[i] = 0u;
        }
    }
    ink::dspreg::run_host(plan.dspreg_plan());
}

// ================================================================================================================
// TARGET 2: df2_attn Occupancy-Optimized Non-Causal SWA-2048 Attention (RH=8, NRH=4, adaptive CH in {32, 64, 128})
// ================================================================================================================

constexpr bool attn_ch_ok(int ch) noexcept { return ch == 32 || ch == 64 || ch == 128; }
constexpr bool attn_rh_ok(int rh) noexcept { return rh == 8; } // Strictly RH=8 -> SLM <= 8,288 B (<= 16 KiB)

// Adaptive key chunk size policy maximizing XVE occupancy while bounding AttnCombK fold depth (<= 17):
//   - nk <= 512  (and nch_cap >= 16): CH = 32  (64..512 WGs = 512..4096 SG16s; 4x-8x incumbent occupancy!)
//   - nk <= 1024 (and nch_cap >= 16): CH = 64  (256..512 WGs = 2048..4096 SG16s; 4x incumbent occupancy!)
//   - nk > 1024                     : CH = 128 (288..544 WGs = 2304..4352 SG16s; 2x incumbent WGs, same nch<=17!)
constexpr int choose_attn_ch(int64_t nk, int nch_cap) noexcept {
    if (nk <= 512 && nch_cap >= 16) return 32;
    if (nk <= 1024 && nch_cap >= 16) return 64;
    return 128;
}

struct AttnFastPlanInput {
    int P0 = -1;        // Anchor position >= 0
    int win = WIN_DEFAULT; // Sliding window size > 0 (2048)
    int km = RING_DEFAULT - 1; // Ring mask (ring_slots - 1; ring_slots must be power of 2 >= nctx)
    int ch = 0;         // 0 = auto (choose_attn_ch), or explicit 32 / 64 / 128
    int rh = 8;         // Rows per WG: must be 8 (NRH=4, SLM = 8,288 B)
    int nch_cap = 0;    // Allocated chunk capacity of pO/pM/pL (1..NCH_MAX)
    bool use_fma = DEFAULT_USE_FMA; // Matches build mode (true in FMA build, false in -DINK_NO_FMA)

    const float *q = nullptr;       // [B][HQ][HD]
    size_t q_elems = 0;
    const float *k = nullptr;       // [B][HKV][HD]
    size_t k_elems = 0;
    const float *v = nullptr;       // [B][HKV][HD]
    size_t v_elems = 0;

    const uint16_t *K = nullptr;    // [ring_slots][HKV * HD] FP16 (16-byte aligned)
    size_t K_elems = 0;
    const uint16_t *Vv = nullptr;   // [ring_slots][HKV * HD] FP16 (16-byte aligned)
    size_t Vv_elems = 0;

    float *pO = nullptr;            // [HKV][NR][nch_cap][HD]
    size_t pO_elems = 0;
    float *pM = nullptr;            // [HKV][NR][nch_cap]
    size_t pM_elems = 0;
    float *pL = nullptr;            // [HKV][NR][nch_cap]
    size_t pL_elems = 0;

    uint16_t *ah = nullptr;         // Optional [B][HQ * HD] FP16 output of combine (16-byte aligned when non-null)
    size_t ah_elems = 0;
};

class AttnFastPlan {
  public:
    AttnFastPlan() = delete;
    AttnFastPlan(const AttnFastPlan &) = default;
    AttnFastPlan(AttnFastPlan &&) = default;
    AttnFastPlan &operator=(const AttnFastPlan &) = delete;
    AttnFastPlan &operator=(AttnFastPlan &&) = delete;

    static bool validate(const AttnFastPlanInput &in, const char **why = nullptr, bool require_ah = false) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (in.P0 < 0 || in.P0 > INT_MAX - SLOTS) return fail("P0 must be in [0, INT_MAX - 8]");
        if (in.win <= 0) return fail("win must be positive");
        if (in.km < 0) return fail("km must be non-negative");
        const size_t ring_slots = static_cast<size_t>(in.km) + 1u;
        if (!detail::is_pow2(ring_slots)) return fail("km + 1 (ring_slots) must be a power of 2");
        if (in.nch_cap < 1 || in.nch_cap > NCH_MAX) return fail("nch_cap must be in [1, NCH_MAX]");
        if (!attn_rh_ok(in.rh)) return fail("rh must be 8 (SLM <= 8,288 B)");

        const int64_t lo64 = std::max<int64_t>(0, static_cast<int64_t>(in.P0) - static_cast<int64_t>(in.win) + 1);
        const int64_t nctx64 = static_cast<int64_t>(in.P0) - lo64;
        const int64_t nk64 = nctx64 + SLOTS;
        if (nctx64 < 0 || nk64 > static_cast<int64_t>(INT_MAX)) return fail("nk overflow");
        if (nctx64 > 0 && static_cast<size_t>(nctx64) > ring_slots) return fail("ring_slots smaller than nctx");

        const int ch = (in.ch == 0) ? choose_attn_ch(nk64, in.nch_cap) : in.ch;
        if (!attn_ch_ok(ch)) return fail("ch must be 0 (auto), 32, 64, or 128");

        const int64_t ch_cap = static_cast<int64_t>(ch) * static_cast<int64_t>(in.nch_cap);
        const int64_t mult = std::max<int64_t>(1, (nk64 + ch_cap - 1) / ch_cap);
        if (mult > (std::numeric_limits<int64_t>::max() / ch)) return fail("span overflow");
        const int64_t span64 = mult * static_cast<int64_t>(ch);
        if (span64 > (std::numeric_limits<int64_t>::max() / static_cast<int64_t>(in.nch_cap + 1))) {
            return fail("span * nch overflow");
        }
        const int nch = static_cast<int>((nk64 + span64 - 1) / span64);
        if (nch < 1 || nch > in.nch_cap) return fail("computed nch out of range");

        const int nrh = NR / in.rh;
        size_t total_wi = 0;
        if (!detail::mul4_ok(static_cast<size_t>(HKV), static_cast<size_t>(nch), static_cast<size_t>(nrh),
                             static_cast<size_t>(HD), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }

        if (!in.q || !in.k || !in.v || !in.K || !in.Vv || !in.pO || !in.pM || !in.pL) {
            return fail("required buffer pointer is null");
        }
        if (!detail::aligned_ok(in.q, ALIGN_F32) || !detail::aligned_ok(in.k, ALIGN_F32) ||
            !detail::aligned_ok(in.v, ALIGN_F32) || !detail::aligned_ok(in.pO, ALIGN_F32) ||
            !detail::aligned_ok(in.pM, ALIGN_F32) || !detail::aligned_ok(in.pL, ALIGN_F32)) {
            return fail("FP32 buffer pointer misaligned (need 4-byte alignment)");
        }
        if (!detail::aligned_ok(in.K, ALIGN_H16_VEC) || !detail::aligned_ok(in.Vv, ALIGN_H16_VEC)) {
            return fail("K and Vv ring pointers must be 16-byte aligned");
        }

        const size_t q_need = static_cast<size_t>(SLOTS) * HQ * HD;
        const size_t kv_need = static_cast<size_t>(SLOTS) * HKV * HD;
        size_t ring_need = 0;
        if (!detail::mul_ok(ring_slots, static_cast<size_t>(HKV * HD), ring_need)) {
            return fail("ring buffer size overflow");
        }
        size_t pO_need = 0, pML_need = 0;
        if (!detail::mul4_ok(static_cast<size_t>(HKV), static_cast<size_t>(NR), static_cast<size_t>(nch),
                             static_cast<size_t>(HD), pO_need) ||
            !detail::mul3_ok(static_cast<size_t>(HKV), static_cast<size_t>(NR), static_cast<size_t>(nch), pML_need)) {
            return fail("partial buffer size overflow");
        }

        if (in.q_elems < q_need) return fail("q_elems smaller than B * HQ * HD");
        if (in.k_elems < kv_need) return fail("k_elems smaller than B * HKV * HD");
        if (in.v_elems < kv_need) return fail("v_elems smaller than B * HKV * HD");
        if (nctx64 > 0 && in.K_elems < ring_need) return fail("K_elems smaller than ring_slots * HKV * HD");
        if (nctx64 > 0 && in.Vv_elems < ring_need) return fail("Vv_elems smaller than ring_slots * HKV * HD");
        if (in.pO_elems < pO_need) return fail("pO_elems smaller than HKV * NR * nch * HD");
        if (in.pM_elems < pML_need) return fail("pM_elems smaller than HKV * NR * nch");
        if (in.pL_elems < pML_need) return fail("pL_elems smaller than HKV * NR * nch");

        size_t q_b = 0, k_b = 0, v_b = 0, K_b = 0, Vv_b = 0, pO_b = 0, pM_b = 0, pL_b = 0;
        if (!detail::mul_ok(in.q_elems, sizeof(float), q_b) ||
            !detail::mul_ok(in.k_elems, sizeof(float), k_b) ||
            !detail::mul_ok(in.v_elems, sizeof(float), v_b) ||
            !detail::mul_ok(in.K_elems, sizeof(uint16_t), K_b) ||
            !detail::mul_ok(in.Vv_elems, sizeof(uint16_t), Vv_b) ||
            !detail::mul_ok(in.pO_elems, sizeof(float), pO_b) ||
            !detail::mul_ok(in.pM_elems, sizeof(float), pM_b) ||
            !detail::mul_ok(in.pL_elems, sizeof(float), pL_b)) {
            return fail("buffer byte capacity overflow");
        }
        if (!detail::range_ok(in.q, q_b) || !detail::range_ok(in.k, k_b) || !detail::range_ok(in.v, v_b) ||
            !detail::range_ok(in.K, K_b) || !detail::range_ok(in.Vv, Vv_b) ||
            !detail::range_ok(in.pO, pO_b) || !detail::range_ok(in.pM, pM_b) || !detail::range_ok(in.pL, pL_b)) {
            return fail("buffer extent overflows address space");
        }

        const void *outs[3] = {in.pO, in.pM, in.pL};
        const size_t out_bs[3] = {pO_b, pM_b, pL_b};
        const void *ins[5] = {in.q, in.k, in.v, in.K, in.Vv};
        const size_t in_bs[5] = {q_b, k_b, v_b, K_b, Vv_b};
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (detail::ranges_overlap(outs[a], out_bs[a], outs[b], out_bs[b])) {
                    return fail("partial output buffers (pO/pM/pL) overlap each other");
                }
            }
            for (int c = 0; c < 5; ++c) {
                if (detail::ranges_overlap(outs[a], out_bs[a], ins[c], in_bs[c])) {
                    return fail("partial output buffer overlaps input buffer");
                }
            }
        }

        if (require_ah || in.ah != nullptr) {
            if (!in.ah) return fail("ah is null when combine output is required");
            if (!detail::aligned_ok(in.ah, ALIGN_H16_VEC)) return fail("ah must be 16-byte aligned");
            if (in.ah_elems < q_need) return fail("ah_elems smaller than B * HQ * HD");
            size_t ah_b = 0;
            if (!detail::mul_ok(in.ah_elems, sizeof(uint16_t), ah_b) || !detail::range_ok(in.ah, ah_b)) {
                return fail("ah byte extent overflow");
            }
            for (int a = 0; a < 3; ++a) {
                if (detail::ranges_overlap(in.ah, ah_b, outs[a], out_bs[a])) {
                    return fail("ah overlaps partial buffer (pO/pM/pL)");
                }
            }
            for (int c = 0; c < 5; ++c) {
                if (detail::ranges_overlap(in.ah, ah_b, ins[c], in_bs[c])) {
                    return fail("ah overlaps input buffer");
                }
            }
        }

        return true;
    }

    static AttnFastPlan make(const AttnFastPlanInput &in, bool require_ah = false) {
        const char *why = nullptr;
        if (!validate(in, &why, require_ah)) {
            throw std::invalid_argument(std::string("ink::df2fast::AttnFastPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return AttnFastPlan(in);
    }

    int64_t P0() const noexcept { return static_cast<int64_t>(in_.P0); }
    int64_t win() const noexcept { return static_cast<int64_t>(in_.win); }
    int64_t lo() const noexcept { return lo_; }
    int64_t nctx() const noexcept { return nctx_; }
    int64_t nk() const noexcept { return nk_; }
    int64_t km() const noexcept { return static_cast<int64_t>(in_.km); }
    int kd() const noexcept { return HKV * HD; }
    int ch() const noexcept { return ch_; }
    int rh() const noexcept { return in_.rh; }
    int nrh() const noexcept { return NR / in_.rh; }
    int64_t span() const noexcept { return span_; }
    int nch() const noexcept { return nch_; }
    bool use_fma() const noexcept { return in_.use_fma; }
    float scale() const noexcept { return scale_; }
    size_t ngroups() const noexcept {
        return static_cast<size_t>(HKV) * static_cast<size_t>(nch_) * static_cast<size_t>(nrh());
    }
    size_t slm_bytes() const noexcept {
        // qs[RH*HD] + ps[WG*RH] + rs[3*RH] floats (strictly 8,288 B for RH=8)
        return static_cast<size_t>(in_.rh * HD + HD * in_.rh + 3 * in_.rh) * sizeof(float);
    }

    const float *q() const noexcept { return in_.q; }
    const float *k() const noexcept { return in_.k; }
    const float *v() const noexcept { return in_.v; }
    const uint16_t *K() const noexcept { return in_.K; }
    const uint16_t *Vv() const noexcept { return in_.Vv; }
    float *pO() const noexcept { return in_.pO; }
    float *pM() const noexcept { return in_.pM; }
    float *pL() const noexcept { return in_.pL; }
    uint16_t *ah() const noexcept { return in_.ah; }

  private:
    explicit AttnFastPlan(const AttnFastPlanInput &in) noexcept : in_(in) {
        const int64_t p0_64 = static_cast<int64_t>(in.P0);
        const int64_t win_64 = static_cast<int64_t>(in.win);
        lo_ = std::max<int64_t>(0, p0_64 - win_64 + 1);
        nctx_ = p0_64 - lo_;
        nk_ = nctx_ + SLOTS;
        ch_ = (in.ch == 0) ? choose_attn_ch(nk_, in.nch_cap) : in.ch;
        const int64_t ch_cap = static_cast<int64_t>(ch_) * static_cast<int64_t>(in.nch_cap);
        const int64_t mult = std::max<int64_t>(1, (nk_ + ch_cap - 1) / ch_cap);
        span_ = mult * static_cast<int64_t>(ch_);
        nch_ = static_cast<int>((nk_ + span_ - 1) / span_);
        scale_ = 1.0f / std::sqrt(static_cast<float>(HD));
    }

    AttnFastPlanInput in_;
    int64_t lo_ = 0;
    int64_t nctx_ = 0;
    int64_t nk_ = 0;
    int ch_ = 0;
    int64_t span_ = 0;
    int nch_ = 0;
    float scale_ = 0.0f;
};

// Exact host emulation of AttnSpanFastK<CH, RH, USE_FMA> (mirrors every loop, D-split reduction, SWA mask, and FMA).
namespace detail {

template <int CH, int RH, bool USE_FMA>
inline void attn_span_fast_host_impl(const AttnFastPlan &plan) noexcept {
    static_assert(RH == 8, "attn_span_fast_host_impl: RH must be 8");
    constexpr int NRH = NR / RH;
    constexpr int WG = HD;
    constexpr int DK_SPLIT = WG / CH;
    constexpr int D_PER_SG = HD / DK_SPLIT;
    constexpr int KEYS_PER_LANE = CH / SG_SIZE;

    const float *q = plan.q();
    const float *k = plan.k();
    const float *v = plan.v();
    const uint16_t *K = plan.K();
    const uint16_t *Vv = plan.Vv();
    float *pO = plan.pO();
    float *pM = plan.pM();
    float *pL = plan.pL();

    const int64_t P0 = plan.P0();
    const int64_t win = plan.win();
    const int64_t lo = plan.lo();
    const int64_t nctx = plan.nctx();
    const int64_t nk = plan.nk();
    const int64_t km = plan.km();
    const int kd = plan.kd();
    const int64_t span = plan.span();
    const int nch = plan.nch();
    const float scale = plan.scale();

    const size_t ng = plan.ngroups();
    float qs[RH * HD];
    float ps[DK_SPLIT * RH * CH];
    float rs[3 * RH];
    float acc[HD][RH];

    for (size_t gi = 0; gi < ng; ++gi) {
        const int rh = static_cast<int>(gi % static_cast<size_t>(NRH));
        const int tmp = static_cast<int>(gi / static_cast<size_t>(NRH));
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;

        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            const size_t q_row =
                (static_cast<size_t>(rg / G_RATIO) * HQ + static_cast<size_t>(kvh * G_RATIO + (rg % G_RATIO))) * HD;
            for (int dd = 0; dd < HD; ++dd) {
                qs[r * HD + dd] = q[q_row + dd] * scale;
            }
            rs[r] = -std::numeric_limits<float>::infinity();
            rs[RH + r] = 0.0f;
            rs[2 * RH + r] = 0.0f;
            for (int dd = 0; dd < HD; ++dd) acc[dd][r] = 0.0f;
        }

        const int64_t j0 = static_cast<int64_t>(c) * span;
        const int64_t j1 = std::min(nk, j0 + span);

        for (int64_t sb = j0; sb < j1; sb += CH) {
            const int nkc = static_cast<int>(std::min<int64_t>(CH, j1 - sb));

            // Scores: (kg, ds, ln)
            for (int kg = 0; kg < CH / SG_SIZE; ++kg) {
                for (int ds = 0; ds < DK_SPLIT; ++ds) {
                    const int d_start = ds * D_PER_SG;
                    const int d_end = d_start + D_PER_SG;
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int kk = kg * SG_SIZE + ln;
                        const int64_t j = sb + static_cast<int64_t>(std::min(kk, nkc - 1));
                        const bool cache = (j < nctx);

                        float sv[RH];
                        for (int r = 0; r < RH; ++r) sv[r] = 0.0f;
                        if (cache) {
                            const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                            const uint16_t *kp = K + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                            for (int d0 = d_start; d0 < d_end; d0 += SG_SIZE) {
                                float kv[SG_SIZE];
                                for (int w = 0; w < SG_SIZE; ++w) kv[w] = ink::dspreg::f16_to_f32(kp[d0 + w]);
                                for (int u = 0; u < SG_SIZE; ++u) {
                                    for (int r = 0; r < RH; ++r) {
                                        sv[r] = host_mac<USE_FMA>(qs[r * HD + d0 + u], kv[u], sv[r]);
                                    }
                                }
                            }
                        } else {
                            const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                            for (int d0 = d_start; d0 < d_end; d0 += SG_SIZE) {
                                float kv[SG_SIZE];
                                for (int w = 0; w < SG_SIZE; ++w) kv[w] = kf[d0 + w];
                                for (int u = 0; u < SG_SIZE; ++u) {
                                    for (int r = 0; r < RH; ++r) {
                                        sv[r] = host_mac<USE_FMA>(qs[r * HD + d0 + u], kv[u], sv[r]);
                                    }
                                }
                            }
                        }

                        const bool valid_key = (kk < nkc);
                        const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
                        const bool is_cached = valid_key && (j_raw64 < nctx);
                        const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
                        for (int r = 0; r < RH; ++r) {
                            const int slot = (r_base + r) / G_RATIO;
                            const bool swa_masked =
                                is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                            const bool keep = valid_key && !swa_masked;
                            if constexpr (DK_SPLIT == 1) {
                                ps[r * CH + kk] = keep ? sv[r] : -std::numeric_limits<float>::infinity();
                            } else {
                                const float mv = (ds == 0) ? -std::numeric_limits<float>::infinity() : 0.0f;
                                ps[(ds * RH + r) * CH + kk] = keep ? sv[r] : mv;
                            }
                        }
                    }
                }
            }

            // Softmax per row
            for (int r = 0; r < RH; ++r) {
                float s_row[CH];
                float m = -std::numeric_limits<float>::infinity();
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    float lm = -std::numeric_limits<float>::infinity();
                    for (int t = 0; t < KEYS_PER_LANE; ++t) {
                        const int i = ln + t * SG_SIZE;
                        float val = ps[r * CH + i];
                        if constexpr (DK_SPLIT == 2) {
                            val = val + ps[(RH + r) * CH + i];
                        } else if constexpr (DK_SPLIT == 4) {
                            const float s01 = val + ps[(RH + r) * CH + i];
                            const float s23 = ps[(2 * RH + r) * CH + i] + ps[(3 * RH + r) * CH + i];
                            val = s01 + s23;
                        }
                        s_row[i] = val;
                        lm = std::max(lm, val);
                    }
                    m = std::max(m, lm);
                }
                const float mo = rs[r];
                const float mn = std::max(mo, m);
                float lane_su[SG_SIZE];
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    float lsu = 0.0f;
                    for (int t = 0; t < KEYS_PER_LANE; ++t) {
                        const int i = ln + t * SG_SIZE;
                        const float pv = (mn > -std::numeric_limits<float>::infinity())
                                             ? std::exp(s_row[i] - mn)
                                             : 0.0f;
                        ps[r * CH + i] = pv;
                        lsu = lsu + pv;
                    }
                    lane_su[ln] = lsu;
                }
                // 4-step butterfly tree reduction over 16 lanes (matches Xe2 SG16 reduce_over_group)
                for (int off = 1; off < SG_SIZE; off <<= 1) {
                    float next[SG_SIZE];
                    for (int ln = 0; ln < SG_SIZE; ++ln) next[ln] = lane_su[ln] + lane_su[ln ^ off];
                    for (int ln = 0; ln < SG_SIZE; ++ln) lane_su[ln] = next[ln];
                }
                const float su = lane_su[0];
                const float f = (mo > -std::numeric_limits<float>::infinity() &&
                                 mn > -std::numeric_limits<float>::infinity())
                                    ? std::exp(mo - mn)
                                    : 0.0f;
                rs[r] = mn;
                rs[RH + r] = rs[RH + r] * f + su;
                rs[2 * RH + r] = f;
            }

            // P.V (guard p_val != 0.0f so masked V NaN/Inf can never contaminate active slots via 0.0f * NaN)
            for (int dd = 0; dd < HD; ++dd) {
                for (int r = 0; r < RH; ++r) acc[dd][r] = acc[dd][r] * rs[2 * RH + r];
                for (int k0 = 0; k0 < nkc; k0 += SG_SIZE) {
                    const int blk_len = std::min(SG_SIZE, nkc - k0);
                    for (int u = 0; u < blk_len; ++u) {
                        const int64_t j = sb + static_cast<int64_t>(k0 + u);
                        float vv = 0.0f;
                        if (j < nctx) {
                            const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                            vv = ink::dspreg::f16_to_f32(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + dd]);
                        } else {
                            vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + dd];
                        }
                        for (int r = 0; r < RH; ++r) {
                            const float p_val = ps[r * CH + k0 + u];
                            const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                            acc[dd][r] = host_mac<USE_FMA>(p_val, v_m, acc[dd][r]);
                        }
                    }
                }
            }
        }

        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            const size_t base =
                (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c);
            for (int dd = 0; dd < HD; ++dd) {
                pO[base * HD + dd] = acc[dd][r];
            }
            pM[base] = rs[r];
            pL[base] = rs[RH + r];
        }
    }
}

} // namespace detail

inline void attn_span_fast_host(const AttnFastPlan &plan) {
    if (plan.rh() != 8) {
        throw std::invalid_argument("ink::df2fast::attn_span_fast_host: RH must be 8");
    }
    auto dispatch_fma = [&](auto ch_tag) {
        constexpr int CH = decltype(ch_tag)::value;
        if (plan.use_fma()) detail::attn_span_fast_host_impl<CH, 8, true>(plan);
        else detail::attn_span_fast_host_impl<CH, 8, false>(plan);
    };
    if (plan.ch() == 32) dispatch_fma(std::integral_constant<int, 32>{});
    else if (plan.ch() == 64) dispatch_fma(std::integral_constant<int, 64>{});
    else if (plan.ch() == 128) dispatch_fma(std::integral_constant<int, 128>{});
    else throw std::invalid_argument("ink::df2fast::attn_span_fast_host: unsupported CH");
}

// Exact host reference for AttnCombFastK (writes both optional FP32 out and FP16 ah).
inline void attn_comb_fast_host(const AttnFastPlan &plan, float *out_f32 = nullptr) {
    if (!plan.ah() && !out_f32) {
        throw std::invalid_argument("ink::df2fast::attn_comb_fast_host: both ah and out_f32 are null");
    }
    const int nch = plan.nch();
    const float *pO = plan.pO();
    const float *pM = plan.pM();
    const float *pL = plan.pL();
    uint16_t *ah = plan.ah();
    for (int gi = 0; gi < HKV * NR; ++gi) {
        const int kvh = gi / NR;
        const int rg = gi % NR;
        const float *m = pM + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *lsum = pL + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *o = pO + static_cast<size_t>(gi) * static_cast<size_t>(nch) * HD;

        float mx = -std::numeric_limits<float>::infinity();
        for (int cc = 0; cc < nch; ++cc) mx = std::max(mx, m[cc]);

        const size_t dst_row =
            static_cast<size_t>(rg / G_RATIO) * (HQ * HD) + static_cast<size_t>(kvh * G_RATIO + (rg % G_RATIO)) * HD;
        for (int dd = 0; dd < HD; ++dd) {
            float su = 0.0f;
            float ov = 0.0f;
            for (int cc = 0; cc < nch; ++cc) {
                const float f = (m[cc] > -std::numeric_limits<float>::infinity() &&
                                 mx > -std::numeric_limits<float>::infinity())
                                    ? std::exp(m[cc] - mx)
                                    : 0.0f;
                su = su + lsum[cc] * f;
                ov = ov + o[static_cast<size_t>(cc) * HD + dd] * f;
            }
            const float out_v = (su > 0.0f) ? (ov / su) : 0.0f;
            if (out_f32) out_f32[dst_row + dd] = out_v;
            if (ah) ah[dst_row + dd] = ink::dspreg::f32_to_f16_bits(out_v);
        }
    }
}

// ================================================================================================================
// TARGET 3 (Bonus): Fused DspFfnGateUpSiluK (KS=4 gate + KS=4 up in 1 WG -> FP16 gh, 4 KiB SLM, grf_size<128>)
// ================================================================================================================

inline constexpr int GUS_KS = 4; // 4 SGs for gate + 4 SGs for up = 8 SGs/WG = 128 work-items

struct GateUpSiluPlanInput {
    int N = 0; // FFN hidden dim > 0, multiple of 16 (canonically 6912)
    int K = 0; // Model dim > 0, multiple of 128 (so KB = K/32 divisible by 4; canonically 2304)

    const uint8_t *W_gate = nullptr; // Repacked 544 B/tile Q8_0 (32-byte aligned)
    size_t w_gate_bytes = 0;
    const uint8_t *W_up = nullptr;   // Repacked 544 B/tile Q8_0 (32-byte aligned)
    size_t w_up_bytes = 0;

    const uint16_t *X = nullptr;     // FP16 [8][K] (16-byte aligned)
    size_t x_elems = 0;

    uint16_t *GH = nullptr;          // FP16 [8][N] output (16-byte aligned)
    size_t gh_elems = 0;
};

class GateUpSiluPlan {
  public:
    GateUpSiluPlan() = delete;
    GateUpSiluPlan(const GateUpSiluPlan &) = default;
    GateUpSiluPlan(GateUpSiluPlan &&) = default;
    GateUpSiluPlan &operator=(const GateUpSiluPlan &) = delete;
    GateUpSiluPlan &operator=(GateUpSiluPlan &&) = delete;

    static bool validate(const GateUpSiluPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (in.N <= 0 || (in.N % ink::dspreg::TILE_ROWS) != 0) return fail("N must be a positive multiple of 16");
        if (in.K <= 0 || (in.K % (ink::dspreg::TILE_K * GUS_KS)) != 0) {
            return fail("K must be a positive multiple of 128 (so K/32 divisible by KS=4)");
        }
        const int ntiles = in.N / ink::dspreg::TILE_ROWS;
        size_t total_wi = 0;
        if (!detail::mul_ok(static_cast<size_t>(ntiles), static_cast<size_t>(ink::dspreg::WG_ITEMS), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }

        if (!in.W_gate || !in.W_up || !in.X || !in.GH) return fail("required pointer is null");
        if (!detail::aligned_ok(in.W_gate, ALIGN_W) || !detail::aligned_ok(in.W_up, ALIGN_W)) {
            return fail("W_gate and W_up must be 32-byte aligned");
        }
        if (!detail::aligned_ok(in.X, ALIGN_H16_VEC) || !detail::aligned_ok(in.GH, ALIGN_H16_VEC)) {
            return fail("X and GH must be 16-byte aligned");
        }

        size_t w_need = 0;
        if (!ink::dspreg::detail::tile_bytes_checked(in.N, in.K, w_need)) return fail("W byte size overflow");
        if (in.w_gate_bytes < w_need) return fail("w_gate_bytes smaller than (N/16)*(K/32)*544");
        if (in.w_up_bytes < w_need) return fail("w_up_bytes smaller than (N/16)*(K/32)*544");

        size_t x_need = 0, x_cap_b = 0, gh_need = 0, gh_cap_b = 0;
        if (!detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.K), x_need) ||
            !detail::mul_ok(in.x_elems, sizeof(uint16_t), x_cap_b) ||
            !detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.N), gh_need) ||
            !detail::mul_ok(in.gh_elems, sizeof(uint16_t), gh_cap_b)) {
            return fail("X or GH byte size overflow");
        }
        if (in.x_elems < x_need) return fail("x_elems smaller than 8 * K");
        if (in.gh_elems < gh_need) return fail("gh_elems smaller than 8 * N");

        if (!detail::range_ok(in.W_gate, in.w_gate_bytes) || !detail::range_ok(in.W_up, in.w_up_bytes) ||
            !detail::range_ok(in.X, x_cap_b) || !detail::range_ok(in.GH, gh_cap_b)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(in.GH, gh_cap_b, in.W_gate, in.w_gate_bytes) ||
            detail::ranges_overlap(in.GH, gh_cap_b, in.W_up, in.w_up_bytes) ||
            detail::ranges_overlap(in.GH, gh_cap_b, in.X, x_cap_b)) {
            return fail("GH overlaps W_gate, W_up, or X");
        }
        return true;
    }

    static GateUpSiluPlan make(const GateUpSiluPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2fast::GateUpSiluPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return GateUpSiluPlan(in);
    }

    int N() const noexcept { return in_.N; }
    int K() const noexcept { return in_.K; }
    int ntiles() const noexcept { return in_.N / ink::dspreg::TILE_ROWS; }
    int kb() const noexcept { return in_.K / ink::dspreg::TILE_K; }
    int kbs() const noexcept { return (in_.K / ink::dspreg::TILE_K) / GUS_KS; }
    int nwg() const noexcept { return ntiles(); }
    const uint8_t *W_gate() const noexcept { return in_.W_gate; }
    const uint8_t *W_up() const noexcept { return in_.W_up; }
    const uint16_t *X() const noexcept { return in_.X; }
    uint16_t *GH() const noexcept { return in_.GH; }

  private:
    explicit GateUpSiluPlan(const GateUpSiluPlanInput &in) noexcept : in_(in) {}
    GateUpSiluPlanInput in_;
};

// Exact host reference for DspFfnGateUpSiluK.
inline void gate_up_silu_host(const GateUpSiluPlan &plan) noexcept {
    const int N = plan.N();
    const int K = plan.K();
    const int ntiles = plan.ntiles();
    const int KB = plan.kb();
    const int kbs = plan.kbs();
    const uint8_t *Wg = plan.W_gate();
    const uint8_t *Wu = plan.W_up();
    const uint16_t *X = plan.X();
    uint16_t *GH = plan.GH();

    for (int nt = 0; nt < ntiles; ++nt) {
        float red[ink::dspreg::SLM_RED_FLOATS];
        for (int sgi = 0; sgi < ink::dspreg::WG_SG; ++sgi) {
            const bool is_up = (sgi >= GUS_KS);
            const int ks = sgi & (GUS_KS - 1);
            const uint8_t *W = is_up ? Wu : Wg;
            const int b0 = ks * kbs;
            const uint8_t *wt = W + ink::dspreg::tile_byte_offset(nt, KB, b0);

            float acc[SLOTS][SG_SIZE];
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) acc[t][ln] = 0.0f;

            for (int b = 0; b < kbs; ++b) {
                const uint8_t *tile = wt + static_cast<size_t>(b) * ink::dspreg::TILE_BYTES;
                const int kc = ink::dspreg::TILE_K * (b0 + b);
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    uint32_t bw0[8], bw1[8];
                    ink::dspreg::decode_tile_lane_bwords(tile, ln, bw0, bw1);
                    for (int t = 0; t < SLOTS; ++t) {
                        const uint16_t *xr0 =
                            X + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(kc);
                        const uint16_t *xr1 = xr0 + ink::dspreg::STEP_K;
                        acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr0, bw0, acc[t][ln]);
                        acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr1, bw1, acc[t][ln]);
                    }
                }
            }
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) red[sgi * 128 + t * 16 + ln] = acc[t][ln];
        }

        for (int li = 0; li < ink::dspreg::WG_ITEMS; ++li) {
            float g = 0.0f;
            float u = 0.0f;
            for (int k2 = 0; k2 < GUS_KS; ++k2) {
                g = g + red[k2 * 128 + li];
                u = u + red[(GUS_KS + k2) * 128 + li];
            }
            const float out_v = (g / (1.0f + std::exp(-g))) * u;
            GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
                ink::dspreg::f32_to_f16_bits(out_v);
        }
    }
}

// ================================================================================================================
// SYCL DEVICE KERNELS (grf_size<128>, reqd_sub_group_size(16), 0 spills)
// ================================================================================================================

#ifndef INK_DF2FAST_HOST_ONLY

// ---- Target 1 helper: Cast FP32 y[0..n_draft-1][E] -> FP16 yh16[0..7][E] with zero-padded tail slots ----------

struct CastPadF32ToH16K {
    static constexpr int WG = 128;

    const float *y_f32;
    sycl::half *yh16;
    size_t active_elems;
    size_t total_elems;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= total_elems) return;
        yh16[idx] = (idx < active_elems) ? static_cast<sycl::half>(y_f32[idx]) : static_cast<sycl::half>(0.0f);
    }
};

inline sycl::event launch_sel_gate_fast(sycl::queue &q, const SelGateFastPlan &plan,
                                        sycl::event *cast_ev_out = nullptr) {
    if (!plan.preconverted_h16()) {
        if (!q.is_in_order()) {
            throw std::invalid_argument("ink::df2fast::launch_sel_gate_fast: in-order queue required when casting");
        }
        const size_t active = static_cast<size_t>(plan.n_draft()) * static_cast<size_t>(plan.E());
        const size_t total = static_cast<size_t>(SLOTS) * static_cast<size_t>(plan.E());
        const size_t nwg = (total + CastPadF32ToH16K::WG - 1u) / CastPadF32ToH16K::WG;
        sycl::event cev = q.submit([&](sycl::handler &h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * CastPadF32ToH16K::WG), sycl::range<1>(CastPadF32ToH16K::WG)),
                CastPadF32ToH16K{plan.y_f32(), reinterpret_cast<sycl::half *>(plan.yh16()), active, total});
        });
        if (cast_ev_out) *cast_ev_out = cev;
    }
    return ink::dspreg::launch(q, plan.dspreg_plan());
}

// ---- Target 2 kernel: Occupancy-optimized non-causal SWA-2048 AttnSpanFastK<CH, RH, USE_FMA> -------------------

template <int CH, int RH = 8, bool USE_FMA = DEFAULT_USE_FMA>
struct AttnSpanFastK {
    static constexpr int G = G_RATIO;
    static constexpr int NRH = NR / RH;
    static constexpr int WG = HD;
    static constexpr int NSG = WG / SG_SIZE;
    static constexpr int DK_SPLIT = WG / CH;
    static constexpr int D_PER_SG = HD / DK_SPLIT;
    static constexpr int KEYS_PER_LANE = CH / SG_SIZE;
    static_assert(attn_ch_ok(CH) && attn_rh_ok(RH) && (NR % RH == 0) && (WG == HD) && (WG % CH == 0) &&
                      (CH % SG_SIZE == 0) && (HD % DK_SPLIT == 0) && (D_PER_SG % SG_SIZE == 0),
                  "AttnSpanFastK: geometry mismatch");

    const float *q;
    const float *k;
    const float *v;
    const sycl::half *K;
    const sycl::half *Vv;
    int64_t P0;
    int64_t win;
    int64_t lo;
    int64_t nctx;
    int64_t nk;
    int64_t km;
    int kd;
    int64_t span;
    int nch;
    float scale;
    float *pO;
    float *pM;
    float *pL;
    sycl::local_accessor<float, 1> qs; // [RH * HD]
    sycl::local_accessor<float, 1> ps; // [DK_SPLIT * RH * CH] == [WG * RH]
    sycl::local_accessor<float, 1> rs; // [3 * RH]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % NRH;
        const int tmp = gi / NRH;
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        for (int i = li; i < RH * HD; i += WG) {
            const int r = i / HD;
            const int dd = i % HD;
            const int rg = r_base + r;
            qs[i] = q[(static_cast<size_t>(rg / G) * HQ + static_cast<size_t>(kvh * G + (rg % G))) * HD + dd] * scale;
        }
        if (li < RH) {
            rs[li] = -INFINITY;
            rs[RH + li] = 0.0f;
            rs[2 * RH + li] = 0.0f;
        }

        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;

        const int64_t j0 = static_cast<int64_t>(c) * span;
        const int64_t j1 = (j0 + span < nk) ? (j0 + span) : nk;

        for (int64_t sb = j0; sb < j1; sb += CH) {
            const int nkc = static_cast<int>((j1 - sb < static_cast<int64_t>(CH)) ? (j1 - sb) : static_cast<int64_t>(CH));
            sycl::group_barrier(it.get_group());

            // 1. Q.K scores: DK_SPLIT sub-groups split HD=128 per 16-key group (0 idle SGs).
            {
                const int kg = sgi / DK_SPLIT;
                const int ds = sgi % DK_SPLIT;
                const int kk = kg * SG_SIZE + ln;
                const int d_start = ds * D_PER_SG;
                const int d_end = d_start + D_PER_SG;
                const int64_t j = sb + static_cast<int64_t>(sycl::min(kk, nkc - 1));
                const bool all_cached = (sb + static_cast<int64_t>(nkc) <= nctx);
                const bool cache = all_cached || (j < nctx);

                float sv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;

                for (int d0 = d_start; d0 < d_end; d0 += SG_SIZE) {
                    float kv[SG_SIZE];
                    if (cache) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        const sycl::half *kp = K + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                        const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>(kp + d0);
                        sycl::vec<sycl::half, 8> h0, h1;
                        h0.load(0, mp);
                        h1.load(1, mp);
#pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            kv[w] = static_cast<float>(h0[w]);
                            kv[8 + w] = static_cast<float>(h1[w]);
                        }
                    } else {
                        const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
#pragma unroll
                        for (int w = 0; w < SG_SIZE; ++w) kv[w] = kf[d0 + w];
                    }
                    // Converged across all 16 lanes before subgroup select_from_group!
                    float qv[RH];
#pragma unroll
                    for (int r = 0; r < RH; ++r) qv[r] = qs[r * HD + d0 + ln];
#pragma unroll
                    for (int u = 0; u < SG_SIZE; ++u) {
#pragma unroll
                        for (int r = 0; r < RH; ++r) {
                            const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                            if constexpr (USE_FMA) sv[r] = sycl::fma(q_val, kv[u], sv[r]);
                            else sv[r] = sv[r] + (q_val * kv[u]);
                        }
                    }
                }

                // Exact per-query SWA-2048 cutoff in int64 (zero signed overflow on padded lanes).
                const bool valid_key = (kk < nkc);
                const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
                const bool is_cached = valid_key && (j_raw64 < nctx);
                const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
#pragma unroll
                for (int r = 0; r < RH; ++r) {
                    const int slot = (r_base + r) / G;
                    const bool swa_masked = is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                    const bool keep = valid_key && !swa_masked;
                    if constexpr (DK_SPLIT == 1) {
                        ps[r * CH + kk] = keep ? sv[r] : -INFINITY;
                    } else {
                        const float mv = (ds == 0) ? -INFINITY : 0.0f;
                        ps[(ds * RH + r) * CH + kk] = keep ? sv[r] : mv;
                    }
                }
            }

            sycl::group_barrier(it.get_group());

            // 2. Online softmax + D-split score fold (RH=8: exactly 1 row per SG16, scores kept in registers).
            for (int r = sgi; r < RH; r += NSG) {
                float s_reg[KEYS_PER_LANE];
                float m = -INFINITY;
#pragma unroll
                for (int t = 0; t < KEYS_PER_LANE; ++t) {
                    const int i = ln + t * SG_SIZE;
                    float val = ps[r * CH + i];
                    if constexpr (DK_SPLIT == 2) {
                        val = val + ps[(RH + r) * CH + i];
                    } else if constexpr (DK_SPLIT == 4) {
                        const float s01 = val + ps[(RH + r) * CH + i];
                        const float s23 = ps[(2 * RH + r) * CH + i] + ps[(3 * RH + r) * CH + i];
                        val = s01 + s23;
                    }
                    s_reg[t] = val;
                    m = sycl::max(m, val);
                }
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = rs[r];
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
#pragma unroll
                for (int t = 0; t < KEYS_PER_LANE; ++t) {
                    const int i = ln + t * SG_SIZE;
                    const float pv = (mn > -INFINITY) ? sycl::exp(s_reg[t] - mn) : 0.0f;
                    ps[r * CH + i] = pv;
                    su = su + pv;
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                if (ln == 0) {
                    const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                    rs[r] = mn;
                    rs[RH + r] = rs[RH + r] * f + su;
                    rs[2 * RH + r] = f;
                }
            }

            sycl::group_barrier(it.get_group());

            // 3. P.V for dimension li across RH rows (guard p_val != 0.0f so masked V NaN/Inf never contaminates).
#pragma unroll
            for (int r = 0; r < RH; ++r) acc[r] = acc[r] * rs[2 * RH + r];

            for (int k0 = 0; k0 < nkc; k0 += SG_SIZE) {
                float pv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
                const int blk_len = sycl::min(SG_SIZE, nkc - k0);
                if (blk_len == SG_SIZE) {
                    const bool blk_cached = (sb + static_cast<int64_t>(k0 + SG_SIZE) <= nctx);
#pragma unroll 4
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const int64_t j = sb + static_cast<int64_t>(k0 + u);
                        float vv = 0.0f;
                        if (blk_cached || j < nctx) {
                            const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                            vv = static_cast<float>(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + li]);
                        } else {
                            vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                        }
#pragma unroll
                        for (int r = 0; r < RH; ++r) {
                            const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                            const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                            if constexpr (USE_FMA) acc[r] = sycl::fma(p_val, v_m, acc[r]);
                            else acc[r] = acc[r] + (p_val * v_m);
                        }
                    }
                } else {
                    for (int u = 0; u < blk_len; ++u) {
                        const int64_t j = sb + static_cast<int64_t>(k0 + u);
                        float vv = 0.0f;
                        if (j < nctx) {
                            const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                            vv = static_cast<float>(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + li]);
                        } else {
                            vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                        }
#pragma unroll
                        for (int r = 0; r < RH; ++r) {
                            const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                            const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                            if constexpr (USE_FMA) acc[r] = sycl::fma(p_val, v_m, acc[r]);
                            else acc[r] = acc[r] + (p_val * v_m);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            pO[((static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c)) *
                   HD +
               li] = acc[r];
        }
        if (li < RH) {
            const int rg = r_base + li;
            pM[(static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
               static_cast<size_t>(c)] = rs[li];
            pL[(static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
               static_cast<size_t>(c)] = rs[RH + li];
        }
    }
};

// Combine spans per (kvh, rg) directly into FP16 ah[B][HQ*HD] (identical layout & math to df2_detail::AttnCombK).
struct AttnCombFastK {
    static constexpr int G = G_RATIO;

    const float *pO;
    const float *pM;
    const float *pL;
    sycl::half *ah;
    int nch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / NR;
        const int rg = gi % NR;
        const int dd = static_cast<int>(it.get_local_id(0));
        const float *m = pM + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *lsum = pL + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *o = pO + static_cast<size_t>(gi) * static_cast<size_t>(nch) * HD;

        float mx = -INFINITY;
        for (int cc = 0; cc < nch; ++cc) mx = sycl::max(mx, m[cc]);
        float su = 0.0f;
        float ov = 0.0f;
        for (int cc = 0; cc < nch; ++cc) {
            const float f = (m[cc] > -INFINITY && mx > -INFINITY) ? sycl::exp(m[cc] - mx) : 0.0f;
            su = su + lsum[cc] * f;
            ov = ov + o[static_cast<size_t>(cc) * HD + dd] * f;
        }
        const float out_v = (su > 0.0f) ? (ov / su) : 0.0f;
        ah[static_cast<size_t>(rg / G) * (HQ * HD) + static_cast<size_t>(kvh * G + (rg % G)) * HD + dd] =
            static_cast<sycl::half>(out_v);
    }
};

template <int CH, int RH = 8, bool USE_FMA = DEFAULT_USE_FMA>
inline sycl::event launch_attn_span_fast_cfg(sycl::queue &q, const AttnFastPlan &plan) {
    if (plan.ch() != CH || plan.rh() != RH || plan.use_fma() != USE_FMA) {
        throw std::invalid_argument("ink::df2fast::launch_attn_span_fast_cfg: plan config mismatch");
    }
    using KTy = AttnSpanFastK<CH, RH, USE_FMA>;
    const size_t ng = plan.ngroups();
    return q.submit([&](sycl::handler &hd) {
        sycl::local_accessor<float, 1> qs(RH * HD, hd);
        sycl::local_accessor<float, 1> ps(KTy::WG * RH, hd);
        sycl::local_accessor<float, 1> rs(3 * RH, hd);
        hd.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(ng * KTy::WG), sycl::range<1>(KTy::WG)),
            KTy{plan.q(), plan.k(), plan.v(), reinterpret_cast<const sycl::half *>(plan.K()),
                reinterpret_cast<const sycl::half *>(plan.Vv()), plan.P0(), plan.win(), plan.lo(), plan.nctx(),
                plan.nk(), plan.km(), plan.kd(), plan.span(), plan.nch(), plan.scale(), plan.pO(), plan.pM(),
                plan.pL(), qs, ps, rs});
    });
}

// Lazy dynamic dispatch supports CH in {32, 64, 128} (only instantiated if called;
// dflash2.hpp calls launch_attn_span_fast_cfg<32, 8> and <64, 8> directly).
template <class = void>
inline sycl::event launch_attn_span_fast(sycl::queue &q, const AttnFastPlan &plan) {
    if (plan.rh() != 8 || plan.use_fma() != DEFAULT_USE_FMA) {
        throw std::invalid_argument(
            "ink::df2fast::launch_attn_span_fast: dynamic dispatch requires RH=8 and build-default USE_FMA");
    }
    if (plan.ch() == 32) return launch_attn_span_fast_cfg<32, 8, DEFAULT_USE_FMA>(q, plan);
    if (plan.ch() == 64) return launch_attn_span_fast_cfg<64, 8, DEFAULT_USE_FMA>(q, plan);
    if (plan.ch() == 128) return launch_attn_span_fast_cfg<128, 8, DEFAULT_USE_FMA>(q, plan);
    throw std::invalid_argument("ink::df2fast::launch_attn_span_fast: dynamic dispatch supports CH in {32, 64, 128}");
}

template <class = void>
inline sycl::event launch_attn_comb_fast(sycl::queue &q, const AttnFastPlan &plan) {
    if (!plan.ah()) {
        throw std::invalid_argument("ink::df2fast::launch_attn_comb_fast: plan.ah() is null");
    }
    return q.submit([&](sycl::handler &hd) {
        hd.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(HKV) * NR * HD), sycl::range<1>(HD)),
            AttnCombFastK{plan.pO(), plan.pM(), plan.pL(), reinterpret_cast<sycl::half *>(plan.ah()), plan.nch()});
    });
}

// ---- Target 3 (Bonus) kernel: Fused DspFfnGateUpSiluK (KS=4 gate + KS=4 up -> FP16 gh, 4 KiB SLM) --------------

struct DspFfnGateUpSiluK {
    static constexpr int T = SLOTS;
    static constexpr int NSG = ink::dspreg::WG_SG; // 8 (4 gate + 4 up)
    static constexpr int KS = GUS_KS;              // 4
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W_gate;
    const uint8_t *W_up;
    const uint16_t *X;
    sycl::half *GH;
    int N;
    int K;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red; // [8 * 128] = 4,096 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int nt = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const bool is_up = (sgi >= KS);
        const int ks = sgi & (KS - 1);

        ink::dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int b0 = ks * kbs;
        const uint8_t *W = is_up ? W_up : W_gate;
        const uint8_t *wt = W + ink::dspreg::tile_byte_offset(nt, KB, b0);

        ink::dspreg::detail::Uint8 cur_q = ink::dspreg::detail::load_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(ink::dspreg::detail::load_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(ink::dspreg::TILE_BYTES);

            const ink::dspreg::detail::Uint8 nxt_q = ink::dspreg::detail::load_tile_codes(nx);
            const uint16_t nxt_d_bits = ink::dspreg::detail::load_tile_scale_bits(nx);

            const int kc = ink::dspreg::TILE_K * (b0 + b);
            ink::dspreg::detail::Short8 a0, a1;
            ink::dspreg::detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

            const ink::dspreg::detail::Int8 b_step0 =
                ink::dspreg::detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
            acc = ink::dspreg::detail::dpas_f16_8x16x16(a0, b_step0, acc);

            const ink::dspreg::detail::Int8 b_step1 =
                ink::dspreg::detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
            acc = ink::dspreg::detail::dpas_f16_8x16x16(a1, b_step1, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            g = g + red[k2 * 128 + li];
            u = u + red[(KS + k2) * 128 + li];
        }
        const float out_v = (g / (1.0f + sycl::exp(-g))) * u;
        GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
            static_cast<sycl::half>(out_v);
    }
};

inline sycl::event launch_gate_up_silu(sycl::queue &q, const GateUpSiluPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(ink::dspreg::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(ink::dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(ink::dspreg::WG_ITEMS)),
            DspFfnGateUpSiluK{plan.W_gate(), plan.W_up(), plan.X(), reinterpret_cast<sycl::half *>(plan.GH()),
                              plan.N(), plan.K(), plan.kb(), plan.kbs(), red});
    });
}

#endif // INK_DF2FAST_HOST_ONLY

} // namespace ink::df2fast
