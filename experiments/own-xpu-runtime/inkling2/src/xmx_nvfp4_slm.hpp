#pragma once
// xmx_nvfp4_slm.hpp: Win #50A (XSmall3SLM) — Work-Group-Flipped Parallel-K SLM-Folded NVFP4 MoE (namespace ink::nvsp).
//
// Replaces the DRAM S-buffer ping-pong in M = 2..8 NVFP4 MoE (XSmall3S<0> -> S -> mfo::ROW_C2 -> Hp, and
// XSmall3S<1> -> S -> YSeg ffn_tail / TP2LocalCombineSegK) with on-chip SLM folding while preserving 100% of
// XSmall3S's sub-group parallelism (zero straggler regression on skewed M = 5..8 tiles):
//
//   1. XSmall3SlmGu<IU> (MODE = 0, gate|up, NSEG = 9, cols = 2304, nff = 1152):
//      - Grid: nd_range<2>(range<2>(tiles, (nff / 16) * 9 * 16), range<2>(1, 9 * 16)) -> 144 work-items/WG (9 SG16s).
//      - Each WG owns (tile t, row-block pair rbk) across all 9 K-segments (seg = sgi in 0..8).
//      - Win #51A Branch-Split SLM: 9 * 8 * 16 floats = 4,608 B (fits inside an 8 KiB Xe2 hardware SLM slot ->
//        residency jumps from 4 WGs/core = 36/64 SGs [56%] at 16 KiB to 7 WGs/core = 63/64 SGs [98.4%] at 64 KiB SLM!).
//      - Zero recompute: s3_pack computes BOTH gate and up in registers; gate is written to 4,608 B SLM while up stays
//        in 8 SROA-scalarized registers (0 B private, 0 B spill). Barrier #1 -> Phase 2 folds gate into tg -> Barrier #2
//        -> up written to the same 4,608 B SLM -> Barrier #3 -> Phase 2 folds up into tu, applies act(tg, tu), and
//        writes 3-plane BF16 split3_store directly into Hp[(s0 + sub + seg) * nff + rbk * 16 + ln].
//      - 0 bank conflicts: lanes 0..15 write/read contiguous 64 B (even rows banks 0..15, odd rows banks 16..31).
//
//   2. XSmall3SlmDn<IU> (MODE = 1, down, NSEG = 5, cols = 1152, E = 2304):
//      - Grid: nd_range<2>(range<2>(tiles, (E / 32) * 5 * 16), range<2>(1, 5 * 16)) -> 80 work-items/WG (5 SG16s).
//      - Each WG owns (tile t, 32-col pair rbk) across all 5 K-segments (seg = sgi in 0..4; seg 4 has ns = 8 steps).
//      - SLM: 5 * 8 * 32 floats = 5,120 B (Xe2 SLM allocation granularity rounds up to 8 KiB/WG -> calculated
//        residency ceiling: up to 12 WGs/core = 60/64 SGs at 128 KiB SLM or 8 WGs/core = 40/64 SGs at 64 KiB SLM).
//      - 0 bank conflicts: identical 32-float row stride.
//      - Post-barrier: for r = seg; r < cnt; r += 5 folds s = 0..4 in strict ascending FP32 order from +0.0f and writes
//        coalesced 2 x 16 floats directly into flat contiguous Y[slots[s0 + r] * E + rbk * 32 + ln (+16)] (ldy == E,
//        eliminating ~240 MB/step of DRAM S/YSeg traffic; directly feeds flat fz::ffn_tail_reuse / fz::ffn_tail /
//        tp2m::TP2LocalCombineFlatK).
//
// Trusted-producer routing preconditions (produced on-device by moe_group / TP2FilterK):
//   - Live tile spans [tile_s0[t], tile_s0[t] + tile_n[t]) for t in [0, ntiles[0]) are pairwise disjoint and in bounds.
//   - For MODE = 1 (down), live original slot IDs slots[tile_s0[t] + r] are unique in [0, y_rows) and match sloc[]'s
//     bijection so concurrent work-groups never alias the same Y row and flat consumers read only written slots.
//   - For MODE = 0 (gate|up) with escale != nullptr, an out-of-range tile_exp[t] outside [0, ne) exits WG-uniformly
//     before the barrier without writing Hp, matching mfo::ROW_C2's invalid-expert skip.
//
// Bit-exactness (0 ULP in BOTH FMA and -DINK_NO_FMA builds):
//   - Phase 1 runs nvsp::s3_pack<M, IU> unchanged (exact same SEP_PACK scale expansion, DecPP, dpas_m<M>, c1 + c23).
//   - Phase 2 initializes accumulators to +0.0f (preserving exact signed-zero semantics vs mfo::sum_segments_9,
//     fz::combine_seg, and TP2LocalCombineSegK) and adds segments s = 0..NSEG-1 in strict ascending order.
//   - Phase 1 and Phase 2 live ranges are disjoint (escale / slots / Hp / Y loaded only after local_space barrier) ->
//     grf_size<128> with 0 spills.
//
// Build switches (zero leaked macros):
//   -DINK_NVSP_HOST_ONLY : pure host C++20 (no SYCL), for tools/test_xsmall3_slm.cpp (ASan/UBSan).
//   -DINK_NVSP_ISA_ONLY  : minimal SYCL device build (instantiates only XSmall3SlmGu & XSmall3SlmDn for ISA probes).

#include "xmx_nvfp4_scale_pack.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__clang__)
#define INK_NVSP_SLM_UNROLL _Pragma("unroll")
#else
#define INK_NVSP_SLM_UNROLL
#endif

namespace ink::nvsp {

// ---- Compile-time geometry & SLM layout constants ---------------------------------------------------------------

inline constexpr int SLM_GU_NSEG = 9;                            // Inkling-2-Mini NVFP4 gate|up: (2304 / 16) / 16 = 9
inline constexpr int SLM_DN_NSEG = 5;                            // Inkling-2-Mini NVFP4 down default: ceil((1152 / 16) / 16) = 5
inline constexpr int SLM_MMAX = S3_MMAX;                         // 8 rows max per SLM sub-pass
inline constexpr int SLM_TILE_MAX = 16;                          // MOE_TS = 16 max rows per tile (2 sub-passes of <= 8 rows)
inline constexpr int SLM_GU_STRIDE_ROW = 16;                     // 1 branch x 16 lanes (Win #51A branch-split SLM, 0 bank conflicts)
inline constexpr int SLM_GU_STRIDE_SEG = SLM_MMAX * SLM_GU_STRIDE_ROW; // 128 floats = 512 B per segment
inline constexpr int SLM_STRIDE_ROW = 32;                        // 2 branches x 16 lanes (DN SLM, 0 bank conflicts on Xe2 32-bank SLM)
inline constexpr int SLM_STRIDE_SEG = SLM_MMAX * SLM_STRIDE_ROW; // 256 floats = 1,024 B per segment
inline constexpr size_t SLM_GU_FLOATS = (size_t)SLM_GU_NSEG * (size_t)SLM_GU_STRIDE_SEG; // 1,152 floats = 4,608 B (fits 8 KiB slot!)
inline constexpr size_t SLM_DN_FLOATS = (size_t)SLM_DN_NSEG * (size_t)SLM_STRIDE_SEG;    // 1,280 floats = 5,120 B (fits 8 KiB slot!)
inline constexpr size_t SLM_GU_BYTES = SLM_GU_FLOATS * sizeof(float);
inline constexpr size_t SLM_DN_BYTES = SLM_DN_FLOATS * sizeof(float);

// Win #54 (n_ff-split MoE TP): supported DN segment counts {1, 2, 3, 5} for nff_loc in {256, 320, 576, 1152}.
constexpr bool slm_dn_nseg_ok(int nseg) noexcept {
    return nseg == 1 || nseg == 2 || nseg == 3 || nseg == 5;
}
constexpr int slm_dn_nseg_of(int cols) noexcept {
    return ((cols / 16) + SEG - 1) / SEG;
}
constexpr size_t slm_dn_floats_of(int nseg) noexcept {
    return (size_t)nseg * (size_t)SLM_STRIDE_SEG;
}
constexpr size_t slm_dn_bytes_of(int nseg) noexcept {
    return slm_dn_floats_of(nseg) * sizeof(float);
}

static_assert(SLM_GU_BYTES == 4608u && SLM_DN_BYTES == 5120u, "nvsp: XSmall3SLM byte budgets must stay 4,608 B / 5,120 B (both <= 8 KiB)");
static_assert(slm_dn_bytes_of(1) == 1024u && slm_dn_bytes_of(2) == 2048u &&
                  slm_dn_bytes_of(3) == 3072u && slm_dn_bytes_of(5) == 5120u,
              "nvsp: XSmall3SlmDn<IU, NSEG> byte budgets must stay <= 8 KiB");

// Exact mathematical upper bound on ntiles[0] for K routed slots across ne_loc local experts when every tile has
// max height H = SLM_MMAX (8, TP2RouteFilterK) or H = SLM_TILE_MAX (16, moe_group / rgo):
//   sum_{i: c_i > 0} ceil(c_i / 8) = m + sum floor((c_i - 1) / 8) <= m + floor((K - m) / 8),
// monotonically non-decreasing in m = |{i: c_i > 0}| <= min(K, ne_loc), maximized at m = min(K, ne_loc).
// Overflow-free for all int K, ne_loc (since m <= K and m + (K - m) / 8 <= K).
constexpr int slm_max_tiles(int K, int ne_loc) noexcept {
    if (K <= 0 || ne_loc <= 0) return 0;
    const int m = (K < ne_loc) ? K : ne_loc;
    return m + (K - m) / SLM_MMAX;
}

// Bank-conflict-free GU branch-split SLM float index for (seg, row, ln).
constexpr size_t slm_gu_index(int seg, int row, int ln) noexcept {
    return (size_t)seg * (size_t)SLM_GU_STRIDE_SEG + (size_t)row * (size_t)SLM_GU_STRIDE_ROW + (size_t)ln;
}

// Bank-conflict-free DN dual-branch SLM float index for (seg, row, branch, ln).
constexpr size_t slm_index(int seg, int row, int branch, int ln) noexcept {
    return (size_t)seg * (size_t)SLM_STRIDE_SEG + (size_t)row * (size_t)SLM_STRIDE_ROW + (size_t)branch * 16u + (size_t)ln;
}

// Steps covered by segment `seg` of a `steps`-step K dimension.
constexpr int slm_seg_ns(int steps, int seg) noexcept {
    const int k0 = seg * SEG;
    return imin(SEG, steps - k0);
}

// Strict ascending segment sum from +0.0f (preserves signed-zero semantics identical to mfo / fz::combine_seg / tp2m).
template <int NSEG>
inline float slm_fold_asc(const float *seg_vals) noexcept {
    float acc = 0.0f;
    INK_NVSP_SLM_UNROLL
    for (int s = 0; s < NSEG; ++s) acc = acc + seg_vals[s];
    return acc;
}

// ---- Host-safe scalar reference helpers (used by host ASan/UBSan tests) -----------------------------------------

inline uint16_t slm_bf_rn_host(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float slm_bf_f_host(uint16_t b) noexcept {
    return std::bit_cast<float>((uint32_t)b << 16);
}
inline void slm_split3_host(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = slm_bf_rn_host(x);
    const float r1 = x - slm_bf_f_host(a);
    b = slm_bf_rn_host(r1);
    c = slm_bf_rn_host(r1 - slm_bf_f_host(b));
}
inline float slm_act_host(float g, float u, float s, bool sc, float beta, float lb) noexcept {
    if (sc) {
        g = g * s;
        u = u * s;
    }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

// ---- Immutable host-validated Plan 1: XSmall3SlmGu (MODE = 0, gate|up -> Hp) ------------------------------------

template <class CertT>
struct Small3SlmGuArgsBase {
    CertT cert; // gate|up tensor: Arm::SEP_PACK, rows == 2 * nff, cols == E, nseg == 9
    int cols = 0, nff = 0, tiles = 0;
    detail::Tiles g; // ntiles [1], tile_exp / tile_s0 / tile_n [cap]
    const uint16_t *P = nullptr;
    size_t pp = 0, p_cap = 0; // P capacity in uint16_t elements
    int p_rows = 0;
    bool one = false;
    const float *escale = nullptr; // optional: null disables per-expert scaling
    size_t escale_cap = 0;         // floats (>= ne when non-null)
    float beta = 0.0f, lb = 0.0f;
    uint16_t *Hp = nullptr;
    size_t hpp = 0, hp_cap = 0; // Hp capacity in uint16_t elements (>= 2 * hpp + hp_rows * nff)
    int hp_rows = 0;            // >= K live sorted rows
};
using Small3SlmGuArgs = Small3SlmGuArgsBase<Cert>;
using Small3SlmGuViewArgs = Small3SlmGuArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<Small3SlmGuViewArgs>, "nvsp::Small3SlmGuViewArgs must be trivially copyable");

class Small3SlmGuPlan {
  public:
    Small3SlmGuPlan() = delete;
    Small3SlmGuPlan(const Small3SlmGuPlan &) = default;
    Small3SlmGuPlan(Small3SlmGuPlan &&) = default;
    Small3SlmGuPlan &operator=(const Small3SlmGuPlan &) = delete;
    Small3SlmGuPlan &operator=(Small3SlmGuPlan &&) = delete;

    static Small3SlmGuPlan make(const Small3SlmGuViewArgs &a) {
        using detail::require;
        require(a.cert.arm() == Arm::SEP_PACK, "Small3SlmGu requires Arm::SEP_PACK certificate");
        require(a.cols > 0 && a.cols % 16 == 0 && a.nff > 0 && a.nff % 16 == 0 && a.nff <= INT_MAX / 2,
                "Small3SlmGu: cols % 16 == 0, nff % 16 == 0, 2 * nff in int");
        const int steps = a.cols / 16;
        require(steps == SLM_GU_NSEG * SEG, "Small3SlmGu: requires exact 9 full 16-step segments (cols == 2304)");
        size_t rows2 = 0;
        require(dt::mul_ok((size_t)a.nff, 2u, rows2) && rows2 <= (size_t)INT_MAX, "Small3SlmGu: 2 * nff overflows int");
        detail::cert_view_ok(a.cert, (int)rows2, a.cols);
        require(a_ok(a.P, a.pp, a.cols), "Small3SlmGu: P block-read alignment (nvd::a_ok)");
        detail::tiles_ok(a.g, a.tiles);
        require(a.p_rows >= 1 && (!a.one || a.p_rows >= SLM_MMAX), "Small3SlmGu: P rows (one requires >= 8)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok((size_t)a.p_rows, (size_t)a.cols, prow) && a.pp >= prow, "Small3SlmGu: P part stride < rows * cols");
        require(dt::mul_ok(a.pp, 2u, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap, "Small3SlmGu: P capacity");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "Small3SlmGu: P address range overflow");
        require(a.hp_rows >= 1 && a.Hp && detail::aligned(a.Hp, 2), "Small3SlmGu: Hp missing / misaligned / hp_rows < 1");
        size_t hrow = 0, hneed = 0, hb = 0;
        require(dt::mul_ok((size_t)a.hp_rows, (size_t)a.nff, hrow) && a.hpp >= hrow, "Small3SlmGu: Hp part stride < hp_rows * nff");
        require(dt::mul_ok(a.hpp, 2u, hneed) && hneed <= SIZE_MAX - hrow && hneed + hrow <= a.hp_cap, "Small3SlmGu: Hp capacity");
        require(detail::bytes_of<uint16_t>(a.hp_cap, hb) && dt::range_ok(a.Hp, hb), "Small3SlmGu: Hp address range overflow");
        require(std::isfinite(a.beta) && a.beta > 0.0f && std::isfinite(a.lb), "Small3SlmGu: beta > 0 finite, lb finite");
        size_t eb = 0;
        if (a.escale) {
            require(a.escale_cap >= (size_t)a.cert.geo().ne && detail::aligned(a.escale, 4) &&
                        detail::bytes_of<float>(a.escale_cap, eb) && dt::range_ok(a.escale, eb),
                    "Small3SlmGu: escale capacity / alignment / range");
        }
        require(!dt::overlap(a.Hp, hb, a.cert.W(), a.cert.geo().tensor_bytes) && !dt::overlap(a.Hp, hb, a.P, pb) &&
                    !(a.escale && dt::overlap(a.Hp, hb, a.escale, eb)) && !detail::tiles_overlap(a.g, a.Hp, hb),
                "Small3SlmGu: Hp overlaps a read buffer");
        size_t g1 = 0, g2 = 0;
        require((size_t)a.tiles <= (size_t)INT_MAX &&
                    dt::mul_ok((size_t)(a.nff / 16), (size_t)SLM_GU_NSEG, g1) &&
                    dt::mul_ok(g1, 16u, g2) && g2 <= (size_t)INT_MAX,
                "Small3SlmGu: grid overflows int");
        return Small3SlmGuPlan(a);
    }
    static Small3SlmGuPlan make(const Small3SlmGuArgs &a) {
        return make(Small3SlmGuViewArgs{CertView::from(a.cert), a.cols, a.nff, a.tiles, a.g, a.P, a.pp, a.p_cap, a.p_rows, a.one,
                                        a.escale, a.escale_cap, a.beta, a.lb, a.Hp, a.hpp, a.hp_cap, a.hp_rows});
    }
    const Small3SlmGuViewArgs &args() const noexcept { return a_; }
    Arm arm() const noexcept { return a_.cert.arm(); }
    const Geo &geo() const noexcept { return a_.cert.geo(); }

  private:
    explicit Small3SlmGuPlan(const Small3SlmGuViewArgs &a) noexcept : a_(a) {}
    const Small3SlmGuViewArgs a_;
};
static_assert(!std::is_default_constructible_v<Small3SlmGuPlan> && !std::is_copy_assignable_v<Small3SlmGuPlan>,
              "Small3SlmGuPlan must be immutable");

// ---- Immutable host-validated Plan 2: XSmall3SlmDn (MODE = 1, down -> flat Y[orig_slot][col]) -------------------

template <class CertT>
struct Small3SlmDnArgsBase {
    CertT cert; // down tensor: Arm::SEP_PACK, rows == E, cols == nff, nseg == 5
    int cols = 0, E = 0, tiles = 0;
    detail::Tiles g;                  // ntiles [1], tile_exp / tile_s0 / tile_n [cap]
    const int32_t *slots = nullptr;   // sorted position -> original slot id in [0, y_rows)
    size_t slots_cap = 0;             // int32_t elements
    const uint16_t *P = nullptr;
    size_t pp = 0, p_cap = 0; // P (Hp) capacity in uint16_t elements
    int p_rows = 0;
    bool one = false;
    float *Y = nullptr;
    int ldy = 0, y_rows = 0;
    size_t y_cap = 0; // Y capacity in floats
};
using Small3SlmDnArgs = Small3SlmDnArgsBase<Cert>;
using Small3SlmDnViewArgs = Small3SlmDnArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<Small3SlmDnViewArgs>, "nvsp::Small3SlmDnViewArgs must be trivially copyable");

class Small3SlmDnPlan {
  public:
    Small3SlmDnPlan() = delete;
    Small3SlmDnPlan(const Small3SlmDnPlan &) = default;
    Small3SlmDnPlan(Small3SlmDnPlan &&) = default;
    Small3SlmDnPlan &operator=(const Small3SlmDnPlan &) = delete;
    Small3SlmDnPlan &operator=(Small3SlmDnPlan &&) = delete;

    static Small3SlmDnPlan make(const Small3SlmDnViewArgs &a) {
        using detail::require;
        require(a.cert.arm() == Arm::SEP_PACK, "Small3SlmDn requires Arm::SEP_PACK certificate");
        require(a.cols >= 64 && a.cols % 64 == 0 && a.E > 0 && a.E % 32 == 0,
                "Small3SlmDn: cols >= 64, cols % 64 == 0, and E % 32 == 0 required");
        const int steps = a.cols / 16;
        const int nseg = (steps + SEG - 1) / SEG;
        const int tail_steps = steps % SEG;
        require(slm_dn_nseg_ok(nseg) && (tail_steps == 0 || tail_steps == 4 || tail_steps == 8) &&
                    !(nseg == SLM_DN_NSEG && tail_steps == 4),
                "Small3SlmDn: requires nseg in {1, 2, 3, 5} and tail steps in {0, 4, 8} (nseg==5 disallows tail_steps==4)");
        detail::cert_view_ok(a.cert, a.E, a.cols);
        require(a_ok(a.P, a.pp, a.cols), "Small3SlmDn: P block-read alignment (nvd::a_ok)");
        detail::tiles_ok(a.g, a.tiles);
        size_t slb = 0;
        require(a.slots && detail::aligned(a.slots, 4) && a.slots_cap >= 1u &&
                    detail::bytes_of<int32_t>(a.slots_cap, slb) && dt::range_ok(a.slots, slb),
                "Small3SlmDn: slots missing / misaligned / capacity");
        require(a.p_rows >= 1 && (!a.one || a.p_rows >= SLM_MMAX), "Small3SlmDn: P rows (one requires >= 8)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok((size_t)a.p_rows, (size_t)a.cols, prow) && a.pp >= prow, "Small3SlmDn: P part stride < rows * cols");
        require(dt::mul_ok(a.pp, 2u, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap, "Small3SlmDn: P capacity");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "Small3SlmDn: P address range overflow");
        require(a.Y && detail::aligned(a.Y, 16) && a.ldy == a.E && a.y_rows >= 1, "Small3SlmDn: Y alignment / ldy == E / y_rows");
        size_t yneed = 0, yb = 0;
        require(dt::mul_ok((size_t)a.y_rows, (size_t)a.E, yneed), "Small3SlmDn: Y size overflow");
        require(yneed <= a.y_cap && detail::bytes_of<float>(a.y_cap, yb) && dt::range_ok(a.Y, yb), "Small3SlmDn: Y capacity / range");
        require(!dt::overlap(a.Y, yb, a.cert.W(), a.cert.geo().tensor_bytes) && !dt::overlap(a.Y, yb, a.P, pb) &&
                    !dt::overlap(a.Y, yb, a.slots, slb) && !detail::tiles_overlap(a.g, a.Y, yb),
                "Small3SlmDn: Y overlaps a read buffer");
        size_t g1 = 0, g2 = 0;
        require((size_t)a.tiles <= (size_t)INT_MAX &&
                    dt::mul_ok((size_t)(a.E / 32), (size_t)nseg, g1) &&
                    dt::mul_ok(g1, 16u, g2) && g2 <= (size_t)INT_MAX,
                "Small3SlmDn: grid overflows int");
        return Small3SlmDnPlan(a);
    }
    static Small3SlmDnPlan make(const Small3SlmDnArgs &a) {
        return make(Small3SlmDnViewArgs{CertView::from(a.cert), a.cols, a.E, a.tiles, a.g, a.slots, a.slots_cap,
                                        a.P, a.pp, a.p_cap, a.p_rows, a.one, a.Y, a.ldy, a.y_rows, a.y_cap});
    }
    const Small3SlmDnViewArgs &args() const noexcept { return a_; }
    Arm arm() const noexcept { return a_.cert.arm(); }
    const Geo &geo() const noexcept { return a_.cert.geo(); }
    int nseg() const noexcept { return slm_dn_nseg_of(a_.cols); }

  private:
    explicit Small3SlmDnPlan(const Small3SlmDnViewArgs &a) noexcept : a_(a) {}
    const Small3SlmDnViewArgs a_;
};
static_assert(!std::is_default_constructible_v<Small3SlmDnPlan> && !std::is_copy_assignable_v<Small3SlmDnPlan>,
              "Small3SlmDnPlan must be immutable");

// ---- Device kernels & launchers (omitted in pure-host builds) ---------------------------------------------------

#ifndef INK_NVSP_HOST_ONLY

// Extract element m from an M-row accumulator (float for M=1, ext_vector_type<M> for M in {2,4,8});
// works uniformly in both normal SYCL builds and -DINK_NVSP_ISA_ONLY builds.
template <int M>
inline float slm_lane_el(typename DevSGPack::template C<M> c, int m) {
    if constexpr (M == 1) {
        (void)m;
        return c;
    } else {
        return c[m];
    }
}

// DevSGPack policy for Win #51A branch-split GU SLM (4,608 B):
//   - Branch 0 (gate) is written directly into AS(3) local_accessor SLM (only live rows m < cnt).
//   - Branch 1 (up) is captured into SROA-scalarized register array up_out[0..M-1] (0 B private, 0 B spill).
struct DevSGPackSLMGu : DevSGPack {
    sycl::local_accessor<float, 1> slm;
    size_t seg_base;
    int cnt;
    const float *b0_tag;
    float *up_out;

    // Small3SlmGuPlan enforces steps == 9 * SEG (cols == 2304): every segment is full 16-step SEG (compile-time constant!).
    RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int) const { return load_row<false>(pay, cap, d, SEG, ln); }
    static Words4 expand(const RowWords &g, uint32_t d, int) { return expand_row<0, false>(g, d, SEG); }

    template <int M>
    void store(float *dst, typename DevSGPack::template C<M> c) const {
        if (dst == b0_tag) {
            INK_NVSP_SLM_UNROLL
            for (int m = 0; m < M; ++m) {
                if (m < cnt) {
                    slm[seg_base + (size_t)m * (size_t)SLM_GU_STRIDE_ROW + (size_t)ln] = slm_lane_el<M>(c, m);
                }
            }
        } else {
            INK_NVSP_SLM_UNROLL
            for (int m = 0; m < M; ++m) {
                up_out[m] = slm_lane_el<M>(c, m);
            }
        }
    }
};

// DevSGPack policy writing dual-branch segment outputs directly to AS(3) local_accessor SLM (DN: 1..5 KiB).
// ALLOW_NS4=false for NSEG=5 (1xB70 cols=1152) keeps 0 extra branch instructions vs Mega-Win #53.
template <bool ALLOW_NS4 = true>
struct DevSGPackSLM : DevSGPack {
    sycl::local_accessor<float, 1> slm;
    size_t seg_base;
    int cnt;
    const float *b0_tag;

    RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int ns) const { return load_row<ALLOW_NS4>(pay, cap, d, ns, ln); }
    static Words4 expand(const RowWords &g, uint32_t d, int ns) { return expand_row<0, ALLOW_NS4>(g, d, ns); }

    template <int M>
    void store(float *dst, typename DevSGPack::template C<M> c) const {
        const size_t boff = (dst == b0_tag) ? 0u : 16u;
        INK_NVSP_SLM_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                slm[seg_base + (size_t)m * (size_t)SLM_STRIDE_ROW + boff + (size_t)ln] = slm_lane_el<M>(c, m);
            }
        }
    }
};

// Kernel 1: WG-flipped parallel-K branch-split SLM-folded NVFP4 gate|up (NSEG = 9, 144 work-items/WG, 4,608 B SLM <= 8 KiB, grf_size<128>).
template <int IU = IU_DEF>
struct XSmall3SlmGu {
    static constexpr int GRF = 128, MMAX = SLM_MMAX, NSEG = SLM_GU_NSEG;
    const uint8_t *W;
    LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int M>
    void run_seg(sycl::sub_group sg, int ln, int seg, int cnt, const uint8_t *We, int blk0, int blk1, int k0, int ns,
                 const uint16_t *pa, float *up_buf) const {
        const uint8_t *c0 = We + (size_t)blk0 * (size_t)L.steps * (size_t)CSB;
        const uint8_t *c1 = We + (size_t)blk1 * (size_t)L.steps * (size_t)CSB;
        const uint32_t d0 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk0 * (size_t)L.ngroups + (size_t)seg) * 4u);
        const uint32_t d1 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk1 * (size_t)L.ngroups + (size_t)seg) * 4u);
        float btag[2];
        const DevSGPackSLMGu o{{{sg, ln, cols, 2 * nff}}, slm, (size_t)seg * (size_t)SLM_GU_STRIDE_SEG, cnt, &btag[0], up_buf};
        s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, ns, pa, pp, cols, &btag[0], &btag[1]);
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (deadlock-free; supports cnt in [1, SLM_TILE_MAX=16])
        const int t = (int)it.get_group(0);
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return; // matches mfo::ROW_C2 invalid-expert skip

        const auto sg = it.get_sub_group();
        const int seg = (int)sg.get_group_linear_id(); // 0..8
        const int ln = (int)sg.get_local_linear_id();  // 0..15
        const int rbk = (int)it.get_group(1);          // 0..nff/16 - 1
        const size_t seg_base = (size_t)seg * (size_t)SLM_GU_STRIDE_SEG;

        // 1 pass for normal cnt <= 8 tiles (0 extra pass barriers); 2 passes of <= 8 rows for degenerate cnt in 9..16
        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            // Constant-indexed across #pragma unroll loops so IGC SROA-promotes up_buf to 8 scalar registers (0 B private)
            float up_buf[MMAX] = {};
            {
                const int e = clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + (size_t)e * L.estride;
                const int blk0 = s3p::blkof<0>(nff, rbk, 0);
                const int blk1 = s3p::blkof<0>(nff, rbk, 1);
                const int k0 = seg * SEG;
                constexpr int ns = SEG; // Small3SlmGuPlan guarantees steps == 9 * SEG (all 9 segments full 16-step)
                const uint16_t *pa = P + (size_t)sub_s0 * (size_t)cols + (size_t)k0 * 16u;
                if (scnt <= 1) run_seg<1>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa, up_buf);
                else if (scnt <= 2) run_seg<2>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa, up_buf);
                else if (scnt <= 4) run_seg<4>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa, up_buf);
                else run_seg<8>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa, up_buf);
            }

            // Barrier #1 (WG-uniform): all 9 SGs have written branch 0 (gate) into 4,608 B SLM
            it.barrier(sycl::access::fence_space::local_space);

            float tg = 0.0f;
            const size_t rbase = (size_t)seg * (size_t)SLM_GU_STRIDE_ROW + (size_t)ln;
            if (seg < scnt) {
                INK_NVSP_SLM_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    tg = tg + slm[(size_t)s * (size_t)SLM_GU_STRIDE_SEG + rbase];
                }
            }

            // Barrier #2 (WG-uniform): all SGs finished reading gate before reusing the 4,608 B SLM for branch 1 (up)
            it.barrier(sycl::access::fence_space::local_space);

            INK_NVSP_SLM_UNROLL
            for (int m = 0; m < MMAX; ++m) {
                if (m < scnt) {
                    slm[seg_base + (size_t)m * (size_t)SLM_GU_STRIDE_ROW + (size_t)ln] = up_buf[m];
                }
            }

            // Barrier #3 (WG-uniform): all 9 SGs have written branch 1 (up) into 4,608 B SLM
            it.barrier(sycl::access::fence_space::local_space);

            if (seg < scnt) {
                float tu = 0.0f;
                INK_NVSP_SLM_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    tu = tu + slm[(size_t)s * (size_t)SLM_GU_STRIDE_SEG + rbase];
                }
                const bool sc = op.escale != nullptr;
                const float es = sc ? op.escale[clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
                const float v = dev::act(tg, tu, es, sc, op.beta, op.lb);
                ink::split3_store(v, Hp + (size_t)(hp_s0 + sub + seg) * (size_t)nff + (size_t)rbk * 16u + (size_t)ln, hpp);
            }
        }
    }
};

// Kernel 2: WG-flipped parallel-K SLM-folded NVFP4 down (NSEG in {1, 2, 3, 5}, 16..80 work-items/WG, 1..5 KiB SLM <= 8 KiB, grf_size<128>).
template <int IU = IU_DEF, int NSEG_V = SLM_DN_NSEG>
struct XSmall3SlmDn {
    static_assert(slm_dn_nseg_ok(NSEG_V), "XSmall3SlmDn: NSEG_V must be in {1, 2, 3, 5}");
    static constexpr int GRF = 128, MMAX = SLM_MMAX, NSEG = NSEG_V;
    const uint8_t *W;
    LayoutDev L;
    int cols, E, p_rows, slots_lim, y_rows, ldy;
    DevGroups g;
    const int32_t *slots;
    const uint16_t *P;
    size_t pp;
    bool one;
    float *Y;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int M>
    void run_seg(sycl::sub_group sg, int ln, int seg, int cnt, const uint8_t *We, int blk0, int blk1, int k0, int ns,
                 const uint16_t *pa) const {
        const uint8_t *c0 = We + (size_t)blk0 * (size_t)L.steps * (size_t)CSB;
        const uint8_t *c1 = We + (size_t)blk1 * (size_t)L.steps * (size_t)CSB;
        const uint32_t d0 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk0 * (size_t)L.ngroups + (size_t)seg) * 4u);
        const uint32_t d1 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk1 * (size_t)L.ngroups + (size_t)seg) * 4u);
        float btag[2];
        const DevSGPackSLM<(NSEG_V != SLM_DN_NSEG)> o{{{sg, ln, cols, E}}, slm, (size_t)seg * (size_t)SLM_STRIDE_SEG, cnt, &btag[0]};
        s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, ns, pa, pp, cols, &btag[0], &btag[1]);
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (deadlock-free; supports cnt in [1, SLM_TILE_MAX=16])
        const int t = (int)it.get_group(0);
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int slot_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : slot_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) return;

        const auto sg = it.get_sub_group();
        const int seg = (int)sg.get_group_linear_id(); // 0..4
        const int ln = (int)sg.get_local_linear_id();  // 0..15
        const int rbk = (int)it.get_group(1);          // 0..E/32 - 1

        // 1 pass for normal cnt <= 8 tiles (0 extra barriers); 2 passes of <= 8 rows for degenerate cnt in 9..16
        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            {
                const int e = clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + (size_t)e * L.estride;
                const int blk0 = s3p::blkof<1>(cols, rbk, 0);
                const int blk1 = s3p::blkof<1>(cols, rbk, 1);
                const int k0 = seg * SEG;
                const int ns = imin(SEG, L.steps - k0);
                const uint16_t *pa = P + (size_t)sub_s0 * (size_t)cols + (size_t)k0 * 16u;
                if (scnt <= 1) run_seg<1>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                else if (scnt <= 2) run_seg<2>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                else if (scnt <= 4) run_seg<4>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                else run_seg<8>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
            }

            it.barrier(sycl::access::fence_space::local_space);

            // Phase 2 (disjoint live range): 5 SGs fold up to 8 live rows in strict ascending order s = 0..4
            for (int r = seg; r < scnt; r += NSEG) {
                float y0 = 0.0f, y1 = 0.0f;
                const size_t rbase = (size_t)r * (size_t)SLM_STRIDE_ROW + (size_t)ln;
                INK_NVSP_SLM_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    const size_t sb = (size_t)s * (size_t)SLM_STRIDE_SEG + rbase;
                    y0 = y0 + slm[sb];
                    y1 = y1 + slm[sb + 16u];
                }
                const int32_t orig_slot = slots[slot_s0 + sub + r];
                if (orig_slot >= 0 && orig_slot < y_rows) {
                    float *yo = Y + (size_t)orig_slot * (size_t)ldy + (size_t)rbk * 32u + (size_t)ln;
                    yo[0] = y0;
                    yo[16] = y1;
                }
            }
        }
    }
};

template <int IU = IU_DEF>
inline sycl::event launch_small3_slm_gu(sycl::queue &q, const Small3SlmGuPlan &p) {
    const Small3SlmGuViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.nff / 16;
    const LayoutDev L = LayoutDev::of(a.cert.geo());
    const DevGroups g = DevGroups::of(a.g);
    const dev::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(SLM_GU_FLOATS, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.tiles, (size_t)nrb * (size_t)SLM_GU_NSEG * 16u),
                                         sycl::range<2>(1u, (size_t)SLM_GU_NSEG * 16u)),
                       XSmall3SlmGu<IU>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
    });
}

template <int NSEG_V, int IU = IU_DEF>
inline sycl::event launch_small3_slm_dn_seg(sycl::queue &q, const Small3SlmDnPlan &p) {
    static_assert(slm_dn_nseg_ok(NSEG_V), "launch_small3_slm_dn_seg: NSEG_V must be in {1, 2, 3, 5}");
    if (p.nseg() != NSEG_V) throw std::invalid_argument("ink::nvsp::launch_small3_slm_dn_seg: plan nseg mismatch");
    const Small3SlmDnViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.E / 32;
    const LayoutDev L = LayoutDev::of(a.cert.geo());
    const DevGroups g = DevGroups::of(a.g);
    const int slots_lim = (int)std::min<size_t>(a.slots_cap, (size_t)INT_MAX);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(slm_dn_floats_of(NSEG_V), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.tiles, (size_t)nrb * (size_t)NSEG_V * 16u),
                                         sycl::range<2>(1u, (size_t)NSEG_V * 16u)),
                       XSmall3SlmDn<IU, NSEG_V>{a.cert.W(), L, a.cols, a.E, a.p_rows, slots_lim, a.y_rows, a.ldy, g,
                                                a.slots, a.P, a.pp, a.one, a.Y, slm});
    });
}

template <int IU = IU_DEF>
inline sycl::event launch_small3_slm_dn(sycl::queue &q, const Small3SlmDnPlan &p) {
    switch (p.nseg()) {
    case 1: return launch_small3_slm_dn_seg<1, IU>(q, p);
    case 2: return launch_small3_slm_dn_seg<2, IU>(q, p);
    case 3: return launch_small3_slm_dn_seg<3, IU>(q, p);
    case 5: return launch_small3_slm_dn_seg<5, IU>(q, p);
    default: throw std::invalid_argument("ink::nvsp::launch_small3_slm_dn: unsupported nseg");
    }
}

#endif // INK_NVSP_HOST_ONLY

} // namespace ink::nvsp

#undef INK_NVSP_SLM_UNROLL
