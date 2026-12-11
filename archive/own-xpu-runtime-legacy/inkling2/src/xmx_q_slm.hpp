#pragma once
// xmx_q_slm.hpp: Win #52B (XSmallQSLM) — Direct Register Decode + WG-Flipped Parallel-K SLM-Folded
//                Layers 20-23 XQ MoE Kernels (M = 2..8, namespace ink::xqs).
//
// Targets physical layers 20-23 (K_XQ experts):
//   - Gate|Up (cols = 2304, nb = 72 = 9 groups of 8 blocks, nff = 1152):
//       F_Q5_K (layers 20, 21), F_Q4_K (layer 22), F_IQ4_XS (layer 23).
//     WG = 9 SGs (144 threads, 1 SG per 8-block group), 16 rows (gate + up) per WG.
//     Branch-split AoSoA fold SLM = 4,608 B (Q5_K/Q4_K: 0 B LUT -> 4,608 B <= 8 KiB hw slot;
//     IQ4_XS: 4,608 B + 1,024 B 256-entry LUT = 5,632 B <= 8 KiB hw slot; architectural target up to 63/64 SGs = 98.4%
//     Xe2 SLM-slot residency, with 0 B private / 0 B spill enforced per-build by bench_xmx_q_slm's fail-hard resource gate).
//     F_Q5_K / F_Q4_K decode directly in registers (0 B LUT SLM, 0 LUT init/barrier, 0 inner SLM reads).
//   - Down (cols = 1152, nb = 36 = 4 groups of 8 + 1 tail group of 4 = 5 groups, E = 2304):
//       F_Q5_0 (layers 20, 21, 22), F_IQ4_NL (layer 23).
//     WG = 5 SGs (80 threads, 1 SG per group), 32 rows (2 blocks of 16 rows sharing A loads) per WG.
//     Dual-branch AoSoA fold SLM = 5,120 B (Q5_0: 0 B LUT -> 5,120 B <= 8 KiB hw slot;
//     IQ4_NL: 5,120 B + 1,024 B 256-entry LUT = 6,144 B <= 8 KiB hw slot; architectural target up to 60/64 SGs = 93.8%
//     Xe2 SLM-slot residency, with 0 B private / 0 B spill enforced per-build by bench_xmx_q_slm's fail-hard resource gate).
//     Direct flat scatter to Y[slots[s0 + r] * ldy + row], 1 barrier per sub-pass.
//
// Exact 0-ULP contract (for cnt in [1, 8], 100% bit-identical to xq::XFullQ<F, 8, MODE> in both FMA and -DINK_NO_FMA
// builds — like XFullQ, both use explicit sycl::fma + DPAS, so -DINK_NO_FMA executes the same arithmetic path; for
// degenerate cnt in [9, 16], two-pass overflow safety matches two split <= 8-row XFullQ<F, 8, MODE> tiles on the same
// expert and the idealized sequential reference):
//   - Per 32-element block b: ONE DPAS chain from +0.0f across h=0..1, parts 0,1,2 (s3p::dpas_m<M>),
//     gs = sycl::fma(s, c, gs), then (Q4_K/Q5_K GU) gs = sycl::fma(nm, X[tok[m]*nb + b], gs).
//   - Exact group boundary (b & 7) == 7 || b == nb - 1 aligns 1:1 with SG index seg = 0..NSEG-1.
//   - Strict ascending fold from +0.0f: tot = 0.0f; for (s = 0..NSEG-1) tot = tot + slm[s];
//   - GU epilogue: xm::act(tg, tu, es, sc, beta, lb) -> split3_store into Hp.
//   - Two-pass overflow safety: handles cnt in [1, 16] via 1 pass (cnt <= 8) or 2 passes of <= 8 rows (cnt in 9..16).
//
// Host-only mode: define INK_XQS_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are left defined by this header.

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef INK_XQS_HOST_ONLY
#include "xmx_q.hpp"
#include "xmx_small3_ppair.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#endif

#if defined(__clang__)
#define INK_XQS_UNROLL _Pragma("unroll")
#else
#define INK_XQS_UNROLL
#endif

namespace ink::xqs {

// ---- Format IDs & Layout Geometry (exact mirror of xq::Fmt & xq::Lay<F>) ---------------------------------------

enum Fmt : int {
    F_Q5_0 = 0,
    F_IQ4_NL = 1,
    F_IQ4_XS = 2,
    F_Q4_K = 3,
    F_Q5_K = 4,
};

#ifndef INK_XQS_HOST_ONLY
static_assert(static_cast<int>(F_Q5_0) == static_cast<int>(xq::F_Q5_0) &&
                  static_cast<int>(F_IQ4_NL) == static_cast<int>(xq::F_IQ4_NL) &&
                  static_cast<int>(F_IQ4_XS) == static_cast<int>(xq::F_IQ4_XS) &&
                  static_cast<int>(F_Q4_K) == static_cast<int>(xq::F_Q4_K) &&
                  static_cast<int>(F_Q5_K) == static_cast<int>(xq::F_Q5_K),
              "xqs: Fmt enum must match xq::Fmt");
#endif

template <int F>
struct Lay {
    static constexpr bool HB = (F == F_Q5_0 || F == F_Q5_K);     // 5-bit codes
    static constexpr bool KQ = (F == F_Q4_K || F == F_Q5_K);     // per-block min + X block sum
    static constexpr bool NL = (F == F_IQ4_NL || F == F_IQ4_XS); // kvalues_iq4nl LUT
    static constexpr bool GD = (KQ || F == F_IQ4_XS);            // per-group d / (d, dmin)
    static constexpr int RD0 = 256 + (HB ? 64 : 0);
    static constexpr int UB = RD0 + (F == F_IQ4_XS ? 16 : 32);
    static constexpr int GX = KQ ? 64 : (F == F_IQ4_XS ? 32 : 0);
    static constexpr int GB = 8 * UB + GX;
    static constexpr size_t rb16(int cols) noexcept {
        return (cols % 256 == 0) ? static_cast<size_t>(cols / 256) * static_cast<size_t>(GB)
                                 : static_cast<size_t>(cols / 32) * static_cast<size_t>(UB);
    }
    static constexpr size_t unit(int b) noexcept {
        return static_cast<size_t>(b >> 3) * static_cast<size_t>(GB) +
               static_cast<size_t>(b & 7) * static_cast<size_t>(UB);
    }
    static constexpr size_t garea(int b) noexcept {
        return static_cast<size_t>(b >> 3) * static_cast<size_t>(GB) + 8u * static_cast<size_t>(UB);
    }
};

#ifndef INK_XQS_HOST_ONLY
template <int F>
constexpr bool lay_matches_xq() noexcept {
    return Lay<F>::RD0 == xq::Lay<F>::RD0 && Lay<F>::UB == xq::Lay<F>::UB &&
           Lay<F>::GX == xq::Lay<F>::GX && Lay<F>::GB == xq::Lay<F>::GB;
}
static_assert(lay_matches_xq<F_Q5_0>() && lay_matches_xq<F_IQ4_NL>() && lay_matches_xq<F_IQ4_XS>() &&
                  lay_matches_xq<F_Q4_K>() && lay_matches_xq<F_Q5_K>(),
              "xqs: Lay<F> RD0/UB/GX/GB must match xq::Lay<F> across all 5 formats");
#endif

constexpr bool is_gu_fmt(int f) noexcept { return f == F_Q5_K || f == F_Q4_K || f == F_IQ4_XS; }
constexpr bool is_dn_fmt(int f) noexcept { return f == F_Q5_0 || f == F_IQ4_NL; }
constexpr bool is_kq_fmt(int f) noexcept { return f == F_Q4_K || f == F_Q5_K; }
constexpr bool is_nl_fmt(int f) noexcept { return f == F_IQ4_XS || f == F_IQ4_NL; }

constexpr size_t rb16_of(int f, int cols) noexcept {
    switch (f) {
    case F_Q5_0: return Lay<F_Q5_0>::rb16(cols);
    case F_IQ4_NL: return Lay<F_IQ4_NL>::rb16(cols);
    case F_IQ4_XS: return Lay<F_IQ4_XS>::rb16(cols);
    case F_Q4_K: return Lay<F_Q4_K>::rb16(cols);
    case F_Q5_K: return Lay<F_Q5_K>::rb16(cols);
    default: return 0u;
    }
}

// ---- SLM & Scheduling Constants (strict <= 8 KiB hw slot for ALL 5 formats) ------------------------------------

inline constexpr int SG_SIZE = 16;
inline constexpr int SLM_MMAX = 8;             // max rows per SLM sub-pass
inline constexpr int SLM_TILE_MAX = 16;        // max rows per tile (1 pass for <= 8, 2 passes for 9..16)
inline constexpr int GU_COLS = 2304;           // Inkling-2-Mini E
inline constexpr int DN_COLS = 1152;           // Inkling-2-Mini n_ff
inline constexpr int SLM_GU_NSEG = 9;          // 2304 / 256 = 9 groups of 8 blocks
inline constexpr int SLM_DN_NSEG = 5;          // ceil(1152 / 256) = 5 groups (4 x 8 + 1 x 4 blocks)
inline constexpr int SLM_GU_STRIDE_ROW = 16;   // 1 branch x 16 lanes (branch-split GU SLM, 0 bank conflicts)
inline constexpr int SLM_GU_STRIDE_SEG = SLM_MMAX * SLM_GU_STRIDE_ROW; // 128 u32 = 512 B/seg
inline constexpr int SLM_DN_STRIDE_ROW = 32;   // 2 branches x 16 lanes (dual-branch DN SLM, 0 bank conflicts)
inline constexpr int SLM_DN_STRIDE_SEG = SLM_MMAX * SLM_DN_STRIDE_ROW; // 256 u32 = 1,024 B/seg
inline constexpr size_t SLM_GU_FOLD_U32 = static_cast<size_t>(SLM_GU_NSEG) * static_cast<size_t>(SLM_GU_STRIDE_SEG); // 1,152 (4,608 B)
inline constexpr size_t SLM_DN_FOLD_U32 = static_cast<size_t>(SLM_DN_NSEG) * static_cast<size_t>(SLM_DN_STRIDE_SEG); // 1,280 (5,120 B)
inline constexpr size_t SLM_NL_LUT_U32 = 256u; // 1,024 B 256-entry pair LUT (ONLY for F_IQ4_XS / F_IQ4_NL)

template <int F>
constexpr size_t slm_gu_u32() noexcept {
    return SLM_GU_FOLD_U32 + (Lay<F>::NL ? SLM_NL_LUT_U32 : 0u);
}
// Win #54 (n_ff-split MoE TP): supported DN segment counts {1, 2, 3, 5} for nff_loc in {256, 320, 576, 1152}.
constexpr bool slm_dn_nseg_ok(int nseg) noexcept {
    return nseg == 1 || nseg == 2 || nseg == 3 || nseg == 5;
}
constexpr int slm_dn_nseg_of(int cols) noexcept {
    return ((cols / 32) + 7) / 8;
}
template <int NSEG_V = SLM_DN_NSEG>
constexpr size_t slm_dn_fold_u32_of() noexcept {
    return static_cast<size_t>(NSEG_V) * static_cast<size_t>(SLM_DN_STRIDE_SEG);
}
template <int F, int NSEG_V = SLM_DN_NSEG>
constexpr size_t slm_dn_u32_of() noexcept {
    return slm_dn_fold_u32_of<NSEG_V>() + (Lay<F>::NL ? SLM_NL_LUT_U32 : 0u);
}
template <int F>
constexpr size_t slm_dn_u32() noexcept {
    return slm_dn_u32_of<F, SLM_DN_NSEG>();
}

static_assert(slm_gu_u32<F_Q5_K>() * 4u == 4608u && slm_gu_u32<F_Q4_K>() * 4u == 4608u,
              "xqs: Q5_K/Q4_K GU SLM must be exact 4,608 B (0 B LUT)");
static_assert(slm_gu_u32<F_IQ4_XS>() * 4u == 5632u && slm_gu_u32<F_IQ4_XS>() * 4u <= 8192u,
              "xqs: IQ4_XS GU SLM must be 5,632 B (<= 8 KiB hw slot)");
static_assert(slm_dn_u32<F_Q5_0>() * 4u == 5120u && slm_dn_u32<F_IQ4_NL>() * 4u == 6144u &&
                  slm_dn_u32<F_IQ4_NL>() * 4u <= 8192u,
              "xqs: Q5_0/IQ4_NL DN SLM must be 5,120 / 6,144 B (<= 8 KiB hw slot)");
static_assert(slm_dn_u32_of<F_Q5_0, 1>() * 4u == 1024u && slm_dn_u32_of<F_IQ4_NL, 1>() * 4u == 2048u &&
                  slm_dn_u32_of<F_Q5_0, 2>() * 4u == 2048u && slm_dn_u32_of<F_IQ4_NL, 2>() * 4u == 3072u &&
                  slm_dn_u32_of<F_Q5_0, 3>() * 4u == 3072u && slm_dn_u32_of<F_IQ4_NL, 3>() * 4u == 4096u &&
                  slm_dn_u32_of<F_Q5_0, 5>() * 4u == 5120u && slm_dn_u32_of<F_IQ4_NL, 5>() * 4u == 6144u,
              "xqs: XSmallQSlmDn<F, NSEG> SLM budgets must stay <= 8 KiB");

constexpr int imin(int a, int b) noexcept { return (a < b) ? a : b; }
constexpr int width_of(int cnt) noexcept { return (cnt <= 1) ? 1 : (cnt <= 2) ? 2 : (cnt <= 4) ? 4 : 8; }

// Exact upper bound on ntiles[0] for K routed slots across ne_loc local experts (H = 8 TP2RouteFilterK or H = 16).
constexpr int slm_max_tiles(int K, int ne_loc) noexcept {
    if (K <= 0 || ne_loc <= 0) return 0;
    const int m = (K < ne_loc) ? K : ne_loc;
    return m + (K - m) / SLM_MMAX;
}

constexpr size_t slm_gu_idx(int seg, int row, int ln) noexcept {
    return static_cast<size_t>(seg) * static_cast<size_t>(SLM_GU_STRIDE_SEG) +
           static_cast<size_t>(row) * static_cast<size_t>(SLM_GU_STRIDE_ROW) + static_cast<size_t>(ln);
}
constexpr size_t slm_dn_idx(int seg, int row, int branch, int ln) noexcept {
    return static_cast<size_t>(seg) * static_cast<size_t>(SLM_DN_STRIDE_SEG) +
           static_cast<size_t>(row) * static_cast<size_t>(SLM_DN_STRIDE_ROW) +
           static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln);
}

// ---- Exact Weight Code Decoders (shared between host reference & device kernels) -------------------------------

inline constexpr int kv_nl_sel(int i) noexcept {
    const uint32_t w = (i & 8) ? ((i & 4) ? 0x71594535u : 0x26190D01u) : ((i & 4) ? 0xF6EADDCFu : 0xBFAD9881u);
    return static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(w >> (8 * (i & 3)))));
}

template <int F>
inline constexpr int pval(int nib, int h) noexcept {
    if constexpr (Lay<F>::NL) return kv_nl_sel(nib);
    else if constexpr (F == F_Q4_K) return nib - 8;
    else return (nib | (h << 4)) - 16; // F_Q5_0, F_Q5_K
}

// Exact bit-for-bit match to xq::lut_pair<F>(i) (bf16 top-16 bits of exact small integer values).
template <int F>
inline uint32_t lut_pair(int i) noexcept {
    const int b = i & 255;
    const int h = i >> 8;
    const uint32_t lo = std::bit_cast<uint32_t>(static_cast<float>(pval<F>(b & 15, h & 1))) >> 16;
    const uint32_t hi = std::bit_cast<uint32_t>(static_cast<float>(pval<F>(b >> 4, h >> 1))) & 0xFFFF0000u;
    return lo | hi;
}

// Direct register decode of one bf16-pair word j in [0, 7] for non-LUT formats (F_Q5_K, F_Q4_K, F_Q5_0).
// Bit-identical to lut_pair<F>(byte | (hb2 << 8)) with ZERO SLM reads!
template <int F>
inline uint32_t direct_pair(uint32_t lo, uint32_t hi, uint32_t h16, int j) noexcept {
    static_assert(!Lay<F>::NL, "xqs::direct_pair is for Q5_K/Q4_K/Q5_0 (non-LUT formats)");
    const uint32_t byte = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
    const int n0 = static_cast<int>(byte & 0xFu);
    const int n1 = static_cast<int>(byte >> 4);
    int q0 = 0, q1 = 0;
    if constexpr (Lay<F>::HB) {
        const int h0 = static_cast<int>((h16 >> (2 * j)) & 1u);
        const int h1 = static_cast<int>((h16 >> (2 * j + 1)) & 1u);
        q0 = (n0 | (h0 << 4)) - 16;
        q1 = (n1 | (h1 << 4)) - 16;
    } else {
        q0 = n0 - 8;
        q1 = n1 - 8;
    }
    const uint32_t w0 = std::bit_cast<uint32_t>(static_cast<float>(q0)) >> 16;
    const uint32_t w1 = std::bit_cast<uint32_t>(static_cast<float>(q1)) & 0xFFFF0000u;
    return w0 | w1;
}

// ---- Host-Validated Immutable Plans (fail-closed, default-init & assignment deleted) ---------------------------

struct GroupSpan {
    const int32_t *ntiles = nullptr;
    const int32_t *tile_exp = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_n = nullptr;
    size_t tiles_cap = 0;
};

struct SmallQSlmGuArgs {
    int fmt = -1;                  // F_Q5_K, F_Q4_K, or F_IQ4_XS
    const uint8_t *W = nullptr;    // K_XQ repacked weights [n_expert][estride]
    size_t estride = 0;            // bytes per expert (>= (2 * nff / 16) * rb16(cols), multiple of 16)
    size_t w_bytes = 0;            // verified device capacity of W in bytes
    int n_expert = 0;              // local expert count (>= 1)
    int cols = 0;                  // 2304 (9 groups of 8 blocks)
    int nff = 0;                   // multiple of 16 (1152)
    int tiles = 0;                 // launch tile upper bound (0..tiles_cap)
    GroupSpan g{};
    const int32_t *slots = nullptr; // required when KQ && !one
    size_t slots_cap = 0;
    const uint16_t *P = nullptr;   // split3 bf16 inputs [3][pp]
    size_t pp = 0;                 // part stride in uint16_t (>= p_rows * cols, multiple of 8)
    size_t p_cap = 0;              // verified capacity of P in uint16_t (>= 3 * pp)
    int p_rows = 0;                // allocated rows in P (incl. >= 8 trailing slack rows for MMAX padding)
    bool one = false;
    const float *X = nullptr;      // Neumaier block sums [x_rows][cols/32] (required when KQ)
    size_t x_cap = 0;              // verified capacity of X in floats
    int x_rows = 0;                // allocated token rows in X
    int xdiv = 0;                  // n_used (divisor slots[s] / xdiv -> token)
    const float *escale = nullptr; // optional per-expert scale [n_expert]
    size_t escale_cap = 0;
    float beta = 0.0f;
    float lb = 0.0f;
    uint16_t *Hp = nullptr;        // split3 bf16 outputs [3][hpp]
    size_t hpp = 0;                // output part stride in uint16_t (>= hp_rows * nff)
    size_t hp_cap = 0;             // verified capacity of Hp in uint16_t (>= 3 * hpp)
    int hp_rows = 0;               // live slot count K
};

struct SmallQSlmDnArgs {
    int fmt = -1;                  // F_Q5_0 or F_IQ4_NL
    const uint8_t *W = nullptr;    // K_XQ repacked weights [n_expert][estride]
    size_t estride = 0;            // bytes per expert (>= (E / 16) * rb16(cols), multiple of 16)
    size_t w_bytes = 0;            // verified device capacity of W in bytes
    int n_expert = 0;              // local expert count (>= 1)
    int cols = 0;                  // 1152 (5 groups: 4 x 8 + 1 x 4 blocks)
    int E = 0;                     // multiple of 32 (2304)
    int tiles = 0;                 // launch tile upper bound (0..tiles_cap)
    GroupSpan g{};
    const int32_t *slots = nullptr; // sorted slot -> original slot [slots_cap]
    size_t slots_cap = 0;
    const uint16_t *P = nullptr;   // split3 bf16 inputs [3][pp]
    size_t pp = 0;                 // part stride in uint16_t (>= p_rows * cols, multiple of 8)
    size_t p_cap = 0;              // verified capacity of P in uint16_t (>= 3 * pp)
    int p_rows = 0;
    bool one = false;
    float *Y = nullptr;            // flat output [y_rows][ldy]
    int ldy = 0;                   // >= E
    int y_rows = 0;                // live slot count K
    size_t y_cap = 0;              // verified capacity of Y in floats
};

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0u && (reinterpret_cast<uintptr_t>(p) % align) == 0u;
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept { return !__builtin_mul_overflow(a, b, &out); }
inline bool add_ok(size_t a, size_t b, size_t &out) noexcept { return !__builtin_add_overflow(a, b, &out); }
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return nbytes <= std::numeric_limits<uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t xb = reinterpret_cast<uintptr_t>(b);
    if (na > std::numeric_limits<uintptr_t>::max() - xa || nb > std::numeric_limits<uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::xqs::Plan: ") + msg);
}
inline void check_group_nonoverlap(const GroupSpan &g, const void *out_p, size_t out_b) {
    require(aligned_ok(g.ntiles, 4) && aligned_ok(g.tile_exp, 4) && aligned_ok(g.tile_s0, 4) && aligned_ok(g.tile_n, 4),
            "group pointers null or misaligned");
    size_t tb = 0;
    require(mul_ok(g.tiles_cap, sizeof(int32_t), tb), "group byte size overflow");
    require(range_ok(g.ntiles, sizeof(int32_t)) && range_ok(g.tile_exp, tb) && range_ok(g.tile_s0, tb) &&
                range_ok(g.tile_n, tb),
            "group address range overflow");
    require(!overlap(out_p, out_b, g.ntiles, sizeof(int32_t)) && !overlap(out_p, out_b, g.tile_exp, tb) &&
                !overlap(out_p, out_b, g.tile_s0, tb) && !overlap(out_p, out_b, g.tile_n, tb),
            "output overlaps group metadata");
}

} // namespace detail

class SmallQSlmGuPlan {
  public:
    SmallQSlmGuPlan() = delete;
    SmallQSlmGuPlan(const SmallQSlmGuPlan &) = default;
    SmallQSlmGuPlan(SmallQSlmGuPlan &&) = default;
    SmallQSlmGuPlan &operator=(const SmallQSlmGuPlan &) = delete;
    SmallQSlmGuPlan &operator=(SmallQSlmGuPlan &&) = delete;

    static SmallQSlmGuPlan make(const SmallQSlmGuArgs &a) {
        using namespace detail;
        require(is_gu_fmt(a.fmt), "GU fmt must be F_Q5_K, F_Q4_K, or F_IQ4_XS");
        require(a.cols == GU_COLS, "GU cols must be 2304");
        require(a.nff > 0 && (a.nff % 16) == 0 && a.nff <= (1 << 16), "GU nff invalid");
        require(a.n_expert >= 1 && a.n_expert <= (1 << 16), "GU n_expert invalid");
        require(a.tiles >= 0 && static_cast<size_t>(a.tiles) <= a.g.tiles_cap, "GU tiles out of range");
        require(a.p_rows >= 1 && a.hp_rows >= 1, "GU p_rows/hp_rows must be >= 1");
        require(std::isfinite(a.beta) && a.beta > 0.0f && std::isfinite(a.lb), "GU beta/lb invalid");

        const size_t r16 = rb16_of(a.fmt, a.cols);
        size_t exp_min_es = 0, w_need = 0;
        require(mul_ok(static_cast<size_t>(2 * (a.nff / 16)), r16, exp_min_es), "GU estride overflow");
        require(a.estride >= exp_min_es && (a.estride % 16u) == 0u, "GU estride too small or misaligned");
        require(aligned_ok(a.W, 16u), "GU W null or not 16-byte aligned");
        require(mul_ok(static_cast<size_t>(a.n_expert), a.estride, w_need), "GU W total bytes overflow");
        require(a.w_bytes >= w_need && range_ok(a.W, a.w_bytes), "GU W capacity too small or range overflow");

        size_t p_plane = 0, p_need = 0, p_bytes = 0;
        require(aligned_ok(a.P, 16u) && (a.pp % 8u) == 0u, "GU P alignment or pp % 8");
        require(mul_ok(static_cast<size_t>(a.p_rows), static_cast<size_t>(a.cols), p_plane) && a.pp >= p_plane &&
                    mul_ok(a.pp, 3u, p_need) && a.p_cap >= p_need && mul_ok(a.p_cap, sizeof(uint16_t), p_bytes) &&
                    range_ok(a.P, p_bytes),
                "GU P capacity too small or range overflow");

        size_t hp_plane = 0, hp_need = 0, hp_bytes = 0;
        require(aligned_ok(a.Hp, 2u), "GU Hp null or misaligned");
        require(mul_ok(static_cast<size_t>(a.hp_rows), static_cast<size_t>(a.nff), hp_plane) && a.hpp >= hp_plane &&
                    mul_ok(a.hpp, 3u, hp_need) && a.hp_cap >= hp_need && mul_ok(a.hp_cap, sizeof(uint16_t), hp_bytes) &&
                    range_ok(a.Hp, hp_bytes),
                "GU Hp capacity too small or range overflow");

        require(!overlap(a.Hp, hp_bytes, a.W, a.w_bytes), "GU Hp overlaps W");
        require(!overlap(a.Hp, hp_bytes, a.P, p_bytes), "GU Hp overlaps P");
        if (a.tiles > 0) check_group_nonoverlap(a.g, a.Hp, hp_bytes);

        if (is_kq_fmt(a.fmt)) {
            require(a.xdiv >= 1 && a.x_rows >= 1, "GU KQ requires xdiv >= 1 and x_rows >= 1");
            size_t x_need = 0, x_bytes = 0;
            const size_t nb = static_cast<size_t>(a.cols / 32);
            require(aligned_ok(a.X, 4u) && mul_ok(static_cast<size_t>(a.x_rows), nb, x_need) && a.x_cap >= x_need &&
                        mul_ok(a.x_cap, sizeof(float), x_bytes) && range_ok(a.X, x_bytes),
                    "GU X capacity too small or range overflow");
            require(!overlap(a.Hp, hp_bytes, a.X, x_bytes), "GU Hp overlaps X");
            if (!a.one) {
                size_t sb = 0;
                require(aligned_ok(a.slots, 4u) && a.slots_cap >= 1u && mul_ok(a.slots_cap, sizeof(int32_t), sb) &&
                            range_ok(a.slots, sb),
                        "GU KQ slots missing or invalid");
                require(!overlap(a.Hp, hp_bytes, a.slots, sb), "GU Hp overlaps slots");
            }
        }

        if (a.escale) {
            size_t eb = 0;
            require(aligned_ok(a.escale, 4u) && a.escale_cap >= static_cast<size_t>(a.n_expert) &&
                        mul_ok(a.escale_cap, sizeof(float), eb) && range_ok(a.escale, eb),
                    "GU escale capacity too small or misaligned");
            require(!overlap(a.Hp, hp_bytes, a.escale, eb), "GU Hp overlaps escale");
        }

        size_t g1 = 0;
        require(mul_ok(static_cast<size_t>(a.nff / 16), static_cast<size_t>(SLM_GU_NSEG * SG_SIZE), g1) &&
                    g1 <= static_cast<size_t>(INT_MAX),
                "GU grid overflow");
        return SmallQSlmGuPlan(a);
    }

    const SmallQSlmGuArgs &args() const noexcept { return a_; }
    bool valid() const noexcept { return valid_; }

  private:
    SmallQSlmGuArgs a_{};
    bool valid_ = false;
    explicit SmallQSlmGuPlan(const SmallQSlmGuArgs &a) noexcept : a_(a), valid_(true) {}
};

class SmallQSlmDnPlan {
  public:
    SmallQSlmDnPlan() = delete;
    SmallQSlmDnPlan(const SmallQSlmDnPlan &) = default;
    SmallQSlmDnPlan(SmallQSlmDnPlan &&) = default;
    SmallQSlmDnPlan &operator=(const SmallQSlmDnPlan &) = delete;
    SmallQSlmDnPlan &operator=(SmallQSlmDnPlan &&) = delete;

    static SmallQSlmDnPlan make(const SmallQSlmDnArgs &a) {
        using namespace detail;
        require(is_dn_fmt(a.fmt), "DN fmt must be F_Q5_0 or F_IQ4_NL");
        require(a.cols >= 64 && (a.cols % 64) == 0, "DN cols must be >= 64 and a multiple of 64");
        const int nseg = slm_dn_nseg_of(a.cols);
        require(slm_dn_nseg_ok(nseg), "DN nseg must be in {1, 2, 3, 5}");
        require(a.E > 0 && (a.E % 32) == 0 && a.E <= (1 << 16), "DN E invalid");
        require(a.n_expert >= 1 && a.n_expert <= (1 << 16), "DN n_expert invalid");
        require(a.tiles >= 0 && static_cast<size_t>(a.tiles) <= a.g.tiles_cap, "DN tiles out of range");
        require(a.p_rows >= 1 && a.y_rows >= 1 && a.ldy >= a.E, "DN p_rows/y_rows/ldy invalid");

        const size_t r16 = rb16_of(a.fmt, a.cols);
        size_t exp_min_es = 0, w_need = 0;
        require(mul_ok(static_cast<size_t>(a.E / 16), r16, exp_min_es), "DN estride overflow");
        require(a.estride >= exp_min_es && (a.estride % 16u) == 0u, "DN estride too small or misaligned");
        require(aligned_ok(a.W, 16u), "DN W null or not 16-byte aligned");
        require(mul_ok(static_cast<size_t>(a.n_expert), a.estride, w_need), "DN W total bytes overflow");
        require(a.w_bytes >= w_need && range_ok(a.W, a.w_bytes), "DN W capacity too small or range overflow");

        size_t p_plane = 0, p_need = 0, p_bytes = 0;
        require(aligned_ok(a.P, 16u) && (a.pp % 8u) == 0u, "DN P alignment or pp % 8");
        require(mul_ok(static_cast<size_t>(a.p_rows), static_cast<size_t>(a.cols), p_plane) && a.pp >= p_plane &&
                    mul_ok(a.pp, 3u, p_need) && a.p_cap >= p_need && mul_ok(a.p_cap, sizeof(uint16_t), p_bytes) &&
                    range_ok(a.P, p_bytes),
                "DN P capacity too small or range overflow");

        size_t y_pref = 0, y_need = 0, y_bytes = 0;
        require(aligned_ok(a.Y, 4u), "DN Y null or misaligned");
        require(mul_ok(static_cast<size_t>(a.y_rows - 1), static_cast<size_t>(a.ldy), y_pref) &&
                    add_ok(y_pref, static_cast<size_t>(a.E), y_need) && a.y_cap >= y_need &&
                    mul_ok(a.y_cap, sizeof(float), y_bytes) && range_ok(a.Y, y_bytes),
                "DN Y capacity too small or range overflow");

        size_t sb = 0;
        require(aligned_ok(a.slots, 4u) && a.slots_cap >= 1u && mul_ok(a.slots_cap, sizeof(int32_t), sb) &&
                    range_ok(a.slots, sb),
                "DN slots null or invalid");

        require(!overlap(a.Y, y_bytes, a.W, a.w_bytes), "DN Y overlaps W");
        require(!overlap(a.Y, y_bytes, a.P, p_bytes), "DN Y overlaps P");
        require(!overlap(a.Y, y_bytes, a.slots, sb), "DN Y overlaps slots");
        if (a.tiles > 0) check_group_nonoverlap(a.g, a.Y, y_bytes);

        size_t g1 = 0;
        require(mul_ok(static_cast<size_t>(a.E / 32), static_cast<size_t>(nseg * SG_SIZE), g1) &&
                    g1 <= static_cast<size_t>(INT_MAX),
                "DN grid overflow");
        return SmallQSlmDnPlan(a);
    }

    const SmallQSlmDnArgs &args() const noexcept { return a_; }
    bool valid() const noexcept { return valid_; }
    int nseg() const noexcept { return slm_dn_nseg_of(a_.cols); }

  private:
    SmallQSlmDnArgs a_{};
    bool valid_ = false;
    explicit SmallQSlmDnPlan(const SmallQSlmDnArgs &a) noexcept : a_(a), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<SmallQSlmGuPlan> && !std::is_copy_assignable_v<SmallQSlmGuPlan> &&
                  !std::is_move_assignable_v<SmallQSlmGuPlan>,
              "SmallQSlmGuPlan must be immutable");
static_assert(!std::is_default_constructible_v<SmallQSlmDnPlan> && !std::is_copy_assignable_v<SmallQSlmDnPlan> &&
                  !std::is_move_assignable_v<SmallQSlmDnPlan>,
              "SmallQSlmDnPlan must be immutable");

// ---- Pure-Host Reference & Emulation (0-ULP oracle & SLM AoSoA mirror for Tier-0 ASan+UBSan) -------------------

namespace host {

inline float h2f_u16(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t f = m;
            int ex = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                --ex;
            }
            bits = s | (static_cast<uint32_t>(ex + 127) << 23) | ((f & 0x03FFu) << 13);
        }
    } else if (e == 31u) {
        bits = (m == 0u) ? (s | 0x7F800000u) : (s | 0x7FC00000u | (m << 13));
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return std::bit_cast<float>(bits);
}

inline float bf2f(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f2bf_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void split3_host(float v, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = f2bf_rne(v);
    const float r1 = v - bf2f(a);
    b = f2bf_rne(r1);
    const float r2 = r1 - bf2f(b);
    c = f2bf_rne(r2);
}

inline void split3_store_host(float v, uint16_t *p, size_t ps) noexcept {
    uint16_t a = 0, b = 0, c = 0;
    split3_host(v, a, b, c);
    p[0] = a;
    p[ps] = b;
    p[2u * ps] = c;
}

inline float act_host(float g, float u, float s, bool sc, float beta, float lb) noexcept {
    if (sc) {
        g = g * s;
        u = u * s;
    }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

struct QRawHost {
    uint32_t c[4]{};
    uint32_t hb = 0, rd = 0, gd = 0;
};

template <int F>
inline QRawHost fetch_host(const uint8_t *u, const uint8_t *ga, int ln) noexcept {
    using LF = Lay<F>;
    QRawHost r{};
    std::memcpy(&r.c[0], u + 8 * ln, 4);
    std::memcpy(&r.c[1], u + 8 * ln + 4, 4);
    std::memcpy(&r.c[2], u + 128 + 8 * ln, 4);
    std::memcpy(&r.c[3], u + 128 + 8 * ln + 4, 4);
    if constexpr (LF::HB) std::memcpy(&r.hb, u + 256 + 4 * ln, 4);
    if constexpr (F == F_IQ4_XS) r.rd = u[LF::RD0 + ln];
    else {
        uint16_t t = 0;
        std::memcpy(&t, u + LF::RD0 + 2 * ln, 2);
        r.rd = t;
    }
    if constexpr (LF::KQ) std::memcpy(&r.gd, ga + 4 * ln, 4);
    else if constexpr (F == F_IQ4_XS) {
        uint16_t t = 0;
        std::memcpy(&t, ga + 2 * ln, 2);
        r.gd = t;
    }
    return r;
}

template <int F>
inline void scale_host(const QRawHost &r, float &s, float &nm) noexcept {
    if constexpr (F == F_Q5_0 || F == F_IQ4_NL) {
        s = h2f_u16(static_cast<uint16_t>(r.rd));
        nm = 0.0f;
    } else if constexpr (F == F_IQ4_XS) {
        s = h2f_u16(static_cast<uint16_t>(r.gd)) * static_cast<float>(static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(r.rd))));
        nm = 0.0f;
    } else {
        s = h2f_u16(static_cast<uint16_t>(r.gd)) * static_cast<float>(static_cast<int>(r.rd & 0xFFu));
        const float m1 = h2f_u16(static_cast<uint16_t>(r.gd >> 16)) * static_cast<float>(static_cast<int>(r.rd >> 8));
        nm = std::fma(s, F == F_Q5_K ? 16.0f : 8.0f, -m1);
    }
}

// Host model of one bf16xbf16->fp32 DPAS k=16 step (ordered exact dot product from acc).
inline float dpas16_host(const uint16_t *a_row, const uint32_t b_words[8], float acc) noexcept {
    float sum = acc;
    for (int j = 0; j < 8; ++j) {
        const float b0 = bf2f(static_cast<uint16_t>(b_words[j] & 0xFFFFu));
        const float b1 = bf2f(static_cast<uint16_t>(b_words[j] >> 16));
        const float a0 = bf2f(a_row[2 * j]);
        const float a1 = bf2f(a_row[2 * j + 1]);
        sum = std::fma(a0, b0, sum);
        sum = std::fma(a1, b1, sum);
    }
    return sum;
}

template <int F>
inline void decode_step_words_host(const QRawHost &r, int h, uint32_t out[8], const uint32_t *lut) noexcept {
    const uint32_t lo = r.c[2 * h];
    const uint32_t hi = r.c[2 * h + 1];
    const uint32_t h16 = r.hb >> (16 * h);
    for (int j = 0; j < 8; ++j) {
        if constexpr (Lay<F>::NL) {
            const uint32_t idx = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
            out[j] = lut[idx];
        } else {
            out[j] = direct_pair<F>(lo, hi, h16, j);
        }
    }
}

// Exact host mirror of XSmallQSlmGu<F> (verifies 4,608/5,632 B AoSoA SLM + branch-split + 2-pass cnt=9..16).
template <int F, int MUT = 0>
inline void eval_gu_host(const SmallQSlmGuPlan &p) {
    using LF = Lay<F>;
    detail::require(p.valid() && p.args().fmt == F, "eval_gu_host: plan/fmt mismatch");
    const SmallQSlmGuArgs &a = p.args();
    if (a.tiles == 0) return;
    const int nt = a.g.ntiles[0];
    if (nt <= 0) return;
    const int nb = a.cols / 32;
    const int nrb = a.nff / 16;
    const int slots_lim = static_cast<int>(std::min<size_t>(a.slots_cap, static_cast<size_t>(INT_MAX)));

    std::array<uint32_t, slm_gu_u32<F>()> slm{};
    if constexpr (LF::NL) {
        for (int i = 0; i < static_cast<int>(SLM_NL_LUT_U32); ++i)
            slm[SLM_GU_FOLD_U32 + static_cast<size_t>(i)] = lut_pair<F>(i);
    }
    const uint32_t *lut_ptr = LF::NL ? (slm.data() + SLM_GU_FOLD_U32) : nullptr;

    for (int t = 0; t < a.tiles; ++t) {
        if (t >= nt) continue;
        const int cnt = a.g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) continue;
        const int last_sub = (cnt > SLM_MMAX) ? SLM_MMAX : 0;
        const int p_need = a.one ? width_of(imin(SLM_MMAX, cnt)) : (last_sub + width_of(cnt - last_sub));
        const int hp_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : hp_s0;
        if (s0 < 0 || s0 > a.p_rows - p_need) continue;
        if (hp_s0 < 0 || hp_s0 > a.hp_rows - cnt) continue;
        const int raw_e = a.g.tile_exp[t];
        if (raw_e < 0 || raw_e >= a.n_expert) continue;
        if constexpr (LF::KQ) {
            if (!a.one) {
                if (hp_s0 > slots_lim - cnt) continue;
                bool tok_ok = true;
                for (int i = 0; i < cnt; ++i) {
                    const int32_t sl = a.slots[hp_s0 + i];
                    if (sl < 0 || (sl / a.xdiv) >= a.x_rows) {
                        tok_ok = false;
                        break;
                    }
                }
                if (!tok_ok) continue;
            }
        }
        const uint8_t *We = a.W + static_cast<size_t>(raw_e) * a.estride;

        for (int rbk = 0; rbk < nrb; ++rbk) {
            const uint8_t *w0 = We + static_cast<size_t>(rbk) * LF::rb16(a.cols);
            const uint8_t *w1 = We + static_cast<size_t>(nrb + rbk) * LF::rb16(a.cols);

            for (int sub = 0; sub < cnt; sub += SLM_MMAX) {
                const int scnt = imin(SLM_MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);
                std::array<int, SLM_MMAX> tok{};
                if constexpr (LF::KQ) {
                    for (int q = 0; q < SLM_MMAX; ++q) {
                        tok[static_cast<size_t>(q)] =
                            a.one ? 0 : (a.slots[hp_s0 + sub + imin(q, scnt - 1)] / a.xdiv);
                    }
                }
                std::array<std::array<std::array<float, SG_SIZE>, SLM_MMAX>, SLM_GU_NSEG> up_buf{};

                // Phase 1: 9 SGs compute groups seg = 0..8, store gate into SLM and keep up in up_buf
                for (int seg = 0; seg < SLM_GU_NSEG; ++seg) {
                    const int b0 = seg * 8;
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        std::array<float, SLM_MMAX> gs0{}, gs1{};
                        for (int i = 0; i < 8; ++i) {
                            const int b = b0 + i;
                            const QRawHost r0 = fetch_host<F>(w0 + LF::unit(b), LF::GD ? (w0 + LF::garea(b)) : nullptr, ln);
                            const QRawHost r1 = fetch_host<F>(w1 + LF::unit(b), LF::GD ? (w1 + LF::garea(b)) : nullptr, ln);
                            float s_g = 0.0f, nm_g = 0.0f, s_u = 0.0f, nm_u = 0.0f;
                            scale_host<F>(r0, s_g, nm_g);
                            scale_host<F>(r1, s_u, nm_u);
                            std::array<float, SLM_MMAX> c0{}, c1{};
                            for (int h = 0; h < 2; ++h) {
                                uint32_t bw0[8], bw1[8];
                                decode_step_words_host<F>(r0, h, bw0, lut_ptr);
                                decode_step_words_host<F>(r1, h, bw1, lut_ptr);
                                for (int m = 0; m < scnt; ++m) {
                                    const uint16_t *pa = a.P + static_cast<size_t>(sub_s0 + m) * static_cast<size_t>(a.cols) +
                                                         static_cast<size_t>(2 * b + h) * 16u;
                                    float cg = c0[static_cast<size_t>(m)];
                                    float cu = c1[static_cast<size_t>(m)];
                                    if constexpr (MUT == 1) {
                                        cg = dpas16_host(pa + a.pp, bw0, cg);
                                        cg = dpas16_host(pa, bw0, cg);
                                        cg = dpas16_host(pa + 2u * a.pp, bw0, cg);
                                    } else {
                                        cg = dpas16_host(pa, bw0, cg);
                                        cg = dpas16_host(pa + a.pp, bw0, cg);
                                        cg = dpas16_host(pa + 2u * a.pp, bw0, cg);
                                    }
                                    cu = dpas16_host(pa, bw1, cu);
                                    cu = dpas16_host(pa + a.pp, bw1, cu);
                                    cu = dpas16_host(pa + 2u * a.pp, bw1, cu);
                                    c0[static_cast<size_t>(m)] = cg;
                                    c1[static_cast<size_t>(m)] = cu;
                                }
                            }
                            for (int m = 0; m < scnt; ++m) {
                                gs0[static_cast<size_t>(m)] = std::fma(s_g, c0[static_cast<size_t>(m)], gs0[static_cast<size_t>(m)]);
                                gs1[static_cast<size_t>(m)] = std::fma(s_u, c1[static_cast<size_t>(m)], gs1[static_cast<size_t>(m)]);
                                if constexpr (LF::KQ) {
                                    if constexpr (MUT != 2) {
                                        const float xv = a.X[static_cast<size_t>(tok[static_cast<size_t>(m)]) * static_cast<size_t>(nb) +
                                                             static_cast<size_t>(b)];
                                        gs0[static_cast<size_t>(m)] = std::fma(nm_g, xv, gs0[static_cast<size_t>(m)]);
                                        gs1[static_cast<size_t>(m)] = std::fma(nm_u, xv, gs1[static_cast<size_t>(m)]);
                                    }
                                }
                            }
                        }
                        for (int m = 0; m < scnt; ++m) {
                            slm[slm_gu_idx(seg, m, ln)] = std::bit_cast<uint32_t>(gs0[static_cast<size_t>(m)]);
                            up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)] = gs1[static_cast<size_t>(m)];
                        }
                    }
                }

                // Barrier #1 -> SGs seg < scnt fold gate from 4,608 B SLM
                std::array<std::array<float, SG_SIZE>, SLM_MMAX> tg{};
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        float acc = 0.0f;
                        if constexpr (MUT == 3) {
                            for (int s = SLM_GU_NSEG - 1; s >= 0; --s) acc = acc + std::bit_cast<float>(slm[slm_gu_idx(s, r, ln)]);
                        } else {
                            for (int s = 0; s < SLM_GU_NSEG; ++s) acc = acc + std::bit_cast<float>(slm[slm_gu_idx(s, r, ln)]);
                        }
                        tg[static_cast<size_t>(r)][static_cast<size_t>(ln)] = acc;
                    }
                }

                // Barrier #2 -> reuse 4,608 B SLM for up branch
                for (int seg = 0; seg < SLM_GU_NSEG; ++seg) {
                    for (int m = 0; m < scnt; ++m) {
                        for (int ln = 0; ln < SG_SIZE; ++ln) {
                            slm[slm_gu_idx(seg, m, ln)] =
                                std::bit_cast<uint32_t>(up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)]);
                        }
                    }
                }

                // Barrier #3 -> SGs seg < scnt fold up, act, split3_store into Hp
                const bool sc = (a.escale != nullptr);
                const float es = sc ? a.escale[raw_e] : 1.0f;
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        float tu = 0.0f;
                        for (int s = 0; s < SLM_GU_NSEG; ++s) tu = tu + std::bit_cast<float>(slm[slm_gu_idx(s, r, ln)]);
                        const float v = act_host(tg[static_cast<size_t>(r)][static_cast<size_t>(ln)], tu, es, sc, a.beta, a.lb);
                        split3_store_host(v, a.Hp + static_cast<size_t>(hp_s0 + sub + r) * static_cast<size_t>(a.nff) +
                                                 static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                                          a.hpp);
                    }
                }
            }
        }
    }
}

// Exact host mirror of XSmallQSlmDn<F> (verifies 5,120/6,144 B dual-branch AoSoA SLM + 2-pass cnt=9..16).
template <int F, int MUT = 0>
inline void eval_dn_host(const SmallQSlmDnPlan &p) {
    using LF = Lay<F>;
    detail::require(p.valid() && p.args().fmt == F, "eval_dn_host: plan/fmt mismatch");
    const SmallQSlmDnArgs &a = p.args();
    if (a.tiles == 0) return;
    const int nt = a.g.ntiles[0];
    if (nt <= 0) return;
    const int nb = a.cols / 32;
    const int nseg = p.nseg();
    const int nrb = a.E / 32;
    const int slots_lim = static_cast<int>(std::min<size_t>(a.slots_cap, static_cast<size_t>(INT_MAX)));

    const size_t fold_u32 = static_cast<size_t>(nseg) * static_cast<size_t>(SLM_DN_STRIDE_SEG);
    std::vector<uint32_t> slm(fold_u32 + (LF::NL ? SLM_NL_LUT_U32 : 0u), 0x7FC01234u);
    if constexpr (LF::NL) {
        for (int i = 0; i < static_cast<int>(SLM_NL_LUT_U32); ++i)
            slm[fold_u32 + static_cast<size_t>(i)] = lut_pair<F>(i);
    }
    const uint32_t *lut_ptr = LF::NL ? (slm.data() + fold_u32) : nullptr;

    for (int t = 0; t < a.tiles; ++t) {
        if (t >= nt) continue;
        const int cnt = a.g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) continue;
        const int last_sub = (cnt > SLM_MMAX) ? SLM_MMAX : 0;
        const int p_need = a.one ? width_of(imin(SLM_MMAX, cnt)) : (last_sub + width_of(cnt - last_sub));
        const int slot_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : slot_s0;
        if (s0 < 0 || s0 > a.p_rows - p_need) continue;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) continue;
        const int raw_e = a.g.tile_exp[t];
        if (raw_e < 0 || raw_e >= a.n_expert) continue;
        const uint8_t *We = a.W + static_cast<size_t>(raw_e) * a.estride;

        for (int rbk = 0; rbk < nrb; ++rbk) {
            const uint8_t *w0 = We + static_cast<size_t>(2 * rbk) * LF::rb16(a.cols);
            const uint8_t *w1 = We + static_cast<size_t>(2 * rbk + 1) * LF::rb16(a.cols);

            for (int sub = 0; sub < cnt; sub += SLM_MMAX) {
                const int scnt = imin(SLM_MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);

                for (int seg = 0; seg < nseg; ++seg) {
                    const int b0 = seg * 8;
                    const int nb_seg = imin(8, nb - b0);
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        std::array<float, SLM_MMAX> gs0{}, gs1{};
                        for (int i = 0; i < nb_seg; ++i) {
                            const int b = b0 + i;
                            const QRawHost r0 = fetch_host<F>(w0 + LF::unit(b), nullptr, ln);
                            const QRawHost r1 = fetch_host<F>(w1 + LF::unit(b), nullptr, ln);
                            float s0_f = 0.0f, nm0 = 0.0f, s1_f = 0.0f, nm1 = 0.0f;
                            scale_host<F>(r0, s0_f, nm0);
                            scale_host<F>(r1, s1_f, nm1);
                            std::array<float, SLM_MMAX> c0{}, c1{};
                            for (int h = 0; h < 2; ++h) {
                                uint32_t bw0[8], bw1[8];
                                decode_step_words_host<F>(r0, h, bw0, lut_ptr);
                                decode_step_words_host<F>(r1, h, bw1, lut_ptr);
                                for (int m = 0; m < scnt; ++m) {
                                    const uint16_t *pa = a.P + static_cast<size_t>(sub_s0 + m) * static_cast<size_t>(a.cols) +
                                                         static_cast<size_t>(2 * b + h) * 16u;
                                    float v0 = c0[static_cast<size_t>(m)];
                                    float v1 = c1[static_cast<size_t>(m)];
                                    v0 = dpas16_host(pa, bw0, v0);
                                    v0 = dpas16_host(pa + a.pp, bw0, v0);
                                    v0 = dpas16_host(pa + 2u * a.pp, bw0, v0);
                                    v1 = dpas16_host(pa, bw1, v1);
                                    v1 = dpas16_host(pa + a.pp, bw1, v1);
                                    v1 = dpas16_host(pa + 2u * a.pp, bw1, v1);
                                    c0[static_cast<size_t>(m)] = v0;
                                    c1[static_cast<size_t>(m)] = v1;
                                }
                            }
                            for (int m = 0; m < scnt; ++m) {
                                gs0[static_cast<size_t>(m)] = std::fma(s0_f, c0[static_cast<size_t>(m)], gs0[static_cast<size_t>(m)]);
                                gs1[static_cast<size_t>(m)] = std::fma(s1_f, c1[static_cast<size_t>(m)], gs1[static_cast<size_t>(m)]);
                            }
                        }
                        for (int m = 0; m < scnt; ++m) {
                            slm[slm_dn_idx(seg, m, 0, ln)] = std::bit_cast<uint32_t>(gs0[static_cast<size_t>(m)]);
                            slm[slm_dn_idx(seg, m, 1, ln)] = std::bit_cast<uint32_t>(gs1[static_cast<size_t>(m)]);
                        }
                    }
                }

                // Barrier -> fold s = 0..nseg-1 and scatter directly to Y[orig_slot * ldy + row]
                for (int r = 0; r < scnt; ++r) {
                    const int32_t orig_slot = a.slots[slot_s0 + sub + r];
                    if (orig_slot < 0 || orig_slot >= a.y_rows) continue;
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        float y0 = 0.0f, y1 = 0.0f;
                        if constexpr (MUT == 3) {
                            for (int s = nseg - 1; s >= 0; --s) {
                                y0 = y0 + std::bit_cast<float>(slm[slm_dn_idx(s, r, 0, ln)]);
                                y1 = y1 + std::bit_cast<float>(slm[slm_dn_idx(s, r, 1, ln)]);
                            }
                        } else {
                            for (int s = 0; s < nseg; ++s) {
                                y0 = y0 + std::bit_cast<float>(slm[slm_dn_idx(s, r, 0, ln)]);
                                y1 = y1 + std::bit_cast<float>(slm[slm_dn_idx(s, r, 1, ln)]);
                            }
                        }
                        float *yo = a.Y + static_cast<size_t>(orig_slot) * static_cast<size_t>(a.ldy) +
                                    static_cast<size_t>(rbk) * 32u + static_cast<size_t>(ln);
                        yo[0] = y0;
                        yo[16] = y1;
                    }
                }
            }
        }
    }
}

} // namespace host

// ---- SYCL Device Kernels & Launchers (omitted in pure-host builds) ---------------------------------------------

#ifndef INK_XQS_HOST_ONLY

namespace dev {

struct DevGroups {
    const int32_t *ntiles;
    const int32_t *tile_exp;
    const int32_t *tile_s0;
    const int32_t *tile_n;
    static DevGroups of(const GroupSpan &g) noexcept { return {g.ntiles, g.tile_exp, g.tile_s0, g.tile_n}; }
};

struct QBlk {
    uint32_t c0, c1, c2, c3;
    uint32_t hb, rd;
};

template <int F>
inline QBlk fetch_blk(const uint8_t *u, int ln) noexcept {
    using LF = Lay<F>;
    QBlk r{};
    const sycl::vec<uint32_t, 2> a = *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(u + 8 * ln);
    const sycl::vec<uint32_t, 2> b = *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(u + 128 + 8 * ln);
    r.c0 = a[0]; r.c1 = a[1]; r.c2 = b[0]; r.c3 = b[1];
    r.hb = LF::HB ? *reinterpret_cast<const uint32_t *>(u + 256 + 4 * ln) : 0u;
    if constexpr (F == F_IQ4_XS) r.rd = u[LF::RD0 + ln];
    else r.rd = *reinterpret_cast<const uint16_t *>(u + LF::RD0 + 2 * ln);
    return r;
}

template <int F>
inline uint32_t fetch_gd(const uint8_t *ga, int ln) noexcept {
    if constexpr (Lay<F>::KQ) return *reinterpret_cast<const uint32_t *>(ga + 4 * ln);
    else if constexpr (F == F_IQ4_XS) return *reinterpret_cast<const uint16_t *>(ga + 2 * ln);
    else return 0u;
}

template <int F>
inline void scale_blk(const QBlk &r, float gd_d, float gd_dm, float &s, float &nm) noexcept {
    if constexpr (F == F_Q5_0 || F == F_IQ4_NL) {
        s = xq::h2f(r.rd);
        nm = 0.0f;
    } else if constexpr (F == F_IQ4_XS) {
        s = gd_d * static_cast<float>(static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(r.rd))));
        nm = 0.0f;
    } else {
        s = gd_d * static_cast<float>(static_cast<int>(r.rd & 0xFFu));
        const float m1 = gd_dm * static_cast<float>(static_cast<int>(r.rd >> 8));
        nm = sycl::fma(s, F == F_Q5_K ? 16.0f : 8.0f, -m1);
    }
}

template <int F, size_t LUT_OFF>
inline nvd_int8 decode_b_words(const QBlk &r, int h, const sycl::local_accessor<uint32_t, 1> &slm) noexcept {
    const uint32_t lo = (h == 0) ? r.c0 : r.c2;
    const uint32_t hi = (h == 0) ? r.c1 : r.c3;
    const uint32_t h16 = r.hb >> (16 * h);
    nvd_int8 bw;
    INK_XQS_UNROLL
    for (int j = 0; j < 8; ++j) {
        uint32_t w = 0u;
        if constexpr (Lay<F>::NL) {
            const uint32_t idx = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
            w = slm[LUT_OFF + static_cast<size_t>(idx)];
        } else {
            (void)slm;
            w = direct_pair<F>(lo, hi, h16, j);
        }
        bw[j] = static_cast<int>(w);
    }
    return bw;
}

template <int M>
inline typename s3p::DT<M>::C zero_c() noexcept {
    if constexpr (M == 1) return 0.0f;
    else {
        typename s3p::DT<M>::C z{};
        INK_XQS_UNROLL
        for (int m = 0; m < M; ++m) z[m] = 0.0f;
        return z;
    }
}

template <int M>
inline typename s3p::DT<M>::C fma_scalar_c(float s, typename s3p::DT<M>::C a, typename s3p::DT<M>::C acc) noexcept {
    if constexpr (M == 1) return sycl::fma(s, a, acc);
    else {
        typename s3p::DT<M>::C r;
        INK_XQS_UNROLL
        for (int m = 0; m < M; ++m) r[m] = sycl::fma(s, a[m], acc[m]);
        return r;
    }
}

} // namespace dev

// Kernel 1: WG-flipped parallel-K branch-split SLM-folded XQ Gate|Up
// (NSEG = 9, 144 work-items/WG, grf_size<128>, 4,608 B Q5_K/Q4_K / 5,632 B IQ4_XS <= 8 KiB).
template <int F>
struct XSmallQSlmGu {
    static_assert(is_gu_fmt(F), "XSmallQSlmGu: F must be F_Q5_K, F_Q4_K, or F_IQ4_XS");
    using LF = Lay<F>;
    static constexpr int GRF = 128, MMAX = SLM_MMAX, NSEG = SLM_GU_NSEG;

    const uint8_t *W;
    size_t estride;
    int n_expert, cols, nff, p_rows, hp_rows, slots_lim, x_rows, xdiv;
    dev::DevGroups g;
    const int32_t *slots;
    const uint16_t *P;
    size_t pp;
    bool one;
    const float *X;
    xm::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<uint32_t, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_group(sycl::sub_group sg, int ln, int seg, int scnt, const uint8_t *w0, const uint8_t *w1,
                   const uint16_t *pa, const int *tok, float *up_buf) const {
        const int nb = cols / 32;
        const int b0 = seg * 8;
        const uint32_t gd0_raw = LF::GD ? dev::fetch_gd<F>(w0 + LF::garea(b0), ln) : 0u;
        const uint32_t gd1_raw = LF::GD ? dev::fetch_gd<F>(w1 + LF::garea(b0), ln) : 0u;
        const float gd0_d = LF::GD ? xq::h2f(gd0_raw) : 0.0f;
        const float gd0_dm = LF::KQ ? xq::h2f(gd0_raw >> 16) : 0.0f;
        const float gd1_d = LF::GD ? xq::h2f(gd1_raw) : 0.0f;
        const float gd1_dm = LF::KQ ? xq::h2f(gd1_raw >> 16) : 0.0f;

        auto gs0 = dev::zero_c<M>();
        auto gs1 = dev::zero_c<M>();
        dev::QBlk r0 = dev::fetch_blk<F>(w0 + LF::unit(b0), ln);
        dev::QBlk r1 = dev::fetch_blk<F>(w1 + LF::unit(b0), ln);

        for (int i = 0; i < 8; ++i) {
            const int b = b0 + i;
            auto c0 = dev::zero_c<M>();
            auto c1 = dev::zero_c<M>();
            INK_XQS_UNROLL
            for (int h = 0; h < 2; ++h) {
                const uint16_t *pk = pa + static_cast<size_t>(2 * b + h) * 16u;
                const auto x0 = s3p::load_rows<M>(sg, pk, cols);
                const auto x1 = s3p::load_rows<M>(sg, pk + pp, cols);
                const auto x2 = s3p::load_rows<M>(sg, pk + 2u * pp, cols);
                {
                    const nvd_int8 bw0 = dev::decode_b_words<F, SLM_GU_FOLD_U32>(r0, h, slm);
                    c0 = s3p::dpas_m<M>(x0, bw0, c0);
                    c0 = s3p::dpas_m<M>(x1, bw0, c0);
                    c0 = s3p::dpas_m<M>(x2, bw0, c0);
                }
                {
                    const nvd_int8 bw1 = dev::decode_b_words<F, SLM_GU_FOLD_U32>(r1, h, slm);
                    c1 = s3p::dpas_m<M>(x0, bw1, c1);
                    c1 = s3p::dpas_m<M>(x1, bw1, c1);
                    c1 = s3p::dpas_m<M>(x2, bw1, c1);
                }
            }
            float s0 = 0.0f, nm0 = 0.0f, s1 = 0.0f, nm1 = 0.0f;
            dev::scale_blk<F>(r0, gd0_d, gd0_dm, s0, nm0);
            dev::scale_blk<F>(r1, gd1_d, gd1_dm, s1, nm1);
            if (i + 1 < 8) {
                r0 = dev::fetch_blk<F>(w0 + LF::unit(b + 1), ln);
                r1 = dev::fetch_blk<F>(w1 + LF::unit(b + 1), ln);
            }
            gs0 = dev::fma_scalar_c<M>(s0, c0, gs0);
            gs1 = dev::fma_scalar_c<M>(s1, c1, gs1);
            if constexpr (LF::KQ) {
                if constexpr (M == 1) {
                    const float xv = X[static_cast<size_t>(tok[0]) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                    gs0 = sycl::fma(nm0, xv, gs0);
                    gs1 = sycl::fma(nm1, xv, gs1);
                } else {
                    INK_XQS_UNROLL
                    for (int m = 0; m < M; ++m) {
                        const float xv = X[static_cast<size_t>(tok[m]) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                        gs0[m] = sycl::fma(nm0, xv, gs0[m]);
                        gs1[m] = sycl::fma(nm1, xv, gs1[m]);
                    }
                }
            }
        }

        const size_t seg_base = static_cast<size_t>(seg) * static_cast<size_t>(SLM_GU_STRIDE_SEG);
        INK_XQS_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < scnt) {
                slm[seg_base + static_cast<size_t>(m) * static_cast<size_t>(SLM_GU_STRIDE_ROW) + static_cast<size_t>(ln)] =
                    sycl::bit_cast<uint32_t>(s3p::lane_el<M>(gs0, m));
                up_buf[m] = s3p::lane_el<M>(gs1, m);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (deadlock-free; supports cnt in [1, 16])
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? width_of(imin(MMAX, cnt)) : (last_sub + width_of(cnt - last_sub));
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (raw_e < 0 || raw_e >= n_expert) return;
        if constexpr (LF::KQ) {
            if (!one) {
                if (hp_s0 > slots_lim - cnt) return;
                for (int i = 0; i < cnt; ++i) {
                    const int32_t sl = slots[hp_s0 + i];
                    if (sl < 0 || (sl / xdiv) >= x_rows) return;
                }
            }
        }

        const auto sg = it.get_sub_group();
        const int seg = static_cast<int>(sg.get_group_linear_id()); // 0..8
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk = static_cast<int>(it.get_group(1));          // 0..nff/16 - 1
        const size_t seg_base = static_cast<size_t>(seg) * static_cast<size_t>(SLM_GU_STRIDE_SEG);

        if constexpr (LF::NL) {
            const int lid = seg * SG_SIZE + ln;
            for (int i = lid; i < static_cast<int>(SLM_NL_LUT_U32); i += NSEG * SG_SIZE) {
                slm[SLM_GU_FOLD_U32 + static_cast<size_t>(i)] = lut_pair<F>(i);
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        const uint8_t *Wp = ink::gptr(W) + static_cast<size_t>(raw_e) * estride;
        const int nrb = nff / 16;
        const uint8_t *w0 = Wp + static_cast<size_t>(rbk) * LF::rb16(cols);
        const uint8_t *w1 = Wp + static_cast<size_t>(nrb + rbk) * LF::rb16(cols);

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            int tok[MMAX];
            INK_XQS_UNROLL
            for (int q = 0; q < MMAX; ++q) {
                tok[q] = (one || !LF::KQ) ? 0 : (slots[hp_s0 + sub + imin(q, scnt - 1)] / xdiv);
            }
            float up_buf[MMAX] = {};
            const uint16_t *pa = ink::gptr(P) + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);
            if (scnt <= 1) run_group<1>(sg, ln, seg, scnt, w0, w1, pa, tok, up_buf);
            else if (scnt <= 2) run_group<2>(sg, ln, seg, scnt, w0, w1, pa, tok, up_buf);
            else if (scnt <= 4) run_group<4>(sg, ln, seg, scnt, w0, w1, pa, tok, up_buf);
            else run_group<8>(sg, ln, seg, scnt, w0, w1, pa, tok, up_buf);

            // Barrier #1 (WG-uniform): all 9 SGs have written branch 0 (gate) into 4,608 B fold SLM
            it.barrier(sycl::access::fence_space::local_space);

            float tg = 0.0f;
            const size_t rbase = static_cast<size_t>(seg) * static_cast<size_t>(SLM_GU_STRIDE_ROW) + static_cast<size_t>(ln);
            if (seg < scnt) {
                INK_XQS_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    tg = tg + sycl::bit_cast<float>(slm[static_cast<size_t>(s) * static_cast<size_t>(SLM_GU_STRIDE_SEG) + rbase]);
                }
            }

            // Barrier #2 (WG-uniform): all SGs finished reading gate before reusing fold SLM for branch 1 (up)
            it.barrier(sycl::access::fence_space::local_space);

            INK_XQS_UNROLL
            for (int m = 0; m < MMAX; ++m) {
                if (m < scnt) {
                    slm[seg_base + static_cast<size_t>(m) * static_cast<size_t>(SLM_GU_STRIDE_ROW) + static_cast<size_t>(ln)] =
                        sycl::bit_cast<uint32_t>(up_buf[m]);
                }
            }

            // Barrier #3 (WG-uniform): all 9 SGs have written branch 1 (up) into fold SLM
            it.barrier(sycl::access::fence_space::local_space);

            if (seg < scnt) {
                float tu = 0.0f;
                INK_XQS_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    tu = tu + sycl::bit_cast<float>(slm[static_cast<size_t>(s) * static_cast<size_t>(SLM_GU_STRIDE_SEG) + rbase]);
                }
                const bool sc = (op.escale != nullptr);
                const float es = sc ? op.escale[raw_e] : 1.0f;
                const float v = xm::act(tg, tu, es, sc, op.beta, op.lb);
                ink::split3_store(v, ink::gptr(Hp) + static_cast<size_t>(hp_s0 + sub + seg) * static_cast<size_t>(nff) +
                                         static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                                  hpp);
            }
        }
    }
};

// Kernel 2: WG-flipped parallel-K dual-branch SLM-folded XQ Down
// (NSEG in {1, 2, 3, 5}, 16..80 work-items/WG, grf_size<128>, 1..5 KiB Q5_0 / 2..6 KiB IQ4_NL <= 8 KiB).
template <int F, int NSEG_V = SLM_DN_NSEG>
struct XSmallQSlmDn {
    static_assert(is_dn_fmt(F), "XSmallQSlmDn: F must be F_Q5_0 or F_IQ4_NL");
    static_assert(slm_dn_nseg_ok(NSEG_V), "XSmallQSlmDn: NSEG_V must be in {1, 2, 3, 5}");
    using LF = Lay<F>;
    static constexpr int GRF = 128, MMAX = SLM_MMAX, NSEG = NSEG_V;
    static constexpr size_t FOLD_U32 = slm_dn_fold_u32_of<NSEG_V>();

    const uint8_t *W;
    size_t estride;
    int n_expert, cols, E, p_rows, slots_lim, y_rows, ldy;
    dev::DevGroups g;
    const int32_t *slots;
    const uint16_t *P;
    size_t pp;
    bool one;
    float *Y;
    sycl::local_accessor<uint32_t, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_group(sycl::sub_group sg, int ln, int seg, int scnt, const uint8_t *w0, const uint8_t *w1,
                   const uint16_t *pa) const {
        const int nb = cols / 32;
        const int b0 = seg * 8;
        const int nb_seg = imin(8, nb - b0);

        auto gs0 = dev::zero_c<M>();
        auto gs1 = dev::zero_c<M>();
        dev::QBlk r0 = dev::fetch_blk<F>(w0 + LF::unit(b0), ln);
        dev::QBlk r1 = dev::fetch_blk<F>(w1 + LF::unit(b0), ln);

        for (int i = 0; i < nb_seg; ++i) {
            const int b = b0 + i;
            auto c0 = dev::zero_c<M>();
            auto c1 = dev::zero_c<M>();
            INK_XQS_UNROLL
            for (int h = 0; h < 2; ++h) {
                const uint16_t *pk = pa + static_cast<size_t>(2 * b + h) * 16u;
                const auto x0 = s3p::load_rows<M>(sg, pk, cols);
                const auto x1 = s3p::load_rows<M>(sg, pk + pp, cols);
                const auto x2 = s3p::load_rows<M>(sg, pk + 2u * pp, cols);
                {
                    const nvd_int8 bw0 = dev::decode_b_words<F, FOLD_U32>(r0, h, slm);
                    c0 = s3p::dpas_m<M>(x0, bw0, c0);
                    c0 = s3p::dpas_m<M>(x1, bw0, c0);
                    c0 = s3p::dpas_m<M>(x2, bw0, c0);
                }
                {
                    const nvd_int8 bw1 = dev::decode_b_words<F, FOLD_U32>(r1, h, slm);
                    c1 = s3p::dpas_m<M>(x0, bw1, c1);
                    c1 = s3p::dpas_m<M>(x1, bw1, c1);
                    c1 = s3p::dpas_m<M>(x2, bw1, c1);
                }
            }
            float s0 = 0.0f, nm0 = 0.0f, s1 = 0.0f, nm1 = 0.0f;
            dev::scale_blk<F>(r0, 0.0f, 0.0f, s0, nm0);
            dev::scale_blk<F>(r1, 0.0f, 0.0f, s1, nm1);
            if (i + 1 < nb_seg) {
                r0 = dev::fetch_blk<F>(w0 + LF::unit(b + 1), ln);
                r1 = dev::fetch_blk<F>(w1 + LF::unit(b + 1), ln);
            }
            gs0 = dev::fma_scalar_c<M>(s0, c0, gs0);
            gs1 = dev::fma_scalar_c<M>(s1, c1, gs1);
        }

        const size_t seg_base = static_cast<size_t>(seg) * static_cast<size_t>(SLM_DN_STRIDE_SEG);
        INK_XQS_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < scnt) {
                const size_t row_off = seg_base + static_cast<size_t>(m) * static_cast<size_t>(SLM_DN_STRIDE_ROW) +
                                       static_cast<size_t>(ln);
                slm[row_off] = sycl::bit_cast<uint32_t>(s3p::lane_el<M>(gs0, m));
                slm[row_off + 16u] = sycl::bit_cast<uint32_t>(s3p::lane_el<M>(gs1, m));
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (deadlock-free; supports cnt in [1, 16])
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > SLM_TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? width_of(imin(MMAX, cnt)) : (last_sub + width_of(cnt - last_sub));
        const int slot_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : slot_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (raw_e < 0 || raw_e >= n_expert) return;

        const auto sg = it.get_sub_group();
        const int seg = static_cast<int>(sg.get_group_linear_id()); // 0..NSEG-1
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk = static_cast<int>(it.get_group(1));          // 0..E/32 - 1

        if constexpr (LF::NL) {
            const int lid = seg * SG_SIZE + ln;
            for (int i = lid; i < static_cast<int>(SLM_NL_LUT_U32); i += NSEG * SG_SIZE) {
                slm[FOLD_U32 + static_cast<size_t>(i)] = lut_pair<F>(i);
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        const uint8_t *Wp = ink::gptr(W) + static_cast<size_t>(raw_e) * estride;
        const uint8_t *w0 = Wp + static_cast<size_t>(2 * rbk) * LF::rb16(cols);
        const uint8_t *w1 = Wp + static_cast<size_t>(2 * rbk + 1) * LF::rb16(cols);

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            const uint16_t *pa = ink::gptr(P) + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);

            if (scnt <= 1) run_group<1>(sg, ln, seg, scnt, w0, w1, pa);
            else if (scnt <= 2) run_group<2>(sg, ln, seg, scnt, w0, w1, pa);
            else if (scnt <= 4) run_group<4>(sg, ln, seg, scnt, w0, w1, pa);
            else run_group<8>(sg, ln, seg, scnt, w0, w1, pa);

            it.barrier(sycl::access::fence_space::local_space);

            for (int r = seg; r < scnt; r += NSEG) {
                float y0 = 0.0f, y1 = 0.0f;
                const size_t rbase = static_cast<size_t>(r) * static_cast<size_t>(SLM_DN_STRIDE_ROW) + static_cast<size_t>(ln);
                INK_XQS_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(SLM_DN_STRIDE_SEG) + rbase;
                    y0 = y0 + sycl::bit_cast<float>(slm[sb]);
                    y1 = y1 + sycl::bit_cast<float>(slm[sb + 16u]);
                }
                const int32_t orig_slot = slots[slot_s0 + sub + r];
                if (orig_slot >= 0 && orig_slot < y_rows) {
                    float *yo = ink::gptr(Y) + static_cast<size_t>(orig_slot) * static_cast<size_t>(ldy) +
                                static_cast<size_t>(rbk) * 32u + static_cast<size_t>(ln);
                    yo[0] = y0;
                    yo[16] = y1;
                }
            }
        }
    }
};

template <int F>
inline sycl::event launch_gu_fmt(sycl::queue &q, const SmallQSlmGuPlan &p) {
    detail::require(p.valid() && p.args().fmt == F, "launch_gu_fmt: plan/fmt mismatch");
    const SmallQSlmGuArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.nff / 16;
    const int slots_lim = static_cast<int>(std::min<size_t>(a.slots_cap, static_cast<size_t>(INT_MAX)));
    const dev::DevGroups g = dev::DevGroups::of(a.g);
    const xm::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> slm(slm_gu_u32<F>(), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles),
                                             static_cast<size_t>(nrb) * static_cast<size_t>(SLM_GU_NSEG * SG_SIZE)),
                              sycl::range<2>(1u, static_cast<size_t>(SLM_GU_NSEG * SG_SIZE))),
            XSmallQSlmGu<F>{a.W, a.estride, a.n_expert, a.cols, a.nff, a.p_rows, a.hp_rows, slots_lim, a.x_rows, a.xdiv,
                            g, a.slots, a.P, a.pp, a.one, a.X, op, a.Hp, a.hpp, slm});
    });
}

inline sycl::event launch_gu(sycl::queue &q, const SmallQSlmGuPlan &p) {
    detail::require(p.valid(), "launch_gu: invalid plan");
    switch (p.args().fmt) {
    case F_Q5_K: return launch_gu_fmt<F_Q5_K>(q, p);
    case F_Q4_K: return launch_gu_fmt<F_Q4_K>(q, p);
    case F_IQ4_XS: return launch_gu_fmt<F_IQ4_XS>(q, p);
    default: throw std::invalid_argument("ink::xqs::launch_gu: unsupported format");
    }
}

template <int F, int NSEG_V>
inline sycl::event launch_dn_fmt_seg(sycl::queue &q, const SmallQSlmDnPlan &p) {
    static_assert(slm_dn_nseg_ok(NSEG_V), "launch_dn_fmt_seg: NSEG_V must be in {1, 2, 3, 5}");
    detail::require(p.valid() && p.args().fmt == F && p.nseg() == NSEG_V, "launch_dn_fmt_seg: plan/fmt/nseg mismatch");
    const SmallQSlmDnArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.E / 32;
    const int slots_lim = static_cast<int>(std::min<size_t>(a.slots_cap, static_cast<size_t>(INT_MAX)));
    const dev::DevGroups g = dev::DevGroups::of(a.g);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> slm(slm_dn_u32_of<F, NSEG_V>(), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles),
                                             static_cast<size_t>(nrb) * static_cast<size_t>(NSEG_V * SG_SIZE)),
                              sycl::range<2>(1u, static_cast<size_t>(NSEG_V * SG_SIZE))),
            XSmallQSlmDn<F, NSEG_V>{a.W, a.estride, a.n_expert, a.cols, a.E, a.p_rows, slots_lim, a.y_rows, a.ldy, g,
                                    a.slots, a.P, a.pp, a.one, a.Y, slm});
    });
}

template <int F>
inline sycl::event launch_dn_fmt(sycl::queue &q, const SmallQSlmDnPlan &p) {
    detail::require(p.valid() && p.args().fmt == F, "launch_dn_fmt: plan/fmt mismatch");
    switch (p.nseg()) {
    case 1: return launch_dn_fmt_seg<F, 1>(q, p);
    case 2: return launch_dn_fmt_seg<F, 2>(q, p);
    case 3: return launch_dn_fmt_seg<F, 3>(q, p);
    case 5: return launch_dn_fmt_seg<F, 5>(q, p);
    default: throw std::invalid_argument("ink::xqs::launch_dn_fmt: unsupported nseg");
    }
}

inline sycl::event launch_dn(sycl::queue &q, const SmallQSlmDnPlan &p) {
    detail::require(p.valid(), "launch_dn: invalid plan");
    switch (p.args().fmt) {
    case F_Q5_0: return launch_dn_fmt<F_Q5_0>(q, p);
    case F_IQ4_NL: return launch_dn_fmt<F_IQ4_NL>(q, p);
    default: throw std::invalid_argument("ink::xqs::launch_dn: unsupported format");
    }
}

#endif // INK_XQS_HOST_ONLY

} // namespace ink::xqs

#ifdef INK_XQS_UNROLL
#undef INK_XQS_UNROLL
#endif
