#pragma once
// tp2_down_combine_m28.hpp: Mega-Win #60A — Multi-Row (M=2..8) Fused NVFP4 SEP_PACK moe_down +
// rank-local tp2_combine for n_ff-split TP=4 (256/320) and TP=2 (576) decode (namespace ink::tp2dm).
//
// Fuses NVFP4 moe_down + rank-local tp2_combine into a single launch with 0.5-3 KiB SLM inside one
// work-group per (token, channel-strip) and ZERO cross-WG atomics/fences, writing directly to
// tp2_y_local[t, c].
//
// Three micro-architectural arms for Tier-1 Card-0 ABBA evaluation:
//   - Arm::SEG_PAR_32 (0): Codex Track A baseline — 1 WG per (token, 32 ch), 8 * NSEG SG16s/WG
//       (8/16/24 SGs for NSEG=1/2/3), 1/2/3 KiB SLM, 1 local-space barrier. Each SG computes one
//       (slot, segment) across 32 channels (2 B-tiles sharing A loads) via s3_pack_m1, then SGs 0..1
//       combine channels 0..15 and 16..31 in parallel.
//   - Arm::FULLK_16   (1): Multi-row generalization of Win #55B XDownCombineNvfp4K — 1 WG per
//       (token, 16 ch), 8 SG16s/WG for all NSEG in {1, 2, 3}, 512 B SLM, 1 local-space barrier.
//       Each SG computes all K-segments of one slot via nvsp::plain_body (PF=4 + L1 prefetch),
//       eliminating ns=4 tail-segment barrier imbalance, then SG 0 combines slots 0..7.
//   - Arm::FULLK_32   (2): Dual-block full-K — 1 WG per (token, 32 ch), 8 SG16s/WG for all NSEG,
//       1,024 B SLM, 1 local-space barrier. Each SG loops s3_pack_m1 over seg=0..NSEG-1 into
//       registers (halving A loads with zero tail-segment imbalance), then SGs 0..1 combine.
//
// Exactness contract (0-ULP bit-exact in BOTH FMA and -DINK_NO_FMA builds):
//   - Exact incumbent NVFP4 SEP_PACK scale expansion + DecPP + DPAS accumulator chains (c1, c23) +
//     final c1 + c23 per segment.
//   - Exact ascending segment fold starting from +0.0f (`v = +0.0f; for s=0..NSEG-1: v = v + seg[s];`).
//   - Optional down_s (`escale[e]`) multiply, then routing weight (`wts[slot]`) multiply.
//   - Exact ascending slot order k=0..7 with first-valid init `acc = any ? (acc + v) : v;`
//     (preserves -0.0f on 1 valid slot, writes +0.0f on 0 valid slots).
//   - Matches BOTH (XSmall3S + TP2CombineAll8SegK<NSEG>) AND (XSmall3SlmDn<NSEG> + TP2CombineAll8FlatK)
//     bit-for-bit across all M in {2..8} and nff in {256, 320, 576} (plus general 64-aligned nseg<=3).
//
// Resource contract:
//   - grf_size<128>, reqd_sub_group_size(16), 0 B private memory, 0 B spill on EVERY kernel.
//
// Build switch (zero leaked macros):
//   -DINK_TP2DM_HOST_ONLY : pure host C++20 (no SYCL) for Tier-0 ASan+UBSan verification.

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
#include <utility>

#if defined(INK_TP2DM_HOST_ONLY) && !defined(INK_NVSP_HOST_ONLY)
#define INK_NVSP_HOST_ONLY 1
#define INK_TP2DM_OWNS_NVSP_HOST 1
#endif

#include "xmx_nvfp4_scale_pack.hpp"

#ifdef INK_TP2DM_OWNS_NVSP_HOST
#undef INK_NVSP_HOST_ONLY
#undef INK_TP2DM_OWNS_NVSP_HOST
#endif

#ifndef INK_TP2DM_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

#if defined(__clang__)
#define INK_TP2DM_UNROLL _Pragma("unroll")
#define INK_TP2DM_NOUNROLL _Pragma("nounroll")
#else
#define INK_TP2DM_UNROLL
#define INK_TP2DM_NOUNROLL
#endif

namespace ink::tp2dm {

inline constexpr int NU = 8;              // routed expert slots per token
inline constexpr int SG_SIZE = 16;        // Intel Xe2 sub-group width
inline constexpr int GRF = 128;           // register budget target (0 B private / 0 B spill)
inline constexpr int M_MIN = 2;           // multi-row decode lower bound
inline constexpr int M_MAX = 8;           // multi-row decode upper bound
inline constexpr int NE_GLOBAL_MAX = 128; // Inkling-2 max experts
inline constexpr int E_MIN = 32;          // minimum E (multiple of 32 for 2-block arms)
inline constexpr int E_MAX = 16384;
inline constexpr int NFF_MIN = 64;
inline constexpr int NFF_MAX = 768;       // max 3 segments x 256 cols
inline constexpr int NUM_ARMS = 3;

enum class Arm : int {
    SEG_PAR_32 = 0, // 32 ch/WG, 8 * NSEG SG16s/WG, 1..3 KiB SLM, parallel K-segments
    FULLK_16 = 1,   // 16 ch/WG, 8 SG16s/WG, 512 B SLM, xfull_pack PF=4 full-K per slot
    FULLK_32 = 2,   // 32 ch/WG, 8 SG16s/WG, 1 KiB SLM, s3_pack_m1 full-K loop per slot
};

constexpr bool arm_valid(Arm a) noexcept {
    const int v = static_cast<int>(a);
    return v >= 0 && v < NUM_ARMS;
}

constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::SEG_PAR_32: return "SEG_PAR_32";
    case Arm::FULLK_16: return "FULLK_16";
    case Arm::FULLK_32: return "FULLK_32";
    }
    return "UNKNOWN";
}

constexpr int nseg_of(int nff) noexcept {
    return ((nff / 16) + nvsp::SEG - 1) / nvsp::SEG;
}

constexpr bool nseg_supported(int ns) noexcept {
    return ns == 1 || ns == 2 || ns == 3;
}

constexpr bool needs_ns4(int nff) noexcept {
    return (nff % 128) != 0;
}

// Bank-conflict-free SLM float indices (Xe2 32-bank SLM, 4 B/bank):
// - SEG_PAR_32: [NU][NSEG][2][16] = NU * NSEG * 32 floats (1 KiB / 2 KiB / 3 KiB)
// - FULLK_16:   [NU][16]          = 128 floats (512 B)
// - FULLK_32:   [NU][2][16]       = 256 floats (1,024 B)
template <int NSEG>
constexpr size_t slm_idx_seg32(int slot, int seg, int branch, int ln) noexcept {
    return (static_cast<size_t>(slot) * static_cast<size_t>(NSEG) + static_cast<size_t>(seg)) * 32u +
           static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln);
}

constexpr size_t slm_floats_seg32(int nseg) noexcept {
    return static_cast<size_t>(NU) * static_cast<size_t>(nseg) * 32u;
}

constexpr size_t slm_idx_full16(int slot, int ln) noexcept {
    return static_cast<size_t>(slot) * 16u + static_cast<size_t>(ln);
}

constexpr size_t slm_floats_full16() noexcept {
    return static_cast<size_t>(NU) * 16u;
}

constexpr size_t slm_idx_full32(int slot, int branch, int ln) noexcept {
    return static_cast<size_t>(slot) * 32u + static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln);
}

constexpr size_t slm_floats_full32() noexcept {
    return static_cast<size_t>(NU) * 32u;
}

static_assert(slm_floats_seg32(1) * 4u == 1024u && slm_floats_seg32(2) * 4u == 2048u &&
                  slm_floats_seg32(3) * 4u == 3072u,
              "tp2dm: SEG_PAR_32 SLM must be 1/2/3 KiB for NSEG=1/2/3");
static_assert(slm_floats_full16() * 4u == 512u && slm_floats_full32() * 4u == 1024u,
              "tp2dm: FULLK SLM must be 512 B / 1 KiB");

// Shared fail-closed slot resolver used identically by Phase 1, Phase 2, and host reference.
struct SlotRef {
    int32_t e_global; // valid global expert ID in [e_lo, e_hi), or -1 if invalid/inactive
    int32_t hp_row;   // valid Hp row in [0, hp_rows), or -1 if invalid/inactive
};

inline SlotRef resolve_slot(int slot_idx, const int32_t *sloc, const int32_t *tile_s0,
                            const int32_t *ids, int tiles_lim, int mmax,
                            int e_lo, int e_hi, int hp_rows) noexcept {
    const int32_t loc = sloc[slot_idx];
    if (loc < 0) return SlotRef{-1, -1};
    const int32_t tl = loc >> 4;
    const int32_t r = loc & 15;
    if (tl < 0 || tl >= tiles_lim || r >= mmax) return SlotRef{-1, -1};
    const int32_t e = ids[slot_idx];
    if (e < e_lo || e >= e_hi) return SlotRef{-1, -1};
    const int32_t base = tile_s0[tl];
    if (base < 0 || base >= hp_rows || r > hp_rows - 1 - base) return SlotRef{-1, -1};
    const int32_t hp_row = base + r;
    return SlotRef{e, hp_row};
}

namespace detail {

constexpr bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (nbytes == 0u) return true;
    if (p == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return addr <= std::numeric_limits<uintptr_t>::max() - nbytes;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (na == 0u || nb == 0u || a == nullptr || b == nullptr) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}

inline void require(bool cond, const char *what) {
    if (!cond) throw std::invalid_argument(std::string("ink::tp2dm: ") + what);
}

template <int N, class F, int... Is>
inline void unroll_impl(F &&f, std::integer_sequence<int, Is...>) {
    (f.template operator()<Is>(), ...);
}

template <int N, class F>
inline void unroll(F &&f) {
    unroll_impl<N>(std::forward<F>(f), std::make_integer_sequence<int, N>{});
}

#ifdef INK_TP2DM_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
#endif

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

struct Spec {
    nvsp::CertView cert{};            // SEP_PACK certified down tensor: rows == E, cols == nff, ne == e_hi - e_lo
    int ntok = 0;                     // tokens in [2, 8]
    int E = 0;                        // output channels (multiple of 32 in [32, 16384])
    int nff = 0;                      // local intermediate width (multiple of 64 in [64, 768], nseg in {1, 2, 3})
    int ne_global = NE_GLOBAL_MAX;    // global expert count in [1, 128]
    int e_lo = 0;                     // inclusive local expert start in [0, ne_global)
    int e_hi = 0;                     // exclusive local expert end in (e_lo, ne_global]
    int tiles = 0;                    // upper bound on active tile index (> 0, <= tile_s0_cap)
    int mmax = 8;                     // max row-in-tile in [1, 16] (typically 8 for M=2..8)
    const int32_t *ntiles = nullptr;  // optional [1] live tile count (if non-null, clamps tiles)
    size_t ntiles_cap = 0;            // capacity in int32_t (>= 1 when ntiles != nullptr, else 0)
    const int32_t *tile_s0 = nullptr; // [tile_s0_cap] sorted Hp row base per tile
    size_t tile_s0_cap = 0;           // capacity in int32_t (>= tiles)
    const int32_t *sloc = nullptr;    // [sloc_cap] slot -> (tile << 4) | row_in_tile (or < 0 if inactive)
    size_t sloc_cap = 0;              // capacity in int32_t (>= ntok * 8)
    const uint16_t *Hp = nullptr;     // 3-plane BF16 activations [3][hpp], row hp_row at Hp + hp_row * nff
    size_t hpp = 0;                   // uint16_t plane stride (>= hp_rows * nff, even)
    size_t hp_cap = 0;                // total uint16_t capacity (>= 3 * hpp)
    int hp_rows = 0;                  // valid rows in Hp (>= 1)
    const int32_t *ids = nullptr;     // [ids_cap] global routed expert IDs (>= ntok * 8)
    size_t ids_cap = 0;
    const float *wts = nullptr;       // [wts_cap] routing weights (>= ntok * 8)
    size_t wts_cap = 0;
    const float *escale = nullptr;    // optional [ne_global] global down_s scales (nullptr if none)
    size_t escale_cap = 0;            // capacity in floats (>= ne_global when non-null, else 0)
    float *y_out = nullptr;           // [ntok * E] combined local partial output (tp2_y_local)
    size_t y_out_cap = 0;             // capacity in floats (>= ntok * E)
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s, Arm arm = Arm::SEG_PAR_32) {
        using namespace detail;
        require(arm_valid(arm), "Plan: invalid Arm");
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "Plan: ntok must be in [2, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 32) == 0, "Plan: E must be a multiple of 32 in [32, 16384]");
        require(s.nff >= NFF_MIN && s.nff <= NFF_MAX && (s.nff % 64) == 0,
                "Plan: nff must be a multiple of 64 in [64, 768]");
        const int steps = s.nff / 16;
        const int nseg = nseg_of(s.nff);
        const int tail_steps = steps % nvsp::SEG;
        require(nseg_supported(nseg) && (tail_steps == 0 || tail_steps == 4 || tail_steps == 8),
                "Plan: nff must map to nseg in {1, 2, 3} with tail_steps in {0, 4, 8}");
        require(s.ne_global >= 1 && s.ne_global <= NE_GLOBAL_MAX, "Plan: ne_global must be in [1, 128]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= s.ne_global, "Plan: invalid [e_lo, e_hi) range");
        const int ne_loc = s.e_hi - s.e_lo;

        require(s.cert.ok() && s.cert.arm() == nvsp::Arm::SEP_PACK, "Plan: cert must be ok SEP_PACK");
        require(aligned_ok(s.cert.W(), 64u), "Plan: W null or not 64-byte aligned");
        const nvsp::Geo &g = s.cert.geo();
        require(g.rows == s.E && g.cols == s.nff && g.ne == ne_loc, "Plan: cert geometry mismatch (E, nff, ne_loc)");
        require(g.steps == steps && g.ngroups == nseg && (g.steps % nvsp::TP) == 0 && g.tensor_bytes > 0u,
                "Plan: cert steps/ngroups/tensor_bytes invalid");
        require(range_ok(s.cert.W(), g.tensor_bytes), "Plan: W address range wraps");

        require(s.tiles > 0 && s.tiles <= INT_MAX, "Plan: tiles must be > 0");
        require(s.mmax >= 1 && s.mmax <= 16, "Plan: mmax must be in [1, 16]");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU);

        size_t ntiles_b = 0u, ts0_b = 0u, sloc_b = 0u, ids_b = 0u, wts_b = 0u, es_b = 0u, yo_b = 0u;
        if (s.ntiles != nullptr) {
            require(aligned_ok(s.ntiles, alignof(int32_t)) && s.ntiles_cap >= 1u &&
                        mul_ok(s.ntiles_cap, sizeof(int32_t), ntiles_b) && range_ok(s.ntiles, ntiles_b),
                    "Plan: ntiles misaligned, capacity < 1, or wraps");
        } else {
            require(s.ntiles_cap == 0u, "Plan: null ntiles must have ntiles_cap == 0");
        }
        require(aligned_ok(s.tile_s0, alignof(int32_t)) && s.tile_s0_cap >= static_cast<size_t>(s.tiles) &&
                    mul_ok(s.tile_s0_cap, sizeof(int32_t), ts0_b) && range_ok(s.tile_s0, ts0_b),
                "Plan: tile_s0 invalid, capacity < tiles, or wraps");
        require(aligned_ok(s.sloc, alignof(int32_t)) && s.sloc_cap >= K &&
                    mul_ok(s.sloc_cap, sizeof(int32_t), sloc_b) && range_ok(s.sloc, sloc_b),
                "Plan: sloc invalid, capacity < ntok*8, or wraps");

        require(s.hp_rows >= 1 && s.hp_rows <= INT_MAX / s.nff, "Plan: hp_rows out of range");
        require(nvsp::a_ok(s.Hp, s.hpp, s.nff), "Plan: Hp/hpp/nff alignment check failed (nvsp::a_ok)");
        size_t hp_plane_need = 0u, hp_need_u16 = 0u, hp_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.hp_rows), static_cast<size_t>(s.nff), hp_plane_need) &&
                    s.hpp >= hp_plane_need,
                "Plan: hpp smaller than hp_rows * nff");
        require(mul_ok(3u, s.hpp, hp_need_u16) && s.hp_cap >= hp_need_u16 &&
                    mul_ok(s.hp_cap, sizeof(uint16_t), hp_cap_b) && range_ok(s.Hp, hp_cap_b),
                "Plan: Hp capacity too small or wraps");

        require(aligned_ok(s.ids, alignof(int32_t)) && s.ids_cap >= K &&
                    mul_ok(s.ids_cap, sizeof(int32_t), ids_b) && range_ok(s.ids, ids_b),
                "Plan: ids invalid, capacity < ntok*8, or wraps");
        require(aligned_ok(s.wts, alignof(float)) && s.wts_cap >= K &&
                    mul_ok(s.wts_cap, sizeof(float), wts_b) && range_ok(s.wts, wts_b),
                "Plan: wts invalid, capacity < ntok*8, or wraps");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)) && s.escale_cap >= static_cast<size_t>(s.ne_global) &&
                        mul_ok(s.escale_cap, sizeof(float), es_b) && range_ok(s.escale, es_b),
                    "Plan: escale invalid, capacity < ne_global, or wraps");
        } else {
            require(s.escale_cap == 0u, "Plan: null escale must have escale_cap == 0");
        }

        size_t yo_need = 0u;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), yo_need), "Plan: y_out size overflow");
        require(aligned_ok(s.y_out, alignof(float)) && s.y_out_cap >= yo_need &&
                    mul_ok(s.y_out_cap, sizeof(float), yo_b) && range_ok(s.y_out, yo_b),
                "Plan: y_out invalid, capacity < ntok*E, or wraps");

        // Strict non-overlap between y_out and every input buffer over full declared capacities
        require(!ranges_overlap(s.y_out, yo_b, s.cert.W(), g.tensor_bytes) &&
                    !ranges_overlap(s.y_out, yo_b, s.ntiles, ntiles_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.tile_s0, ts0_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.sloc, sloc_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.Hp, hp_cap_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.ids, ids_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.wts, wts_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.escale, es_b),
                "Plan: y_out overlaps an input buffer");

        const int wg_sg = (arm == Arm::SEG_PAR_32) ? (NU * nseg) : NU;
        const size_t wg_wi = static_cast<size_t>(wg_sg) * static_cast<size_t>(SG_SIZE);
        const size_t nblk_wg = static_cast<size_t>((arm == Arm::FULLK_16) ? (s.E / 16) : (s.E / 32));
        size_t g1 = 0u, tot_wi = 0u;
        require(mul_ok(static_cast<size_t>(s.ntok), wg_wi, g1) && g1 <= static_cast<size_t>(INT_MAX) &&
                    mul_ok(nblk_wg, g1, tot_wi) && tot_wi <= static_cast<size_t>(INT_MAX),
                "Plan: launch grid overflows int");

        return Plan(s, arm, nseg);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return arm_; }
    int nseg() const noexcept { return nseg_; }
    bool allow_ns4() const noexcept { return needs_ns4(s_.nff); }

  private:
    Plan(const Spec &s, Arm arm, int nseg) noexcept : s_(s), arm_(arm), nseg_(nseg) {}
    Spec s_;
    Arm arm_;
    int nseg_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host 0-ULP Exact Reference (Tier-0 ASan+UBSan verification) ------------------------------------------

namespace host_ref {

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline void dpas1_host(const uint16_t a[16], const std::array<std::array<uint32_t, 8>, 16> &b,
                       std::array<float, 16> &c) noexcept {
    for (int ln = 0; ln < 16; ++ln) {
        float acc = c[ln];
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = b[ln][j];
            const float b0 = bf16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
            const float b1 = bf16_to_f32(static_cast<uint16_t>(w >> 16));
            acc = detail::add_f32(acc, detail::mul_f32(bf16_to_f32(a[2 * j]), b0));
            acc = detail::add_f32(acc, detail::mul_f32(bf16_to_f32(a[2 * j + 1]), b1));
        }
        c[ln] = acc;
    }
}

// Evaluates one 16-channel block `blk` of segment `seg` for one expert `We` and one `Hp` row `pa`.
inline std::array<float, 16> eval_block_seg_host(const uint8_t *We, const nvsp::Geo &g, int blk, int seg,
                                                 const uint16_t *pa, size_t hpp) noexcept {
    const int k0 = seg * nvsp::SEG;
    const int ns = g.ns_of(seg);
    const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(g.steps) * static_cast<size_t>(nvsp::CSB);
    const uint32_t d = nvsp::ldg<uint32_t>(
        We + g.desc_off + (static_cast<size_t>(blk) * static_cast<size_t>(g.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint8_t *pay = We + g.pay_off;

    std::array<nvsp::Words4, 16> x{};
    for (int ln = 0; ln < 16; ++ln) {
        x[ln] = nvsp::expand_row<0, true>(nvsp::load_row<true>(pay, g.pay_cap, d, ns, ln), d, ns);
    }

    std::array<float, 16> c1{};
    std::array<float, 16> c23{};
    for (int kk = 0; kk < ns; ++kk) {
        std::array<std::array<uint32_t, 8>, 16> bw{};
        for (int ln = 0; ln < 16; ++ln) {
            const uint64_t cw = nvsp::code_fetch1(cb, k0 + kk, ln);
            const uint32_t sc = nvsp::pass_byte(x[ln], kk);
            nvd::DecPP<nvd::HostOps>::words(cw, sc, bw[ln].data());
        }
        const uint16_t *pk = pa + static_cast<size_t>(k0 + kk) * 16u;
        dpas1_host(pk, bw, c1);
        dpas1_host(pk + hpp, bw, c23);
        dpas1_host(pk + 2u * hpp, bw, c23);
    }
    std::array<float, 16> out{};
    for (int ln = 0; ln < 16; ++ln) out[ln] = detail::add_f32(c1[ln], c23[ln]);
    return out;
}

inline void eval(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const nvsp::Geo &g = s.cert.geo();
    const uint8_t *W = s.cert.W();
    const int nseg = p.nseg();
    const int nblk = s.E / 16;
    const bool has_es = (s.escale != nullptr);
    const int tl_lim = s.ntiles ? std::min(s.tiles, std::max(0, s.ntiles[0])) : s.tiles;

    for (int t = 0; t < s.ntok; ++t) {
        for (int b = 0; b < nblk; ++b) {
            std::array<float, 16> acc{};
            bool any = false;
            for (int k = 0; k < NU; ++k) {
                const int slot_idx = t * NU + k;
                const SlotRef sr =
                    resolve_slot(slot_idx, s.sloc, s.tile_s0, s.ids, tl_lim, s.mmax, s.e_lo, s.e_hi, s.hp_rows);
                if (sr.e_global < 0) continue;
                const uint8_t *We = W + static_cast<size_t>(sr.e_global - s.e_lo) * g.estride;
                const uint16_t *pa = s.Hp + static_cast<size_t>(sr.hp_row) * static_cast<size_t>(s.nff);
                std::array<float, 16> v{}; // +0.0f
                for (int seg = 0; seg < nseg; ++seg) {
                    const auto sv = eval_block_seg_host(We, g, b, seg, pa, s.hpp);
                    for (int ln = 0; ln < 16; ++ln) v[ln] = detail::add_f32(v[ln], sv[ln]);
                }
                const float es = has_es ? s.escale[sr.e_global] : 1.0f;
                const float wt = s.wts[slot_idx];
                for (int ln = 0; ln < 16; ++ln) {
                    float val = v[ln];
                    if (has_es) val = detail::mul_f32(val, es);
                    val = detail::mul_f32(val, wt);
                    acc[ln] = any ? detail::add_f32(acc[ln], val) : val;
                }
                any = true;
            }
            for (int ln = 0; ln < 16; ++ln) {
                s.y_out[static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(b) * 16u +
                        static_cast<size_t>(ln)] = acc[ln];
            }
        }
    }
}

} // namespace host_ref

// ---- Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B private / 0 B spill) --------------------------

#ifndef INK_TP2DM_HOST_ONLY

namespace detail {

struct PairF32 {
    float y0;
    float y1;
};

// Exact single-row (M=1) dual-block NVFP4 SEP_PACK segment body matching nvsp::s3_pack<1, IU> bit-for-bit.
// Keeps all state in scalar registers (0 B private memory, 0 B spill).
template <bool ALLOW_NS4, int IU = nvsp::IU_DEF>
inline PairF32 s3_pack_m1(sycl::sub_group sg, int ln, const uint8_t *We, const nvsp::LayoutDev &L,
                          int blk0, int blk1, int seg, int k0, int ns,
                          const uint16_t *pa, size_t pp, int cols) {
    const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
    const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
    const uint32_t d0 = nvsp::ldg<uint32_t>(
        We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint32_t d1 = nvsp::ldg<uint32_t>(
        We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint8_t *pay = We + L.pay_off;
    const size_t cap = L.pay_cap;

    uint64_t r0 = nvsp::code_fetch1(c0, k0, ln);
    uint64_t r1 = nvsp::code_fetch1(c1, k0, ln);
    nvsp::Words4 x0 = nvsp::expand_row<0, ALLOW_NS4>(nvsp::load_row<ALLOW_NS4>(pay, cap, d0, ns, ln), d0, ns);
    nvsp::Words4 x1 = nvsp::expand_row<0, ALLOW_NS4>(nvsp::load_row<ALLOW_NS4>(pay, cap, d1, ns, ln), d1, ns);

    float c1a = 0.0f, c23a = 0.0f, c1b = 0.0f, c23b = 0.0f;
    for (int b = 0; b < ns; b += nvsp::TP) {
        uint32_t q0 = x0.w[0], q1 = x1.w[0];
        auto step = [&](int i) {
            const int kk = b + i;
            const int kn = s3p::next_pass(k0, kk, ns, 1);
            const uint64_t n0 = nvsp::code_fetch1(c0, kn, ln);
            const uint64_t n1 = nvsp::code_fetch1(c1, kn, ln);
            const nvd_int8 bw0 = nvsp::dev::b_operand_pp(nvsp::dev::Raw{r0, q0 & 0xFFu});
            const nvd_int8 bw1 = nvsp::dev::b_operand_pp(nvsp::dev::Raw{r1, q1 & 0xFFu});
            const uint16_t *pk = pa + static_cast<size_t>(kk) * 16u;
            const short x0a = nvsp::dev::load_a1(sg, pk, cols);
            const short x1a = nvsp::dev::load_a1(sg, pk + pp, cols);
            const short x2a = nvsp::dev::load_a1(sg, pk + 2u * pp, cols);
            c1a = nvsp::dev::dpas1(x0a, bw0, c1a);
            c23a = nvsp::dev::dpas1(x1a, bw0, c23a);
            c23a = nvsp::dev::dpas1(x2a, bw0, c23a);
            c1b = nvsp::dev::dpas1(x0a, bw1, c1b);
            c23b = nvsp::dev::dpas1(x1a, bw1, c23b);
            c23b = nvsp::dev::dpas1(x2a, bw1, c23b);
            q0 >>= 8;
            q1 >>= 8;
            r0 = n0;
            r1 = n1;
        };
        if constexpr (IU != 0) {
            INK_TP2DM_UNROLL
            for (int i = 0; i < nvsp::TP; ++i) step(i);
        } else {
            INK_TP2DM_NOUNROLL
            for (int i = 0; i < nvsp::TP; ++i) step(i);
        }
        x0.w[0] = x0.w[1];
        x0.w[1] = x0.w[2];
        x0.w[2] = x0.w[3];
        x1.w[0] = x1.w[1];
        x1.w[1] = x1.w[2];
        x1.w[2] = x1.w[3];
    }
    return PairF32{c1a + c23a, c1b + c23b};
}

} // namespace detail

// Kernel 1 (Arm::SEG_PAR_32): 1 WG per (token t, 32-channel pair rbk), 8 * NSEG SG16s/WG, 1..3 KiB SLM, 1 barrier.
// Grid: nd_range<2>(range<2>(E/32, ntok * NU * NSEG * 16), range<2>(1, NU * NSEG * 16))
// Block-outer, token-inner dispatch maximizes L2 weight reuse across tokens sharing experts.
template <int NSEG, bool ALLOW_NS4>
struct XDownCombineM28Seg32K {
    static_assert(nseg_supported(NSEG), "XDownCombineM28Seg32K: NSEG must be in {1, 2, 3}");
    const uint8_t *W;
    nvsp::LayoutDev L;
    int E;
    int nff;
    int e_lo;
    int e_hi;
    int tiles;
    int mmax;
    int hp_rows;
    const int32_t *ntiles;
    const int32_t *tile_s0;
    const int32_t *sloc;
    const uint16_t *Hp;
    size_t hpp;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    sycl::local_accessor<float, 1> slm; // [NU * NSEG * 32] = 1/2/3 KiB

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int rbk = static_cast<int>(it.get_group(0)); // 0 .. E/32 - 1
        const int t = static_cast<int>(it.get_group(1));   // 0 .. ntok - 1
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const int slot = sgi / NSEG; // 0 .. 7
        const int seg = sgi % NSEG;  // 0 .. NSEG - 1
        const int tl_lim = ntiles ? sycl::min(tiles, sycl::max(0, ntiles[0])) : tiles;

        const int slot_idx = t * NU + slot;
        const SlotRef sr = resolve_slot(slot_idx, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
        if (sr.e_global >= 0) {
            const uint8_t *We = W + static_cast<size_t>(sr.e_global - e_lo) * L.estride;
            const int blk0 = rbk * 2;
            const int blk1 = rbk * 2 + 1;
            const int k0 = seg * nvsp::SEG;
            const int ns = nvsp::imin(nvsp::SEG, L.steps - k0);
            const uint16_t *pa = Hp + static_cast<size_t>(sr.hp_row) * static_cast<size_t>(nff) +
                                 static_cast<size_t>(k0) * 16u;
            const detail::PairF32 res = detail::s3_pack_m1<ALLOW_NS4>(sg, ln, We, L, blk0, blk1, seg, k0, ns, pa, hpp, nff);
            slm[slm_idx_seg32<NSEG>(slot, seg, 0, ln)] = res.y0;
            slm[slm_idx_seg32<NSEG>(slot, seg, 1, ln)] = res.y1;
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (sgi >= 2) return;

        // Phase 2 (disjoint live range): SG 0 combines channels 0..15, SG 1 combines channels 16..31 in parallel.
        const int branch = sgi;
        const bool has_es = (escale != nullptr);
        int32_t valid_l = 0;
        float es_l = 1.0f;
        float wt_l = 0.0f;
        if (ln < NU) {
            const int s_i = t * NU + ln;
            const SlotRef sr2 = resolve_slot(s_i, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
            if (sr2.e_global >= 0) {
                valid_l = 1;
                es_l = has_es ? escale[sr2.e_global] : 1.0f;
                wt_l = wts[s_i];
            }
        }

        float acc = 0.0f;
        bool any = false;
        detail::unroll<NU>([&]<int K>() {
            const int32_t vk = sycl::select_from_group(sg, valid_l, static_cast<uint32_t>(K));
            const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
            const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
            if (vk != 0) {
                float v = 0.0f;
                detail::unroll<NSEG>([&]<int S>() {
                    v = v + slm[slm_idx_seg32<NSEG>(K, S, branch, ln)];
                });
                if (has_es) v = v * esk;
                v = v * wtk;
                acc = any ? (acc + v) : v;
                any = true;
            }
        });
        y_out[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(rbk) * 32u +
              static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln)] = acc;
    }
};

// Kernel 2 (Arm::FULLK_16): 1 WG per (token t, 16-channel strip b), 8 SG16s/WG, 512 B SLM, 1 barrier.
// Grid: nd_range<2>(range<2>(E/16, ntok * NU * 16), range<2>(1, NU * 16))
// Multi-row generalization of Win #55B XDownCombineNvfp4K: zero tail-segment imbalance, PF=4 + L1 prefetch.
template <bool ALLOW_NS4>
struct XDownCombineM28Full16K {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int E;
    int nff;
    int e_lo;
    int e_hi;
    int tiles;
    int mmax;
    int hp_rows;
    const int32_t *ntiles;
    const int32_t *tile_s0;
    const int32_t *sloc;
    const uint16_t *Hp;
    size_t hpp;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    sycl::local_accessor<float, 1> st; // [NU * 16] = 512 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int b = static_cast<int>(it.get_group(0));   // 0 .. E/16 - 1
        const int t = static_cast<int>(it.get_group(1));   // 0 .. ntok - 1
        const int k = static_cast<int>(sg.get_group_linear_id()); // slot 0..7
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int tl_lim = ntiles ? sycl::min(tiles, sycl::max(0, ntiles[0])) : tiles;

        const int slot_idx = t * NU + k;
        const SlotRef sr = resolve_slot(slot_idx, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
        if (sr.e_global >= 0) {
            const uint8_t *We = W + static_cast<size_t>(sr.e_global - e_lo) * L.estride;
            const nvsp::DevX1T<ALLOW_NS4> o{sg, ln};
            st[slm_idx_full16(k, ln)] = nvsp::plain_body<nvsp::Arm::SEP_PACK, ALLOW_NS4>(
                o, We, L, b, Hp + static_cast<size_t>(sr.hp_row) * static_cast<size_t>(nff), hpp);
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (k != 0) return;

        const bool has_es = (escale != nullptr);
        int32_t valid_l = 0;
        float es_l = 1.0f;
        float wt_l = 0.0f;
        if (ln < NU) {
            const int s_i = t * NU + ln;
            const SlotRef sr2 = resolve_slot(s_i, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
            if (sr2.e_global >= 0) {
                valid_l = 1;
                es_l = has_es ? escale[sr2.e_global] : 1.0f;
                wt_l = wts[s_i];
            }
        }

        float acc = 0.0f;
        bool any = false;
        detail::unroll<NU>([&]<int K>() {
            const int32_t vk = sycl::select_from_group(sg, valid_l, static_cast<uint32_t>(K));
            const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
            const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
            if (vk != 0) {
                float v = st[slm_idx_full16(K, ln)];
                if (has_es) v = v * esk;
                v = v * wtk;
                acc = any ? (acc + v) : v;
                any = true;
            }
        });
        y_out[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(b) * 16u +
              static_cast<size_t>(ln)] = acc;
    }
};

// Kernel 3 (Arm::FULLK_32): 1 WG per (token t, 32-channel pair rbk), 8 SG16s/WG, 1,024 B SLM, 1 barrier.
// Grid: nd_range<2>(range<2>(E/32, ntok * NU * 16), range<2>(1, NU * 16))
// Each SG loops s3_pack_m1 over all NSEG segments sequentially into registers: halves A loads with zero tail imbalance.
template <int NSEG, bool ALLOW_NS4>
struct XDownCombineM28Full32K {
    static_assert(nseg_supported(NSEG), "XDownCombineM28Full32K: NSEG must be in {1, 2, 3}");
    const uint8_t *W;
    nvsp::LayoutDev L;
    int E;
    int nff;
    int e_lo;
    int e_hi;
    int tiles;
    int mmax;
    int hp_rows;
    const int32_t *ntiles;
    const int32_t *tile_s0;
    const int32_t *sloc;
    const uint16_t *Hp;
    size_t hpp;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    sycl::local_accessor<float, 1> slm; // [NU * 32] = 1,024 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int rbk = static_cast<int>(it.get_group(0)); // 0 .. E/32 - 1
        const int t = static_cast<int>(it.get_group(1));   // 0 .. ntok - 1
        const int k = static_cast<int>(sg.get_group_linear_id()); // slot 0..7
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int tl_lim = ntiles ? sycl::min(tiles, sycl::max(0, ntiles[0])) : tiles;

        const int slot_idx = t * NU + k;
        const SlotRef sr = resolve_slot(slot_idx, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
        if (sr.e_global >= 0) {
            const uint8_t *We = W + static_cast<size_t>(sr.e_global - e_lo) * L.estride;
            const int blk0 = rbk * 2;
            const int blk1 = rbk * 2 + 1;
            const uint16_t *hp_base = Hp + static_cast<size_t>(sr.hp_row) * static_cast<size_t>(nff);
            float tot0 = 0.0f;
            float tot1 = 0.0f;
            for (int seg = 0; seg < NSEG; ++seg) {
                const int k0 = seg * nvsp::SEG;
                const int ns = nvsp::imin(nvsp::SEG, L.steps - k0);
                const detail::PairF32 res = detail::s3_pack_m1<ALLOW_NS4>(
                    sg, ln, We, L, blk0, blk1, seg, k0, ns, hp_base + static_cast<size_t>(k0) * 16u, hpp, nff);
                tot0 = tot0 + res.y0;
                tot1 = tot1 + res.y1;
            }
            slm[slm_idx_full32(k, 0, ln)] = tot0;
            slm[slm_idx_full32(k, 1, ln)] = tot1;
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (k >= 2) return;

        const int branch = k;
        const bool has_es = (escale != nullptr);
        int32_t valid_l = 0;
        float es_l = 1.0f;
        float wt_l = 0.0f;
        if (ln < NU) {
            const int s_i = t * NU + ln;
            const SlotRef sr2 = resolve_slot(s_i, sloc, tile_s0, ids, tl_lim, mmax, e_lo, e_hi, hp_rows);
            if (sr2.e_global >= 0) {
                valid_l = 1;
                es_l = has_es ? escale[sr2.e_global] : 1.0f;
                wt_l = wts[s_i];
            }
        }

        float acc = 0.0f;
        bool any = false;
        detail::unroll<NU>([&]<int K>() {
            const int32_t vk = sycl::select_from_group(sg, valid_l, static_cast<uint32_t>(K));
            const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
            const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
            if (vk != 0) {
                float v = slm[slm_idx_full32(K, branch, ln)];
                if (has_es) v = v * esk;
                v = v * wtk;
                acc = any ? (acc + v) : v;
                any = true;
            }
        });
        y_out[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(rbk) * 32u +
              static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln)] = acc;
    }
};

// ---- Typed Launchers (instantiate only the arm / specialization called) ----------------------------------------

namespace detail {

template <int NSEG, bool ALLOW_NS4>
inline sycl::event launch_seg32_t(sycl::queue &q, const Plan &p, const sycl::event *dep) {
    const Spec &s = p.spec();
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(s.cert.geo());
    const size_t wg_wi = static_cast<size_t>(NU * NSEG * SG_SIZE);
    const sycl::nd_range<2> nr(
        sycl::range<2>(static_cast<size_t>(s.E / 32), static_cast<size_t>(s.ntok) * wg_wi),
        sycl::range<2>(1u, wg_wi));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(slm_floats_seg32(NSEG), h);
        h.parallel_for(nr, XDownCombineM28Seg32K<NSEG, ALLOW_NS4>{
                               s.cert.W(), L, s.E, s.nff, s.e_lo, s.e_hi, s.tiles, s.mmax, s.hp_rows,
                               s.ntiles, s.tile_s0, s.sloc, s.Hp, s.hpp, s.ids, s.wts, s.escale, s.y_out, slm});
    });
}

template <bool ALLOW_NS4>
inline sycl::event launch_full16_t(sycl::queue &q, const Plan &p, const sycl::event *dep) {
    const Spec &s = p.spec();
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(s.cert.geo());
    const size_t wg_wi = static_cast<size_t>(NU * SG_SIZE);
    const sycl::nd_range<2> nr(
        sycl::range<2>(static_cast<size_t>(s.E / 16), static_cast<size_t>(s.ntok) * wg_wi),
        sycl::range<2>(1u, wg_wi));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> st(slm_floats_full16(), h);
        h.parallel_for(nr, XDownCombineM28Full16K<ALLOW_NS4>{
                               s.cert.W(), L, s.E, s.nff, s.e_lo, s.e_hi, s.tiles, s.mmax, s.hp_rows,
                               s.ntiles, s.tile_s0, s.sloc, s.Hp, s.hpp, s.ids, s.wts, s.escale, s.y_out, st});
    });
}

template <int NSEG, bool ALLOW_NS4>
inline sycl::event launch_full32_t(sycl::queue &q, const Plan &p, const sycl::event *dep) {
    const Spec &s = p.spec();
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(s.cert.geo());
    const size_t wg_wi = static_cast<size_t>(NU * SG_SIZE);
    const sycl::nd_range<2> nr(
        sycl::range<2>(static_cast<size_t>(s.E / 32), static_cast<size_t>(s.ntok) * wg_wi),
        sycl::range<2>(1u, wg_wi));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(slm_floats_full32(), h);
        h.parallel_for(nr, XDownCombineM28Full32K<NSEG, ALLOW_NS4>{
                               s.cert.W(), L, s.E, s.nff, s.e_lo, s.e_hi, s.tiles, s.mmax, s.hp_rows,
                               s.ntiles, s.tile_s0, s.sloc, s.Hp, s.hpp, s.ids, s.wts, s.escale, s.y_out, slm});
    });
}

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    if (p.arm() != A) throw std::invalid_argument("ink::tp2dm::launch_arm: plan arm mismatch");
    const bool ns4 = p.allow_ns4();
    const int nseg = p.nseg();
    if constexpr (A == Arm::FULLK_16) {
        return ns4 ? launch_full16_t<true>(q, p, dep) : launch_full16_t<false>(q, p, dep);
    } else if constexpr (A == Arm::SEG_PAR_32) {
        if (nseg == 1) return ns4 ? launch_seg32_t<1, true>(q, p, dep) : launch_seg32_t<1, false>(q, p, dep);
        if (nseg == 2) return ns4 ? launch_seg32_t<2, true>(q, p, dep) : launch_seg32_t<2, false>(q, p, dep);
        if (nseg == 3) return ns4 ? launch_seg32_t<3, true>(q, p, dep) : launch_seg32_t<3, false>(q, p, dep);
        throw std::invalid_argument("ink::tp2dm::launch_arm<SEG_PAR_32>: unsupported nseg");
    } else {
        if (nseg == 1) return ns4 ? launch_full32_t<1, true>(q, p, dep) : launch_full32_t<1, false>(q, p, dep);
        if (nseg == 2) return ns4 ? launch_full32_t<2, true>(q, p, dep) : launch_full32_t<2, false>(q, p, dep);
        if (nseg == 3) return ns4 ? launch_full32_t<3, true>(q, p, dep) : launch_full32_t<3, false>(q, p, dep);
        throw std::invalid_argument("ink::tp2dm::launch_arm<FULLK_32>: unsupported nseg");
    }
}

} // namespace detail

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    switch (p.arm()) {
    case Arm::SEG_PAR_32: return detail::launch_arm<Arm::SEG_PAR_32>(q, p, dep);
    case Arm::FULLK_16: return detail::launch_arm<Arm::FULLK_16>(q, p, dep);
    case Arm::FULLK_32: return detail::launch_arm<Arm::FULLK_32>(q, p, dep);
    }
    throw std::invalid_argument("ink::tp2dm::launch: invalid Arm");
}

#endif // INK_TP2DM_HOST_ONLY

} // namespace ink::tp2dm

#undef INK_TP2DM_UNROLL
#undef INK_TP2DM_NOUNROLL
