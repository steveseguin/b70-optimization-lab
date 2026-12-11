#pragma once
// xmx_moe_fold_opt.hpp: Live-Slot-Parallel NVFP4 Gate/Up Fold (ink::mfo), replacing xm::small_fold_act_c
// (src/xmx_moe.hpp:1421) for M = 2..8 token NVFP4 MoE steps.
//
// Why incumbent xm::small_fold_act_c is slow (~10.2-10.5 us/launch, ~449-462 us/step across 44 NVFP4 apps):
//   1. It launches an unnamed sycl::range<2>(tiles, nff) over (tile, channel) where tiles = K = 8*M, so every
//      tile >= g.ntiles[0] exits immediately while each active tile serially loops r = 0..tile_n[t]-1 (up to 8x
//      critical-path work on popular shared experts, leaving most work-groups idle).
//   2. Without explicit nd_range + reqd_sub_group_size(16) + grf_size<128>, channel coalescing and occupancy are
//      left to runtime heuristics.
//
// Live-Slot-Parallel Design (0 extra VRAM, 0 SLM, 0 barriers, grf_size<128>, 0 spills):
//   - Grid launches directly over live sorted slot positions pos in [0, K) and channel groups covering [0, nff):
//       nd_range<2>(range<2>(K, nwg_c * WG), range<2>(1, WG))
//   - Every metadata read is 100% uniform across all lanes of a work-group (fixed pos = get_group(0)):
//       nt = ntiles[0]; if (nt <= 0) return;
//       nt_cap = min(nt, tiles);
//       k_live = tile_s0[nt_cap - 1] + tile_n[nt_cap - 1];
//       if (pos >= k_live) return;
//       orig_slot = slots[pos];
//       loc = sloc[orig_slot];
//       t = loc >> 4; r = loc & 15;
//       es = escale ? escale[tile_exp[t]] : 1.0f;
//   - Exact written set: Hp[p * hpp + pos * nff + c] for pos in [0, k_live), c in [0, nff), p in {0, 1, 2}.
//     Just like xm::small_fold_act_c, NO padded rows (r >= tile_n[t] or pos >= k_live) are ever written.
//   - Exact arithmetic (0 differing uint16_t bits in BOTH FMA and -DINK_NO_FMA builds):
//     Starts tg = +0.0f, tu = +0.0f; adds segments s = 0..nseg-1 in strict ascending order; evaluates xm::act
//     (g * (1.0f / beta), tanh, exp, optional lb tanh) and ink::split3 (round-to-nearest-even 3-plane BF16 split).
//
// Arms (ink::mfo::Arm):
//   ROW_C1 (1): 1 channel/item, WG=128 (8 SG16s; 1152 = 9 * 128), scalar coalesced 64B float loads + uint16 stores.
//   ROW_C2 (2): 2 contiguous channels/item, WG=64 (4 SG16s; 576 = 9 * 64), coalesced 128B float2 loads (all 9
//               segments preloaded = 36 GRFs) + full 64B cache-line vec<uint16_t, 2> stores.
//   ROW_C4 (3): 4 contiguous channels/item, WG=96 (6 SG16s; 288 = 3 * 96), coalesced 256B float4 loads (streamed
//               in 3-segment batches = 32 GRFs) + 128B vec<uint16_t, 4> stores.
//
// Host-only mode: define INK_MFO_HOST_ONLY before including this header (and #undef it immediately after).
// Zero #define directives exist in this header (zero leaked macros).

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef INK_MFO_HOST_ONLY
#include "xmx_moe.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::mfo {

inline constexpr int SG_SIZE = 16;
inline constexpr int MOE_TILE_MAX = 16; // sloc packs row in low 4 bits: (tile << 4) | (r & 15)
inline constexpr int NS_FAST = 9;       // Inkling-2-Mini NVFP4 gate|up segments: ceil((2304/16)/16) = 9
inline constexpr int WG_C1 = 128;       // 8 SG16s/WG: 1152 / 128 = 9 WGs/slot (0 tail lanes)
inline constexpr int WG_C2 = 64;        // 4 SG16s/WG:  576 /  64 = 9 WGs/slot (0 tail lanes)
inline constexpr int WG_C4 = 96;        // 6 SG16s/WG:  288 /  96 = 3 WGs/slot (0 tail lanes)

enum class Arm : int {
    ROW_C1 = 1,
    ROW_C2 = 2,
    ROW_C4 = 3,
};

constexpr bool arm_ok(Arm a) noexcept {
    return a == Arm::ROW_C1 || a == Arm::ROW_C2 || a == Arm::ROW_C4;
}

inline const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::ROW_C1: return "ROW_C1";
    case Arm::ROW_C2: return "ROW_C2";
    case Arm::ROW_C4: return "ROW_C4";
    }
    return "?";
}

constexpr int arm_c_per_item(Arm a) noexcept {
    return a == Arm::ROW_C1 ? 1 : (a == Arm::ROW_C2 ? 2 : 4);
}

constexpr int arm_wg(Arm a) noexcept {
    return a == Arm::ROW_C1 ? WG_C1 : (a == Arm::ROW_C2 ? WG_C2 : WG_C4);
}

constexpr size_t arm_s_align(Arm a) noexcept {
    return a == Arm::ROW_C1 ? alignof(float) : (a == Arm::ROW_C2 ? 8u : 16u);
}

constexpr size_t arm_hp_align(Arm a) noexcept {
    return a == Arm::ROW_C1 ? alignof(uint16_t) : (a == Arm::ROW_C2 ? 4u : 8u);
}

// ---- pure layout & indexing helpers (shared by host tests and device kernels) ----------------------------------

constexpr int decode_tile(int32_t loc) noexcept { return loc >> 4; }
constexpr int decode_row(int32_t loc) noexcept { return loc & 15; }

constexpr size_t s_seg_stride(int mmax, int nff) noexcept {
    return static_cast<size_t>(mmax) * 2u * static_cast<size_t>(nff);
}

constexpr size_t s_row_offset(int t, int nseg, int s, int mmax, int r, int nff) noexcept {
    return ((static_cast<size_t>(t) * static_cast<size_t>(nseg) + static_cast<size_t>(s)) *
                static_cast<size_t>(mmax) +
            static_cast<size_t>(r)) *
           2u * static_cast<size_t>(nff);
}

constexpr size_t hp_offset(int pos, int nff, size_t c) noexcept {
    return static_cast<size_t>(pos) * static_cast<size_t>(nff) + c;
}

constexpr size_t channel_items(int nff, Arm a) noexcept {
    return static_cast<size_t>(nff / arm_c_per_item(a));
}

constexpr size_t channel_wgs(int nff, Arm a) noexcept {
    const size_t items = channel_items(nff, a);
    const size_t wg = static_cast<size_t>(arm_wg(a));
    return (items + wg - 1u) / wg;
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

inline uint16_t bf_rn_u16(float f) noexcept {
#ifndef INK_MFO_HOST_ONLY
    return ink::bf_rn(f);
#else
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
#endif
}

inline float bf_to_f32(uint16_t b) noexcept {
#ifndef INK_MFO_HOST_ONLY
    return ink::bf_f(b);
#else
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
#endif
}

inline void split3_u16(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
#ifndef INK_MFO_HOST_ONLY
    ink::split3(x, a, b, c);
#else
    a = bf_rn_u16(x);
    const float r1 = x - bf_to_f32(a);
    b = bf_rn_u16(r1);
    c = bf_rn_u16(r1 - bf_to_f32(b));
#endif
}

inline float act_f32(float g, float u, float s, bool sc, float beta, float lb) noexcept {
#ifndef INK_MFO_HOST_ONLY
    return xm::act(g, u, s, sc, beta, lb);
#else
    if (sc) {
        g = g * s;
        u = u * s;
    }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
#endif
}

inline void fold_act_split3(float tg, float tu, float es, bool sc, float beta, float lb,
                            uint16_t &a, uint16_t &b, uint16_t &d) noexcept {
    split3_u16(act_f32(tg, tu, es, sc, beta, lb), a, b, d);
}

inline float sum_segments_9(const float v[NS_FAST]) noexcept {
    float acc = 0.0f;
    for (int s = 0; s < NS_FAST; ++s) acc = acc + v[s];
    return acc;
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

// Explicit capacities default to 0 (never silently valid): callers must always supply real extents.
struct FoldInput {
    const int32_t *ntiles = nullptr;
    const int32_t *tile_exp = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_n = nullptr;
    const int32_t *slots = nullptr;
    const int32_t *sloc = nullptr;
    const float *S = nullptr;
    const float *escale = nullptr; // optional: null disables per-expert scaling
    uint16_t *Hp = nullptr;

    int K = 0;        // sorted live-slot launch bound (ntok * n_used; 0 = legal no-op)
    int tiles = 0;    // tile-table bound (0 = legal no-op)
    int nseg = 0;     // segments per (tile, row); Inkling-2 NVFP4 gate|up = 9
    int mmax = 0;     // padded rows per (tile, seg) slab in S; Inkling-2 = 8 (must be 1..16)
    int nff = 0;      // channels per branch (gate/up); Inkling-2 = 1152
    int n_expert = 0; // number of experts (required > 0 when escale != nullptr)
    size_t hpp = 0;   // uint16_t plane stride in Hp (must be >= K * nff when active)
    float beta = 0.0f;
    float lb = 0.0f;

    // Explicit buffer capacities in elements from each pointer onward.
    size_t ntiles_i32 = 0;
    size_t tile_exp_i32 = 0;
    size_t tile_s0_i32 = 0;
    size_t tile_n_i32 = 0;
    size_t slots_i32 = 0;
    size_t sloc_i32 = 0;
    size_t s_floats = 0;
    size_t escale_floats = 0;
    size_t hp_u16 = 0;
};

namespace detail {

inline bool checked_mul(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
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
        nb > std::numeric_limits<std::uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::mfo::Plan: ") + msg);
}

} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const FoldInput &in, Arm arm = Arm::ROW_C2) {
        detail::require(arm_ok(arm), "unknown arm");
        detail::require(in.K >= 0, "K must be non-negative");
        detail::require(in.tiles >= 0, "tiles must be non-negative");
        detail::require(in.nseg > 0, "nseg must be positive");
        detail::require(in.mmax > 0 && in.mmax <= MOE_TILE_MAX, "mmax must be in 1..16");
        detail::require(in.nff > 0, "nff must be positive");
        detail::require(in.n_expert >= 0, "n_expert must be non-negative");
        detail::require(std::isfinite(in.beta) && in.beta > 0.0f, "beta must be finite and positive");
        detail::require(std::isfinite(in.lb), "lb must be finite");

        const int c_per = arm_c_per_item(arm);
        detail::require((in.nff % c_per) == 0, "nff must be divisible by arm channels/item");
        detail::require((in.hpp % static_cast<size_t>(c_per)) == 0u, "hpp must be divisible by arm channels/item");

        if (in.K == 0 || in.tiles == 0) {
            return Plan(in, arm, true);
        }

        // Compute required element counts with overflow checking.
        size_t s_need = 0, t1 = 0, t2 = 0, t3 = 0;
        detail::require(detail::checked_mul(static_cast<size_t>(in.tiles), static_cast<size_t>(in.nseg), t1) &&
                            detail::checked_mul(t1, static_cast<size_t>(in.mmax), t2) &&
                            detail::checked_mul(t2, 2u, t3) &&
                            detail::checked_mul(t3, static_cast<size_t>(in.nff), s_need),
                        "S element count overflow");

        size_t hp_plane_min = 0, hp_need = 0;
        detail::require(detail::checked_mul(static_cast<size_t>(in.K), static_cast<size_t>(in.nff), hp_plane_min),
                        "Hp plane element count overflow");
        detail::require(in.hpp >= hp_plane_min, "hpp smaller than K * nff");
        detail::require(detail::checked_mul(in.hpp, 3u, hp_need), "Hp total element count overflow");

        const size_t tiles_u = static_cast<size_t>(in.tiles);
        const size_t k_u = static_cast<size_t>(in.K);
        size_t esc_need = 0;
        if (in.escale != nullptr) {
            detail::require(in.n_expert > 0, "n_expert must be positive when escale is non-null");
            esc_need = static_cast<size_t>(in.n_expert);
        }

        // Byte counts with overflow checking.
        size_t ntiles_b = 0, tiles_b = 0, k_b = 0, s_b = 0, esc_b = 0, hp_b = 0;
        detail::require(detail::checked_mul(1u, sizeof(int32_t), ntiles_b) &&
                            detail::checked_mul(tiles_u, sizeof(int32_t), tiles_b) &&
                            detail::checked_mul(k_u, sizeof(int32_t), k_b) &&
                            detail::checked_mul(s_need, sizeof(float), s_b) &&
                            detail::checked_mul(esc_need, sizeof(float), esc_b) &&
                            detail::checked_mul(hp_need, sizeof(uint16_t), hp_b),
                        "buffer byte size overflow");

        // Null checks.
        detail::require(in.ntiles != nullptr, "null ntiles");
        detail::require(in.tile_exp != nullptr, "null tile_exp");
        detail::require(in.tile_s0 != nullptr, "null tile_s0");
        detail::require(in.tile_n != nullptr, "null tile_n");
        detail::require(in.slots != nullptr, "null slots");
        detail::require(in.sloc != nullptr, "null sloc");
        detail::require(in.S != nullptr, "null S");
        detail::require(in.Hp != nullptr, "null Hp");

        // Capacity checks (explicit capacities default to 0, so omitted extents always fail here).
        detail::require(in.ntiles_i32 >= 1u, "ntiles capacity < 1");
        detail::require(in.tile_exp_i32 >= tiles_u, "tile_exp capacity < tiles");
        detail::require(in.tile_s0_i32 >= tiles_u, "tile_s0 capacity < tiles");
        detail::require(in.tile_n_i32 >= tiles_u, "tile_n capacity < tiles");
        detail::require(in.slots_i32 >= k_u, "slots capacity < K");
        detail::require(in.sloc_i32 >= k_u, "sloc capacity < K");
        detail::require(in.s_floats >= s_need, "S capacity < tiles * nseg * mmax * 2 * nff");
        if (in.escale != nullptr) {
            detail::require(in.escale_floats >= esc_need, "escale capacity < n_expert");
        }
        detail::require(in.hp_u16 >= hp_need, "Hp capacity < 3 * hpp");

        // Alignment checks.
        detail::require(detail::aligned_ok(in.ntiles, alignof(int32_t)), "ntiles misaligned");
        detail::require(detail::aligned_ok(in.tile_exp, alignof(int32_t)), "tile_exp misaligned");
        detail::require(detail::aligned_ok(in.tile_s0, alignof(int32_t)), "tile_s0 misaligned");
        detail::require(detail::aligned_ok(in.tile_n, alignof(int32_t)), "tile_n misaligned");
        detail::require(detail::aligned_ok(in.slots, alignof(int32_t)), "slots misaligned");
        detail::require(detail::aligned_ok(in.sloc, alignof(int32_t)), "sloc misaligned");
        detail::require(detail::aligned_ok(in.S, arm_s_align(arm)), "S misaligned for chosen arm");
        if (in.escale != nullptr) {
            detail::require(detail::aligned_ok(in.escale, alignof(float)), "escale misaligned");
        }
        detail::require(detail::aligned_ok(in.Hp, arm_hp_align(arm)), "Hp misaligned for chosen arm");

        // Address-range wrap checks.
        detail::require(detail::range_ok(in.ntiles, ntiles_b), "ntiles address range wraps");
        detail::require(detail::range_ok(in.tile_exp, tiles_b), "tile_exp address range wraps");
        detail::require(detail::range_ok(in.tile_s0, tiles_b), "tile_s0 address range wraps");
        detail::require(detail::range_ok(in.tile_n, tiles_b), "tile_n address range wraps");
        detail::require(detail::range_ok(in.slots, k_b), "slots address range wraps");
        detail::require(detail::range_ok(in.sloc, k_b), "sloc address range wraps");
        detail::require(detail::range_ok(in.S, s_b), "S address range wraps");
        if (in.escale != nullptr) {
            detail::require(detail::range_ok(in.escale, esc_b), "escale address range wraps");
        }
        detail::require(detail::range_ok(in.Hp, hp_b), "Hp address range wraps");

        // Strict output disjointness: Hp must not overlap any read-only input.
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.S, s_b), "Hp overlaps S");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.ntiles, ntiles_b), "Hp overlaps ntiles");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.tile_exp, tiles_b), "Hp overlaps tile_exp");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.tile_s0, tiles_b), "Hp overlaps tile_s0");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.tile_n, tiles_b), "Hp overlaps tile_n");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.slots, k_b), "Hp overlaps slots");
        detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.sloc, k_b), "Hp overlaps sloc");
        if (in.escale != nullptr) {
            detail::require(!detail::ranges_overlap(in.Hp, hp_b, in.escale, esc_b), "Hp overlaps escale");
        }

        return Plan(in, arm, false);
    }

    Arm arm() const noexcept { return arm_; }
    bool valid() const noexcept { return valid_; }
    bool empty() const noexcept { return empty_; }

    const int32_t *ntiles() const noexcept { return ntiles_; }
    const int32_t *tile_exp() const noexcept { return tile_exp_; }
    const int32_t *tile_s0() const noexcept { return tile_s0_; }
    const int32_t *tile_n() const noexcept { return tile_n_; }
    const int32_t *slots() const noexcept { return slots_; }
    const int32_t *sloc() const noexcept { return sloc_; }
    const float *S() const noexcept { return S_; }
    const float *escale() const noexcept { return escale_; }
    uint16_t *Hp() const noexcept { return Hp_; }

    int K() const noexcept { return K_; }
    int tiles() const noexcept { return tiles_; }
    int nseg() const noexcept { return nseg_; }
    int mmax() const noexcept { return mmax_; }
    int nff() const noexcept { return nff_; }
    int n_expert() const noexcept { return n_expert_; }
    size_t hpp() const noexcept { return hpp_; }
    float beta() const noexcept { return beta_; }
    float lb() const noexcept { return lb_; }

private:
    const int32_t *ntiles_ = nullptr;
    const int32_t *tile_exp_ = nullptr;
    const int32_t *tile_s0_ = nullptr;
    const int32_t *tile_n_ = nullptr;
    const int32_t *slots_ = nullptr;
    const int32_t *sloc_ = nullptr;
    const float *S_ = nullptr;
    const float *escale_ = nullptr;
    uint16_t *Hp_ = nullptr;
    int K_ = 0;
    int tiles_ = 0;
    int nseg_ = 0;
    int mmax_ = 0;
    int nff_ = 0;
    int n_expert_ = 0;
    size_t hpp_ = 0;
    float beta_ = 0.0f;
    float lb_ = 0.0f;
    Arm arm_ = Arm::ROW_C2;
    bool empty_ = true;
    bool valid_ = false;

    Plan(const FoldInput &in, Arm arm, bool empty) noexcept
        : ntiles_(in.ntiles), tile_exp_(in.tile_exp), tile_s0_(in.tile_s0), tile_n_(in.tile_n),
          slots_(in.slots), sloc_(in.sloc), S_(in.S), escale_(in.escale), Hp_(in.Hp),
          K_(in.K), tiles_(in.tiles), nseg_(in.nseg), mmax_(in.mmax), nff_(in.nff), n_expert_(in.n_expert),
          hpp_(in.hpp), beta_(in.beta), lb_(in.lb), arm_(arm), empty_(empty), valid_(true) {}
};

inline Plan make_plan(const FoldInput &in, Arm arm = Arm::ROW_C2) {
    return Plan::make(in, arm);
}

// ---- host-executable kernel model (exact live-slot-parallel schedule & shared scalar arithmetic) ---------------

inline void eval_fold_host(const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::mfo::eval_fold_host: invalid plan");
    if (plan.empty()) return;

    const int nt = plan.ntiles()[0];
    if (nt <= 0) return;
    const int nt_cap = nt < plan.tiles() ? nt : plan.tiles();
    const int64_t s0_last = static_cast<int64_t>(plan.tile_s0()[nt_cap - 1]);
    const int64_t tn_last = static_cast<int64_t>(plan.tile_n()[nt_cap - 1]);
    if (s0_last < 0 || tn_last < 0) return;
    int64_t k_live64 = s0_last + tn_last;
    if (k_live64 <= 0) return;
    if (k_live64 > static_cast<int64_t>(plan.K())) k_live64 = static_cast<int64_t>(plan.K());
    const int k_live = static_cast<int>(k_live64);

    const int K = plan.K();
    const int nseg = plan.nseg();
    const int mmax = plan.mmax();
    const int nff = plan.nff();
    const int n_expert = plan.n_expert();
    const size_t hpp = plan.hpp();
    const bool sc = plan.escale() != nullptr;
    const float beta = plan.beta();
    const float lb = plan.lb();
    const size_t c_per = static_cast<size_t>(arm_c_per_item(plan.arm()));
    const size_t n_grp = static_cast<size_t>(nff) / c_per;
    const size_t s_step = s_seg_stride(mmax, nff);

    for (int pos = 0; pos < k_live; ++pos) {
        const int orig_slot = plan.slots()[pos];
        if (orig_slot < 0 || orig_slot >= K) continue;
        const int loc = plan.sloc()[orig_slot];
        if (loc < 0) continue;
        const int t = decode_tile(loc);
        const int r = decode_row(loc);
        if (t < 0 || t >= nt_cap || r < 0 || r >= mmax || r >= plan.tile_n()[t]) continue;

        float es = 1.0f;
        if (sc) {
            const int e = plan.tile_exp()[t];
            if (e < 0 || e >= n_expert) continue;
            es = plan.escale()[e];
        }
        const size_t row_base = s_row_offset(t, nseg, 0, mmax, r, nff);
        const float *sg_row = plan.S() + row_base;
        const float *su_row = sg_row + static_cast<size_t>(nff);
        uint16_t *hp_row = plan.Hp() + hp_offset(pos, nff, 0u);

        for (size_t c_grp = 0; c_grp < n_grp; ++c_grp) {
            const size_t c0 = c_grp * c_per;
            for (size_t lane_c = 0; lane_c < c_per; ++lane_c) {
                const size_t c = c0 + lane_c;
                float tg = 0.0f, tu = 0.0f;
                if (nseg == NS_FAST) {
                    float vg[NS_FAST], vu[NS_FAST];
                    for (int s = 0; s < NS_FAST; ++s) {
                        const size_t off = static_cast<size_t>(s) * s_step + c;
                        vg[s] = sg_row[off];
                        vu[s] = su_row[off];
                    }
                    tg = sum_segments_9(vg);
                    tu = sum_segments_9(vu);
                } else {
                    for (int s = 0; s < nseg; ++s) {
                        const size_t off = static_cast<size_t>(s) * s_step + c;
                        tg = tg + sg_row[off];
                        tu = tu + su_row[off];
                    }
                }
                uint16_t a = 0, b = 0, d = 0;
                fold_act_split3(tg, tu, es, sc, beta, lb, a, b, d);
                hp_row[c] = a;
                hp_row[hpp + c] = b;
                hp_row[2u * hpp + c] = d;
            }
        }
    }
}

#ifndef INK_MFO_HOST_ONLY

static_assert(SG_SIZE == SG, "ink::mfo: SG_SIZE disagrees with ink::SG");
static_assert(MOE_TILE_MAX == MOE_TS, "ink::mfo: MOE_TILE_MAX disagrees with ink::MOE_TS");

namespace detail {

template <class T>
inline T *gptr_cast(T *p) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p).get();
}

template <int N, class T>
inline sycl::vec<T, N> vload_global(const T *p) noexcept {
    sycl::vec<T, N> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}

template <int N, class T>
inline void vstore_global(T *p, const sycl::vec<T, N> &v) noexcept {
    v.store(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
}

} // namespace detail

// Helper building a FoldInput from MoeGroups + xm::ActOp with explicit caller capacities (never silent defaults).
inline FoldInput from_moe_groups(const MoeGroups &g, int K, int tiles, int nseg, int mmax,
                                 const float *S, size_t s_floats, int nff, int n_expert,
                                 const xm::ActOp &op, size_t escale_floats,
                                 uint16_t *Hp, size_t hpp, size_t hp_u16,
                                 size_t ntiles_i32, size_t tile_exp_i32, size_t tile_s0_i32,
                                 size_t tile_n_i32, size_t slots_i32, size_t sloc_i32) noexcept {
    FoldInput in{};
    in.ntiles = g.ntiles;
    in.tile_exp = g.tile_exp;
    in.tile_s0 = g.tile_s0;
    in.tile_n = g.tile_n;
    in.slots = g.slots;
    in.sloc = g.sloc;
    in.S = S;
    in.escale = op.escale;
    in.Hp = Hp;
    in.K = K;
    in.tiles = tiles;
    in.nseg = nseg;
    in.mmax = mmax;
    in.nff = nff;
    in.n_expert = n_expert;
    in.hpp = hpp;
    in.beta = op.beta;
    in.lb = op.lb;
    in.ntiles_i32 = ntiles_i32;
    in.tile_exp_i32 = tile_exp_i32;
    in.tile_s0_i32 = tile_s0_i32;
    in.tile_n_i32 = tile_n_i32;
    in.slots_i32 = slots_i32;
    in.sloc_i32 = sloc_i32;
    in.s_floats = s_floats;
    in.escale_floats = escale_floats;
    in.hp_u16 = hp_u16;
    return in;
}

template <int ARM>
struct MoeFoldOptK {
    static_assert(ARM >= 1 && ARM <= 3, "ink::mfo::MoeFoldOptK: ARM must be 1 (ROW_C1), 2 (ROW_C2), or 3 (ROW_C4)");

    const int32_t *ntiles;
    const int32_t *tile_exp;
    const int32_t *tile_s0;
    const int32_t *tile_n;
    const int32_t *slots;
    const int32_t *sloc;
    const float *S;
    const float *escale;
    uint16_t *Hp;
    int K;
    int tiles;
    int nseg;
    int mmax;
    int nff;
    int n_expert;
    size_t hpp;
    float beta;
    float lb;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const int pos = static_cast<int>(it.get_group(0));
        const int32_t *g_ntiles = detail::gptr_cast(ntiles);
        const int nt = g_ntiles[0];
        if (nt <= 0) return;

        const int nt_cap = nt < tiles ? nt : tiles;
        const int32_t *g_ts0 = detail::gptr_cast(tile_s0);
        const int32_t *g_tn = detail::gptr_cast(tile_n);
        const int64_t s0_last = static_cast<int64_t>(g_ts0[nt_cap - 1]);
        const int64_t tn_last = static_cast<int64_t>(g_tn[nt_cap - 1]);
        if (s0_last < 0 || tn_last < 0) return;
        int64_t k_live64 = s0_last + tn_last;
        if (k_live64 <= 0) return;
        if (k_live64 > static_cast<int64_t>(K)) k_live64 = static_cast<int64_t>(K);
        if (pos >= static_cast<int>(k_live64)) return;

        // Check channel-group index in size_t BEFORE multiplying by C (no signed int overflow).
        constexpr size_t C = (ARM == 1) ? 1u : (ARM == 2 ? 2u : 4u);
        const size_t c_grp = it.get_global_id(1);
        const size_t n_grp = static_cast<size_t>(nff) / C;
        if (c_grp >= n_grp) return;
        const size_t c = c_grp * C;

        const int32_t *g_slots = detail::gptr_cast(slots);
        const int orig_slot = g_slots[pos];
        if (orig_slot < 0 || orig_slot >= K) return;

        const int32_t *g_sloc = detail::gptr_cast(sloc);
        const int loc = g_sloc[orig_slot];
        if (loc < 0) return;

        const int t = decode_tile(loc);
        const int r = decode_row(loc);
        if (t < 0 || t >= nt_cap || r < 0 || r >= mmax || r >= g_tn[t]) return;

        const bool sc = escale != nullptr;
        float es = 1.0f;
        if (sc) {
            const int e = detail::gptr_cast(tile_exp)[t];
            if (e < 0 || e >= n_expert) return;
            es = detail::gptr_cast(escale)[e];
        }

        const size_t s_base = s_row_offset(t, nseg, 0, mmax, r, nff) + c;
        const size_t s_step = s_seg_stride(mmax, nff);
        const float *sg_ptr = detail::gptr_cast(S) + s_base;
        const float *su_ptr = sg_ptr + static_cast<size_t>(nff);
        uint16_t *o = detail::gptr_cast(Hp) + hp_offset(pos, nff, c);

        if constexpr (ARM == 1) {
            float tg = 0.0f, tu = 0.0f;
            if (nseg == NS_FAST) {
                float vg[NS_FAST], vu[NS_FAST];
#pragma unroll
                for (int s = 0; s < NS_FAST; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step;
                    vg[s] = sg_ptr[off];
                    vu[s] = su_ptr[off];
                }
#pragma unroll
                for (int s = 0; s < NS_FAST; ++s) {
                    tg = tg + vg[s];
                    tu = tu + vu[s];
                }
            } else {
                for (int s = 0; s < nseg; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step;
                    tg = tg + sg_ptr[off];
                    tu = tu + su_ptr[off];
                }
            }
            uint16_t a, b, d;
            fold_act_split3(tg, tu, es, sc, beta, lb, a, b, d);
            o[0] = a;
            o[hpp] = b;
            o[2u * hpp] = d;
        } else if constexpr (ARM == 2) {
            float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
            if (nseg == NS_FAST) {
                sycl::float2 vg[NS_FAST], vu[NS_FAST];
#pragma unroll
                for (int s = 0; s < NS_FAST; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step;
                    vg[s] = detail::vload_global<2>(sg_ptr + off);
                    vu[s] = detail::vload_global<2>(su_ptr + off);
                }
#pragma unroll
                for (int s = 0; s < NS_FAST; ++s) {
                    tg0 = tg0 + vg[s].x();
                    tg1 = tg1 + vg[s].y();
                    tu0 = tu0 + vu[s].x();
                    tu1 = tu1 + vu[s].y();
                }
            } else {
                for (int s = 0; s < nseg; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step;
                    const sycl::float2 gv = detail::vload_global<2>(sg_ptr + off);
                    const sycl::float2 uv = detail::vload_global<2>(su_ptr + off);
                    tg0 = tg0 + gv.x();
                    tg1 = tg1 + gv.y();
                    tu0 = tu0 + uv.x();
                    tu1 = tu1 + uv.y();
                }
            }
            uint16_t a0, b0, d0, a1, b1, d1;
            fold_act_split3(tg0, tu0, es, sc, beta, lb, a0, b0, d0);
            fold_act_split3(tg1, tu1, es, sc, beta, lb, a1, b1, d1);
            detail::vstore_global<2>(o, sycl::vec<uint16_t, 2>(a0, a1));
            detail::vstore_global<2>(o + hpp, sycl::vec<uint16_t, 2>(b0, b1));
            detail::vstore_global<2>(o + 2u * hpp, sycl::vec<uint16_t, 2>(d0, d1));
        } else {
            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
            float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
            if (nseg == NS_FAST) {
                // Stream 3 batches of 3 segments (24 + 8 = 32 float GRFs live) to guarantee 0 spills at grf_size<128>.
#pragma unroll
                for (int sb = 0; sb < NS_FAST; sb += 3) {
                    sycl::float4 vg[3], vu[3];
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const size_t off = static_cast<size_t>(sb + k) * s_step;
                        vg[k] = detail::vload_global<4>(sg_ptr + off);
                        vu[k] = detail::vload_global<4>(su_ptr + off);
                    }
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        tg0 = tg0 + vg[k].x();
                        tg1 = tg1 + vg[k].y();
                        tg2 = tg2 + vg[k].z();
                        tg3 = tg3 + vg[k].w();
                        tu0 = tu0 + vu[k].x();
                        tu1 = tu1 + vu[k].y();
                        tu2 = tu2 + vu[k].z();
                        tu3 = tu3 + vu[k].w();
                    }
                }
            } else {
                for (int s = 0; s < nseg; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step;
                    const sycl::float4 gv = detail::vload_global<4>(sg_ptr + off);
                    const sycl::float4 uv = detail::vload_global<4>(su_ptr + off);
                    tg0 = tg0 + gv.x();
                    tg1 = tg1 + gv.y();
                    tg2 = tg2 + gv.z();
                    tg3 = tg3 + gv.w();
                    tu0 = tu0 + uv.x();
                    tu1 = tu1 + uv.y();
                    tu2 = tu2 + uv.z();
                    tu3 = tu3 + uv.w();
                }
            }
            uint16_t a0, b0, d0, a1, b1, d1, a2, b2, d2, a3, b3, d3;
            fold_act_split3(tg0, tu0, es, sc, beta, lb, a0, b0, d0);
            fold_act_split3(tg1, tu1, es, sc, beta, lb, a1, b1, d1);
            fold_act_split3(tg2, tu2, es, sc, beta, lb, a2, b2, d2);
            fold_act_split3(tg3, tu3, es, sc, beta, lb, a3, b3, d3);
            detail::vstore_global<4>(o, sycl::vec<uint16_t, 4>(a0, a1, a2, a3));
            detail::vstore_global<4>(o + hpp, sycl::vec<uint16_t, 4>(b0, b1, b2, b3));
            detail::vstore_global<4>(o + 2u * hpp, sycl::vec<uint16_t, 4>(d0, d1, d2, d3));
        }
    }
};

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &plan) {
    static_assert(arm_ok(A), "ink::mfo::launch_arm: invalid arm");
    if (!plan.valid()) throw std::invalid_argument("ink::mfo::launch_arm: invalid plan");
    if (plan.arm() != A) throw std::invalid_argument("ink::mfo::launch_arm: plan arm mismatch");
    if (plan.empty()) return sycl::event{};

    constexpr int ARM_ID = static_cast<int>(A);
    const size_t wg = static_cast<size_t>(arm_wg(A));
    const size_t nwg_c = channel_wgs(plan.nff(), A);
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(plan.K()), nwg_c * wg), sycl::range<2>(1u, wg)),
            MoeFoldOptK<ARM_ID>{
                plan.ntiles(), plan.tile_exp(), plan.tile_s0(), plan.tile_n(), plan.slots(), plan.sloc(),
                plan.S(), plan.escale(), plan.Hp(), plan.K(), plan.tiles(), plan.nseg(), plan.mmax(),
                plan.nff(), plan.n_expert(), plan.hpp(), plan.beta(), plan.lb()});
    });
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::mfo::launch: invalid plan");
    switch (plan.arm()) {
    case Arm::ROW_C1: return launch_arm<Arm::ROW_C1>(q, plan);
    case Arm::ROW_C2: return launch_arm<Arm::ROW_C2>(q, plan);
    case Arm::ROW_C4: return launch_arm<Arm::ROW_C4>(q, plan);
    }
    throw std::invalid_argument("ink::mfo::launch: unknown arm");
}

#endif // INK_MFO_HOST_ONLY

} // namespace ink::mfo
