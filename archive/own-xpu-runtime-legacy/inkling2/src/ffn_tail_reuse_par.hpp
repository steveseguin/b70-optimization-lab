#pragma once
// ffn_tail_reuse_par.hpp: Slot-Parallel DSpark FFN Tail (ink::ftrp) for the 44 NVFP4 YSeg visits
// (nseg == 5, nu == 8, ntok in [2, 8]), replacing the serial 8-slot x 5-segment combine inside
// ink::fz::ffn_tail_reuse (src/fused.hpp:402).
//
// Why incumbent fz::ffn_tail_reuse is slow (~0.297/0.301 ms/check across 48 visits; 44 NV YSeg visits):
//   One work-item serially loads and sums all 8 routed slots x 5 down segments = 40 FP32 values (high
//   register live-set and serialized address/load issue per lane, only 144 * ntok SG16s in flight).
//
// Slot-Parallel Design (0 extra VRAM, 0 cross-WG counters, grf_size<128>, reqd_sub_group_size(16), 0 spills):
//   - Grid: nstrip = ceil(E / 16) work-groups (144 WGs for E = 2304), 1 WG per 16-channel strip.
//   - Each WG has ntok * SPERT SG16s (wg_size = ntok * SPERT * 16):
//       Arm::WG8_2BAR (1): SPERT = 8 (1 slot/SG, WG <= 1,024), 2 local_space barriers, slot_buf + comb <= 4,608 B SLM.
//       Arm::WG8_1BAR (2): SPERT = 8 (1 slot/SG, WG <= 1,024), 1 local_space barrier, slot_buf <= 4,096 B SLM,
//                          SG 0 runs sliding-window combine + conv_out + stores (loads st_in & cw once).
//       Arm::WG4_2BAR (3): SPERT = 4 (2 slots/SG, WG <= 512 for >= 2 WGs/Xe-core at M = 5..8), 2 local_space barriers,
//                          slot_buf + comb <= 4,608 B SLM.
//       Arm::WG4_1BAR (4): SPERT = 4 (2 slots/SG, WG <= 512), 1 local_space barrier, slot_buf <= 4,096 B SLM,
//                          SG 0 runs sliding-window combine + conv_out + stores.
//   - Exact arithmetic (0 differing bits vs fz::ffn_tail_reuse in BOTH FMA and -DINK_NO_FMA builds):
//       * Phase 1 (per slot k in 0..7): start y = +0.0f; add segments g = 0..4 in strict ascending order;
//         if (escale) y = y * escale[ids[s]]; y = y * wts[s]; write slot_buf[(t * 8 + k) * 16 + ln] = y.
//       * Local barrier (fence_space::local_space). All work-items (including channel-padding c >= E) reach it.
//       * Slot combine: initialize acc = slot_buf[t][0][ln] (preserving exact signed-zero semantics!),
//         add slots k = 1..7 in strict ascending order.
//       * Causal 4-tap conv_out via ink::mac (respecting -DINK_NO_FMA), residual out = fi + o,
//         final st_out (t == ntok - 1), and every intermediate rollback state st_tok (t < ntok - 1 when non-null).
//
// Host-only mode: define INK_FTRP_HOST_ONLY before including this header (and #undef it immediately after).
// Zero #define directives exist in this header (zero leaked macros).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INK_FTRP_HOST_ONLY
#include "formats.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::ftrp {

inline constexpr int SG_SIZE = 16;
inline constexpr int NU = 8;
inline constexpr int NSEG = 5;
inline constexpr int NTOK_MIN = 2;
inline constexpr int NTOK_MAX = 8;
inline constexpr int MOE_TILE_MAX = 16; // sloc packs row in low 4 bits: (tl << 4) | (r & 15)
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;

enum class Arm : int {
    WG8_2BAR = 1,
    WG8_1BAR = 2,
    WG4_2BAR = 3,
    WG4_1BAR = 4,
};

constexpr bool arm_ok(Arm a) noexcept {
    return a == Arm::WG8_2BAR || a == Arm::WG8_1BAR || a == Arm::WG4_2BAR || a == Arm::WG4_1BAR;
}

inline const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::WG8_2BAR: return "WG8_2BAR";
    case Arm::WG8_1BAR: return "WG8_1BAR";
    case Arm::WG4_2BAR: return "WG4_2BAR";
    case Arm::WG4_1BAR: return "WG4_1BAR";
    }
    return "?";
}

constexpr int arm_spert(Arm a) noexcept {
    return (a == Arm::WG8_2BAR || a == Arm::WG8_1BAR) ? 8 : 4;
}

constexpr bool arm_one_bar(Arm a) noexcept {
    return a == Arm::WG8_1BAR || a == Arm::WG4_1BAR;
}

constexpr int arm_wg_size(Arm a, int ntok) noexcept {
    return ntok * arm_spert(a) * SG_SIZE;
}

constexpr size_t arm_slot_slm_floats(int ntok) noexcept {
    return static_cast<size_t>(ntok) * static_cast<size_t>(NU) * static_cast<size_t>(SG_SIZE);
}

constexpr size_t arm_comb_slm_floats(int ntok) noexcept {
    return static_cast<size_t>(ntok) * static_cast<size_t>(SG_SIZE);
}

constexpr size_t arm_slm_floats(Arm a, int ntok) noexcept {
    return arm_one_bar(a) ? arm_slot_slm_floats(ntok)
                          : (arm_slot_slm_floats(ntok) + arm_comb_slm_floats(ntok));
}

constexpr size_t arm_slm_bytes(Arm a, int ntok) noexcept {
    return arm_slm_floats(a, ntok) * sizeof(float);
}

constexpr size_t strips(int E) noexcept {
    return (static_cast<size_t>(E) + static_cast<size_t>(SG_SIZE) - 1u) / static_cast<size_t>(SG_SIZE);
}

// ---- pure layout & indexing helpers (shared by host tests and device kernels) ----------------------------------

constexpr int decode_tile(int32_t loc) noexcept { return loc >> 4; }
constexpr int decode_row(int32_t loc) noexcept { return loc & 15; }

constexpr size_t ys_seg_stride(int mmax, int E) noexcept {
    return static_cast<size_t>(mmax) * static_cast<size_t>(E);
}

constexpr size_t ys_base_offset(int tl, int r, int mmax, int E, int c) noexcept {
    return (static_cast<size_t>(tl) * static_cast<size_t>(NSEG) * static_cast<size_t>(mmax) +
            static_cast<size_t>(r)) *
               static_cast<size_t>(E) +
           static_cast<size_t>(c);
}

constexpr size_t ys_offset(int tl, int g, int r, int mmax, int E, int c) noexcept {
    return ((static_cast<size_t>(tl) * static_cast<size_t>(NSEG) + static_cast<size_t>(g)) *
                static_cast<size_t>(mmax) +
            static_cast<size_t>(r)) *
               static_cast<size_t>(E) +
           static_cast<size_t>(c);
}

constexpr size_t st_base_offset(int off, int c) noexcept {
    return (static_cast<size_t>(off) + static_cast<size_t>(c)) * static_cast<size_t>(CONV_ST);
}

constexpr size_t st_offset(int off, int c, int k) noexcept {
    return st_base_offset(off, c) + static_cast<size_t>(k);
}

constexpr size_t cw_offset(int c, int i) noexcept {
    return static_cast<size_t>(c) * static_cast<size_t>(CONV_W) + static_cast<size_t>(i);
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_FTRP_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

inline float fold_5_segments(const float v[NSEG], bool has_escale, float ev, float wv) noexcept {
    float y = 0.0f;
    for (int g = 0; g < NSEG; ++g) y = y + v[g];
    if (has_escale) y = y * ev;
    return y * wv;
}

inline float combine_8_slots(const float sv[NU]) noexcept {
    float acc = sv[0];
    for (int k = 1; k < NU; ++k) acc = acc + sv[k];
    return acc;
}

inline float conv_out_4(const float win[CONV_W], float w0, float w1, float w2, float w3, float scale) noexcept {
    float s = 0.0f;
    s = mac_f32(s, win[0], w0);
    s = mac_f32(s, win[1], w1);
    s = mac_f32(s, win[2], w2);
    s = mac_f32(s, win[3], w3);
    return (win[3] + s) * scale;
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

// Explicit capacities default to 0 (never silently valid): callers must always supply real extents.
struct TailInput {
    const float *ys = nullptr;      // [tiles][nseg][mmax][E]
    const int32_t *sloc = nullptr;  // [ntok * nu]
    const float *escale = nullptr;  // optional: [n_expert] (null disables per-expert scaling)
    const int32_t *ids = nullptr;   // [ntok * nu] (required non-null when escale != nullptr)
    const float *wts = nullptr;     // [ntok * nu]
    const float *st_in = nullptr;   // [(off + E) * 3]
    float *st_out = nullptr;        // [(off + E) * 3]
    const float *cw = nullptr;      // [E * 4]
    const float *fi = nullptr;      // [ntok * E]
    float *ffn_out = nullptr;       // [ntok * E]
    float *out = nullptr;           // [ntok * E]
    float *st_tok = nullptr;        // optional: [(ntok - 2) * sst + (off + E) * 3]

    int ntok = 0;       // 2..8
    int E = 0;          // >= 1 (Inkling-2-Mini = 2304)
    int nu = 0;         // must be 8
    int nseg = 0;       // must be 5
    int tiles = 0;      // >= 1 (tile table bound for ys)
    int mmax = 0;       // ntok..16 (padded rows per tile slab in ys; Inkling-2-Mini = 8)
    int n_expert = 0;   // >= 0 (required >= 1 when escale != nullptr)
    int off = 0;        // >= 0 (channel offset into convolution state buffers)
    size_t sst = 0;     // stride in floats between intermediate rollback states when st_tok != nullptr
    float scale = 0.0f; // conv_out scale (must be finite; Inkling-2-Mini = 1/sqrt(5))

    // Explicit buffer capacities in elements from each pointer onward.
    size_t ys_floats = 0;
    size_t sloc_i32 = 0;
    size_t ids_i32 = 0;
    size_t escale_floats = 0;
    size_t wts_floats = 0;
    size_t st_in_floats = 0;
    size_t st_out_floats = 0;
    size_t cw_floats = 0;
    size_t fi_floats = 0;
    size_t ffn_out_floats = 0;
    size_t out_floats = 0;
    size_t st_tok_floats = 0;
};

namespace detail {

inline bool checked_add(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0u) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::ftrp::Plan: ") + msg);
}

} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const TailInput &in, Arm arm = Arm::WG8_2BAR) {
        detail::require(arm_ok(arm), "unknown arm");
        detail::require(in.ntok >= NTOK_MIN && in.ntok <= NTOK_MAX, "ntok must be in 2..8");
        detail::require(in.E >= 1, "E must be positive");
        detail::require(in.nu == NU, "nu must be 8");
        detail::require(in.nseg == NSEG, "nseg must be 5");
        detail::require(in.tiles >= 1, "tiles must be positive");
        detail::require(in.mmax >= in.ntok && in.mmax <= MOE_TILE_MAX, "mmax must be in ntok..16");
        detail::require(in.n_expert >= 0, "n_expert must be non-negative");
        detail::require(in.off >= 0, "off must be non-negative");
        detail::require(std::isfinite(in.scale), "scale must be finite");

        const size_t ntok_u = static_cast<size_t>(in.ntok);
        const size_t E_u = static_cast<size_t>(in.E);
        const size_t K_u = ntok_u * static_cast<size_t>(NU);

        // Grid overflow check.
        const size_t nstrip = strips(in.E);
        const size_t wg_sz = static_cast<size_t>(arm_wg_size(arm, in.ntok));
        size_t global_items = 0;
        detail::require(detail::checked_mul(nstrip, wg_sz, global_items) && global_items > 0u,
                        "launch grid item count overflow");

        // Element counts with overflow checking.
        size_t ys_t1 = 0, ys_t2 = 0, ys_need = 0;
        detail::require(detail::checked_mul(static_cast<size_t>(in.tiles), static_cast<size_t>(NSEG), ys_t1) &&
                            detail::checked_mul(ys_t1, static_cast<size_t>(in.mmax), ys_t2) &&
                            detail::checked_mul(ys_t2, E_u, ys_need),
                        "ys element count overflow");

        size_t tok_e_need = 0;
        detail::require(detail::checked_mul(ntok_u, E_u, tok_e_need), "ntok * E overflow");

        size_t off_e = 0, st_need = 0;
        detail::require(detail::checked_add(static_cast<size_t>(in.off), E_u, off_e) &&
                            detail::checked_mul(off_e, static_cast<size_t>(CONV_ST), st_need),
                        "(off + E) * 3 overflow");

        size_t cw_need = 0;
        detail::require(detail::checked_mul(E_u, static_cast<size_t>(CONV_W), cw_need), "E * 4 overflow");

        size_t esc_need = 0;
        if (in.escale != nullptr) {
            detail::require(in.n_expert >= 1, "n_expert must be positive when escale is non-null");
            esc_need = static_cast<size_t>(in.n_expert);
        }

        size_t st_tok_min = 0;
        size_t st_tok_span = 0;
        if (in.st_tok != nullptr) {
            detail::require(in.sst >= st_need, "sst smaller than (off + E) * 3");
            size_t prev_span = 0;
            detail::require(detail::checked_mul(ntok_u - 2u, in.sst, prev_span) &&
                                detail::checked_add(prev_span, st_need, st_tok_min),
                            "st_tok element count overflow");
            detail::require(in.st_tok_floats >= st_tok_min,
                            "st_tok capacity < (ntok - 2) * sst + (off + E) * 3");
            // Protect the full caller-declared st_tok span (including any supplied final rollback slot)
            // against output and input aliasing while preserving the minimum-capacity rule above.
            st_tok_span = in.st_tok_floats;
        }

        // Byte counts with overflow checking.
        size_t ys_b = 0, sloc_b = 0, ids_b = 0, esc_b = 0, wts_b = 0;
        size_t st_b = 0, cw_b = 0, tok_e_b = 0, st_tok_b = 0;
        detail::require(detail::checked_mul(ys_need, sizeof(float), ys_b) &&
                            detail::checked_mul(K_u, sizeof(int32_t), sloc_b) &&
                            detail::checked_mul(in.escale ? K_u : 0u, sizeof(int32_t), ids_b) &&
                            detail::checked_mul(esc_need, sizeof(float), esc_b) &&
                            detail::checked_mul(K_u, sizeof(float), wts_b) &&
                            detail::checked_mul(st_need, sizeof(float), st_b) &&
                            detail::checked_mul(cw_need, sizeof(float), cw_b) &&
                            detail::checked_mul(tok_e_need, sizeof(float), tok_e_b) &&
                            detail::checked_mul(st_tok_span, sizeof(float), st_tok_b),
                        "buffer byte size overflow");

        // Null pointer checks.
        detail::require(in.ys != nullptr, "null ys");
        detail::require(in.sloc != nullptr, "null sloc");
        if (in.escale != nullptr) {
            detail::require(in.ids != nullptr, "null ids with non-null escale");
        }
        detail::require(in.wts != nullptr, "null wts");
        detail::require(in.st_in != nullptr, "null st_in");
        detail::require(in.st_out != nullptr, "null st_out");
        detail::require(in.cw != nullptr, "null cw");
        detail::require(in.fi != nullptr, "null fi");
        detail::require(in.ffn_out != nullptr, "null ffn_out");
        detail::require(in.out != nullptr, "null out");

        // Capacity checks.
        detail::require(in.ys_floats >= ys_need, "ys capacity < tiles * 5 * mmax * E");
        detail::require(in.sloc_i32 >= K_u, "sloc capacity < ntok * 8");
        if (in.escale != nullptr) {
            detail::require(in.ids_i32 >= K_u, "ids capacity < ntok * 8");
            detail::require(in.escale_floats >= esc_need, "escale capacity < n_expert");
        }
        detail::require(in.wts_floats >= K_u, "wts capacity < ntok * 8");
        detail::require(in.st_in_floats >= st_need, "st_in capacity < (off + E) * 3");
        detail::require(in.st_out_floats >= st_need, "st_out capacity < (off + E) * 3");
        detail::require(in.cw_floats >= cw_need, "cw capacity < E * 4");
        detail::require(in.fi_floats >= tok_e_need, "fi capacity < ntok * E");
        detail::require(in.ffn_out_floats >= tok_e_need, "ffn_out capacity < ntok * E");
        detail::require(in.out_floats >= tok_e_need, "out capacity < ntok * E");

        // Alignment checks.
        detail::require(detail::aligned_ok(in.ys, alignof(float)), "ys misaligned");
        detail::require(detail::aligned_ok(in.sloc, alignof(int32_t)), "sloc misaligned");
        if (in.escale != nullptr) {
            detail::require(detail::aligned_ok(in.ids, alignof(int32_t)), "ids misaligned");
            detail::require(detail::aligned_ok(in.escale, alignof(float)), "escale misaligned");
        }
        detail::require(detail::aligned_ok(in.wts, alignof(float)), "wts misaligned");
        detail::require(detail::aligned_ok(in.st_in, alignof(float)), "st_in misaligned");
        detail::require(detail::aligned_ok(in.st_out, alignof(float)), "st_out misaligned");
        detail::require(detail::aligned_ok(in.cw, alignof(float)), "cw misaligned");
        detail::require(detail::aligned_ok(in.fi, alignof(float)), "fi misaligned");
        detail::require(detail::aligned_ok(in.ffn_out, alignof(float)), "ffn_out misaligned");
        detail::require(detail::aligned_ok(in.out, alignof(float)), "out misaligned");
        if (in.st_tok != nullptr) {
            detail::require(detail::aligned_ok(in.st_tok, alignof(float)), "st_tok misaligned");
        }

        // Address-range wrap checks.
        detail::require(detail::range_ok(in.ys, ys_b), "ys address range wraps");
        detail::require(detail::range_ok(in.sloc, sloc_b), "sloc address range wraps");
        if (in.escale != nullptr) {
            detail::require(detail::range_ok(in.ids, ids_b), "ids address range wraps");
            detail::require(detail::range_ok(in.escale, esc_b), "escale address range wraps");
        }
        detail::require(detail::range_ok(in.wts, wts_b), "wts address range wraps");
        detail::require(detail::range_ok(in.st_in, st_b), "st_in address range wraps");
        detail::require(detail::range_ok(in.st_out, st_b), "st_out address range wraps");
        detail::require(detail::range_ok(in.cw, cw_b), "cw address range wraps");
        detail::require(detail::range_ok(in.fi, tok_e_b), "fi address range wraps");
        detail::require(detail::range_ok(in.ffn_out, tok_e_b), "ffn_out address range wraps");
        detail::require(detail::range_ok(in.out, tok_e_b), "out address range wraps");
        if (in.st_tok != nullptr) {
            detail::require(detail::range_ok(in.st_tok, st_tok_b), "st_tok address range wraps");
        }

        // Strict output-output disjointness.
        detail::require(!detail::ranges_overlap(in.ffn_out, tok_e_b, in.out, tok_e_b), "ffn_out overlaps out");
        detail::require(!detail::ranges_overlap(in.ffn_out, tok_e_b, in.st_out, st_b), "ffn_out overlaps st_out");
        detail::require(!detail::ranges_overlap(in.out, tok_e_b, in.st_out, st_b), "out overlaps st_out");
        if (in.st_tok != nullptr) {
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_b, in.ffn_out, tok_e_b),
                            "st_tok overlaps ffn_out");
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_b, in.out, tok_e_b), "st_tok overlaps out");
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_b, in.st_out, st_b), "st_tok overlaps st_out");
        }

        // Strict output-input disjointness.
        auto check_out_vs_inputs = [&](const void *op, size_t ob, const char *oname) {
            if (!op || ob == 0u) return;
            auto no_ov = [&](const void *ip, size_t ib, const char *iname) {
                if (!ip || ib == 0u) return;
                if (detail::ranges_overlap(op, ob, ip, ib)) {
                    throw std::invalid_argument(std::string("ink::ftrp::Plan: ") + oname + " overlaps " + iname);
                }
            };
            no_ov(in.ys, ys_b, "ys");
            no_ov(in.sloc, sloc_b, "sloc");
            if (in.escale != nullptr) {
                no_ov(in.ids, ids_b, "ids");
                no_ov(in.escale, esc_b, "escale");
            }
            no_ov(in.wts, wts_b, "wts");
            no_ov(in.st_in, st_b, "st_in");
            no_ov(in.cw, cw_b, "cw");
            no_ov(in.fi, tok_e_b, "fi");
        };
        check_out_vs_inputs(in.ffn_out, tok_e_b, "ffn_out");
        check_out_vs_inputs(in.out, tok_e_b, "out");
        check_out_vs_inputs(in.st_out, st_b, "st_out");
        if (in.st_tok != nullptr) {
            check_out_vs_inputs(in.st_tok, st_tok_b, "st_tok");
        }

        return Plan(in, arm);
    }

    Arm arm() const noexcept { return arm_; }
    bool valid() const noexcept { return valid_; }

    const float *ys() const noexcept { return ys_; }
    const int32_t *sloc() const noexcept { return sloc_; }
    const float *escale() const noexcept { return escale_; }
    const int32_t *ids() const noexcept { return ids_; }
    const float *wts() const noexcept { return wts_; }
    const float *st_in() const noexcept { return st_in_; }
    float *st_out() const noexcept { return st_out_; }
    const float *cw() const noexcept { return cw_; }
    const float *fi() const noexcept { return fi_; }
    float *ffn_out() const noexcept { return ffn_out_; }
    float *out() const noexcept { return out_; }
    float *st_tok() const noexcept { return st_tok_; }

    int ntok() const noexcept { return ntok_; }
    int E() const noexcept { return E_; }
    int nu() const noexcept { return nu_; }
    int nseg() const noexcept { return nseg_; }
    int tiles() const noexcept { return tiles_; }
    int mmax() const noexcept { return mmax_; }
    int n_expert() const noexcept { return n_expert_; }
    int off() const noexcept { return off_; }
    size_t sst() const noexcept { return sst_; }
    float scale() const noexcept { return scale_; }

private:
    const float *ys_ = nullptr;
    const int32_t *sloc_ = nullptr;
    const float *escale_ = nullptr;
    const int32_t *ids_ = nullptr;
    const float *wts_ = nullptr;
    const float *st_in_ = nullptr;
    float *st_out_ = nullptr;
    const float *cw_ = nullptr;
    const float *fi_ = nullptr;
    float *ffn_out_ = nullptr;
    float *out_ = nullptr;
    float *st_tok_ = nullptr;

    int ntok_ = 0;
    int E_ = 0;
    int nu_ = 0;
    int nseg_ = 0;
    int tiles_ = 0;
    int mmax_ = 0;
    int n_expert_ = 0;
    int off_ = 0;
    size_t sst_ = 0;
    float scale_ = 0.0f;
    Arm arm_ = Arm::WG8_2BAR;
    bool valid_ = false;

    Plan(const TailInput &in, Arm arm) noexcept
        : ys_(in.ys), sloc_(in.sloc), escale_(in.escale), ids_(in.escale ? in.ids : nullptr), wts_(in.wts),
          st_in_(in.st_in), st_out_(in.st_out), cw_(in.cw), fi_(in.fi), ffn_out_(in.ffn_out), out_(in.out),
          st_tok_(in.st_tok), ntok_(in.ntok), E_(in.E), nu_(in.nu), nseg_(in.nseg), tiles_(in.tiles),
          mmax_(in.mmax), n_expert_(in.n_expert), off_(in.off), sst_(in.sst), scale_(in.scale), arm_(arm),
          valid_(true) {}
};

inline Plan make_plan(const TailInput &in, Arm arm = Arm::WG8_2BAR) {
    return Plan::make(in, arm);
}

// ---- host-executable kernel model (exact WG / SLM / barrier schedule & shared scalar arithmetic) ---------------

inline void eval_tail_host(const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::ftrp::eval_tail_host: invalid plan");

    const int ntok = plan.ntok();
    const int E = plan.E();
    const int tiles = plan.tiles();
    const int mmax = plan.mmax();
    const int n_expert = plan.n_expert();
    const int off = plan.off();
    const size_t sst = plan.sst();
    const float scale = plan.scale();
    const bool has_escale = plan.escale() != nullptr;
    const int spert = arm_spert(plan.arm());
    const int slots_per_sg = NU / spert;
    const bool one_bar = arm_one_bar(plan.arm());
    const size_t nstrip = strips(E);
    const size_t seg_stride = ys_seg_stride(mmax, E);

    std::vector<float> slot_buf(arm_slot_slm_floats(ntok), 0.0f);
    std::vector<float> comb(one_bar ? 0u : arm_comb_slm_floats(ntok), 0.0f);

    for (size_t strip = 0; strip < nstrip; ++strip) {
        // Phase 1: ntok * spert SG16s fold their assigned slot(s) into slot_buf.
        for (int sgi = 0; sgi < ntok * spert; ++sgi) {
            const int t = sgi / spert;
            const int p = sgi % spert;
            for (int u = 0; u < slots_per_sg; ++u) {
                const int k = p * slots_per_sg + u;
                const int s = t * NU + k;
                const int32_t loc = plan.sloc()[s];
                const float wv = plan.wts()[s];
                const int32_t id = has_escale ? plan.ids()[s] : 0;
                const int tl = decode_tile(loc);
                const int r = decode_row(loc);
                const bool slot_ok =
                    (loc >= 0) && (tl >= 0) && (tl < tiles) && (r >= 0) && (r < mmax) &&
                    (!has_escale || (id >= 0 && id < n_expert));
                const float ev = (has_escale && slot_ok) ? plan.escale()[id] : 1.0f;

                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int c = static_cast<int>(strip) * SG_SIZE + ln;
                    if (c >= E) continue; // padding lane still reaches barriers
                    if (slot_ok) {
                        const size_t base = ys_base_offset(tl, r, mmax, E, c);
                        float v[NSEG];
                        for (int g = 0; g < NSEG; ++g) v[g] = plan.ys()[base + static_cast<size_t>(g) * seg_stride];
                        slot_buf[static_cast<size_t>(s) * SG_SIZE + static_cast<size_t>(ln)] =
                            fold_5_segments(v, has_escale, ev, wv);
                    } else {
                        slot_buf[static_cast<size_t>(s) * SG_SIZE + static_cast<size_t>(ln)] = 0.0f;
                    }
                }
            }
        }
        // Barrier 1 (local_space) reached unconditionally by all work-items.

        if (!one_bar) {
            // Phase 2: p == 0 SG of each token combines slots 0..7 in ascending order into comb.
            for (int t = 0; t < ntok; ++t) {
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int c = static_cast<int>(strip) * SG_SIZE + ln;
                    if (c >= E) continue;
                    float sv[NU];
                    const size_t sb = static_cast<size_t>(t * NU) * SG_SIZE + static_cast<size_t>(ln);
                    for (int k = 0; k < NU; ++k) sv[k] = slot_buf[sb + static_cast<size_t>(k) * SG_SIZE];
                    comb[static_cast<size_t>(t) * SG_SIZE + static_cast<size_t>(ln)] = combine_8_slots(sv);
                }
            }
            // Barrier 2 (local_space) reached unconditionally by all work-items.

            // Phase 3: p == 0 SG of each token runs causal 4-tap conv, residual add, and state stores.
            for (int t = 0; t < ntok; ++t) {
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int c = static_cast<int>(strip) * SG_SIZE + ln;
                    if (c >= E) continue;
                    const size_t st_b = st_base_offset(off, c);
                    float win[CONV_W];
                    for (int i = 0; i < CONV_W; ++i) {
                        const int tt = t - 3 + i;
                        win[i] = (tt >= 0) ? comb[static_cast<size_t>(tt) * SG_SIZE + static_cast<size_t>(ln)]
                                           : plan.st_in()[st_b + static_cast<size_t>(3 + tt)];
                    }
                    const size_t cw_b = cw_offset(c, 0);
                    const float o = conv_out_4(win, plan.cw()[cw_b + 0u], plan.cw()[cw_b + 1u],
                                               plan.cw()[cw_b + 2u], plan.cw()[cw_b + 3u], scale);
                    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
                    plan.ffn_out()[idx] = o;
                    plan.out()[idx] = plan.fi()[idx] + o;
                    if (t == ntok - 1) {
                        for (int k = 0; k < CONV_ST; ++k) plan.st_out()[st_b + static_cast<size_t>(k)] = win[1 + k];
                    } else if (plan.st_tok() != nullptr) {
                        float *st_t = plan.st_tok() + static_cast<size_t>(t) * sst + st_b;
                        for (int k = 0; k < CONV_ST; ++k) st_t[k] = win[1 + k];
                    }
                }
            }
        } else {
            // 1-barrier arm: sgi == 0 loads st_in and cw once and slides tok = 0..ntok-1.
            for (int ln = 0; ln < SG_SIZE; ++ln) {
                const int c = static_cast<int>(strip) * SG_SIZE + ln;
                if (c >= E) continue;
                const size_t st_b = st_base_offset(off, c);
                float win[CONV_W];
                win[0] = 0.0f;
                win[1] = plan.st_in()[st_b + 0u];
                win[2] = plan.st_in()[st_b + 1u];
                win[3] = plan.st_in()[st_b + 2u];
                const size_t cw_b = cw_offset(c, 0);
                const float w0 = plan.cw()[cw_b + 0u];
                const float w1 = plan.cw()[cw_b + 1u];
                const float w2 = plan.cw()[cw_b + 2u];
                const float w3 = plan.cw()[cw_b + 3u];
                for (int tok = 0; tok < ntok; ++tok) {
                    win[0] = win[1];
                    win[1] = win[2];
                    win[2] = win[3];
                    float sv[NU];
                    const size_t sb = static_cast<size_t>(tok * NU) * SG_SIZE + static_cast<size_t>(ln);
                    for (int k = 0; k < NU; ++k) sv[k] = slot_buf[sb + static_cast<size_t>(k) * SG_SIZE];
                    win[3] = combine_8_slots(sv);
                    const float o = conv_out_4(win, w0, w1, w2, w3, scale);
                    const size_t idx = static_cast<size_t>(tok) * static_cast<size_t>(E) + static_cast<size_t>(c);
                    plan.ffn_out()[idx] = o;
                    plan.out()[idx] = plan.fi()[idx] + o;
                    if (tok == ntok - 1) {
                        for (int k = 0; k < CONV_ST; ++k) plan.st_out()[st_b + static_cast<size_t>(k)] = win[1 + k];
                    } else if (plan.st_tok() != nullptr) {
                        float *st_t = plan.st_tok() + static_cast<size_t>(tok) * sst + st_b;
                        for (int k = 0; k < CONV_ST; ++k) st_t[k] = win[1 + k];
                    }
                }
            }
        }
    }
}

#ifndef INK_FTRP_HOST_ONLY

namespace detail {

template <class T>
inline T *gptr_cast(T *p) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p).get();
}

template <int SPERT>
inline void phase1_slot_fold(const float *g_ys, const int32_t *g_sloc, const float *g_escale,
                             const int32_t *g_ids, const float *g_wts, int E, int tiles, int mmax, int n_expert,
                             int t, int p, int c, int ln, const sycl::local_accessor<float, 1> &slot_buf) noexcept {
    static_assert(SPERT == 8 || SPERT == 4, "ink::ftrp: SPERT must be 8 or 4");
    const size_t seg_stride = ys_seg_stride(mmax, E);
    const bool has_escale = g_escale != nullptr;

    if constexpr (SPERT == 8) {
        const int s = t * NU + p;
        const int32_t loc = g_sloc[s];
        const float wv = g_wts[s];
        const int32_t id = has_escale ? g_ids[s] : 0;
        const int tl = decode_tile(loc);
        const int r = decode_row(loc);
        const bool ok = (loc >= 0) && (tl >= 0) && (tl < tiles) && (r >= 0) && (r < mmax) &&
                        (!has_escale || (id >= 0 && id < n_expert));
        const float ev = (has_escale && ok) ? g_escale[id] : 1.0f;

        if (c < E) {
            if (ok) {
                const size_t base = ys_base_offset(tl, r, mmax, E, c);
                float v[NSEG];
#pragma unroll
                for (int g = 0; g < NSEG; ++g) v[g] = g_ys[base + static_cast<size_t>(g) * seg_stride];
                float y = 0.0f;
#pragma unroll
                for (int g = 0; g < NSEG; ++g) y = y + v[g];
                if (has_escale) y = y * ev;
                y = y * wv;
                slot_buf[s * SG_SIZE + ln] = y;
            } else {
                slot_buf[s * SG_SIZE + ln] = 0.0f;
            }
        }
    } else {
        // SPERT == 4: 2 slots per SG16; issue all 10 loads before folding to overlap memory latency (10 GRFs).
        const int s0 = t * NU + (p * 2);
        const int s1 = s0 + 1;
        const int32_t loc0 = g_sloc[s0], loc1 = g_sloc[s1];
        const float wv0 = g_wts[s0], wv1 = g_wts[s1];
        const int32_t id0 = has_escale ? g_ids[s0] : 0;
        const int32_t id1 = has_escale ? g_ids[s1] : 0;
        const int tl0 = decode_tile(loc0), r0 = decode_row(loc0);
        const int tl1 = decode_tile(loc1), r1 = decode_row(loc1);
        const bool ok0 = (loc0 >= 0) && (tl0 >= 0) && (tl0 < tiles) && (r0 >= 0) && (r0 < mmax) &&
                         (!has_escale || (id0 >= 0 && id0 < n_expert));
        const bool ok1 = (loc1 >= 0) && (tl1 >= 0) && (tl1 < tiles) && (r1 >= 0) && (r1 < mmax) &&
                         (!has_escale || (id1 >= 0 && id1 < n_expert));
        const float ev0 = (has_escale && ok0) ? g_escale[id0] : 1.0f;
        const float ev1 = (has_escale && ok1) ? g_escale[id1] : 1.0f;

        if (c < E) {
            float v0[NSEG], v1[NSEG];
            if (ok0) {
                const size_t base0 = ys_base_offset(tl0, r0, mmax, E, c);
#pragma unroll
                for (int g = 0; g < NSEG; ++g) v0[g] = g_ys[base0 + static_cast<size_t>(g) * seg_stride];
            }
            if (ok1) {
                const size_t base1 = ys_base_offset(tl1, r1, mmax, E, c);
#pragma unroll
                for (int g = 0; g < NSEG; ++g) v1[g] = g_ys[base1 + static_cast<size_t>(g) * seg_stride];
            }
            if (ok0) {
                float y0 = 0.0f;
#pragma unroll
                for (int g = 0; g < NSEG; ++g) y0 = y0 + v0[g];
                if (has_escale) y0 = y0 * ev0;
                y0 = y0 * wv0;
                slot_buf[s0 * SG_SIZE + ln] = y0;
            } else {
                slot_buf[s0 * SG_SIZE + ln] = 0.0f;
            }
            if (ok1) {
                float y1 = 0.0f;
#pragma unroll
                for (int g = 0; g < NSEG; ++g) y1 = y1 + v1[g];
                if (has_escale) y1 = y1 * ev1;
                y1 = y1 * wv1;
                slot_buf[s1 * SG_SIZE + ln] = y1;
            } else {
                slot_buf[s1 * SG_SIZE + ln] = 0.0f;
            }
        }
    }
}

} // namespace detail

template <int SPERT>
struct FfnTailPar2BarK {
    static_assert(SPERT == 8 || SPERT == 4, "ink::ftrp::FfnTailPar2BarK: SPERT must be 8 or 4");

    const float *ys;
    const int32_t *sloc;
    const float *escale;
    const int32_t *ids;
    const float *wts;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    int ntok;
    int E;
    int tiles;
    int mmax;
    int n_expert;
    int off;
    size_t sst;
    float scale;
    sycl::local_accessor<float, 1> slot_buf;
    sycl::local_accessor<float, 1> comb;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int strip = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int c = strip * SG_SIZE + ln;
        const int t = sgi / SPERT;
        const int p = sgi % SPERT;

        const float *g_ys = detail::gptr_cast(ys);
        const int32_t *g_sloc = detail::gptr_cast(sloc);
        const float *g_escale = escale ? detail::gptr_cast(escale) : nullptr;
        const int32_t *g_ids = ids ? detail::gptr_cast(ids) : nullptr;
        const float *g_wts = detail::gptr_cast(wts);

        detail::phase1_slot_fold<SPERT>(g_ys, g_sloc, g_escale, g_ids, g_wts, E, tiles, mmax, n_expert, t, p, c, ln,
                                        slot_buf);

        it.barrier(sycl::access::fence_space::local_space);

        if (p == 0 && c < E) {
            const int sb = (t * NU) * SG_SIZE + ln;
            float sv[NU];
#pragma unroll
            for (int k = 0; k < NU; ++k) sv[k] = slot_buf[sb + k * SG_SIZE];
            float acc = sv[0];
#pragma unroll
            for (int k = 1; k < NU; ++k) acc = acc + sv[k];
            comb[t * SG_SIZE + ln] = acc;
        }

        it.barrier(sycl::access::fence_space::local_space);

        if (p != 0 || c >= E) return;

        const float *g_st_in = detail::gptr_cast(st_in);
        const float *g_cw = detail::gptr_cast(cw);
        const float *g_fi = detail::gptr_cast(fi);
        float *g_ffn_out = detail::gptr_cast(ffn_out);
        float *g_out = detail::gptr_cast(out);
        float *g_st_out = detail::gptr_cast(st_out);
        float *g_st_tok = st_tok ? detail::gptr_cast(st_tok) : nullptr;

        const size_t st_b = st_base_offset(off, c);
        float win[CONV_W];
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) {
            const int tt = t - 3 + i;
            win[i] = (tt >= 0) ? comb[tt * SG_SIZE + ln] : g_st_in[st_b + static_cast<size_t>(3 + tt)];
        }
        const size_t cw_b = cw_offset(c, 0);
        const float w0 = g_cw[cw_b + 0u];
        const float w1 = g_cw[cw_b + 1u];
        const float w2 = g_cw[cw_b + 2u];
        const float w3 = g_cw[cw_b + 3u];
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
        const float fiv = g_fi[idx];

        const float o = conv_out_4(win, w0, w1, w2, w3, scale);
        g_ffn_out[idx] = o;
        g_out[idx] = fiv + o;
        if (t == ntok - 1) {
            g_st_out[st_b + 0u] = win[1];
            g_st_out[st_b + 1u] = win[2];
            g_st_out[st_b + 2u] = win[3];
        } else if (g_st_tok != nullptr) {
            float *st_t = g_st_tok + static_cast<size_t>(t) * sst + st_b;
            st_t[0] = win[1];
            st_t[1] = win[2];
            st_t[2] = win[3];
        }
    }
};

template <int SPERT>
struct FfnTailPar1BarK {
    static_assert(SPERT == 8 || SPERT == 4, "ink::ftrp::FfnTailPar1BarK: SPERT must be 8 or 4");

    const float *ys;
    const int32_t *sloc;
    const float *escale;
    const int32_t *ids;
    const float *wts;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    int ntok;
    int E;
    int tiles;
    int mmax;
    int n_expert;
    int off;
    size_t sst;
    float scale;
    sycl::local_accessor<float, 1> slot_buf;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int strip = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int c = strip * SG_SIZE + ln;
        const int t = sgi / SPERT;
        const int p = sgi % SPERT;

        const float *g_ys = detail::gptr_cast(ys);
        const int32_t *g_sloc = detail::gptr_cast(sloc);
        const float *g_escale = escale ? detail::gptr_cast(escale) : nullptr;
        const int32_t *g_ids = ids ? detail::gptr_cast(ids) : nullptr;
        const float *g_wts = detail::gptr_cast(wts);

        detail::phase1_slot_fold<SPERT>(g_ys, g_sloc, g_escale, g_ids, g_wts, E, tiles, mmax, n_expert, t, p, c, ln,
                                        slot_buf);

        it.barrier(sycl::access::fence_space::local_space);

        if (sgi != 0 || c >= E) return;

        const float *g_st_in = detail::gptr_cast(st_in);
        const float *g_cw = detail::gptr_cast(cw);
        const float *g_fi = detail::gptr_cast(fi);
        float *g_ffn_out = detail::gptr_cast(ffn_out);
        float *g_out = detail::gptr_cast(out);
        float *g_st_out = detail::gptr_cast(st_out);
        float *g_st_tok = st_tok ? detail::gptr_cast(st_tok) : nullptr;

        const size_t st_b = st_base_offset(off, c);
        float win[CONV_W];
        win[0] = 0.0f;
        win[1] = g_st_in[st_b + 0u];
        win[2] = g_st_in[st_b + 1u];
        win[3] = g_st_in[st_b + 2u];

        const size_t cw_b = cw_offset(c, 0);
        const float w0 = g_cw[cw_b + 0u];
        const float w1 = g_cw[cw_b + 1u];
        const float w2 = g_cw[cw_b + 2u];
        const float w3 = g_cw[cw_b + 3u];

        for (int tok = 0; tok < ntok; ++tok) {
            win[0] = win[1];
            win[1] = win[2];
            win[2] = win[3];
            const int sb = (tok * NU) * SG_SIZE + ln;
            float sv[NU];
#pragma unroll
            for (int k = 0; k < NU; ++k) sv[k] = slot_buf[sb + k * SG_SIZE];
            const size_t idx = static_cast<size_t>(tok) * static_cast<size_t>(E) + static_cast<size_t>(c);
            const float fiv = g_fi[idx];
            float acc = sv[0];
#pragma unroll
            for (int k = 1; k < NU; ++k) acc = acc + sv[k];
            win[3] = acc;

            const float o = conv_out_4(win, w0, w1, w2, w3, scale);
            g_ffn_out[idx] = o;
            g_out[idx] = fiv + o;
            if (tok == ntok - 1) {
                g_st_out[st_b + 0u] = win[1];
                g_st_out[st_b + 1u] = win[2];
                g_st_out[st_b + 2u] = win[3];
            } else if (g_st_tok != nullptr) {
                float *st_t = g_st_tok + static_cast<size_t>(tok) * sst + st_b;
                st_t[0] = win[1];
                st_t[1] = win[2];
                st_t[2] = win[3];
            }
        }
    }
};

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &plan) {
    static_assert(arm_ok(A), "ink::ftrp::launch_arm: invalid arm");
    if (!plan.valid()) throw std::invalid_argument("ink::ftrp::launch_arm: invalid plan");
    if (plan.arm() != A) throw std::invalid_argument("ink::ftrp::launch_arm: plan arm mismatch");

    constexpr int SPERT = arm_spert(A);
    constexpr bool ONE_BAR = arm_one_bar(A);
    const size_t nstrip = strips(plan.E());
    const size_t wg_sz = static_cast<size_t>(arm_wg_size(A, plan.ntok()));
    const size_t slot_n = arm_slot_slm_floats(plan.ntok());

    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slot_buf(slot_n, h);
        if constexpr (!ONE_BAR) {
            sycl::local_accessor<float, 1> comb(arm_comb_slm_floats(plan.ntok()), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nstrip * wg_sz), sycl::range<1>(wg_sz)),
                FfnTailPar2BarK<SPERT>{
                    plan.ys(), plan.sloc(), plan.escale(), plan.ids(), plan.wts(), plan.st_in(), plan.st_out(),
                    plan.cw(), plan.fi(), plan.ffn_out(), plan.out(), plan.st_tok(), plan.ntok(), plan.E(),
                    plan.tiles(), plan.mmax(), plan.n_expert(), plan.off(), plan.sst(), plan.scale(), slot_buf, comb});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nstrip * wg_sz), sycl::range<1>(wg_sz)),
                FfnTailPar1BarK<SPERT>{
                    plan.ys(), plan.sloc(), plan.escale(), plan.ids(), plan.wts(), plan.st_in(), plan.st_out(),
                    plan.cw(), plan.fi(), plan.ffn_out(), plan.out(), plan.st_tok(), plan.ntok(), plan.E(),
                    plan.tiles(), plan.mmax(), plan.n_expert(), plan.off(), plan.sst(), plan.scale(), slot_buf});
        }
    });
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::ftrp::launch: invalid plan");
    switch (plan.arm()) {
    case Arm::WG8_2BAR: return launch_arm<Arm::WG8_2BAR>(q, plan);
    case Arm::WG8_1BAR: return launch_arm<Arm::WG8_1BAR>(q, plan);
    case Arm::WG4_2BAR: return launch_arm<Arm::WG4_2BAR>(q, plan);
    case Arm::WG4_1BAR: return launch_arm<Arm::WG4_1BAR>(q, plan);
    }
    throw std::invalid_argument("ink::ftrp::launch: unknown arm");
}

#endif // INK_FTRP_HOST_ONLY

} // namespace ink::ftrp
