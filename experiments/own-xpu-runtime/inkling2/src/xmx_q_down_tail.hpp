#pragma once
// xmx_q_down_tail.hpp: Round 17 Bonus — 4-layer XQ (physical layers 20-23: Q5_0 / IQ4_NL) 1-token fused
// moe_down (xqd::full1<1, 5>) + ffn_tail (fz::ffn_tail) inside one work-group with SLM-only local_space barriers.
//
// Replaces the last 4 separate ffn_tail launches per plain decode step (physical layers 20, 21, 22, 23):
//   - Incumbent: xqd::full1<1, 5> (8 tiles x 36 WGs x 4 SG16s = 1,152 SG16s -> global yk[8][E])
//              + fz::ffn_tail (ntok = 1, nu = 8, mr = nullptr, st_tok = nullptr, no YSeg)
//   - Fused:     XqDownTailK<F> (E/16 = 144 WGs x 8 SG16s = 1,152 SG16s, grf_size<128>, 0 extra VRAM)
//                WG b owns output strip [16*b, 16*b + 16); SG k (0..7) computes expert slot k (e = ids[k],
//                Hp row k) via the exact xqd::XFullQD<F, 1, 5, 2> K-loop (including explicit sycl::fma on
//                gs = sycl::fma(s, c, gs) even in -DINK_NO_FMA), writes tot to SLM handoff[k][ln] (512 B),
//                executes ONE SLM-only local_space barrier, and SG 0 executes exact fz::combine + fz::conv_out +
//                residual add + fz::conv_save across the strip's 16 channels.
//
// SLM budget per work-group (128 work-items = 8 SG16s):
//   - F_Q5_0:   512 B handoff (float[8][16]) + 4,096 B code-pair LUT (uint32_t[1024]) = 4,608 B
//   - F_IQ4_NL: 512 B handoff (float[8][16]) + 1,024 B code-pair LUT (uint32_t[256])  = 1,536 B
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA builds, 0 differing uint32_t words):
//   - Down product: exact xqd::XFullQD<F, 1, 5, 2> operand delivery (us4 look-ahead A reads, 8-word B pack from
//     shared SLM LUT, 6 DPAS in chain_index(h, q) = 3*h + q order per 32-input block), explicit sycl::fma(s, c, gs)
//     even under -DINK_NO_FMA, and exact 8-block fold ((b & 7) == 7 || b == nb - 1).
//   - Tail epilogue: exact fz::combine (ascending k = 0..7, optional escale[ids[k]] * wts[k], acc = k==0 ? v : acc + v),
//     exact fz::conv_out (4-tap causal conv via ink::mac respecting -DINK_NO_FMA, then (win[3] + s) * scale),
//     exact residual l_out = fi + o, and exact fz::conv_save(st_out, off, c, win).
//   - Eligibility (enforced by immutable Plan::make before q.submit, matching dt::DownTail):
//     ntok == 1, n_used == 8, conv_w == 4, mr == nullptr, st_tok == nullptr, n_expert in [1, 128],
//     fmt in {F_Q5_0, F_IQ4_NL}, E > 0 && E % 16 == 0, nff > 0 && nff % 64 == 0, explicit capacities,
//     alignments (W/estride 8 B, Hp/hpp 16 B, float/i32 4 B), overflow-safe address bounds, and zero overlaps.
//
// Host-only mode: callers may define INK_XQDT_HOST_ONLY before including this header.
// Zero macros are defined by this header.

#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef INK_XQDT_HOST_ONLY
#include "fused.hpp"
#include "xmx_q_direct.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::xqdt {

inline constexpr int F_Q5_0 = 0;         // matches ink::xq::F_Q5_0
inline constexpr int F_IQ4_NL = 1;       // matches ink::xq::F_IQ4_NL
inline constexpr int NU = 8;             // routed expert slots for 1 token (K == 8)
inline constexpr int STRIP = 16;         // output channels per work-group (one SG16)
inline constexpr int SG_SIZE = 16;       // Intel Xe2 sub-group width
inline constexpr int WG_SG = NU;         // 8 SG16s per work-group
inline constexpr int WG_ITEMS = WG_SG * SG_SIZE; // 128 work-items per work-group
inline constexpr int PB = 2;             // blocks of 32 inputs per pass (64 inputs), matching xqd::full1<1, 5>
inline constexpr int CONV_W = 4;         // causal shortconv tap count (3 history words + 1 current)
inline constexpr int GRF = 128;          // register mode targeting 0 spills
inline constexpr int NEXP_MAX = 128;     // Inkling-2 max experts
inline constexpr int MODEL_E = 2304;     // Inkling-2-Mini embedding dimension
inline constexpr int MODEL_NFF = 1152;   // Inkling-2-Mini expert intermediate dimension
inline constexpr size_t ALIGN_W = 8;     // xq::fetch<F> uses 8-byte vec<uint32_t, 2> loads
inline constexpr size_t ALIGN_HP = 16;   // xqd::load_a4 us4 block reads require 16-byte alignment
inline constexpr size_t ALIGN_F32 = 4;   // float / int32_t alignment

// ---- pure format, geometry, SLM, and schedule helpers (shared by host tests and device kernels) ----------------

constexpr bool fmt_ok(int fmt) noexcept { return fmt == F_Q5_0 || fmt == F_IQ4_NL; }
constexpr bool has_hb(int fmt) noexcept { return fmt == F_Q5_0; }
constexpr int unit_bytes(int fmt) noexcept { return fmt == F_Q5_0 ? 352 : (fmt == F_IQ4_NL ? 288 : 0); }
constexpr int lut_entries(int fmt) noexcept { return fmt == F_Q5_0 ? 1024 : (fmt == F_IQ4_NL ? 256 : 0); }
constexpr size_t rb16_bytes(int fmt, int cols) noexcept {
    return (fmt_ok(fmt) && cols > 0 && (cols % 32) == 0) ? (size_t)(cols / 32) * (size_t)unit_bytes(fmt) : 0;
}
constexpr size_t handoff_floats() noexcept { return (size_t)NU * (size_t)STRIP; } // 128 floats = 512 B
constexpr size_t handoff_bytes() noexcept { return handoff_floats() * sizeof(float); }
constexpr size_t lut_bytes(int fmt) noexcept { return (size_t)lut_entries(fmt) * sizeof(uint32_t); }
constexpr size_t slm_bytes(int fmt) noexcept { return fmt_ok(fmt) ? handoff_bytes() + lut_bytes(fmt) : 0; }

constexpr int groups(int E) noexcept { return E / STRIP; }
constexpr int channel_of(int wg, int ln) noexcept { return wg * STRIP + ln; }
constexpr int handoff_index(int slot, int ln) noexcept { return slot * STRIP + ln; }
constexpr size_t st_index(int off, int c, int i) noexcept { return (size_t)(off + c) * 3 + (size_t)i; }
constexpr size_t wblock_off(int fmt, int e, size_t estride, int blk, int cols) noexcept {
    return (size_t)e * estride + (size_t)blk * rb16_bytes(fmt, cols);
}

// Schedule helpers mirroring ink::xqd (host-safe without requiring xmx_q_direct.hpp in host-only mode)
constexpr int chain_q(int i) noexcept { return i % 3; }
constexpr int chain_index(int h, int q) noexcept { return 3 * h + q; }
constexpr size_t a4_off(int b0, int q, size_t pp) noexcept { return (size_t)q * pp + (size_t)b0 * 32; }
constexpr int a4_elem(int i, int h) noexcept { return 2 * i + h; }
constexpr bool fold_after(int b, int nb) noexcept { return (b & 7) == 7 || b == nb - 1; }
inline bool a4_ok(const void *P, size_t pp, int cols) noexcept {
    return P != nullptr && (reinterpret_cast<std::uintptr_t>(P) & (ALIGN_HP - 1)) == 0 && (pp % 8) == 0 &&
           cols > 0 && (cols % 64) == 0;
}

// ---- host/device scalar helpers for exactness oracle -----------------------------------------------------------

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_XQDT_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

struct TailOut {
    float ffn;
    float out;
    float h[3];
};

// Exact host reference for fz::combine (nu == 8, t == 0, ascending slot order 0..7)
inline float combine_ref(const float y[NU], const float *es_slot, const float w[NU]) noexcept {
    float acc = 0.0f;
    for (int k = 0; k < NU; ++k) {
        float v = y[k];
        if (es_slot != nullptr) v = v * es_slot[k];
        v = v * w[k];
        acc = (k == 0) ? v : (acc + v);
    }
    return acc;
}

// Exact host reference for fz::conv_out (4-tap causal conv, no dynamic taps)
template <class MacFn>
inline float conv_out_ref(const float win[CONV_W], const float cw4[CONV_W], float scale, MacFn &&mac_fn) noexcept {
    float s = 0.0f;
    for (int i = 0; i < CONV_W; ++i) s = mac_fn(s, win[i], cw4[i]);
    return (win[3] + s) * scale;
}

template <class MacFn>
inline TailOut tail_channel_ref(const float y[NU], const float *es_slot, const float w[NU],
                                const float st3[3], const float cw4[CONV_W], float scale, float fi,
                                MacFn &&mac_fn) noexcept {
    const float win[CONV_W] = {st3[0], st3[1], st3[2], combine_ref(y, es_slot, w)};
    const float o = conv_out_ref(win, cw4, scale, mac_fn);
    return TailOut{o, fi + o, {win[1], win[2], win[3]}};
}

// ---- overflow-safe bounds & overlap validation -----------------------------------------------------------------

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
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

} // namespace detail

// Explicit-capacity plan input: all capacities default to 0 (never silently valid).
// Eligibility matches dt::DownTail (ntok == 1, n_used == 8, conv_w == 4, mr == nullptr, st_tok == nullptr).
struct PlanInput {
    int fmt = -1;                  // F_Q5_0 or F_IQ4_NL
    int ntok = 0;                  // must be 1
    int n_used = 0;                // must be 8 (NU)
    int n_expert = 0;              // must be in [1, NEXP_MAX]
    int E = 0;                     // output channels: > 0, multiple of 16 (2304 on Inkling-2-Mini)
    int nff = 0;                   // input channels:  > 0, multiple of 64 (1152 on Inkling-2-Mini)
    int conv_w = 0;                // must be 4 (CONV_W)
    int off = 0;                   // convolution state channel offset (>= 0)

    const uint8_t *W = nullptr;    // XQ-layout down experts [n_expert][estride]
    size_t estride = 0;            // byte stride per expert (>= (E/16)*rb16(nff), multiple of 8)
    size_t w_bytes = 0;            // explicit capacity of W in bytes

    const int32_t *ids = nullptr;  // routed expert ids [8]
    size_t ids_elems = 0;

    const uint16_t *Hp = nullptr;  // 3 bf16 input parts, part stride hpp (16-byte aligned)
    size_t hpp = 0;                // part stride in uint16_t elements (>= 8*nff, multiple of 8)
    size_t hp_elems = 0;           // explicit capacity of Hp in uint16_t elements (>= 3*hpp)

    const float *escale = nullptr; // optional per-expert scale [n_expert] (may be nullptr)
    size_t escale_elems = 0;       // required >= n_expert when escale != nullptr

    const float *wts = nullptr;    // routing weights [8]
    size_t wts_elems = 0;

    const float *st_in = nullptr;  // convolution input state [(off + E) * 3]
    size_t st_in_elems = 0;

    float *st_out = nullptr;       // convolution output state [(off + E) * 3]
    size_t st_out_elems = 0;

    const float *cw = nullptr;     // post-FFN conv weights [4 * E]
    size_t cw_elems = 0;

    float scale = 0.0f;            // fz::conv_scale(false)

    float *ffn_out = nullptr;      // FFN output [E]
    size_t ffn_out_elems = 0;

    const float *fi = nullptr;     // residual input [E]
    size_t fi_elems = 0;

    float *out = nullptr;          // layer output l_out = fi + ffn_out [E]
    size_t out_elems = 0;

    // Eligibility guard fields (matching dt::DownTail: single-sequence 1-token plain decode only).
    const void *mr = nullptr;      // must be nullptr (no multi-sequence SeqRow)
    float *st_tok = nullptr;       // must be nullptr (for ntok == 1, ffn_tail writes st_out only; keep_states ineligible)
    size_t sst = 0;
};

// Immutable validated launch plan: constructible ONLY via Plan::make(PlanInput).
class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static bool validate(const PlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (!fmt_ok(in.fmt)) return fail("fmt must be F_Q5_0 or F_IQ4_NL");
        if (in.ntok != 1) return fail("ntok must be 1");
        if (in.n_used != NU) return fail("n_used must be 8");
        if (in.conv_w != CONV_W) return fail("conv_w must be 4");
        if (in.mr != nullptr) return fail("mr must be nullptr (multi-sequence ineligible)");
        if (in.st_tok != nullptr) return fail("st_tok must be nullptr (keep_states ineligible)");
        if (in.n_expert < 1 || in.n_expert > NEXP_MAX) return fail("n_expert out of [1, 128]");
        if (in.E <= 0 || (in.E % STRIP) != 0) return fail("E must be positive multiple of 16");
        if (in.nff <= 0 || (in.nff % 64) != 0) return fail("nff must be positive multiple of 64");
        if (in.off < 0 || in.off > INT_MAX - in.E) return fail("off out of range");

        const size_t nwg = (size_t)groups(in.E);
        size_t total_wi = 0;
        if (!detail::mul_ok(nwg, (size_t)WG_ITEMS, total_wi) || total_wi > (size_t)INT_MAX) {
            return fail("grid work-items overflow INT_MAX");
        }

        if (!in.W || !in.ids || !in.Hp || !in.wts || !in.st_in || !in.st_out || !in.cw ||
            !in.ffn_out || !in.fi || !in.out) {
            return fail("required pointer is null");
        }

        if (!detail::aligned_ok(in.W, ALIGN_W) || (in.estride % ALIGN_W) != 0) {
            return fail("W and estride must be 8-byte aligned");
        }
        if (!a4_ok(in.Hp, in.hpp, in.nff)) {
            return fail("Hp / hpp / nff failed us4 16-byte block-read alignment check");
        }
        if (!detail::aligned_ok(in.ids, ALIGN_F32) || !detail::aligned_ok(in.wts, ALIGN_F32) ||
            !detail::aligned_ok(in.st_in, ALIGN_F32) || !detail::aligned_ok(in.st_out, ALIGN_F32) ||
            !detail::aligned_ok(in.cw, ALIGN_F32) || !detail::aligned_ok(in.ffn_out, ALIGN_F32) ||
            !detail::aligned_ok(in.fi, ALIGN_F32) || !detail::aligned_ok(in.out, ALIGN_F32)) {
            return fail("float/int32 buffer misaligned (need 4-byte alignment)");
        }
        if (in.escale != nullptr && !detail::aligned_ok(in.escale, ALIGN_F32)) {
            return fail("escale misaligned (need 4-byte alignment)");
        }

        // Strides, extents, and explicit capacities (all overflow-checked).
        const size_t r16 = rb16_bytes(in.fmt, in.nff);
        size_t min_estride = 0, w_need_bytes = 0;
        if (!detail::mul_ok(nwg, r16, min_estride)) return fail("min_estride overflow");
        if (in.estride < min_estride) return fail("estride smaller than (E/16)*rb16(nff)");
        if (!detail::mul_ok((size_t)in.n_expert, in.estride, w_need_bytes)) return fail("W total byte size overflow");
        if (in.w_bytes < w_need_bytes) return fail("w_bytes capacity smaller than n_expert * estride");

        size_t min_hpp = 0, hp_need_elems = 0, hp_need_bytes = 0;
        if (!detail::mul_ok((size_t)NU, (size_t)in.nff, min_hpp)) return fail("min_hpp overflow");
        if (in.hpp < min_hpp) return fail("hpp smaller than 8 * nff");
        if (!detail::mul_ok((size_t)3, in.hpp, hp_need_elems) ||
            !detail::mul_ok(hp_need_elems, sizeof(uint16_t), hp_need_bytes)) {
            return fail("Hp byte size overflow");
        }
        if (in.hp_elems < hp_need_elems) return fail("hp_elems capacity smaller than 3 * hpp");

        if (in.ids_elems < (size_t)NU) return fail("ids_elems capacity < 8");
        if (in.wts_elems < (size_t)NU) return fail("wts_elems capacity < 8");

        const size_t Eu = (size_t)in.E;
        const size_t st_total_ch = (size_t)in.off + Eu;
        size_t st_need_elems = 0, st_need_bytes = 0;
        size_t st_in_cap_bytes = 0, st_out_cap_bytes = 0;
        size_t cw_need_elems = 0, cw_cap_bytes = 0, f_bytes = 0;
        size_t ffn_cap_bytes = 0, out_cap_bytes = 0, fi_cap_bytes = 0;
        size_t ids_cap_bytes = 0, wts_cap_bytes = 0, hp_cap_bytes = 0;
        if (!detail::mul_ok(st_total_ch, (size_t)3, st_need_elems) ||
            !detail::mul_ok(st_need_elems, sizeof(float), st_need_bytes) ||
            !detail::mul_ok(in.st_in_elems, sizeof(float), st_in_cap_bytes) ||
            !detail::mul_ok(in.st_out_elems, sizeof(float), st_out_cap_bytes) ||
            !detail::mul_ok(Eu, (size_t)CONV_W, cw_need_elems) ||
            !detail::mul_ok(in.cw_elems, sizeof(float), cw_cap_bytes) ||
            !detail::mul_ok(Eu, sizeof(float), f_bytes) ||
            !detail::mul_ok(in.ffn_out_elems, sizeof(float), ffn_cap_bytes) ||
            !detail::mul_ok(in.out_elems, sizeof(float), out_cap_bytes) ||
            !detail::mul_ok(in.fi_elems, sizeof(float), fi_cap_bytes) ||
            !detail::mul_ok(in.ids_elems, sizeof(int32_t), ids_cap_bytes) ||
            !detail::mul_ok(in.wts_elems, sizeof(float), wts_cap_bytes) ||
            !detail::mul_ok(in.hp_elems, sizeof(uint16_t), hp_cap_bytes)) {
            return fail("tail buffer byte size overflow");
        }
        if (in.st_in_elems < st_need_elems) return fail("st_in_elems capacity < 3 * (off + E)");
        if (in.st_out_elems < st_need_elems) return fail("st_out_elems capacity < 3 * (off + E)");
        if (in.cw_elems < cw_need_elems) return fail("cw_elems capacity < 4 * E");
        if (in.fi_elems < Eu) return fail("fi_elems capacity < E");
        if (in.ffn_out_elems < Eu) return fail("ffn_out_elems capacity < E");
        if (in.out_elems < Eu) return fail("out_elems capacity < E");

        size_t es_cap_bytes = 0;
        if (in.escale != nullptr) {
            if (in.escale_elems < (size_t)in.n_expert) return fail("escale_elems capacity < n_expert");
            if (!detail::mul_ok(in.escale_elems, sizeof(float), es_cap_bytes)) return fail("escale byte size overflow");
        }

        // Address-space wrap / overflow checks on every buffer's full declared capacity span.
        if (!detail::range_ok(in.W, in.w_bytes) ||
            !detail::range_ok(in.Hp, hp_cap_bytes) ||
            !detail::range_ok(in.ids, ids_cap_bytes) ||
            !detail::range_ok(in.wts, wts_cap_bytes) ||
            !detail::range_ok(in.st_in, st_in_cap_bytes) ||
            !detail::range_ok(in.st_out, st_out_cap_bytes) ||
            !detail::range_ok(in.cw, cw_cap_bytes) ||
            !detail::range_ok(in.fi, fi_cap_bytes) ||
            !detail::range_ok(in.ffn_out, ffn_cap_bytes) ||
            !detail::range_ok(in.out, out_cap_bytes) ||
            (in.escale != nullptr && !detail::range_ok(in.escale, es_cap_bytes))) {
            return fail("buffer address range wraps address space");
        }

        // Overlap checks against FULL capacity spans (including st_out's prefix [0, 3*off) so out == st_out
        // can never clobber earlier convolution states, and full st_in / W / Hp spans).
        const void *wr[3] = {in.ffn_out, in.out, in.st_out};
        const size_t wn[3] = {ffn_cap_bytes, out_cap_bytes, st_out_cap_bytes};
        const void *rd[7] = {in.st_in, in.fi, in.cw, in.wts, in.ids, in.Hp, in.W};
        const size_t rn[7] = {st_in_cap_bytes, fi_cap_bytes, cw_cap_bytes, wts_cap_bytes, ids_cap_bytes, hp_cap_bytes, in.w_bytes};

        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                if (detail::ranges_overlap(wr[i], wn[i], wr[j], wn[j])) {
                    return fail("written output buffers overlap");
                }
            }
            for (int j = 0; j < 7; ++j) {
                if (detail::ranges_overlap(wr[i], wn[i], rd[j], rn[j])) {
                    return fail("written output buffer overlaps read input buffer");
                }
            }
            if (in.escale != nullptr && detail::ranges_overlap(wr[i], wn[i], in.escale, es_cap_bytes)) {
                return fail("written output buffer overlaps escale");
            }
        }

        if (why) *why = nullptr;
        return true;
    }

    static bool eligible(const PlanInput &in) noexcept { return validate(in, nullptr); }

    static Plan make(const PlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::xqdt::Plan: ") + (why ? why : "invalid input"));
        }
        return Plan(in);
    }

    int fmt() const noexcept { return fmt_; }
    int E() const noexcept { return E_; }
    int nff() const noexcept { return nff_; }
    int n_expert() const noexcept { return n_expert_; }
    int off() const noexcept { return off_; }
    int nwg() const noexcept { return groups(E_); }
    size_t estride() const noexcept { return estride_; }
    size_t hpp() const noexcept { return hpp_; }
    size_t slm() const noexcept { return slm_bytes(fmt_); }
    float scale() const noexcept { return scale_; }

    const uint8_t *W() const noexcept { return W_; }
    const int32_t *ids() const noexcept { return ids_; }
    const uint16_t *Hp() const noexcept { return Hp_; }
    const float *escale() const noexcept { return escale_; }
    const float *wts() const noexcept { return wts_; }
    const float *st_in() const noexcept { return st_in_; }
    float *st_out() const noexcept { return st_out_; }
    const float *cw() const noexcept { return cw_; }
    float *ffn_out() const noexcept { return ffn_out_; }
    const float *fi() const noexcept { return fi_; }
    float *out() const noexcept { return out_; }

private:
    explicit Plan(const PlanInput &in) noexcept
        : fmt_(in.fmt),
          E_(in.E),
          nff_(in.nff),
          n_expert_(in.n_expert),
          off_(in.off),
          estride_(in.estride),
          hpp_(in.hpp),
          scale_(in.scale),
          W_(in.W),
          ids_(in.ids),
          Hp_(in.Hp),
          escale_(in.escale),
          wts_(in.wts),
          st_in_(in.st_in),
          st_out_(in.st_out),
          cw_(in.cw),
          ffn_out_(in.ffn_out),
          fi_(in.fi),
          out_(in.out) {}

    int fmt_;
    int E_;
    int nff_;
    int n_expert_;
    int off_;
    size_t estride_;
    size_t hpp_;
    float scale_;
    const uint8_t *W_;
    const int32_t *ids_;
    const uint16_t *Hp_;
    const float *escale_;
    const float *wts_;
    const float *st_in_;
    float *st_out_;
    const float *cw_;
    float *ffn_out_;
    const float *fi_;
    float *out_;
};

#ifndef INK_XQDT_HOST_ONLY

static_assert(F_Q5_0 == xq::F_Q5_0 && F_IQ4_NL == xq::F_IQ4_NL, "xqdt: format enum mismatch with xmx_q.hpp");
static_assert(unit_bytes(F_Q5_0) == xq::Lay<xq::F_Q5_0>::UB && unit_bytes(F_IQ4_NL) == xq::Lay<xq::F_IQ4_NL>::UB,
              "xqdt: unit_bytes mismatch with xmx_q.hpp");
static_assert(lut_entries(F_Q5_0) == xq::Lut<xq::F_Q5_0>::N && lut_entries(F_IQ4_NL) == xq::Lut<xq::F_IQ4_NL>::N,
              "xqdt: lut_entries mismatch with xmx_q.hpp");
static_assert(STRIP == SG && SG_SIZE == SG, "xqdt: strip width must equal SG (16)");

template <int F>
struct XqDownTailK {
    static_assert(F == xq::F_Q5_0 || F == xq::F_IQ4_NL, "xqdt::XqDownTailK: F must be F_Q5_0 or F_IQ4_NL");
    using LF = xq::Lay<F>;
    static_assert(!LF::KQ && !LF::GD, "xqdt::XqDownTailK: down formats have no min or group data");

    const uint8_t *W;
    size_t estride;
    int nff;
    int n_expert;
    const int32_t *ids;
    const uint16_t *Hp;
    size_t hpp;
    const float *escale;
    const float *wts;
    const float *st_in;
    float *st_out;
    int off;
    const float *cw;
    float scale;
    float *ffn_out;
    const float *fi;
    float *out;
    sycl::local_accessor<float, 1> handoff; // [8][16] = 128 floats = 512 B
    sycl::local_accessor<uint32_t, 1> lt;   // Lut<F>::N u32s: 4096 B (Q5_0) or 1024 B (IQ4_NL)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int k = (int)sg.get_group_linear_id();  // expert slot 0..7
        const int ln = (int)sg.get_local_linear_id(); // channel lane 0..15
        const int b = (int)it.get_group(0);           // output strip 0..(E/16 - 1)

        // 1. Cooperatively populate the code-pair LUT in SLM, then SLM-only barrier.
        {
            const int lid = (int)it.get_local_linear_id();
            for (int i = lid; i < xq::Lut<F>::N; i += WG_ITEMS) lt[i] = xq::lut_pair<F>(i);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 2. Exact xqd::XFullQD<F, 1, 5, 2>::body for expert slot k, strip b, input row k.
        //    Runtime bounds guard on e = ids[k] (sub-group uniform): out-of-range router IDs
        //    never OOB-read W and cleanly contribute +0.0f while remaining convergent at the barrier.
        const int e = ids[k];
        float tot = 0.0f;
        if (e >= 0 && e < n_expert) {
            const uint8_t *w = W + (size_t)e * estride + (size_t)b * LF::rb16(nff);
            const uint16_t *pa = Hp + (size_t)k * (size_t)nff;
            const int nb = nff / 32;

            xq::QRaw r[PB];
#pragma unroll
            for (int i = 0; i < PB; ++i) r[i] = xq::fetch<F>(w + LF::unit(i), nullptr, ln);

            float gs = 0.0f;
            xqd::A4 an[3];
#pragma unroll
            for (int q = 0; q < 3; ++q) an[q] = xqd::load_a4(sg, pa + xqd::a4_off(0, q, hpp));

            for (int b0 = 0; b0 < nb; b0 += PB) {
                xqd::A4 au[3];
#pragma unroll
                for (int q = 0; q < 3; ++q) au[q] = an[q];

                xq::QRaw n[PB];
#pragma unroll
                for (int i = 0; i < PB; ++i) {
                    const int bn = sycl::min(b0 + PB + i, nb - 1);
                    n[i] = xq::fetch<F>(w + LF::unit(bn), nullptr, ln);
                }
                const int b1 = sycl::min(b0 + PB, nb - PB);
#pragma unroll
                for (int q = 0; q < 3; ++q) an[q] = xqd::load_a4(sg, pa + xqd::a4_off(b1, q, hpp));

#pragma unroll
                for (int i = 0; i < PB; ++i) {
                    const int bi = b0 + i;
                    float s, nm;
                    xq::scale<F>(r[i], s, nm);
                    float c = 0.0f;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const nvd_int8 bw = xqd::b_words<F>(r[i], h, &lt[0]);
                        short a[3];
#pragma unroll
                        for (int q = 0; q < 3; ++q) a[q] = (short)au[q].e[xqd::a4_elem(i, h)];
#pragma unroll
                        for (int q = 0; q < 3; ++q) c = nvd::dpas1(a[xqd::chain_q(xqd::chain_index(h, q))], bw, c);
                    }
                    // Explicit sycl::fma even under -DINK_NO_FMA: exact parity with xqd::XFullQD::body & xq::XFullQ::body.
                    gs = sycl::fma(s, c, gs);
                    if (xqd::fold_after(bi, nb)) {
                        tot = tot + gs;
                        gs = 0.0f;
                    }
                }
#pragma unroll
                for (int i = 0; i < PB; ++i) r[i] = n[i];
            }
        }

        // 3. Publish slot result to SLM handoff[k][ln]; pre-issue SG 0's read-only tail loads before barrier.
        handoff[(size_t)handoff_index(k, ln)] = tot;
        const int c = channel_of(b, ln);
        float win[CONV_W] = {0.0f, 0.0f, 0.0f, 0.0f};
        float fi_v = 0.0f;
        if (k == 0) {
#pragma unroll
            for (int i = 0; i < 3; ++i) win[i] = st_in[st_index(off, c, i)];
            fi_v = fi[c];
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (k != 0) return;

        // 4. SG 0 executes exact fz::ffn_tail epilogue across the strip's 16 channels, with runtime bounds
        //    guard on ids[0..7] before indexing escale[ids[j]] (op-for-op identical to fz::combine when valid).
        float yv[NU], wv[NU], ev[NU];
        int iv[NU];
#pragma unroll
        for (int j = 0; j < NU; ++j) {
            yv[j] = handoff[(size_t)handoff_index(j, ln)];
            wv[j] = wts[j];
            iv[j] = ids[j];
        }
#pragma unroll
        for (int j = 0; j < NU; ++j) {
            const bool id_ok = (iv[j] >= 0 && iv[j] < n_expert);
            ev[j] = (escale != nullptr && id_ok) ? escale[iv[j]] : 0.0f;
        }
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < NU; ++j) {
            float v = yv[j];
            if (escale != nullptr) v = v * ev[j];
            v = v * wv[j];
            acc = (j == 0) ? v : (acc + v);
        }
        win[3] = acc;
        const float o = fz::conv_out(win, cw, c, nullptr, scale);
        ffn_out[c] = o;
        out[c] = fi_v + o;
        fz::conv_save(st_out, off, c, win);
    }
};

template <int F>
inline sycl::event launch_t(sycl::queue &q, const Plan &p) {
    static_assert(F == xq::F_Q5_0 || F == xq::F_IQ4_NL, "xqdt::launch_t: F must be F_Q5_0 or F_IQ4_NL");
    if (p.fmt() != F) throw std::invalid_argument("ink::xqdt::launch_t: plan format mismatch");
    const size_t nwg = (size_t)p.nwg();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> handoff(handoff_floats(), h);
        sycl::local_accessor<uint32_t, 1> lt(xq::Lut<F>::N, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * (size_t)WG_ITEMS), sycl::range<1>((size_t)WG_ITEMS)),
            XqDownTailK<F>{p.W(), p.estride(), p.nff(), p.n_expert(), p.ids(), p.Hp(), p.hpp(), p.escale(), p.wts(),
                           p.st_in(), p.st_out(), p.off(), p.cw(), p.scale(), p.ffn_out(), p.fi(), p.out(),
                           handoff, lt});
    });
}

inline sycl::event launch(sycl::queue &q, const Plan &p) {
    if (p.fmt() == F_Q5_0) return launch_t<xq::F_Q5_0>(q, p);
    if (p.fmt() == F_IQ4_NL) return launch_t<xq::F_IQ4_NL>(q, p);
    throw std::invalid_argument("ink::xqdt::launch: unsupported format");
}

#endif // INK_XQDT_HOST_ONLY

} // namespace ink::xqdt
