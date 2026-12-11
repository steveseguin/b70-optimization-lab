#pragma once
// ffn_tail_fast_m68_wide.hpp: Mega-Win #60 Track D Lever #3 (ink::ftfw)
//
// Two zero-spill, grf_size<128>, gptr(), 0-extra-VRAM, 0-ULP FFN tail kernels replacing high-indirection fallbacks:
//   1. FfnTailWideK<HAS_ESCALE, TW> (Wide W=9..32 mrows, flat y, nu=8; replaces RoundedRangeKernel ind=120):
//        - Explicit nd_range<2> (144 channel strips x ceil(ntok/TW) token groups, TW in {4, 8}, WG = TW x 16).
//        - Cooperative coalesced cw[c0..c0+15][4] load into bank-conflict-free stride-5 SLM (80 floats = 320 B,
//          1 WG barrier overlapped behind y + st_in loads), cutting cw traffic TWx.
//        - Per-SG coalesced 3x16 st_in & st_out via 48-float (192 B) per-SG SLM tiles + subgroup barrier
//          (gcd(3, 32) = 1 -> zero SLM bank conflicts), cutting conv-state memory transactions 3x.
//   2. FfnTailReuseFastK<HAS_ESCALE, IS_YSEG> (1x DF2 M=2..8, targeted at M=6..8; replaces fz::ffn_tail_reuse ind=59):
//        - Explicit nd_range<1> (144 WGs x ntok SG16s, 1 WG barrier, grf_size<128>, gptr()).
//        - For IS_YSEG=true (nseg=5, nu=8): streams 2 expert slots (10 floats) at a time instead of float v[8][5]
//          (40 floats), preserving exact k=0..7, g=0..4 FP32 order and signed-zero semantics.
//        - Shares coalesced cw (320 B) and coalesced st_in (192 B) across all ntok SGs behind the single existing
//          comb WG barrier; SG-coalesces st_out / st_tok writes via per-SG 192 B SLM tiles + subgroup barrier.
//
// Host-only mode: define INK_FTFW_HOST_ONLY before including this header (and #undef it immediately after).
// Zero #define directives exist in this header.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INK_FTFW_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::ftfw {

inline constexpr int SG_SIZE = 16;
inline constexpr int NU = 8;
inline constexpr int NSEG = 5;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int MOE_TILE_MAX = 16;
inline constexpr int WIDE_NTOK_MIN = 1;
inline constexpr int WIDE_NTOK_MAX = 64;
inline constexpr int REUSE_NTOK_MIN = 2;
inline constexpr int REUSE_NTOK_MAX = 8;

// SLM layout constants (bank-conflict-free: gcd(5, 32) = 1 for cw, gcd(3, 32) = 1 for conv state).
inline constexpr int CW_SLM_STRIDE = 5;
inline constexpr int CW_SLM_FLOATS = SG_SIZE * CW_SLM_STRIDE; // 80 floats used
inline constexpr int CW_SLM_PAD = 96;                         // 384 B (3 x 32-bank aligned)
inline constexpr int ST_SG_FLOATS = SG_SIZE * CONV_ST;        // 48 floats = 192 B per SG

// FfnTailWideK SLM partition: [0..95] cw_slm, [96..96 + TW*48 - 1] st_slm.
inline constexpr int WIDE_ST_SLM_OFF = CW_SLM_PAD;
constexpr size_t wide_slm_floats(int tw) noexcept {
    return static_cast<size_t>(WIDE_ST_SLM_OFF + tw * ST_SG_FLOATS);
}

// FfnTailReuseFastK SLM partition:
//   [0..95]                        cw_slm (80 floats used, padded to 96)
//   [96..143]                      st_in_slm (48 floats)
//   [144..144 + ntok*16 - 1]       comb_slm (ntok * 16 floats)
//   [144 + ntok*16..144 + ntok*64] st_out_slm (ntok * 48 floats)
inline constexpr int REUSE_ST_IN_OFF = CW_SLM_PAD;                   // 96
inline constexpr int REUSE_COMB_OFF = REUSE_ST_IN_OFF + ST_SG_FLOATS; // 144
constexpr size_t reuse_slm_floats(int ntok) noexcept {
    return static_cast<size_t>(REUSE_COMB_OFF + ntok * (SG_SIZE + ST_SG_FLOATS));
}

constexpr size_t strips(int E) noexcept {
    return (static_cast<size_t>(E) + static_cast<size_t>(SG_SIZE) - 1u) / static_cast<size_t>(SG_SIZE);
}
constexpr bool wide_tw_ok(int tw) noexcept { return tw == 4 || tw == 8; }
constexpr size_t wide_tok_groups(int ntok, int tw) noexcept {
    return (static_cast<size_t>(ntok) + static_cast<size_t>(tw) - 1u) / static_cast<size_t>(tw);
}

// ---- pure layout & indexing helpers ----------------------------------------------------------------------------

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
constexpr size_t st_base_offset(int off, int c) noexcept {
    return (static_cast<size_t>(off) + static_cast<size_t>(c)) * static_cast<size_t>(CONV_ST);
}
constexpr size_t cw_offset(int c, int i) noexcept {
    return static_cast<size_t>(c) * static_cast<size_t>(CONV_W) + static_cast<size_t>(i);
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_FTFW_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

inline float conv_out_4(const float win[CONV_W], float w0, float w1, float w2, float w3, float scale) noexcept {
    float s = 0.0f;
    s = mac_f32(s, win[0], w0);
    s = mac_f32(s, win[1], w1);
    s = mac_f32(s, win[2], w2);
    s = mac_f32(s, win[3], w3);
    return (win[3] + s) * scale;
}

#ifdef INK_FTFW_HOST_ONLY
struct SeqRow {
    const float *st_in = nullptr;
    float *st_out = nullptr;
    void *Kc = nullptr;
    void *Vc = nullptr;
    const float *tau = nullptr;
    int pos = 0;
    int pad = 0;
};
#else
using SeqRow = ink::fz::SeqRow;
#endif

// ---- host validation & immutable Plans -------------------------------------------------------------------------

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
    return p && align != 0u && (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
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
    if (!cond) throw std::invalid_argument(std::string("ink::ftfw::Plan: ") + msg);
}

} // namespace detail

// Input spec for FfnTailWideK (Wide W=9..32 mrows, flat y, nu=8).
struct WideInput {
    const float *y = nullptr;       // [ntok * 8 * E]
    const float *escale = nullptr;  // optional [n_expert]
    const int32_t *ids = nullptr;   // [ntok * 8] (required when escale != nullptr)
    const float *wts = nullptr;     // [ntok * 8]
    const SeqRow *mr = nullptr;     // [ntok] (each entry holds st_in / st_out pointers)
    const SeqRow *mr_host = nullptr;// host mirror of mr[0..ntok-1] for st_in/st_out bounds & distinctness validation
    const float *cw = nullptr;      // [E * 4]
    const float *fi = nullptr;      // [ntok * E]
    float *ffn_out = nullptr;       // [ntok * E]
    float *out = nullptr;           // [ntok * E]

    int ntok = 0;
    int E = 0;
    int nu = 0;
    int n_expert = 0;
    int off = 0;
    float scale = 0.0f;

    size_t y_floats = 0;
    size_t ids_i32 = 0;
    size_t escale_floats = 0;
    size_t wts_floats = 0;
    size_t mr_rows = 0;
    size_t st_slot_floats = 0;
    size_t cw_floats = 0;
    size_t fi_floats = 0;
    size_t ffn_out_floats = 0;
    size_t out_floats = 0;
};

class WidePlan {
public:
    WidePlan() = delete;
    WidePlan(const WidePlan &) = default;
    WidePlan(WidePlan &&) = default;
    WidePlan &operator=(const WidePlan &) = delete;
    WidePlan &operator=(WidePlan &&) = delete;

    static WidePlan make(const WideInput &in) {
        detail::require(in.ntok >= WIDE_NTOK_MIN && in.ntok <= WIDE_NTOK_MAX, "WidePlan: ntok out of range");
        detail::require(in.E >= 1 && in.E <= std::numeric_limits<int>::max() - SG_SIZE, "WidePlan: E out of range");
        detail::require(in.nu == NU, "WidePlan: nu must be 8");
        detail::require(in.n_expert >= 0, "WidePlan: n_expert must be non-negative");
        detail::require(in.off >= 0, "WidePlan: off must be non-negative");
        detail::require(std::isfinite(in.scale), "WidePlan: scale must be finite");

        const size_t ntok_u = static_cast<size_t>(in.ntok);
        const size_t E_u = static_cast<size_t>(in.E);
        const size_t K_u = ntok_u * static_cast<size_t>(NU);

        size_t y_need = 0, tok_e_need = 0, cw_need = 0, off_e = 0, st_need = 0;
        detail::require(detail::checked_mul(K_u, E_u, y_need) &&
                            detail::checked_mul(ntok_u, E_u, tok_e_need) &&
                            detail::checked_mul(E_u, static_cast<size_t>(CONV_W), cw_need) &&
                            detail::checked_add(static_cast<size_t>(in.off), E_u, off_e) &&
                            detail::checked_mul(off_e, static_cast<size_t>(CONV_ST), st_need),
                        "WidePlan: size overflow");

        size_t esc_need = 0;
        if (in.escale != nullptr) {
            detail::require(in.n_expert >= 1, "WidePlan: n_expert must be positive when escale != null");
            esc_need = static_cast<size_t>(in.n_expert);
        }

        size_t y_b = 0, ids_b = 0, esc_b = 0, wts_b = 0, mr_b = 0, cw_b = 0, tok_e_b = 0, st_b = 0;
        detail::require(detail::checked_mul(y_need, sizeof(float), y_b) &&
                            detail::checked_mul(in.escale ? K_u : 0u, sizeof(int32_t), ids_b) &&
                            detail::checked_mul(esc_need, sizeof(float), esc_b) &&
                            detail::checked_mul(K_u, sizeof(float), wts_b) &&
                            detail::checked_mul(ntok_u, sizeof(SeqRow), mr_b) &&
                            detail::checked_mul(cw_need, sizeof(float), cw_b) &&
                            detail::checked_mul(tok_e_need, sizeof(float), tok_e_b) &&
                            detail::checked_mul(st_need, sizeof(float), st_b),
                        "WidePlan: byte overflow");

        detail::require(in.y && in.wts && in.mr && in.mr_host && in.cw && in.fi && in.ffn_out && in.out,
                        "WidePlan: null pointer");
        if (in.escale != nullptr) detail::require(in.ids != nullptr, "WidePlan: null ids with non-null escale");

        detail::require(in.y_floats >= y_need, "WidePlan: y capacity too small");
        detail::require(in.wts_floats >= K_u, "WidePlan: wts capacity too small");
        detail::require(in.mr_rows >= ntok_u, "WidePlan: mr capacity too small");
        detail::require(in.st_slot_floats >= st_need, "WidePlan: conv_slot_floats too small");
        detail::require(in.cw_floats >= cw_need, "WidePlan: cw capacity too small");
        detail::require(in.fi_floats >= tok_e_need, "WidePlan: fi capacity too small");
        detail::require(in.ffn_out_floats >= tok_e_need, "WidePlan: ffn_out capacity too small");
        detail::require(in.out_floats >= tok_e_need, "WidePlan: out capacity too small");
        if (in.escale != nullptr) {
            detail::require(in.ids_i32 >= K_u, "WidePlan: ids capacity too small");
            detail::require(in.escale_floats >= esc_need, "WidePlan: escale capacity too small");
        }

        detail::require(detail::aligned_ok(in.y, alignof(float)) && detail::aligned_ok(in.wts, alignof(float)) &&
                            detail::aligned_ok(in.mr, alignof(SeqRow)) && detail::aligned_ok(in.cw, alignof(float)) &&
                            detail::aligned_ok(in.fi, alignof(float)) && detail::aligned_ok(in.ffn_out, alignof(float)) &&
                            detail::aligned_ok(in.out, alignof(float)),
                        "WidePlan: misaligned pointer");
        if (in.escale != nullptr) {
            detail::require(detail::aligned_ok(in.ids, alignof(int32_t)) &&
                                detail::aligned_ok(in.escale, alignof(float)),
                            "WidePlan: misaligned ids/escale");
        }

        detail::require(detail::range_ok(in.y, y_b) && detail::range_ok(in.wts, wts_b) &&
                            detail::range_ok(in.mr, mr_b) && detail::range_ok(in.cw, cw_b) &&
                            detail::range_ok(in.fi, tok_e_b) && detail::range_ok(in.ffn_out, tok_e_b) &&
                            detail::range_ok(in.out, tok_e_b),
                        "WidePlan: address range wrap");
        if (in.escale != nullptr) {
            detail::require(detail::range_ok(in.ids, ids_b) && detail::range_ok(in.escale, esc_b),
                            "WidePlan: ids/escale range wrap");
        }

        const size_t st_off_floats = static_cast<size_t>(in.off) * static_cast<size_t>(CONV_ST);
        const size_t st_span_b = E_u * static_cast<size_t>(CONV_ST) * sizeof(float);
        for (int t = 0; t < in.ntok; ++t) {
            const float *si = in.mr_host[t].st_in;
            float *so = in.mr_host[t].st_out;
            detail::require(si && so && detail::aligned_ok(si, alignof(float)) &&
                                detail::aligned_ok(so, alignof(float)) &&
                                detail::range_ok(si, st_b) && detail::range_ok(so, st_b),
                            "WidePlan: invalid per-row conv state pointer");
            const float *so_span = so + st_off_floats;
            const float *si_span = si + st_off_floats;
            detail::require(!detail::ranges_overlap(so_span, st_span_b, in.y, y_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.wts, wts_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.mr, mr_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.cw, cw_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.fi, tok_e_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.ffn_out, tok_e_b) &&
                                !detail::ranges_overlap(so_span, st_span_b, in.out, tok_e_b),
                            "WidePlan: st_out overlaps tensor buffer");
            if (in.escale != nullptr) {
                detail::require(!detail::ranges_overlap(so_span, st_span_b, in.ids, ids_b) &&
                                    !detail::ranges_overlap(so_span, st_span_b, in.escale, esc_b),
                                "WidePlan: st_out overlaps ids/escale");
            }
            if (so != si) {
                detail::require(!detail::ranges_overlap(so_span, st_span_b, si_span, st_span_b),
                                "WidePlan: shifted st_out/st_in overlap");
            }
            for (int u = 0; u < t; ++u) {
                const float *su_out = in.mr_host[u].st_out + st_off_floats;
                const float *su_in = in.mr_host[u].st_in + st_off_floats;
                detail::require(!detail::ranges_overlap(so_span, st_span_b, su_out, st_span_b) &&
                                    !detail::ranges_overlap(so_span, st_span_b, su_in, st_span_b) &&
                                    !detail::ranges_overlap(si_span, st_span_b, su_out, st_span_b),
                                "WidePlan: cross-row conv state overlap");
            }
        }

        detail::require(!detail::ranges_overlap(in.ffn_out, tok_e_b, in.out, tok_e_b), "WidePlan: ffn_out overlaps out");
        auto check_out = [&](const void *op, const char *oname) {
            auto no_ov = [&](const void *ip, size_t ib, const char *iname) {
                if (ip && ib > 0u && detail::ranges_overlap(op, tok_e_b, ip, ib))
                    throw std::invalid_argument(std::string("ink::ftfw::WidePlan: ") + oname + " overlaps " + iname);
            };
            no_ov(in.y, y_b, "y");
            if (in.escale) { no_ov(in.ids, ids_b, "ids"); no_ov(in.escale, esc_b, "escale"); }
            no_ov(in.wts, wts_b, "wts");
            no_ov(in.mr, mr_b, "mr");
            no_ov(in.cw, cw_b, "cw");
            no_ov(in.fi, tok_e_b, "fi");
        };
        check_out(in.ffn_out, "ffn_out");
        check_out(in.out, "out");
        return WidePlan(in);
    }

    bool valid() const noexcept { return valid_; }
    bool has_escale() const noexcept { return escale_ != nullptr; }
    const float *y() const noexcept { return y_; }
    const float *escale() const noexcept { return escale_; }
    const int32_t *ids() const noexcept { return ids_; }
    const float *wts() const noexcept { return wts_; }
    const SeqRow *mr() const noexcept { return mr_; }
    const float *cw() const noexcept { return cw_; }
    const float *fi() const noexcept { return fi_; }
    float *ffn_out() const noexcept { return ffn_out_; }
    float *out() const noexcept { return out_; }
    int ntok() const noexcept { return ntok_; }
    int E() const noexcept { return E_; }
    int n_expert() const noexcept { return n_expert_; }
    int off() const noexcept { return off_; }
    float scale() const noexcept { return scale_; }

private:
    const float *y_ = nullptr;
    const float *escale_ = nullptr;
    const int32_t *ids_ = nullptr;
    const float *wts_ = nullptr;
    const SeqRow *mr_ = nullptr;
    const float *cw_ = nullptr;
    const float *fi_ = nullptr;
    float *ffn_out_ = nullptr;
    float *out_ = nullptr;
    int ntok_ = 0;
    int E_ = 0;
    int n_expert_ = 0;
    int off_ = 0;
    float scale_ = 0.0f;
    bool valid_ = false;

    explicit WidePlan(const WideInput &in) noexcept
        : y_(in.y), escale_(in.escale), ids_(in.escale ? in.ids : nullptr), wts_(in.wts), mr_(in.mr), cw_(in.cw),
          fi_(in.fi), ffn_out_(in.ffn_out), out_(in.out), ntok_(in.ntok), E_(in.E), n_expert_(in.n_expert),
          off_(in.off), scale_(in.scale), valid_(true) {}
};

// Input spec for FfnTailReuseFastK (1x DF2 M=2..8, supports both YSeg nseg=5 and flat y, nu=8).
struct ReuseInput {
    const float *ys = nullptr;      // YSeg: [tiles][5][mmax][E]; null selects flat y mode
    const int32_t *sloc = nullptr;  // YSeg: [ntok * 8] (required when ys != nullptr)
    const float *y = nullptr;       // Flat: [ntok * 8 * E] (required when ys == nullptr)
    const float *escale = nullptr;  // optional [n_expert]
    const int32_t *ids = nullptr;   // [ntok * 8] (required when escale != nullptr)
    const float *wts = nullptr;     // [ntok * 8]
    const float *st_in = nullptr;   // [(off + E) * 3]
    float *st_out = nullptr;        // [(off + E) * 3]
    const float *cw = nullptr;      // [E * 4]
    const float *fi = nullptr;      // [ntok * E]
    float *ffn_out = nullptr;       // [ntok * E]
    float *out = nullptr;           // [ntok * E]
    float *st_tok = nullptr;        // optional [(ntok - 2) * sst + (off + E) * 3]

    int ntok = 0;       // 2..8
    int E = 0;          // >= 1
    int nu = 0;         // must be 8
    int nseg = 0;       // 5 when ys != nullptr
    int tiles = 0;      // >= 1 when ys != nullptr
    int mmax = 0;       // ntok..16 when ys != nullptr
    int n_expert = 0;
    int off = 0;
    size_t sst = 0;
    float scale = 0.0f;

    size_t ys_floats = 0;
    size_t sloc_i32 = 0;
    size_t y_floats = 0;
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

class ReusePlan {
public:
    ReusePlan() = delete;
    ReusePlan(const ReusePlan &) = default;
    ReusePlan(ReusePlan &&) = default;
    ReusePlan &operator=(const ReusePlan &) = delete;
    ReusePlan &operator=(ReusePlan &&) = delete;

    static ReusePlan make(const ReuseInput &in) {
        const bool is_yseg = (in.ys != nullptr);
        detail::require(in.ntok >= REUSE_NTOK_MIN && in.ntok <= REUSE_NTOK_MAX, "ReusePlan: ntok must be in 2..8");
        detail::require(in.E >= 1 && in.E <= std::numeric_limits<int>::max() - SG_SIZE, "ReusePlan: E out of range");
        detail::require(in.nu == NU, "ReusePlan: nu must be 8");
        detail::require(in.n_expert >= 0, "ReusePlan: n_expert must be non-negative");
        detail::require(in.off >= 0, "ReusePlan: off must be non-negative");
        detail::require(std::isfinite(in.scale), "ReusePlan: scale must be finite");

        const size_t ntok_u = static_cast<size_t>(in.ntok);
        const size_t E_u = static_cast<size_t>(in.E);
        const size_t K_u = ntok_u * static_cast<size_t>(NU);

        size_t ys_need = 0, y_need = 0;
        if (is_yseg) {
            detail::require(in.sloc != nullptr, "ReusePlan: null sloc in YSeg mode");
            detail::require(in.nseg == NSEG, "ReusePlan: nseg must be 5");
            detail::require(in.tiles >= 1, "ReusePlan: tiles must be positive");
            detail::require(in.mmax >= in.ntok && in.mmax <= MOE_TILE_MAX, "ReusePlan: mmax out of range");
            size_t t1 = 0, t2 = 0;
            detail::require(detail::checked_mul(static_cast<size_t>(in.tiles), static_cast<size_t>(NSEG), t1) &&
                                detail::checked_mul(t1, static_cast<size_t>(in.mmax), t2) &&
                                detail::checked_mul(t2, E_u, ys_need),
                            "ReusePlan: ys overflow");
        } else {
            detail::require(in.y != nullptr, "ReusePlan: null y in flat mode");
            detail::require(detail::checked_mul(K_u, E_u, y_need), "ReusePlan: y overflow");
        }

        size_t tok_e_need = 0, off_e = 0, st_need = 0, cw_need = 0;
        detail::require(detail::checked_mul(ntok_u, E_u, tok_e_need) &&
                            detail::checked_add(static_cast<size_t>(in.off), E_u, off_e) &&
                            detail::checked_mul(off_e, static_cast<size_t>(CONV_ST), st_need) &&
                            detail::checked_mul(E_u, static_cast<size_t>(CONV_W), cw_need),
                        "ReusePlan: size overflow");

        size_t esc_need = 0;
        if (in.escale != nullptr) {
            detail::require(in.n_expert >= 1 && in.ids != nullptr, "ReusePlan: escale requires n_expert>=1 & ids");
            esc_need = static_cast<size_t>(in.n_expert);
        }

        size_t st_tok_span = 0;
        if (in.st_tok != nullptr) {
            detail::require(in.sst >= st_need, "ReusePlan: sst < (off + E) * 3");
            size_t prev_span = 0, st_tok_min = 0;
            detail::require(detail::checked_mul(ntok_u - 2u, in.sst, prev_span) &&
                                detail::checked_add(prev_span, st_need, st_tok_min) &&
                                in.st_tok_floats >= st_tok_min,
                            "ReusePlan: st_tok capacity too small");
            st_tok_span = in.st_tok_floats;
        }

        size_t ys_b = 0, sloc_b = 0, y_b = 0, ids_b = 0, esc_b = 0, wts_b = 0;
        size_t st_b = 0, cw_b = 0, tok_e_b = 0, st_tok_b = 0;
        detail::require(detail::checked_mul(ys_need, sizeof(float), ys_b) &&
                            detail::checked_mul(is_yseg ? K_u : 0u, sizeof(int32_t), sloc_b) &&
                            detail::checked_mul(y_need, sizeof(float), y_b) &&
                            detail::checked_mul(in.escale ? K_u : 0u, sizeof(int32_t), ids_b) &&
                            detail::checked_mul(esc_need, sizeof(float), esc_b) &&
                            detail::checked_mul(K_u, sizeof(float), wts_b) &&
                            detail::checked_mul(st_need, sizeof(float), st_b) &&
                            detail::checked_mul(cw_need, sizeof(float), cw_b) &&
                            detail::checked_mul(tok_e_need, sizeof(float), tok_e_b) &&
                            detail::checked_mul(st_tok_span, sizeof(float), st_tok_b),
                        "ReusePlan: byte overflow");

        detail::require(in.wts && in.st_in && in.st_out && in.cw && in.fi && in.ffn_out && in.out,
                        "ReusePlan: null pointer");

        if (is_yseg) {
            detail::require(in.ys_floats >= ys_need && in.sloc_i32 >= K_u, "ReusePlan: ys/sloc capacity too small");
            detail::require(detail::aligned_ok(in.ys, alignof(float)) && detail::aligned_ok(in.sloc, alignof(int32_t)),
                            "ReusePlan: ys/sloc misaligned");
            detail::require(detail::range_ok(in.ys, ys_b) && detail::range_ok(in.sloc, sloc_b),
                            "ReusePlan: ys/sloc range wrap");
        } else {
            detail::require(in.y_floats >= y_need, "ReusePlan: y capacity too small");
            detail::require(detail::aligned_ok(in.y, alignof(float)) && detail::range_ok(in.y, y_b),
                            "ReusePlan: y misaligned/wrap");
        }
        if (in.escale != nullptr) {
            detail::require(in.ids_i32 >= K_u && in.escale_floats >= esc_need, "ReusePlan: ids/escale capacity");
            detail::require(detail::aligned_ok(in.ids, alignof(int32_t)) &&
                                detail::aligned_ok(in.escale, alignof(float)) &&
                                detail::range_ok(in.ids, ids_b) && detail::range_ok(in.escale, esc_b),
                            "ReusePlan: ids/escale misaligned/wrap");
        }
        detail::require(in.wts_floats >= K_u && in.st_in_floats >= st_need && in.st_out_floats >= st_need &&
                            in.cw_floats >= cw_need && in.fi_floats >= tok_e_need &&
                            in.ffn_out_floats >= tok_e_need && in.out_floats >= tok_e_need,
                        "ReusePlan: buffer capacity too small");
        detail::require(detail::aligned_ok(in.wts, alignof(float)) && detail::aligned_ok(in.st_in, alignof(float)) &&
                            detail::aligned_ok(in.st_out, alignof(float)) && detail::aligned_ok(in.cw, alignof(float)) &&
                            detail::aligned_ok(in.fi, alignof(float)) && detail::aligned_ok(in.ffn_out, alignof(float)) &&
                            detail::aligned_ok(in.out, alignof(float)),
                        "ReusePlan: pointer misaligned");
        if (in.st_tok != nullptr) {
            detail::require(detail::aligned_ok(in.st_tok, alignof(float)) && detail::range_ok(in.st_tok, st_tok_b),
                            "ReusePlan: st_tok misaligned/wrap");
        }
        detail::require(detail::range_ok(in.wts, wts_b) && detail::range_ok(in.st_in, st_b) &&
                            detail::range_ok(in.st_out, st_b) && detail::range_ok(in.cw, cw_b) &&
                            detail::range_ok(in.fi, tok_e_b) && detail::range_ok(in.ffn_out, tok_e_b) &&
                            detail::range_ok(in.out, tok_e_b),
                        "ReusePlan: address range wrap");

        // Disjoint outputs vs outputs and outputs vs inputs.
        detail::require(!detail::ranges_overlap(in.ffn_out, tok_e_b, in.out, tok_e_b), "ReusePlan: ffn_out overlaps out");
        detail::require(!detail::ranges_overlap(in.ffn_out, tok_e_b, in.st_out, st_b), "ReusePlan: ffn_out overlaps st_out");
        detail::require(!detail::ranges_overlap(in.out, tok_e_b, in.st_out, st_b), "ReusePlan: out overlaps st_out");
        if (in.st_tok != nullptr) {
            detail::require(!detail::ranges_overlap(in.st_tok, st_tok_b, in.ffn_out, tok_e_b) &&
                                !detail::ranges_overlap(in.st_tok, st_tok_b, in.out, tok_e_b) &&
                                !detail::ranges_overlap(in.st_tok, st_tok_b, in.st_out, st_b),
                            "ReusePlan: st_tok overlaps output");
        }
        auto check_out_vs_in = [&](const void *op, size_t ob, const char *oname) {
            if (!op || ob == 0u) return;
            auto no_ov = [&](const void *ip, size_t ib, const char *iname) {
                if (ip && ib > 0u && detail::ranges_overlap(op, ob, ip, ib))
                    throw std::invalid_argument(std::string("ink::ftfw::ReusePlan: ") + oname + " overlaps " + iname);
            };
            if (is_yseg) { no_ov(in.ys, ys_b, "ys"); no_ov(in.sloc, sloc_b, "sloc"); }
            else { no_ov(in.y, y_b, "y"); }
            if (in.escale) { no_ov(in.ids, ids_b, "ids"); no_ov(in.escale, esc_b, "escale"); }
            no_ov(in.wts, wts_b, "wts");
            no_ov(in.st_in, st_b, "st_in");
            no_ov(in.cw, cw_b, "cw");
            no_ov(in.fi, tok_e_b, "fi");
        };
        check_out_vs_in(in.ffn_out, tok_e_b, "ffn_out");
        check_out_vs_in(in.out, tok_e_b, "out");
        check_out_vs_in(in.st_out, st_b, "st_out");
        if (in.st_tok != nullptr) check_out_vs_in(in.st_tok, st_tok_b, "st_tok");

        return ReusePlan(in);
    }

    bool valid() const noexcept { return valid_; }
    bool is_yseg() const noexcept { return ys_ != nullptr; }
    bool has_escale() const noexcept { return escale_ != nullptr; }
    const float *ys() const noexcept { return ys_; }
    const int32_t *sloc() const noexcept { return sloc_; }
    const float *y() const noexcept { return y_; }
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
    int tiles() const noexcept { return tiles_; }
    int mmax() const noexcept { return mmax_; }
    int n_expert() const noexcept { return n_expert_; }
    int off() const noexcept { return off_; }
    size_t sst() const noexcept { return sst_; }
    float scale() const noexcept { return scale_; }

private:
    const float *ys_ = nullptr;
    const int32_t *sloc_ = nullptr;
    const float *y_ = nullptr;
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
    int tiles_ = 0;
    int mmax_ = 0;
    int n_expert_ = 0;
    int off_ = 0;
    size_t sst_ = 0;
    float scale_ = 0.0f;
    bool valid_ = false;

    explicit ReusePlan(const ReuseInput &in) noexcept
        : ys_(in.ys), sloc_(in.ys ? in.sloc : nullptr), y_(in.ys ? nullptr : in.y), escale_(in.escale),
          ids_(in.escale ? in.ids : nullptr), wts_(in.wts), st_in_(in.st_in), st_out_(in.st_out), cw_(in.cw),
          fi_(in.fi), ffn_out_(in.ffn_out), out_(in.out), st_tok_(in.st_tok), ntok_(in.ntok), E_(in.E),
          tiles_(in.ys ? in.tiles : 0), mmax_(in.ys ? in.mmax : 0), n_expert_(in.n_expert), off_(in.off),
          sst_(in.st_tok ? in.sst : 0), scale_(in.scale), valid_(true) {}
};

// ---- host-executable reference models --------------------------------------------------------------------------

inline void eval_wide_host(const WidePlan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::ftfw::eval_wide_host: invalid plan");
    const int ntok = plan.ntok(), E = plan.E(), off = plan.off(), n_expert = plan.n_expert();
    const float scale = plan.scale();
    const bool has_escale = plan.has_escale();

    for (int t = 0; t < ntok; ++t) {
        const SeqRow &sr = plan.mr()[t];
        for (int c = 0; c < E; ++c) {
            const size_t sb = st_base_offset(off, c);
            float win[CONV_W];
            win[0] = sr.st_in[sb + 0u];
            win[1] = sr.st_in[sb + 1u];
            win[2] = sr.st_in[sb + 2u];
            float acc = 0.0f;
            for (int k = 0; k < NU; ++k) {
                const int s = t * NU + k;
                float v = plan.y()[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                if (has_escale) {
                    const int32_t id = plan.ids()[s];
                    const float ev = (id >= 0 && id < n_expert) ? plan.escale()[id] : 0.0f;
                    v = v * ev;
                }
                v = v * plan.wts()[s];
                acc = (k == 0) ? v : (acc + v);
            }
            win[3] = acc;
            const size_t cb = cw_offset(c, 0);
            const float o = conv_out_4(win, plan.cw()[cb + 0u], plan.cw()[cb + 1u], plan.cw()[cb + 2u],
                                       plan.cw()[cb + 3u], scale);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            plan.ffn_out()[idx] = o;
            plan.out()[idx] = plan.fi()[idx] + o;
            sr.st_out[sb + 0u] = win[1];
            sr.st_out[sb + 1u] = win[2];
            sr.st_out[sb + 2u] = win[3];
        }
    }
}

inline void eval_reuse_host(const ReusePlan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::ftfw::eval_reuse_host: invalid plan");
    const int ntok = plan.ntok(), E = plan.E(), off = plan.off();
    const int tiles = plan.tiles(), mmax = plan.mmax(), n_expert = plan.n_expert();
    const size_t sst = plan.sst();
    const float scale = plan.scale();
    const bool is_yseg = plan.is_yseg();
    const bool has_escale = plan.has_escale();
    const size_t seg_stride = is_yseg ? ys_seg_stride(mmax, E) : 0u;

    std::vector<float> comb(static_cast<size_t>(ntok) * static_cast<size_t>(E), 0.0f);
    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < NU; ++k) {
                const int s = t * NU + k;
                float yv = 0.0f;
                if (is_yseg) {
                    const int32_t loc = plan.sloc()[s];
                    const int tl = decode_tile(loc), r = decode_row(loc);
                    const int32_t id = has_escale ? plan.ids()[s] : 0;
                    const bool ok = (loc >= 0) && (tl >= 0) && (tl < tiles) && (r >= 0) && (r < mmax) &&
                                    (!has_escale || (id >= 0 && id < n_expert));
                    if (ok) {
                        const size_t base = ys_base_offset(tl, r, mmax, E, c);
                        float y = 0.0f;
                        for (int g = 0; g < NSEG; ++g) y = y + plan.ys()[base + static_cast<size_t>(g) * seg_stride];
                        if (has_escale) y = y * plan.escale()[id];
                        yv = y * plan.wts()[s];
                    }
                } else {
                    float y = plan.y()[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                    if (has_escale) {
                        const int32_t id = plan.ids()[s];
                        const float ev = (id >= 0 && id < n_expert) ? plan.escale()[id] : 0.0f;
                        y = y * ev;
                    }
                    yv = y * plan.wts()[s];
                }
                acc = (k == 0) ? yv : (acc + yv);
            }
            comb[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
        }
    }

    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            const size_t sb = st_base_offset(off, c);
            float win[CONV_W];
            for (int i = 0; i < CONV_W; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0) ? comb[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                                   : plan.st_in()[sb + static_cast<size_t>(3 + tt)];
            }
            const size_t cb = cw_offset(c, 0);
            const float o = conv_out_4(win, plan.cw()[cb + 0u], plan.cw()[cb + 1u], plan.cw()[cb + 2u],
                                       plan.cw()[cb + 3u], scale);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            plan.ffn_out()[idx] = o;
            plan.out()[idx] = plan.fi()[idx] + o;
            if (t == ntok - 1) {
                plan.st_out()[sb + 0u] = win[1];
                plan.st_out()[sb + 1u] = win[2];
                plan.st_out()[sb + 2u] = win[3];
            } else if (plan.st_tok() != nullptr) {
                float *st_t = plan.st_tok() + static_cast<size_t>(t) * sst + sb;
                st_t[0] = win[1];
                st_t[1] = win[2];
                st_t[2] = win[3];
            }
        }
    }
}

// ---- SYCL device kernels ---------------------------------------------------------------------------------------
#ifndef INK_FTFW_HOST_ONLY

static_assert(SG_SIZE == SG, "ink::ftfw: SG_SIZE disagrees with ink::SG");

namespace detail {

template <class T>
inline T *gptr_cast(T *p) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p).get();
}

} // namespace detail

// 1) Wide mrows FFN tail: FfnTailWideK<HAS_ESCALE, TW> (TW in {4, 8}, nd_range<2>, grf_size<128>, gptr())
template <bool HAS_ESCALE, int TW = 8>
struct FfnTailWideK {
    static_assert(wide_tw_ok(TW), "FfnTailWideK: TW must be 4 or 8");

    const float *y;
    const float *escale;
    const int32_t *ids;
    const float *wts;
    const SeqRow *mr;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    int ntok;
    int E;
    int n_expert;
    int off;
    float scale;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int tg = static_cast<int>(it.get_group(0));
        const int strip = static_cast<int>(it.get_group(1));
        const int lt = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const int t = tg * TW + lt;
        const int c0 = strip * SG_SIZE;
        const int c = c0 + ln;
        const bool full_strip = (c0 + SG_SIZE <= E); // WG-uniform

        const float *g_y = detail::gptr_cast(y);
        const float *g_escale = HAS_ESCALE ? detail::gptr_cast(escale) : nullptr;
        const int32_t *g_ids = HAS_ESCALE ? detail::gptr_cast(ids) : nullptr;
        const float *g_wts = detail::gptr_cast(wts);
        const SeqRow *g_mr = detail::gptr_cast(mr);
        const float *g_cw = detail::gptr_cast(cw);
        const float *g_fi = detail::gptr_cast(fi);
        float *g_ffn_out = detail::gptr_cast(ffn_out);
        float *g_out = detail::gptr_cast(out);

        // Step 1: Cooperative coalesced cw[c0..c0+15][4] load into bank-conflict-free stride-5 SLM (0..79).
        if (full_strip) {
            if (lt < 4) {
                const int idx = lt * SG_SIZE + ln;
                const float val = g_cw[static_cast<size_t>(c0) * static_cast<size_t>(CONV_W) + static_cast<size_t>(idx)];
                slm[(idx >> 2) * CW_SLM_STRIDE + (idx & 3)] = val;
            }
        } else if (lt == 0 && c < E) {
            const size_t cb = cw_offset(c, 0);
#pragma unroll
            for (int i = 0; i < CONV_W; ++i) slm[ln * CW_SLM_STRIDE + i] = g_cw[cb + static_cast<size_t>(i)];
        }

        // Step 2: Overlap active token's y combine, fi load, and SG-coalesced st_in load BEFORE the single WG barrier.
        float win[CONV_W] = {0.0f, 0.0f, 0.0f, 0.0f};
        float fiv = 0.0f;
        float *row_st_out = nullptr;

        if (t < ntok) {
            const SeqRow sr = g_mr[t];
            const float *row_st_in = detail::gptr_cast(sr.st_in);
            row_st_out = detail::gptr_cast(sr.st_out);

            // SG-coalesced 3x16 st_in load into per-SG 48-float SLM tile (zero bank conflicts).
            if (full_strip) {
                const int st_base = WIDE_ST_SLM_OFF + lt * ST_SG_FLOATS;
                const size_t sb0 = st_base_offset(off, c0);
#pragma unroll
                for (int p = 0; p < CONV_ST; ++p) {
                    slm[st_base + p * SG_SIZE + ln] = row_st_in[sb0 + static_cast<size_t>(p * SG_SIZE + ln)];
                }
                sycl::group_barrier(sg);
                win[0] = slm[st_base + ln * CONV_ST + 0];
                win[1] = slm[st_base + ln * CONV_ST + 1];
                win[2] = slm[st_base + ln * CONV_ST + 2];
            } else if (c < E) {
                const size_t sb = st_base_offset(off, c);
                win[0] = row_st_in[sb + 0u];
                win[1] = row_st_in[sb + 1u];
                win[2] = row_st_in[sb + 2u];
            }

            // Issue all 8 flat expert reads + fi read together, then combine in exact k=0..7 order.
            float wv[NU];
            float ev[NU];
            float yv[NU];
#pragma unroll
            for (int k = 0; k < NU; ++k) {
                const int s = t * NU + k;
                wv[k] = g_wts[s];
                if constexpr (HAS_ESCALE) {
                    const int32_t id = g_ids[s];
                    ev[k] = (id >= 0 && id < n_expert) ? g_escale[id] : 0.0f;
                } else {
                    ev[k] = 1.0f;
                }
            }
            if (c < E) {
#pragma unroll
                for (int k = 0; k < NU; ++k) {
                    const int s = t * NU + k;
                    yv[k] = g_y[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
                fiv = g_fi[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)];

                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < NU; ++k) {
                    float v = yv[k];
                    if constexpr (HAS_ESCALE) v = v * ev[k];
                    v = v * wv[k];
                    acc = (k == 0) ? v : (acc + v);
                }
                win[3] = acc;
            }
        }

        // Single WG barrier (unconditionally reached by all items): cw_slm ready AND per-SG st_slm reads complete.
        it.barrier(sycl::access::fence_space::local_space);

        if (t >= ntok) return;

        if (c < E) {
            const int cw_off = ln * CW_SLM_STRIDE;
            const float w0 = slm[cw_off + 0];
            const float w1 = slm[cw_off + 1];
            const float w2 = slm[cw_off + 2];
            const float w3 = slm[cw_off + 3];
            const float o = conv_out_4(win, w0, w1, w2, w3, scale);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            g_ffn_out[idx] = o;
            g_out[idx] = fiv + o;
        }

        // SG-coalesced 3x16 st_out store via per-SG 48-float SLM tile (zero bank conflicts).
        if (full_strip) {
            const int st_base = WIDE_ST_SLM_OFF + lt * ST_SG_FLOATS;
            slm[st_base + ln * CONV_ST + 0] = win[1];
            slm[st_base + ln * CONV_ST + 1] = win[2];
            slm[st_base + ln * CONV_ST + 2] = win[3];
            sycl::group_barrier(sg);
            const size_t sb0 = st_base_offset(off, c0);
#pragma unroll
            for (int p = 0; p < CONV_ST; ++p) {
                row_st_out[sb0 + static_cast<size_t>(p * SG_SIZE + ln)] = slm[st_base + p * SG_SIZE + ln];
            }
        } else if (c < E) {
            const size_t sb = st_base_offset(off, c);
            row_st_out[sb + 0u] = win[1];
            row_st_out[sb + 1u] = win[2];
            row_st_out[sb + 2u] = win[3];
        }
    }
};

// 1b) Zero-SLM, Zero-Barrier Wide mrows FFN tail: FfnTailWideNoSlmK<HAS_ESCALE, TW>
//     Eliminates RoundedRangeKernel, runtime ys/mr/escale branches, and generic pointer indirection
//     with ZERO SLM and ZERO barriers (relies on Xe2 hardware L1 LSC coalescing across TW SGs per WG).
template <bool HAS_ESCALE, int TW = 8>
struct FfnTailWideNoSlmK {
    static_assert(wide_tw_ok(TW), "FfnTailWideNoSlmK: TW must be 4 or 8");

    const float *y;
    const float *escale;
    const int32_t *ids;
    const float *wts;
    const SeqRow *mr;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    int ntok;
    int E;
    int n_expert;
    int off;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int tg = static_cast<int>(it.get_group(0));
        const int strip = static_cast<int>(it.get_group(1));
        const int lt = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const int t = tg * TW + lt;
        const int c = strip * SG_SIZE + ln;
        if (t >= ntok || c >= E) return;

        const float *g_y = detail::gptr_cast(y);
        const float *g_escale = HAS_ESCALE ? detail::gptr_cast(escale) : nullptr;
        const int32_t *g_ids = HAS_ESCALE ? detail::gptr_cast(ids) : nullptr;
        const float *g_wts = detail::gptr_cast(wts);
        const SeqRow *g_mr = detail::gptr_cast(mr);
        const float *g_cw = detail::gptr_cast(cw);
        const float *g_fi = detail::gptr_cast(fi);
        float *g_ffn_out = detail::gptr_cast(ffn_out);
        float *g_out = detail::gptr_cast(out);

        const SeqRow sr = g_mr[t];
        const float *row_st_in = detail::gptr_cast(sr.st_in);
        float *row_st_out = detail::gptr_cast(sr.st_out);

        float wv[NU], ev[NU], yv[NU];
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k;
            wv[k] = g_wts[s];
            if constexpr (HAS_ESCALE) {
                const int32_t id = g_ids[s];
                ev[k] = (id >= 0 && id < n_expert) ? g_escale[id] : 0.0f;
            } else {
                ev[k] = 1.0f;
            }
            yv[k] = g_y[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
        }

        const size_t sb = st_base_offset(off, c);
        float win[CONV_W];
        win[0] = row_st_in[sb + 0u];
        win[1] = row_st_in[sb + 1u];
        win[2] = row_st_in[sb + 2u];

        const size_t cb = cw_offset(c, 0);
        const float w0 = g_cw[cb + 0u];
        const float w1 = g_cw[cb + 1u];
        const float w2 = g_cw[cb + 2u];
        const float w3 = g_cw[cb + 3u];

        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
        const float fiv = g_fi[idx];

        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            float v = yv[k];
            if constexpr (HAS_ESCALE) v = v * ev[k];
            v = v * wv[k];
            acc = (k == 0) ? v : (acc + v);
        }
        win[3] = acc;

        const float o = conv_out_4(win, w0, w1, w2, w3, scale);
        g_ffn_out[idx] = o;
        g_out[idx] = fiv + o;
        row_st_out[sb + 0u] = win[1];
        row_st_out[sb + 1u] = win[2];
        row_st_out[sb + 2u] = win[3];
    }
};

// 2) Streaming 1x DF2 FFN tail: FfnTailReuseFastK<HAS_ESCALE, IS_YSEG> (144 WGs x ntok SGs, 1 WG barrier, grf_size<128>)
template <bool HAS_ESCALE, bool IS_YSEG = true>
struct FfnTailReuseFastK {
    const float *ys;
    const int32_t *sloc;
    const float *y;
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
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int strip = static_cast<int>(it.get_group(0));
        const int t = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int c0 = strip * SG_SIZE;
        const int c = c0 + ln;
        const bool full_strip = (c0 + SG_SIZE <= E); // WG-uniform

        const float *g_escale = HAS_ESCALE ? detail::gptr_cast(escale) : nullptr;
        const int32_t *g_ids = HAS_ESCALE ? detail::gptr_cast(ids) : nullptr;
        const float *g_wts = detail::gptr_cast(wts);
        const float *g_cw = detail::gptr_cast(cw);
        const float *g_st_in = detail::gptr_cast(st_in);
        const float *g_fi = detail::gptr_cast(fi);

        // Cooperative coalesced cw (SG 0) and st_in (SG 1; ntok >= 2 guaranteed) into SLM before the comb barrier.
        if (t == 0) {
            if (full_strip) {
                const size_t cb0 = static_cast<size_t>(c0) * static_cast<size_t>(CONV_W);
#pragma unroll
                for (int p = 0; p < CONV_W; ++p) {
                    const int idx = p * SG_SIZE + ln;
                    const float val = g_cw[cb0 + static_cast<size_t>(idx)];
                    slm[(idx >> 2) * CW_SLM_STRIDE + (idx & 3)] = val;
                }
            } else if (c < E) {
                const size_t cb = cw_offset(c, 0);
#pragma unroll
                for (int i = 0; i < CONV_W; ++i) slm[ln * CW_SLM_STRIDE + i] = g_cw[cb + static_cast<size_t>(i)];
            }
        } else if (t == 1) {
            if (full_strip) {
                const size_t sb0 = st_base_offset(off, c0);
#pragma unroll
                for (int p = 0; p < CONV_ST; ++p) {
                    slm[REUSE_ST_IN_OFF + p * SG_SIZE + ln] = g_st_in[sb0 + static_cast<size_t>(p * SG_SIZE + ln)];
                }
            } else if (c < E) {
                const size_t sb = st_base_offset(off, c);
                slm[REUSE_ST_IN_OFF + ln * CONV_ST + 0] = g_st_in[sb + 0u];
                slm[REUSE_ST_IN_OFF + ln * CONV_ST + 1] = g_st_in[sb + 1u];
                slm[REUSE_ST_IN_OFF + ln * CONV_ST + 2] = g_st_in[sb + 2u];
            }
        }

        // Phase 1: stream 2 slots at a time (10 floats live instead of 40 for YSeg) in exact k=0..7, g=0..4 order.
        float fiv = 0.0f;
        if (c < E) {
            fiv = g_fi[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)];
            float acc = 0.0f;

            if constexpr (IS_YSEG) {
                const float *g_ys = detail::gptr_cast(ys);
                const int32_t *g_sloc = detail::gptr_cast(sloc);
                const size_t seg_stride = ys_seg_stride(mmax, E);

#pragma unroll
                for (int k0 = 0; k0 < NU; k0 += 2) {
                    const int s0 = t * NU + k0;
                    const int s1 = s0 + 1;
                    const int32_t loc0 = g_sloc[s0];
                    const int32_t loc1 = g_sloc[s1];
                    const float wv0 = g_wts[s0];
                    const float wv1 = g_wts[s1];
                    const int32_t id0 = HAS_ESCALE ? g_ids[s0] : 0;
                    const int32_t id1 = HAS_ESCALE ? g_ids[s1] : 0;
                    const int tl0 = decode_tile(loc0), r0 = decode_row(loc0);
                    const int tl1 = decode_tile(loc1), r1 = decode_row(loc1);
                    const bool ok0 = (loc0 >= 0) && (tl0 >= 0) && (tl0 < tiles) && (r0 >= 0) && (r0 < mmax) &&
                                     (!HAS_ESCALE || (id0 >= 0 && id0 < n_expert));
                    const bool ok1 = (loc1 >= 0) && (tl1 >= 0) && (tl1 < tiles) && (r1 >= 0) && (r1 < mmax) &&
                                     (!HAS_ESCALE || (id1 >= 0 && id1 < n_expert));
                    const float ev0 = (HAS_ESCALE && ok0) ? g_escale[id0] : 1.0f;
                    const float ev1 = (HAS_ESCALE && ok1) ? g_escale[id1] : 1.0f;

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

                    float y0 = 0.0f;
                    if (ok0) {
#pragma unroll
                        for (int g = 0; g < NSEG; ++g) y0 = y0 + v0[g];
                        if constexpr (HAS_ESCALE) y0 = y0 * ev0;
                        y0 = y0 * wv0;
                    }
                    acc = (k0 == 0) ? y0 : (acc + y0);

                    float y1 = 0.0f;
                    if (ok1) {
#pragma unroll
                        for (int g = 0; g < NSEG; ++g) y1 = y1 + v1[g];
                        if constexpr (HAS_ESCALE) y1 = y1 * ev1;
                        y1 = y1 * wv1;
                    }
                    acc = acc + y1;
                }
            } else {
                const float *g_y = detail::gptr_cast(y);
                float wv[NU], ev[NU], yv[NU];
#pragma unroll
                for (int k = 0; k < NU; ++k) {
                    const int s = t * NU + k;
                    wv[k] = g_wts[s];
                    if constexpr (HAS_ESCALE) {
                        const int32_t id = g_ids[s];
                        ev[k] = (id >= 0 && id < n_expert) ? g_escale[id] : 0.0f;
                    } else {
                        ev[k] = 1.0f;
                    }
                    yv[k] = g_y[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
#pragma unroll
                for (int k = 0; k < NU; ++k) {
                    float v = yv[k];
                    if constexpr (HAS_ESCALE) v = v * ev[k];
                    v = v * wv[k];
                    acc = (k == 0) ? v : (acc + v);
                }
            }

            slm[REUSE_COMB_OFF + t * SG_SIZE + ln] = acc;
        }

        // Single WG barrier: comb, cw_slm, and st_in_slm are all ready.
        it.barrier(sycl::access::fence_space::local_space);

        float win[CONV_W] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c < E) {
#pragma unroll
            for (int i = 0; i < CONV_W; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0) ? slm[REUSE_COMB_OFF + tt * SG_SIZE + ln]
                                   : slm[REUSE_ST_IN_OFF + ln * CONV_ST + (3 + tt)];
            }
            const int cw_off = ln * CW_SLM_STRIDE;
            const float w0 = slm[cw_off + 0];
            const float w1 = slm[cw_off + 1];
            const float w2 = slm[cw_off + 2];
            const float w3 = slm[cw_off + 3];
            const float o = conv_out_4(win, w0, w1, w2, w3, scale);

            float *g_ffn_out = detail::gptr_cast(ffn_out);
            float *g_out = detail::gptr_cast(out);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            g_ffn_out[idx] = o;
            g_out[idx] = fiv + o;
        }

        // SG-coalesced st_out / st_tok store via per-SG 48-float SLM tile (t is SG-uniform).
        const bool save_last = (t == ntok - 1);
        const bool save_tok = (!save_last && st_tok != nullptr);
        if (save_last || save_tok) {
            float *dst = save_last ? detail::gptr_cast(st_out)
                                   : (detail::gptr_cast(st_tok) + static_cast<size_t>(t) * sst);
            if (full_strip) {
                const int st_off = REUSE_COMB_OFF + ntok * SG_SIZE + t * ST_SG_FLOATS;
                slm[st_off + ln * CONV_ST + 0] = win[1];
                slm[st_off + ln * CONV_ST + 1] = win[2];
                slm[st_off + ln * CONV_ST + 2] = win[3];
                sycl::group_barrier(sg);
                const size_t sb0 = st_base_offset(off, c0);
#pragma unroll
                for (int p = 0; p < CONV_ST; ++p) {
                    dst[sb0 + static_cast<size_t>(p * SG_SIZE + ln)] = slm[st_off + p * SG_SIZE + ln];
                }
            } else if (c < E) {
                const size_t sb = st_base_offset(off, c);
                dst[sb + 0u] = win[1];
                dst[sb + 1u] = win[2];
                dst[sb + 2u] = win[3];
            }
        }
    }
};

template <int TW = 8>
inline sycl::event launch_wide(sycl::queue &q, const WidePlan &plan) {
    static_assert(wide_tw_ok(TW), "ftfw::launch_wide: TW must be 4 or 8");
    detail::require(plan.valid(), "launch_wide: invalid plan");

    const size_t nstrip = strips(plan.E());
    const size_t ntg = wide_tok_groups(plan.ntok(), TW);
    const sycl::nd_range<2> nr(
        sycl::range<2>(ntg * static_cast<size_t>(TW), nstrip * static_cast<size_t>(SG_SIZE)),
        sycl::range<2>(static_cast<size_t>(TW), static_cast<size_t>(SG_SIZE)));
    const size_t slm_n = wide_slm_floats(TW);

    if (plan.has_escale()) {
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(slm_n, h);
            h.parallel_for(nr, FfnTailWideK<true, TW>{plan.y(), plan.escale(), plan.ids(), plan.wts(), plan.mr(),
                                                      plan.cw(), plan.fi(), plan.ffn_out(), plan.out(), plan.ntok(),
                                                      plan.E(), plan.n_expert(), plan.off(), plan.scale(), slm});
        });
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(slm_n, h);
        h.parallel_for(nr, FfnTailWideK<false, TW>{plan.y(), nullptr, nullptr, plan.wts(), plan.mr(), plan.cw(),
                                                   plan.fi(), plan.ffn_out(), plan.out(), plan.ntok(), plan.E(), 0,
                                                   plan.off(), plan.scale(), slm});
    });
}

template <int TW = 8>
inline sycl::event launch_wide_noslm(sycl::queue &q, const WidePlan &plan) {
    static_assert(wide_tw_ok(TW), "ftfw::launch_wide_noslm: TW must be 4 or 8");
    detail::require(plan.valid(), "launch_wide_noslm: invalid plan");

    const size_t nstrip = strips(plan.E());
    const size_t ntg = wide_tok_groups(plan.ntok(), TW);
    const sycl::nd_range<2> nr(
        sycl::range<2>(ntg * static_cast<size_t>(TW), nstrip * static_cast<size_t>(SG_SIZE)),
        sycl::range<2>(static_cast<size_t>(TW), static_cast<size_t>(SG_SIZE)));

    if (plan.has_escale()) {
        return q.parallel_for(
            nr, FfnTailWideNoSlmK<true, TW>{plan.y(), plan.escale(), plan.ids(), plan.wts(), plan.mr(),
                                            plan.cw(), plan.fi(), plan.ffn_out(), plan.out(), plan.ntok(),
                                            plan.E(), plan.n_expert(), plan.off(), plan.scale()});
    }
    return q.parallel_for(
        nr, FfnTailWideNoSlmK<false, TW>{plan.y(), nullptr, nullptr, plan.wts(), plan.mr(), plan.cw(),
                                         plan.fi(), plan.ffn_out(), plan.out(), plan.ntok(), plan.E(), 0,
                                         plan.off(), plan.scale()});
}

inline sycl::event launch_reuse_fast(sycl::queue &q, const ReusePlan &plan) {
    detail::require(plan.valid(), "launch_reuse_fast: invalid plan");

    const size_t nstrip = strips(plan.E());
    const size_t wg_sz = static_cast<size_t>(plan.ntok()) * static_cast<size_t>(SG_SIZE);
    const sycl::nd_range<1> nr(sycl::range<1>(nstrip * wg_sz), sycl::range<1>(wg_sz));
    const size_t slm_n = reuse_slm_floats(plan.ntok());

    auto submit = [&]<bool HAS_ESCALE, bool IS_YSEG>() {
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(slm_n, h);
            h.parallel_for(
                nr, FfnTailReuseFastK<HAS_ESCALE, IS_YSEG>{
                        plan.ys(), plan.sloc(), plan.y(), plan.escale(), plan.ids(), plan.wts(), plan.st_in(),
                        plan.st_out(), plan.cw(), plan.fi(), plan.ffn_out(), plan.out(), plan.st_tok(), plan.ntok(),
                        plan.E(), plan.tiles(), plan.mmax(), plan.n_expert(), plan.off(), plan.sst(), plan.scale(),
                        slm});
        });
    };

    if (plan.is_yseg()) {
        return plan.has_escale() ? submit.template operator()<true, true>()
                                 : submit.template operator()<false, true>();
    }
    return plan.has_escale() ? submit.template operator()<true, false>()
                             : submit.template operator()<false, false>();
}

#endif // INK_FTFW_HOST_ONLY

} // namespace ink::ftfw
