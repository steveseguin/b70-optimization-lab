// attn_prep_nopriv.hpp: Mega-Win #58D — Zero-Private-Stack Scalarized ApoDcNoPrivK & ApoRtNoPrivK<8, DO_BIAS>
// (0 B private, 0 B spill, 128 GRFs, 1-barrier wg_sum_1bar in Q/K/V, 2-barrier R/bias in Dc, 0-barrier bias tile in Rt).
//
// Problem solved:
//   Incumbent apo::ApoDcK and apo::ApoRtK<8, false> (src/attn_prep_opt.hpp) compile to 256 B private stack per thread
//   because:
//     (1) qkv_wg declares `float win[4]` passed by pointer to conv_win/conv_out/conv_save;
//     (2) ApoDcK declares `float r[16]` and bias_tile declares `float bv[16]` + `float rv[8]`;
//     (3) [=] lambdas capture the 240-byte PrepArgs struct and pass `const PrepArgs &` by reference.
//   In addition, ops::wg_sum<128> emits a redundant second barrier even though `slm[0..7]` is never reused.
//
// Design:
//   - Explicit named kernel functor structs `ApoDcNoPrivK` and `ApoRtNoPrivK<RT_BLK, DO_BIAS>` with flat scalar/pointer
//     members, `grf_size<128>`, `[[sycl::reqd_sub_group_size(16)]]`, ZERO C-arrays, ZERO `[&]` lambdas, and ZERO
//     address-taking of `*this`.
//   - Scalarized 4-tap conv window (w0, w1, w2, w3), scalarized R vector (r0..r15), and scalarized bias tile
//     (bv0..bv15, rv0..rv7) keep 100% of hot state in GRF registers.
//   - 1-barrier local-space `wg_sum_1bar` cuts Q/K/V work-groups from 2 -> 1 barrier and Dc R/bias work-groups from
//     3 -> 2 barriers (`slm[0..7]` and `rs[0..15]` are separate local accessors and never rewritten after publish);
//     Rt bias-tile work-groups remain 0-barrier / 0-SLM, and `DO_BIAS=false` specializes the Rc-only path directly.
//   - 100% 0-ULP bit-exact to apo::attn_prep_dc and apo::attn_prep_tiles<8, false> in BOTH FMA and -DINK_NO_FMA.
//
// Define INK_APONP_HOST_ONLY before including to use Plan validation and host_ref::eval without SYCL.
#pragma once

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
#include <type_traits>

#if defined(INK_APONP_HOST_ONLY) && !defined(INK_APO_HOST_ONLY)
#define INK_APO_HOST_ONLY 1
#define INK_APONP_SET_APO_HOST_ONLY 1
#endif
#include "attn_prep_opt.hpp"
#ifdef INK_APONP_SET_APO_HOST_ONLY
#undef INK_APO_HOST_ONLY
#undef INK_APONP_SET_APO_HOST_ONLY
#endif
#ifndef INK_APONP_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::aponp {

inline constexpr int WG = apo::WG;         // 128
inline constexpr int LN = apo::LN;         // 16
inline constexpr int NSGW = apo::NSGW;     // 8
inline constexpr int GRF_SIZE = 128;
inline constexpr int RT_BLK_FIXED = 8;
inline constexpr int MAX_NKVH = 64;        // keeps c * 4 well inside signed int32 parity with incumbent
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_F16 = alignof(uint16_t);

enum class Mode : int {
    Dc = 0, // ApoDcNoPrivK (D segments per R work-group, production D=8)
    Rt = 1, // ApoRtNoPrivK<8, DO_BIAS> (TR=8 rows x S segments bias tile, production S=2, bias_first=true)
};

#ifdef INK_APONP_HOST_ONLY
struct SeqRowHost {
    const float *st_in = nullptr;
    float *st_out = nullptr;
    uint16_t *Kc = nullptr;
    uint16_t *Vc = nullptr;
    const float *tau = nullptr;
    int pos = 0;
    int pad = 0;
};
using SeqRowT = SeqRowHost;
#else
using SeqRowT = fz::SeqRow;
static_assert(sizeof(sycl::half) == sizeof(uint16_t), "sycl::half must be 2 bytes");
static_assert(alignof(sycl::half) == alignof(uint16_t), "sycl::half must be 2-byte aligned");
#endif

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t bytes) noexcept {
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    return bytes <= std::numeric_limits<uintptr_t>::max() - base;
}

inline bool ranges_overlap(const void *a, size_t ab, const void *b, size_t bb) noexcept {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + ab;
    const uintptr_t b1 = b0 + bb;
    return a0 < b1 && b0 < a1;
}

inline bool km_pow2_mask_ok(int km) noexcept {
    if (km < 0) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

inline float mac_host(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even conversion (host reference matching sycl::half(x)).
inline uint16_t f32_to_f16_rne(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        uint32_t nan_m = (mant >> 13) | 0x0200u; // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (nan_m & 0x03FFu));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> Inf
    }
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign); // underflow -> signed zero
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - e; // in [14, 24]
        const uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        const uint32_t round_up = (rem > half) || (rem == half && (q & 1u) != 0u);
        return static_cast<uint16_t>(sign | (q + round_up));
    }
    const uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u) || (rem == 0x1000u && (q & 1u) != 0u);
    const uint32_t h_exp_mant = (static_cast<uint32_t>(e) << 10) + q + round_up;
    return static_cast<uint16_t>(sign | h_exp_mant);
}

inline float sg_sum_lane0_host(const float v[LN]) noexcept {
    float cur[LN], nxt[LN];
    for (int l = 0; l < LN; ++l) cur[l] = v[l];
    for (int o = LN / 2; o > 0; o >>= 1) {
        for (int l = 0; l < LN; ++l) nxt[l] = cur[l] + cur[l ^ o];
        for (int l = 0; l < LN; ++l) cur[l] = nxt[l];
    }
    return cur[0];
}

inline float wg_sum_128_host(const float v[WG]) noexcept {
    float tot = 0.0f;
    for (int s = 0; s < NSGW; ++s) {
        tot += sg_sum_lane0_host(v + s * LN);
    }
    return tot;
}

} // namespace detail

// ---- Immutable Fail-Closed Plan::make --------------------------------------------------------------------------

struct Spec {
    Mode mode = Mode::Dc;
    int D = 8;               // Dc: segments per R work-group (>= 1)
    int TR = RT_BLK_FIXED;   // Rt: rows per bias tile (must be 8)
    int S = 2;               // Rt: segments per bias tile (>= 1)
    bool bias_first = true;  // Rt: bias tiles placed before Q/K/V work-groups

    int ntok = 0;
    int pos0 = 0;
    int nh = 0;
    int nkvh = 0;
    int hd = WG;
    int nr = LN;
    int ext = 0;
    int q0 = 0;
    int tab_live = 0;
    int vld = 0;
    int km = 0x7fffffff;
    int r_head_off = 0;
    int r_head_stride = 0;
    bool full = false;

    float qk_clip = 0.0f;
    float eps = 0.0f;
    float kv_scale = 0.0f;
    float rel_clip_thr = 0.0f;

    const float *tau = nullptr;     size_t tau_cap = 0;
    float *Q = nullptr;             size_t q_cap = 0;
    const float *q_clip = nullptr;  size_t q_clip_cap = 0;
    const float *Kr = nullptr;      size_t kr_cap = 0;
    const float *Vr = nullptr;      size_t vr_cap = 0;
    const float *dynK = nullptr;    size_t dynk_cap = 0;
    const float *dynV = nullptr;    size_t dynv_cap = 0;
    const float *k_conv = nullptr;  size_t k_conv_cap = 0;
    const float *v_conv = nullptr;  size_t v_conv_cap = 0;

    const float *st_in = nullptr;   size_t st_in_cap = 0;
    float *st_out = nullptr;        size_t st_out_cap = 0;
    float *st_tok = nullptr;        size_t st_tok_cap = 0;
    size_t sst = 0;

    float *Kx = nullptr;            size_t kx_cap = 0;
    float *Vx = nullptr;            size_t vx_cap = 0;
    uint16_t *Kc = nullptr;         size_t kc_cap = 0;
    uint16_t *Vc = nullptr;         size_t vc_cap = 0;

    const float *R = nullptr;       size_t r_cap = 0;
    float *Rc = nullptr;            size_t rc_cap = 0;
    const float *rel_clip = nullptr; size_t rel_clip_cap = 0;
    const float *rel_bias = nullptr; size_t rel_bias_cap = 0;
    float *tab = nullptr;           size_t tab_cap = 0;

    const SeqRowT *mr = nullptr;    size_t mr_cap = 0;
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static bool validate(const Spec &s, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (s.mode != Mode::Dc && s.mode != Mode::Rt) return fail("invalid mode");
        if (s.q0 != 0) return fail("q0 != 0 unsupported");
        if (s.mr != nullptr) return fail("mr != nullptr unsupported");
        if (s.tab_live < 0) return fail("tab_live must be >= 0");
        if (s.vld < 0) return fail("vld must be >= 0");
        if (s.km < 0) return fail("km must be >= 0");
        if (!std::isfinite(s.qk_clip) || s.qk_clip < 0.0f) return fail("qk_clip must be finite and >= 0");
        if (!std::isfinite(s.rel_clip_thr) || s.rel_clip_thr < 0.0f) return fail("rel_clip_thr must be finite and >= 0");
        if (!std::isfinite(s.eps) || s.eps < 0.0f) return fail("eps must be finite and >= 0");
        if (!std::isfinite(s.kv_scale)) return fail("kv_scale must be finite");

        apo::Geo g{};
        g.ntok = s.ntok; g.nh = s.nh; g.nkvh = s.nkvh;
        g.hd = s.hd; g.nr = s.nr; g.ext = s.ext; g.tab_live = s.tab_live;
        g.tab = (s.tab != nullptr);
        if (const char *ge = apo::geo_err(g)) return fail(ge);
        if (s.nkvh > MAX_NKVH) return fail("nkvh exceeds MAX_NKVH (64)");

        // r_head_off / r_head_stride check (mirrors fz::prep_r_head_stride)
        if (s.r_head_off < 0 || s.r_head_stride < 0 || (s.r_head_off > 0 && s.r_head_stride == 0)) {
            return fail("invalid r_head_off/r_head_stride");
        }
        const int r_stride = (s.r_head_stride > 0) ? s.r_head_stride : s.nh;
        if (s.r_head_off > r_stride || s.nh > r_stride - s.r_head_off) {
            return fail("r_head_off + nh exceeds r_head_stride");
        }

        // Mode & grid overflow check
        const int nq = s.ntok * s.nh;
        const int nk = s.ntok * s.nkvh;
        const int nch = apo::nseg(g);
        size_t ngroups_sz = 0u;
        if (s.mode == Mode::Dc) {
            if (s.D < 1) return fail("Dc mode requires D >= 1");
            const int ncg = apo::ceil_div_pos(nch, s.D);
            const long long nbias = static_cast<long long>(nq) * ncg;
            const long long ngrp = static_cast<long long>(nq) + 2LL * nk + nbias;
            if (nbias > INT_MAX || ngrp > INT_MAX) return fail("Dc grid overflow");
            ngroups_sz = static_cast<size_t>(ngrp);
        } else {
            if (s.TR != RT_BLK_FIXED) return fail("Rt mode requires TR == 8");
            if (s.S < 1) return fail("Rt mode requires S >= 1");
            const int nrt = apo::ceil_div_pos(nq, s.TR);
            const int nsgp = apo::ceil_div_pos(nch, s.S);
            const long long nbias = static_cast<long long>(nrt) * nsgp;
            const long long nrow = static_cast<long long>(nq) + 2LL * nk;
            const long long ngrp = nbias + nrow;
            if (nbias > INT_MAX || nrow > INT_MAX || ngrp > INT_MAX) return fail("Rt grid overflow");
            ngroups_sz = static_cast<size_t>(ngrp);
        }
        size_t total_wi = 0u;
        if (!detail::mul_ok(ngroups_sz, static_cast<size_t>(WG), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("total work-items overflow INT_MAX");
        }

        const size_t kd = static_cast<size_t>(s.nkvh) * static_cast<size_t>(WG);
        const size_t st_need = 2u * kd * 3u;

        // Required non-null pointers (mr is already rejected above)
        if (!s.Q || !s.q_clip || !s.Kr || !s.Vr || !s.k_conv || !s.v_conv ||
            !s.st_in || !s.st_out || !s.Kc || !s.Vc ||
            !s.R || !s.Rc || !s.rel_clip) {
            return fail("required buffer pointer is null");
        }
        if (s.full) {
            if (!s.dynK || !s.dynV) return fail("full attention requires dynK and dynV");
            if (!s.tau) return fail("full attention requires tau");
        }
        if (s.tab && !s.rel_bias) return fail("tab != nullptr requires rel_bias");
        if (s.pos0 < 0 || static_cast<int64_t>(s.pos0) + static_cast<int64_t>(s.ntok - 1) > INT_MAX) {
            return fail("pos0 + ntok - 1 out of valid non-negative int range");
        }
        if (s.ntok > 1) {
            if (!detail::km_pow2_mask_ok(s.km) ||
                static_cast<uint64_t>(s.ntok) > static_cast<uint64_t>(static_cast<uint32_t>(s.km)) + 1ull) {
                return fail("km ring mask causes slot collision across ntok > 1");
            }
        }
        if (s.st_tok && s.ntok > 1 && s.sst < st_need) {
            return fail("sst smaller than per-token conv state size (2*nkvh*128*3)");
        }

        // Helper to check alignment, byte overflow, min capacity, and 64-bit address-space wrap
        auto check_buf = [&](const void *p, size_t cap, size_t need, size_t elem_sz, size_t align,
                             size_t &need_b_out) noexcept -> bool {
            if (!detail::aligned_ok(p, align)) return fail("buffer pointer misaligned");
            size_t cap_b = 0u, need_b = 0u;
            if (!detail::mul_ok(cap, elem_sz, cap_b) || !detail::mul_ok(need, elem_sz, need_b)) {
                return fail("buffer capacity byte overflow");
            }
            if (cap < need) return fail("buffer capacity smaller than required elements");
            if (!detail::range_ok(p, cap_b)) return fail("buffer capacity span wraps 64-bit address space");
            need_b_out = need_b;
            return true;
        };

        size_t q_need = 0u, q_b = 0u, qclip_b = 0u, kr_need = 0u, kr_b = 0u, vr_b = 0u;
        size_t kc_conv_need = 0u, kconv_b = 0u, vconv_b = 0u;
        size_t dyn_need = 0u, dynk_b = 0u, dynv_b = 0u, tau_b = 0u;
        size_t stin_b = 0u, stout_b = 0u, sttok_b = 0u, kx_b = 0u, vx_b = 0u, kc_b = 0u, vc_b = 0u;
        size_t r_need = 0u, r_b = 0u, rc_need = 0u, rc_b = 0u, rclip_b = 0u, rbias_b = 0u, tab_b = 0u;

        if (!detail::mul_ok(static_cast<size_t>(nq), static_cast<size_t>(WG), q_need) ||
            !detail::mul_ok(static_cast<size_t>(s.ntok), kd, kr_need) ||
            !detail::mul_ok(kd, 4u, kc_conv_need) ||
            !detail::mul_ok(static_cast<size_t>(nk), 4u, dyn_need) ||
            !detail::mul_ok(static_cast<size_t>(nq), static_cast<size_t>(LN), rc_need)) {
            return fail("element count overflow");
        }
        {
            size_t t0 = 0u, t1 = 0u;
            if (!detail::mul_ok(static_cast<size_t>(s.ntok - 1), static_cast<size_t>(r_stride), t0) ||
                !detail::add_ok(t0, static_cast<size_t>(s.r_head_off + s.nh), t1) ||
                !detail::mul_ok(t1, static_cast<size_t>(LN), r_need)) {
                return fail("R element count overflow");
            }
        }

        if (!check_buf(s.Q, s.q_cap, q_need, sizeof(float), ALIGN_F32, q_b)) return false;
        if (!check_buf(s.q_clip, s.q_clip_cap, static_cast<size_t>(s.nh) * WG, sizeof(float), ALIGN_F32, qclip_b)) return false;
        if (!check_buf(s.Kr, s.kr_cap, kr_need, sizeof(float), ALIGN_F32, kr_b)) return false;
        if (!check_buf(s.Vr, s.vr_cap, kr_need, sizeof(float), ALIGN_F32, vr_b)) return false;
        if (!check_buf(s.k_conv, s.k_conv_cap, kc_conv_need, sizeof(float), ALIGN_F32, kconv_b)) return false;
        if (!check_buf(s.v_conv, s.v_conv_cap, kc_conv_need, sizeof(float), ALIGN_F32, vconv_b)) return false;

        if (s.full) {
            if (!check_buf(s.dynK, s.dynk_cap, dyn_need, sizeof(float), ALIGN_F32, dynk_b)) return false;
            if (!check_buf(s.dynV, s.dynv_cap, dyn_need, sizeof(float), ALIGN_F32, dynv_b)) return false;
            if (!check_buf(s.tau, s.tau_cap, static_cast<size_t>(s.ntok), sizeof(float), ALIGN_F32, tau_b)) return false;
        }
        if (s.Kx) {
            if (!check_buf(s.Kx, s.kx_cap, kr_need, sizeof(float), ALIGN_F32, kx_b)) return false;
        }
        if (s.Vx) {
            if (!check_buf(s.Vx, s.vx_cap, kr_need, sizeof(float), ALIGN_F32, vx_b)) return false;
        }
        if (!check_buf(s.st_in, s.st_in_cap, st_need, sizeof(float), ALIGN_F32, stin_b)) return false;
        if (!check_buf(s.st_out, s.st_out_cap, st_need, sizeof(float), ALIGN_F32, stout_b)) return false;
        if (s.st_tok && s.ntok > 1) {
            size_t off_last = 0u, sttok_need = 0u;
            if (!detail::mul_ok(static_cast<size_t>(s.ntok - 2), s.sst, off_last) ||
                !detail::add_ok(off_last, st_need, sttok_need)) {
                return fail("st_tok size overflow");
            }
            if (!check_buf(s.st_tok, s.st_tok_cap, sttok_need, sizeof(float), ALIGN_F32, sttok_b)) return false;
        }
        int max_slot = 0;
        for (int t = 0; t < s.ntok; ++t) {
            const int sl = (s.pos0 + t) & s.km;
            if (sl > max_slot) max_slot = sl;
        }
        size_t kc_need = 0u, vc_need = 0u;
        if (!detail::mul_ok(static_cast<size_t>(max_slot) + 1u, kd, kc_need)) return fail("Kc size overflow");
        if (s.vld > 0) {
            if (s.vld <= max_slot) return fail("vld <= max cache slot");
            if (!detail::mul_ok(kd, static_cast<size_t>(s.vld), vc_need)) return fail("Vc size overflow");
        } else {
            vc_need = kc_need;
        }
        if (!check_buf(s.Kc, s.kc_cap, kc_need, sizeof(uint16_t), ALIGN_F16, kc_b)) return false;
        if (!check_buf(s.Vc, s.vc_cap, vc_need, sizeof(uint16_t), ALIGN_F16, vc_b)) return false;

        if (!check_buf(s.R, s.r_cap, r_need, sizeof(float), ALIGN_F32, r_b)) return false;
        if (!check_buf(s.Rc, s.rc_cap, rc_need, sizeof(float), ALIGN_F32, rc_b)) return false;
        if (!check_buf(s.rel_clip, s.rel_clip_cap, static_cast<size_t>(s.nh) * LN, sizeof(float), ALIGN_F32, rclip_b)) return false;
        if (s.tab) {
            size_t rbias_need = 0u, tab_need = 0u;
            if (!detail::mul_ok(static_cast<size_t>(nch) * WG, static_cast<size_t>(LN), rbias_need) ||
                !detail::mul_ok(static_cast<size_t>(nq), static_cast<size_t>(s.ext), tab_need)) {
                return fail("rel_bias/tab size overflow");
            }
            if (!check_buf(s.rel_bias, s.rel_bias_cap, rbias_need, sizeof(float), ALIGN_F32, rbias_b)) return false;
            if (!check_buf(s.tab, s.tab_cap, tab_need, sizeof(float), ALIGN_F32, tab_b)) return false;
        }

        // Strict non-overlap among outputs and between outputs and read-only inputs.
        // Exception: exact st_out == st_in is safe when ntok == 1 (single token reads & overwrites its own channel c).
        struct Span { const void *p; size_t b; };
        const Span outs[9] = {
            {s.Q, q_b},
            {s.st_out, stout_b},
            {(s.ntok <= 1) ? nullptr : s.st_tok, sttok_b},
            {s.Kx, kx_b},
            {s.Vx, vx_b},
            {s.Kc, kc_b},
            {s.Vc, vc_b},
            {s.Rc, rc_b},
            {s.tab, tab_b},
        };
        const Span ins[12] = {
            {s.q_clip, qclip_b},
            {s.Kr, kr_b},
            {s.Vr, vr_b},
            {s.full ? s.dynK : nullptr, dynk_b},
            {s.full ? s.dynV : nullptr, dynv_b},
            {s.k_conv, kconv_b},
            {s.v_conv, vconv_b},
            {s.st_in, stin_b},
            {s.full ? s.tau : nullptr, tau_b},
            {s.R, r_b},
            {s.rel_clip, rclip_b},
            {s.tab ? s.rel_bias : nullptr, rbias_b},
        };
        for (int i = 0; i < 9; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                if (detail::ranges_overlap(outs[i].p, outs[i].b, outs[j].p, outs[j].b)) {
                    return fail("output buffers overlap");
                }
            }
        }
        for (int o = 0; o < 9; ++o) {
            for (int i = 0; i < 12; ++i) {
                if (o == 1 && i == 7 && s.ntok == 1 && s.st_out == s.st_in) continue; // safe exact in-place for ntok==1
                if (detail::ranges_overlap(outs[o].p, outs[o].b, ins[i].p, ins[i].b)) {
                    return fail("output buffer overlaps input buffer");
                }
            }
        }
        return true;
    }

    static Plan make(const Spec &s) {
        const char *why = nullptr;
        if (!validate(s, &why)) {
            throw std::invalid_argument(std::string("ink::aponp::Plan::make: ") + (why ? why : "invalid spec"));
        }
        return Plan(s);
    }

    const Spec &spec() const noexcept { return s_; }
    int nq() const noexcept { return nq_; }
    int nk() const noexcept { return nk_; }
    int nch() const noexcept { return nch_; }
    int r_stride() const noexcept { return r_stride_; }
    const apo::DcPlan &dc() const noexcept { return dc_; }
    const apo::RtPlan &rt() const noexcept { return rt_; }
    int ngroups() const noexcept { return s_.mode == Mode::Dc ? dc_.ngroups : rt_.ngroups; }
    size_t global_wi() const noexcept { return static_cast<size_t>(ngroups()) * static_cast<size_t>(WG); }

  private:
    explicit Plan(const Spec &s) noexcept : s_(s) {
        apo::Geo g{};
        g.ntok = s.ntok; g.nh = s.nh; g.nkvh = s.nkvh;
        g.hd = s.hd; g.nr = s.nr; g.ext = s.ext; g.tab_live = s.tab_live;
        g.tab = (s.tab != nullptr);
        nq_ = s.ntok * s.nh;
        nk_ = s.ntok * s.nkvh;
        nch_ = apo::nseg(g);
        r_stride_ = (s.r_head_stride > 0) ? s.r_head_stride : s.nh;
        if (s.mode == Mode::Dc) {
            dc_ = apo::dc_plan(g, s.D);
        } else {
            rt_ = apo::rt_plan(g, s.TR, s.S, false, s.bias_first);
        }
    }

    Spec s_;
    int nq_ = 0;
    int nk_ = 0;
    int nch_ = 0;
    int r_stride_ = 0;
    apo::DcPlan dc_{};
    apo::RtPlan rt_{};
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host Reference (exact mirror of ApoDcK / ApoRtK<8, false>) -------------------------------------------

namespace host_ref {

inline void eval(const Plan &p) {
    const Spec &s = p.spec();
    const int nq = p.nq(), nk = p.nk(), nch = p.nch(), r_stride = p.r_stride();
    const int kd = s.nkvh * WG;

    // 1. Q rows (in-place)
    for (int g = 0; g < nq; ++g) {
        const int t = g / s.nh, hh = g % s.nh;
        float *row = s.Q + static_cast<size_t>(g) * WG;
        float v[WG], sq[WG];
        for (int l = 0; l < WG; ++l) {
            v[l] = row[l] * s.q_clip[static_cast<size_t>(hh) * WG + l];
            sq[l] = v[l] * v[l];
        }
        const float tot = detail::wg_sum_128_host(sq);
        const float norm = std::sqrt(tot) * 1.0f + 1e-6f;
        const float f = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
        for (int l = 0; l < WG; ++l) {
            float x = v[l] * f;
            if (s.full) x = x * s.tau[t];
            row[l] = x;
        }
    }

    // 2. K and V rows
    for (int isv = 0; isv < 2; ++isv) {
        const float *xr = isv ? s.Vr : s.Kr;
        const float *wc = isv ? s.v_conv : s.k_conv;
        const float *dyn = s.full ? (isv ? s.dynV : s.dynK) : nullptr;
        float *kvx = isv ? s.Vx : s.Kx;
        const int off = isv ? kd : 0;

        for (int g = 0; g < nk; ++g) {
            const int t = g / s.nkvh, hh = g % s.nkvh;
            const float *dt = dyn ? (dyn + static_cast<size_t>(t) * s.nkvh * 4 + hh * 4) : nullptr;
            float w1a[WG], w2a[WG], w3a[WG], va[WG], sqa[WG];
            for (int l = 0; l < WG; ++l) {
                const int c = hh * WG + l;
                const float *st = s.st_in + static_cast<size_t>(off + c) * 3u;
                const int t0 = t - 3, t1 = t - 2, t2 = t - 1;
                const float w0 = t0 >= 0 ? xr[static_cast<size_t>(t0) * kd + c] : st[3 + t0];
                const float w1 = t1 >= 0 ? xr[static_cast<size_t>(t1) * kd + c] : st[3 + t1];
                const float w2 = t2 >= 0 ? xr[static_cast<size_t>(t2) * kd + c] : st[3 + t2];
                const float w3 = xr[static_cast<size_t>(t) * kd + c];
                w1a[l] = w1; w2a[l] = w2; w3a[l] = w3;
                float acc = 0.0f;
                acc = detail::mac_host(acc, w0, wc[static_cast<size_t>(c) * 4 + 0]);
                acc = detail::mac_host(acc, w1, wc[static_cast<size_t>(c) * 4 + 1]);
                acc = detail::mac_host(acc, w2, wc[static_cast<size_t>(c) * 4 + 2]);
                acc = detail::mac_host(acc, w3, wc[static_cast<size_t>(c) * 4 + 3]);
                if (dt) {
                    const float p0 = w3 * dt[0]; acc = acc + p0;
                    const float p1 = w2 * dt[1]; acc = acc + p1;
                    const float p2 = w1 * dt[2]; acc = acc + p2;
                    const float p3 = w0 * dt[3]; acc = acc + p3;
                }
                va[l] = (w3 + acc) * s.kv_scale;
                sqa[l] = va[l] * va[l];
            }
            const float tot = detail::wg_sum_128_host(sqa);
            float factor = 0.0f;
            if (!isv) {
                const float norm = std::sqrt(tot) * 1.0f + 1e-6f;
                factor = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
            } else {
                factor = 1.0f / std::sqrt(tot / static_cast<float>(WG) + s.eps);
            }
            const int slot = (s.pos0 + t) & s.km;
            for (int l = 0; l < WG; ++l) {
                const int c = hh * WG + l;
                const float x = va[l] * factor;
                if (kvx) kvx[static_cast<size_t>(t) * kd + c] = x;
                const uint16_t hx = detail::f32_to_f16_rne(x);
                if (isv && s.vld > 0) s.Vc[static_cast<size_t>(c) * s.vld + slot] = hx;
                else (isv ? s.Vc : s.Kc)[static_cast<size_t>(slot) * kd + c] = hx;
                float *dst_st = nullptr;
                if (t == s.ntok - 1) dst_st = s.st_out;
                else if (s.st_tok) dst_st = s.st_tok + static_cast<size_t>(t) * s.sst;
                if (dst_st) {
                    dst_st[static_cast<size_t>(off + c) * 3u + 0u] = w1a[l];
                    dst_st[static_cast<size_t>(off + c) * 3u + 1u] = w2a[l];
                    dst_st[static_cast<size_t>(off + c) * 3u + 2u] = w3a[l];
                }
            }
        }
    }

    // 3. R clip -> Rc and optional rel_bias table [0, nch * 128)
    for (int row = 0; row < nq; ++row) {
        const int t = row / s.nh, hh = row % s.nh;
        const float *rrow = s.R + (static_cast<size_t>(t) * static_cast<size_t>(r_stride) +
                                   static_cast<size_t>(s.r_head_off + hh)) * LN;
        float v[LN], sq[LN], rc_v[LN];
        for (int l = 0; l < LN; ++l) {
            v[l] = rrow[l] * s.rel_clip[static_cast<size_t>(hh) * LN + l];
            sq[l] = v[l] * v[l];
        }
        float tot = 0.0f;
        tot += detail::sg_sum_lane0_host(sq);
        for (int k = 1; k < NSGW; ++k) tot += 0.0f;
        const float norm = std::sqrt(tot) * 1.0f + 1e-6f;
        const float f = std::clamp(s.rel_clip_thr / norm, 0.0f, 1.0f);
        for (int l = 0; l < LN; ++l) {
            float x = v[l] * f;
            if (s.full) x = x * s.tau[t];
            s.Rc[static_cast<size_t>(row) * LN + l] = x;
            rc_v[l] = x;
        }
        if (s.tab) {
            for (int seg = 0; seg < nch; ++seg) {
                for (int l = 0; l < WG; ++l) {
                    const int dd = seg * WG + l;
                    const float *b = s.rel_bias + static_cast<size_t>(dd) * LN;
                    float acc = 0.0f;
                    for (int i = 0; i < LN; ++i) acc = detail::mac_host(acc, b[i], rc_v[i]);
                    s.tab[static_cast<size_t>(row) * s.ext + dd] = acc;
                }
            }
        }
    }
}

} // namespace host_ref

// ---- Zero-Private-Stack Device Kernels -------------------------------------------------------------------------

#ifndef INK_APONP_HOST_ONLY

namespace detail {

// 1-barrier local-space work-group sum over WG=128 (8 sub-groups of 16): bit-identical to ops::wg_sum<128>
// when `slm[0..7]` is written once per WG lifetime.
[[gnu::always_inline]] inline float wg_sum_1bar(sycl::nd_item<1> it, float v, float *slm) {
    const auto sg = it.get_sub_group();
    v = sg_sum(sg, v);
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0u) slm[sid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < NSGW; ++i) t += slm[i];
    return t;
}

[[gnu::always_inline]] inline float sg_sum0_dev(sycl::sub_group sg, float v) {
    return sycl::group_broadcast(sg, sg_sum(sg, v), 0);
}

[[gnu::always_inline]] inline float conv_out4(float w0, float w1, float w2, float w3,
                                              const float *wc, int c, const float *dt, float kv_scale) {
    float s = 0.0f;
    const size_t base = static_cast<size_t>(c) * 4u;
    s = mac(s, w0, wc[base + 0u]);
    s = mac(s, w1, wc[base + 1u]);
    s = mac(s, w2, wc[base + 2u]);
    s = mac(s, w3, wc[base + 3u]);
    if (dt) {
        s = s + w3 * dt[0];
        s = s + w2 * dt[1];
        s = s + w1 * dt[2];
        s = s + w0 * dt[3];
    }
    return (w3 + s) * kv_scale;
}

[[gnu::always_inline]] inline void conv_save4(float *st, int off, int c, float w1, float w2, float w3) {
    const size_t base = static_cast<size_t>(off + c) * 3u;
    st[base + 0u] = w1;
    st[base + 1u] = w2;
    st[base + 2u] = w3;
}

// Scalarized zero-private Q / K / V work-group row (1 barrier via wg_sum_1bar, ZERO C-arrays, flat scalar args).
[[gnu::always_inline]] inline void qkv_wg_nopriv(
    sycl::nd_item<1> it, int g, int l, float *slm,
    int ntok, int pos0, int nh, int nkvh, int nq, int nk, int vld, int km, bool full,
    float qk_clip, float eps, float kv_scale,
    const float *tau, float *Q, const float *q_clip,
    const float *Kr, const float *Vr, const float *dynK, const float *dynV,
    const float *k_conv, const float *v_conv,
    const float *st_in, float *st_out, float *st_tok, size_t sst,
    float *Kx, float *Vx, sycl::half *Kc, sycl::half *Vc) {
    const int kd = nkvh * WG;
    if (g < nq) {
        const int t = g / nh, hh = g % nh;
        float *row = Q + static_cast<size_t>(g) * WG;
        const float v = row[l] * q_clip[static_cast<size_t>(hh) * WG + l];
        const float norm = sycl::sqrt(wg_sum_1bar(it, v * v, slm)) * 1.0f + 1e-6f;
        const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
        float x = v * f;
        if (full) x = x * tau[t];
        row[l] = x;
        return;
    }
    g -= nq;
    const bool isv = g >= nk;
    if (isv) g -= nk;
    const int t = g / nkvh, hh = g % nkvh, c = hh * WG + l;
    const float *xr = isv ? Vr : Kr;
    const float *dyn = full ? (isv ? dynV : dynK) : nullptr;
    const int off = isv ? kd : 0;

    const float *st = st_in + static_cast<size_t>(off + c) * 3u;
    const int t0 = t - 3, t1 = t - 2, t2 = t - 1;
    const float w0 = (t0 >= 0) ? xr[static_cast<size_t>(t0) * kd + c] : st[3 + t0];
    const float w1 = (t1 >= 0) ? xr[static_cast<size_t>(t1) * kd + c] : st[3 + t1];
    const float w2 = (t2 >= 0) ? xr[static_cast<size_t>(t2) * kd + c] : st[3 + t2];
    const float w3 = xr[static_cast<size_t>(t) * kd + c];

    const float *dt = dyn ? (dyn + static_cast<size_t>(t) * nkvh * 4 + hh * 4) : nullptr;
    const float v = conv_out4(w0, w1, w2, w3, isv ? v_conv : k_conv, c, dt, kv_scale);
    const float tot = wg_sum_1bar(it, v * v, slm);

    float x;
    if (!isv) {
        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
        x = v * f;
    } else {
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(WG) + eps);
        x = v * scale;
    }

    prep_kv_store(isv ? Vx : Kx, static_cast<size_t>(t) * kd + c, x);
    const int slot = (pos0 + t) & km;
    if (isv && vld > 0) Vc[static_cast<size_t>(c) * vld + slot] = sycl::half(x);
    else (isv ? Vc : Kc)[static_cast<size_t>(slot) * kd + c] = sycl::half(x);

    if (t == ntok - 1) conv_save4(st_out, off, c, w1, w2, w3);
    else if (st_tok) conv_save4(st_tok + static_cast<size_t>(t) * sst, off, c, w1, w2, w3);
}

[[gnu::always_inline]] inline float clip_r_row_sg(
    sycl::sub_group sg, int g, int ln, bool write_rc,
    int nh, int r_head_off, int r_stride, bool full, float rel_clip_thr,
    const float *R, float *Rc, const float *rel_clip, const float *tau) {
    const int t = g / nh, hh = g % nh;
    const float v = R[(static_cast<size_t>(t) * static_cast<size_t>(r_stride) +
                       static_cast<size_t>(r_head_off + hh)) * LN + ln] *
                    rel_clip[static_cast<size_t>(hh) * LN + ln];
    float tot = 0.0f;
    tot += sg_sum0_dev(sg, v * v);
#pragma unroll
    for (int k = 1; k < NSGW; ++k) tot += 0.0f; // matches wg_sum<128> sub-groups 1..7 (+0)
    const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
    const float f = sycl::clamp(rel_clip_thr / norm, 0.0f, 1.0f);
    float x = v * f;
    if (full) x = x * tau[t];
    if (write_rc) Rc[static_cast<size_t>(g) * LN + ln] = x;
    return x;
}

[[gnu::always_inline]] inline float dot16_bcast(
    sycl::sub_group sg, float rv,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7,
    float b8, float b9, float b10, float b11, float b12, float b13, float b14, float b15) {
    float acc = 0.0f;
    acc = mac(acc, b0,  sycl::group_broadcast(sg, rv, 0));
    acc = mac(acc, b1,  sycl::group_broadcast(sg, rv, 1));
    acc = mac(acc, b2,  sycl::group_broadcast(sg, rv, 2));
    acc = mac(acc, b3,  sycl::group_broadcast(sg, rv, 3));
    acc = mac(acc, b4,  sycl::group_broadcast(sg, rv, 4));
    acc = mac(acc, b5,  sycl::group_broadcast(sg, rv, 5));
    acc = mac(acc, b6,  sycl::group_broadcast(sg, rv, 6));
    acc = mac(acc, b7,  sycl::group_broadcast(sg, rv, 7));
    acc = mac(acc, b8,  sycl::group_broadcast(sg, rv, 8));
    acc = mac(acc, b9,  sycl::group_broadcast(sg, rv, 9));
    acc = mac(acc, b10, sycl::group_broadcast(sg, rv, 10));
    acc = mac(acc, b11, sycl::group_broadcast(sg, rv, 11));
    acc = mac(acc, b12, sycl::group_broadcast(sg, rv, 12));
    acc = mac(acc, b13, sycl::group_broadcast(sg, rv, 13));
    acc = mac(acc, b14, sycl::group_broadcast(sg, rv, 14));
    acc = mac(acc, b15, sycl::group_broadcast(sg, rv, 15));
    return acc;
}

} // namespace detail

// ---- Kernel 1: ApoDcNoPrivK (0 B private, 0 B spill, 128 GRFs, 1-bar Q/K/V, 2-bar Dc R/bias) -------------------

struct ApoDcNoPrivK {
    // Flat scalar/pointer fields (ZERO C-arrays, ZERO [&] lambdas, NEVER take address of *this)
    int ntok, pos0, nh, nkvh, ext, vld, km, r_head_off, r_stride;
    int nq, nk, nch, D, ncg;
    bool full;
    float qk_clip, eps, kv_scale, rel_clip_thr;
    const float *tau;
    float *Q;
    const float *q_clip;
    const float *Kr, *Vr, *dynK, *dynV, *k_conv, *v_conv;
    const float *st_in;
    float *st_out, *st_tok;
    size_t sst;
    float *Kx, *Vx;
    sycl::half *Kc, *Vc;
    const float *R;
    float *Rc;
    const float *rel_clip, *rel_bias;
    float *tab;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> rs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(LN)]] void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int l = static_cast<int>(it.get_local_id(0));
        if (g < nq + 2 * nk) {
            detail::qkv_wg_nopriv(
                it, g, l, &slm[0],
                ntok, pos0, nh, nkvh, nq, nk, vld, km, full,
                qk_clip, eps, kv_scale,
                tau, Q, q_clip, Kr, Vr, dynK, dynV, k_conv, v_conv,
                st_in, st_out, st_tok, sst, Kx, Vx, Kc, Vc);
            return;
        }
        const int gb = g - nq - 2 * nk;
        const int cg = gb % ncg;
        const int row_idx = gb / ncg;
        const int seg0 = cg * D;
        const int rem = nch - seg0;
        const int seg1 = seg0 + (rem < D ? rem : D);

        const int t = row_idx / nh, hh = row_idx % nh;
        const float *rrow = R + (static_cast<size_t>(t) * static_cast<size_t>(r_stride) +
                                 static_cast<size_t>(r_head_off + hh)) * LN;
        const float v = (l < LN) ? (rrow[l] * rel_clip[static_cast<size_t>(hh) * LN + l]) : 0.0f;
        // Barrier 1 (local-space): wg_sum_1bar publishes & reduces slm[0..7]. slm is never written again.
        const float norm = sycl::sqrt(detail::wg_sum_1bar(it, v * v, &slm[0])) * 1.0f + 1e-6f;
        const float f = sycl::clamp(rel_clip_thr / norm, 0.0f, 1.0f);
        if (l < LN) {
            float x = v * f;
            if (full) x = x * tau[t];
            if (seg0 == 0) Rc[static_cast<size_t>(row_idx) * LN + l] = x;
            rs[l] = x;
        }
        if (!tab) return;
        // Barrier 2 (local-space): publish separate rs[0..15] before all 128 lanes read scalar r0..r15.
        it.barrier(sycl::access::fence_space::local_space);
        const float r0  = rs[0],  r1  = rs[1],  r2  = rs[2],  r3  = rs[3];
        const float r4  = rs[4],  r5  = rs[5],  r6  = rs[6],  r7  = rs[7];
        const float r8  = rs[8],  r9  = rs[9],  r10 = rs[10], r11 = rs[11];
        const float r12 = rs[12], r13 = rs[13], r14 = rs[14], r15 = rs[15];

#pragma unroll 2
        for (int seg = seg0; seg < seg1; ++seg) {
            const int dd = seg * WG + l;
            const float *b = rel_bias + static_cast<size_t>(dd) * LN;
            float s = 0.0f;
            s = mac(s, b[0],  r0);  s = mac(s, b[1],  r1);  s = mac(s, b[2],  r2);  s = mac(s, b[3],  r3);
            s = mac(s, b[4],  r4);  s = mac(s, b[5],  r5);  s = mac(s, b[6],  r6);  s = mac(s, b[7],  r7);
            s = mac(s, b[8],  r8);  s = mac(s, b[9],  r9);  s = mac(s, b[10], r10); s = mac(s, b[11], r11);
            s = mac(s, b[12], r12); s = mac(s, b[13], r13); s = mac(s, b[14], r14); s = mac(s, b[15], r15);
            tab[static_cast<size_t>(row_idx) * ext + dd] = s;
        }
    }
};

// ---- Kernel 2: ApoRtNoPrivK<RT_BLK, DO_BIAS> (0 B private, 0 B spill, 128 GRFs, 1-bar Q/K/V, 0-bar bias tile) -

template <int RT_BLK, bool DO_BIAS>
struct ApoRtNoPrivK {
    static_assert(RT_BLK == RT_BLK_FIXED, "ink::aponp::ApoRtNoPrivK: RT_BLK must be 8");

    int ntok, pos0, nh, nkvh, ext, vld, km, r_head_off, r_stride;
    int nq, nk, nch, S, nsgp, nbias, nrow;
    bool full, bias_first;
    float qk_clip, eps, kv_scale, rel_clip_thr;
    const float *tau;
    float *Q;
    const float *q_clip;
    const float *Kr, *Vr, *dynK, *dynV, *k_conv, *v_conv;
    const float *st_in;
    float *st_out, *st_tok;
    size_t sst;
    float *Kx, *Vx;
    sycl::half *Kc, *Vc;
    const float *R;
    float *Rc;
    const float *rel_clip, *rel_bias;
    float *tab;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(LN)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int s = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const bool is_bias = bias_first ? (wg < nbias) : (wg >= nrow);
        if (!is_bias) {
            const int row_wg = bias_first ? (wg - nbias) : wg;
            detail::qkv_wg_nopriv(
                it, row_wg, static_cast<int>(it.get_local_id(0)), &slm[0],
                ntok, pos0, nh, nkvh, nq, nk, vld, km, full,
                qk_clip, eps, kv_scale,
                tau, Q, q_clip, Kr, Vr, dynK, dynV, k_conv, v_conv,
                st_in, st_out, st_tok, sst, Kx, Vx, Kc, Vc);
            return;
        }

        // Bias-tile work-group: 0 barriers, 0 SLM, 100% scalar GRF state!
        const int bt = bias_first ? wg : (wg - nrow);
        const int rt = bt / nsgp;
        const int sp = bt % nsgp;
        const int g0 = rt * RT_BLK;
        const int rem_g = nq - g0;
        const int g1 = g0 + (rem_g < RT_BLK ? rem_g : RT_BLK);
        const bool is_rc_tile = (sp == 0);

        if constexpr (!DO_BIAS) {
            // Rc-only specialization: RT_BLK == 8 == NSGW => sub-group s owns solely row r = s!
            const int g = g0 + s;
            if (g < g1) {
                (void)detail::clip_r_row_sg(
                    sg, g, ln, is_rc_tile,
                    nh, r_head_off, r_stride, full, rel_clip_thr,
                    R, Rc, rel_clip, tau);
            }
            return;
        } else {
            const int seg0 = sp * S;
            const int rem_s = nch - seg0;
            const int seg1 = seg0 + (rem_s < S ? rem_s : S);
            const bool write_rc = is_rc_tile && (s == 0);

            // Preload first segment's 16 rel_bias values into scalar GRFs to overlap R clip latency.
            const int dd0 = seg0 * WG + s * LN + ln;
            const float *b0p = rel_bias + static_cast<size_t>(dd0) * LN;
            float bv0  = b0p[0],  bv1  = b0p[1],  bv2  = b0p[2],  bv3  = b0p[3];
            float bv4  = b0p[4],  bv5  = b0p[5],  bv6  = b0p[6],  bv7  = b0p[7];
            float bv8  = b0p[8],  bv9  = b0p[9],  bv10 = b0p[10], bv11 = b0p[11];
            float bv12 = b0p[12], bv13 = b0p[13], bv14 = b0p[14], bv15 = b0p[15];

            // Scalarized 8-row clip into rv0..rv7 (ZERO float rv[8] array!).
            const float rv0 = (g0 + 0 < g1) ? detail::clip_r_row_sg(sg, g0 + 0, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv1 = (g0 + 1 < g1) ? detail::clip_r_row_sg(sg, g0 + 1, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv2 = (g0 + 2 < g1) ? detail::clip_r_row_sg(sg, g0 + 2, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv3 = (g0 + 3 < g1) ? detail::clip_r_row_sg(sg, g0 + 3, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv4 = (g0 + 4 < g1) ? detail::clip_r_row_sg(sg, g0 + 4, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv5 = (g0 + 5 < g1) ? detail::clip_r_row_sg(sg, g0 + 5, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv6 = (g0 + 6 < g1) ? detail::clip_r_row_sg(sg, g0 + 6, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;
            const float rv7 = (g0 + 7 < g1) ? detail::clip_r_row_sg(sg, g0 + 7, ln, write_rc, nh, r_head_off, r_stride, full, rel_clip_thr, R, Rc, rel_clip, tau) : 0.0f;

            for (int seg = seg0; seg < seg1; ++seg) {
                const int dd = seg * WG + s * LN + ln;
                if (seg != seg0) {
                    const float *bp = rel_bias + static_cast<size_t>(dd) * LN;
                    bv0  = bp[0];  bv1  = bp[1];  bv2  = bp[2];  bv3  = bp[3];
                    bv4  = bp[4];  bv5  = bp[5];  bv6  = bp[6];  bv7  = bp[7];
                    bv8  = bp[8];  bv9  = bp[9];  bv10 = bp[10]; bv11 = bp[11];
                    bv12 = bp[12]; bv13 = bp[13]; bv14 = bp[14]; bv15 = bp[15];
                }
                if (g0 + 0 < g1) tab[static_cast<size_t>(g0 + 0) * ext + dd] = detail::dot16_bcast(sg, rv0, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 1 < g1) tab[static_cast<size_t>(g0 + 1) * ext + dd] = detail::dot16_bcast(sg, rv1, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 2 < g1) tab[static_cast<size_t>(g0 + 2) * ext + dd] = detail::dot16_bcast(sg, rv2, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 3 < g1) tab[static_cast<size_t>(g0 + 3) * ext + dd] = detail::dot16_bcast(sg, rv3, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 4 < g1) tab[static_cast<size_t>(g0 + 4) * ext + dd] = detail::dot16_bcast(sg, rv4, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 5 < g1) tab[static_cast<size_t>(g0 + 5) * ext + dd] = detail::dot16_bcast(sg, rv5, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 6 < g1) tab[static_cast<size_t>(g0 + 6) * ext + dd] = detail::dot16_bcast(sg, rv6, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
                if (g0 + 7 < g1) tab[static_cast<size_t>(g0 + 7) * ext + dd] = detail::dot16_bcast(sg, rv7, bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, bv8, bv9, bv10, bv11, bv12, bv13, bv14, bv15);
            }
        }
    }
};

template <class = void>
inline sycl::event launch_dc(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    if (p.spec().mode != Mode::Dc) {
        throw std::invalid_argument("ink::aponp::launch_dc: plan mode must be Mode::Dc");
    }
    const Spec &s = p.spec();
    const apo::DcPlan &dp = p.dc();
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(NSGW, h);
        sycl::local_accessor<float, 1> rs(LN, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(WG)),
            ApoDcNoPrivK{
                s.ntok, s.pos0, s.nh, s.nkvh, s.ext, s.vld, s.km, s.r_head_off, p.r_stride(),
                dp.nq, dp.nk, dp.nch, dp.D, dp.ncg,
                s.full, s.qk_clip, s.eps, s.kv_scale, s.rel_clip_thr,
                s.tau, s.Q, s.q_clip, s.Kr, s.Vr, s.dynK, s.dynV, s.k_conv, s.v_conv,
                s.st_in, s.st_out, s.st_tok, s.sst,
                s.Kx, s.Vx, reinterpret_cast<sycl::half *>(s.Kc), reinterpret_cast<sycl::half *>(s.Vc),
                s.R, s.Rc, s.rel_clip, s.rel_bias, s.tab, slm, rs});
    });
}

template <int RT_BLK = RT_BLK_FIXED, bool DO_BIAS = true>
inline sycl::event launch_rt_exact(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    static_assert(RT_BLK == RT_BLK_FIXED, "ink::aponp::launch_rt_exact: RT_BLK must be 8");
    if (p.spec().mode != Mode::Rt) {
        throw std::invalid_argument("ink::aponp::launch_rt_exact: plan mode must be Mode::Rt");
    }
    const Spec &s = p.spec();
    if (DO_BIAS != (s.tab != nullptr)) {
        throw std::invalid_argument("ink::aponp::launch_rt_exact: DO_BIAS mismatches plan tab != nullptr");
    }
    const apo::RtPlan &rp = p.rt();
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(NSGW, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(WG)),
            ApoRtNoPrivK<RT_BLK, DO_BIAS>{
                s.ntok, s.pos0, s.nh, s.nkvh, s.ext, s.vld, s.km, s.r_head_off, p.r_stride(),
                rp.nq, rp.nk, rp.nch, rp.S, rp.nsgp, rp.nbias, rp.nrow,
                s.full, rp.bias_first, s.qk_clip, s.eps, s.kv_scale, s.rel_clip_thr,
                s.tau, s.Q, s.q_clip, s.Kr, s.Vr, s.dynK, s.dynV, s.k_conv, s.v_conv,
                s.st_in, s.st_out, s.st_tok, s.sst,
                s.Kx, s.Vx, reinterpret_cast<sycl::half *>(s.Kc), reinterpret_cast<sycl::half *>(s.Vc),
                s.R, s.Rc, s.rel_clip, s.rel_bias, s.tab, slm});
    });
}

template <class = void>
inline sycl::event launch_rt(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    if (p.spec().tab != nullptr) return launch_rt_exact<RT_BLK_FIXED, true>(q, p, dep);
    return launch_rt_exact<RT_BLK_FIXED, false>(q, p, dep);
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    if (p.spec().mode == Mode::Dc) return launch_dc(q, p, dep);
    return launch_rt(q, p, dep);
}

#endif // INK_APONP_HOST_ONLY

} // namespace ink::aponp
