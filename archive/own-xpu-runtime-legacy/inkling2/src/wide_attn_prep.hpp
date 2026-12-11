#pragma once
// wide_attn_prep.hpp: Round 24-B Part B — Wide (M = 20..32) Multi-Sequence (SeqRow) Tiled Attention Prep
// (namespace ink::awp, TR=16 rows/tile, S=2 bias segments/WG, true 0 SLM, 0 barriers, grf_size<128>,
// sub_group_size<16>) for ink_run_multi (0 B extra VRAM, 0 spills, works in BOTH FMA & -DINK_NO_FMA).
//
// Single GPU kernel: WidePrepDirectK<16> (TR=16, S=2), gated at ntok in [20, 32] (keeping incumbent
// apo::attn_prep_tiles<8, true> for ntok <= 19). Covers SWA MASK, SWA RING9, and linear full (km=INT_MAX).
//
// Host-only mode: define INK_AWP_HOST_ONLY before including this header (zero macros leaked).

#if defined(INK_WIDE_MULTI) || defined(INK_AWP_HOST_ONLY)

#include "live_plan.hpp"
#include "swa_ring_plan.hpp"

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
#include <vector>

#ifndef INK_AWP_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::awp {

inline constexpr int WG = 128;        // fz::PREP_WG = head_dim
inline constexpr int LN = 16;         // SG = n_rel
inline constexpr int NSGW = WG / LN;  // 8 sub-groups per WG
inline constexpr int NK = WG / LN;    // 8 channels/lane in Q/K/V sub-group rows
inline constexpr int TR = 16;         // winning Tier-1 Gate #22 bias row tile (TR16_S2)
inline constexpr int S = 2;           // winning Tier-1 Gate #22 bias segments/WG (TR16_S2)
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int NH_REQ = 24;
inline constexpr int NKVH_REQ = 8;
inline constexpr int KD_REQ = NKVH_REQ * WG; // 1024
inline constexpr int E_PROD = 2304;
inline constexpr size_t KV_ST_SLICE_F = static_cast<size_t>(2 * KD_REQ) * CONV_ST;              // 6,144 floats
inline constexpr size_t PROD_ST_SLOT_F = static_cast<size_t>(2 * KD_REQ + 2 * E_PROD) * CONV_ST; // 19,968 floats (production conv_n)
inline constexpr int EXT_REQ = 1024;
inline constexpr int M_MIN = 20;      // Tier-1 Gate #22 promotion threshold (incumbent TR=8 S=2 for <= 19)
inline constexpr int M_MAX = 32;
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_KV = 32; // 32B aligned FP16 KV rings

static_assert(KV_ST_SLICE_F == 6144u && PROD_ST_SLOT_F == 19968u, "ink::awp production state slot layout");

constexpr bool km_mask_ok(int km) noexcept {
    if (km < 127) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}
constexpr int ceil_div_pos(int n, int d) noexcept { return n <= 0 ? 0 : 1 + (n - 1) / d; }

#ifdef INK_AWP_HOST_ONLY
using Half = uint16_t;
struct SeqRow {
    const float *st_in = nullptr;
    float *st_out = nullptr;
    Half *Kc = nullptr;
    Half *Vc = nullptr;
    const float *tau = nullptr;
    int pos = 0;
    int pad = 0;
};
#else
using Half = sycl::half;
using SeqRow = ink::fz::SeqRow;
#endif

struct Spec {
    int ntok = 0;
    int nh = 0;
    int nkvh = 0;
    int hd = 0;
    int nr = 0;
    int ext = 0;
    int tab_live = 0;
    int k_cap_pos = 0;               // owned position capacity of each sequence's Kc buffer (independent of V stride vld)
    int vld = 0;                     // transposed V stride (RING=1152 for ring9, >= ring/linear pos capacity for mask/linear)
    int km = 0;                      // 0 for ring9, INT_MAX (0x7fffffff) for linear full cache, pow2-1 >= 127 for SWA mask
    bool full = false;
    bool is_ring9 = false;
    float qk_clip = 0.0f;
    float rel_clip_thr = 0.0f;
    float eps = 0.0f;
    float kv_scale = 0.0f;

    float *Q = nullptr;
    const float *q_clip = nullptr;
    const float *Kr = nullptr;
    const float *Vr = nullptr;
    const float *dynK = nullptr;
    const float *dynV = nullptr;
    const float *k_conv = nullptr;
    const float *v_conv = nullptr;
    const float *R = nullptr;
    float *Rc = nullptr;
    const float *rel_clip = nullptr;
    const float *rel_bias = nullptr;
    float *tab = nullptr;
    const SeqRow *mr = nullptr;      // device SeqRow table [ntok]
    const SeqRow *mr_host = nullptr; // host mirror of mr[0..ntok-1]

    size_t q_floats = 0;
    size_t q_clip_floats = 0;
    size_t kr_floats = 0;
    size_t vr_floats = 0;
    size_t dynk_floats = 0;
    size_t dynv_floats = 0;
    size_t k_conv_floats = 0;
    size_t v_conv_floats = 0;
    size_t r_floats = 0;
    size_t rc_floats = 0;
    size_t rel_clip_floats = 0;
    size_t rel_bias_floats = 0;
    size_t tab_floats = 0;
    size_t mr_count = 0;
    size_t st_slot_floats = 0;
    size_t k_slot_halves = 0;
    size_t v_slot_halves = 0;
};

namespace detail {
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::awp::Plan: ") + msg);
}
inline bool aligned_ok(const void *p, size_t a) noexcept {
    return p && a != 0 && (reinterpret_cast<uintptr_t>(p) % a) == 0u;
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool range_ok(const void *p, size_t nb) noexcept {
    if (!p) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return nb <= std::numeric_limits<uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t xb = reinterpret_cast<uintptr_t>(b);
    if (na > std::numeric_limits<uintptr_t>::max() - xa || nb > std::numeric_limits<uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}
} // namespace detail

struct Grid {
    int nq = 0, nk = 0, nch = 0;
    int nrt = 0, nsgp = 0, nbias = 0, nrow = 0, ngroups = 0;
};

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan &operator=(const Plan &) = delete;

    static Plan make(const Spec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [20, 32]");
        require(s.nh == NH_REQ && s.nkvh == NKVH_REQ && s.hd == WG && s.nr == LN && s.ext == EXT_REQ,
                "unsupported geometry (requires nh=24 nkvh=8 hd=128 nr=16 ext=1024)");
        require(s.tab_live >= 0 && s.tab_live <= s.ext, "tab_live out of range");
        require(std::isfinite(s.qk_clip) && s.qk_clip > 0.0f &&
                    std::isfinite(s.rel_clip_thr) && s.rel_clip_thr > 0.0f &&
                    std::isfinite(s.eps) && s.eps >= 0.0f &&
                    std::isfinite(s.kv_scale) && s.kv_scale > 0.0f,
                "invalid scalar hyperparams");
        const bool is_linear = (!s.is_ring9 && s.km == std::numeric_limits<int>::max());
        if (s.is_ring9) {
            require(!s.full, "ring9 applies to SWA layers only");
            require(s.k_cap_pos == swa9::RING && s.vld == swa9::RING && s.km == 0,
                    "ring9 requires k_cap_pos == 1152, vld == 1152, km == 0");
        } else if (is_linear) {
            // Linear full-attention cache (km == INT_MAX): validate k_cap_pos and vld independently without km + 1!
            require(s.k_cap_pos >= 1 && s.vld >= LN && (s.vld % LN) == 0,
                    "linear mode requires k_cap_pos >= 1 and vld positive multiple of 16");
        } else {
            require(km_mask_ok(s.km), "mask mode requires km = (power-of-two - 1) >= 127 or INT_MAX");
            const uint64_t ring_pos = static_cast<uint64_t>(static_cast<uint32_t>(s.km)) + 1ull;
            require(s.k_cap_pos >= 128 && static_cast<uint64_t>(s.k_cap_pos) >= ring_pos &&
                        s.vld >= 128 && (s.vld % LN) == 0 && static_cast<uint64_t>(s.vld) >= ring_pos,
                    "k_cap_pos/vld invalid for mask ring");
        }

        require(s.Q && s.q_clip && s.Kr && s.Vr && s.k_conv && s.v_conv &&
                    s.R && s.Rc && s.rel_clip && s.rel_bias && s.tab && s.mr && s.mr_host,
                "null required pointer");
        if (s.full) require(s.dynK && s.dynV, "full layer requires dynK/dynV");

        require(aligned_ok(s.Q, ALIGN_F32) && aligned_ok(s.q_clip, ALIGN_F32) &&
                    aligned_ok(s.Kr, ALIGN_F32) && aligned_ok(s.Vr, ALIGN_F32) &&
                    aligned_ok(s.k_conv, ALIGN_F32) && aligned_ok(s.v_conv, ALIGN_F32) &&
                    aligned_ok(s.R, ALIGN_F32) && aligned_ok(s.Rc, ALIGN_F32) &&
                    aligned_ok(s.rel_clip, ALIGN_F32) && aligned_ok(s.rel_bias, ALIGN_F32) &&
                    aligned_ok(s.tab, ALIGN_F32) &&
                    aligned_ok(s.mr, alignof(SeqRow)) && aligned_ok(s.mr_host, alignof(SeqRow)),
                "misaligned buffer");
        if (s.full) require(aligned_ok(s.dynK, ALIGN_F32) && aligned_ok(s.dynV, ALIGN_F32), "misaligned dynK/dynV");

        const size_t nq = static_cast<size_t>(s.ntok) * NH_REQ;
        const size_t nk = static_cast<size_t>(s.ntok) * NKVH_REQ;
        const size_t q_need = nq * WG;
        const size_t q_clip_need = static_cast<size_t>(NH_REQ) * WG;
        const size_t kv_need = static_cast<size_t>(s.ntok) * KD_REQ;
        const size_t conv_need = static_cast<size_t>(KD_REQ) * CONV_W;
        const size_t dyn_need = nk * CONV_W;
        const size_t r_need = nq * LN;
        const size_t rel_clip_need = static_cast<size_t>(NH_REQ) * LN;
        const size_t rel_bias_need = static_cast<size_t>(EXT_REQ) * LN;
        const size_t tab_need = nq * EXT_REQ;

        require(s.q_floats >= q_need && s.q_clip_floats >= q_clip_need &&
                    s.kr_floats >= kv_need && s.vr_floats >= kv_need &&
                    s.k_conv_floats >= conv_need && s.v_conv_floats >= conv_need &&
                    s.r_floats >= r_need && s.rc_floats >= r_need &&
                    s.rel_clip_floats >= rel_clip_need && s.rel_bias_floats >= rel_bias_need &&
                    s.tab_floats >= tab_need,
                "buffer capacity insufficient");
        if (s.full) require(s.dynk_floats >= dyn_need && s.dynv_floats >= dyn_need, "dynK/dynV capacity insufficient");

        const size_t q_b = q_need * sizeof(float);
        const size_t qc_b = q_clip_need * sizeof(float);
        const size_t kv_b = kv_need * sizeof(float);
        const size_t cv_b = conv_need * sizeof(float);
        const size_t dyn_b = dyn_need * sizeof(float);
        const size_t r_b = r_need * sizeof(float);
        const size_t rc_clip_b = rel_clip_need * sizeof(float);
        const size_t rb_b = rel_bias_need * sizeof(float);
        const size_t tab_b = tab_need * sizeof(float);
        const size_t mr_b = static_cast<size_t>(s.ntok) * sizeof(SeqRow);

        require(s.mr_count >= static_cast<size_t>(s.ntok) && range_ok(s.mr, mr_b) && range_ok(s.mr_host, mr_b),
                "mr/mr_host capacity/range invalid");
        require(range_ok(s.Q, q_b) && range_ok(s.q_clip, qc_b) &&
                    range_ok(s.Kr, kv_b) && range_ok(s.Vr, kv_b) &&
                    range_ok(s.k_conv, cv_b) && range_ok(s.v_conv, cv_b) &&
                    range_ok(s.R, r_b) && range_ok(s.Rc, r_b) &&
                    range_ok(s.rel_clip, rc_clip_b) && range_ok(s.rel_bias, rb_b) &&
                    range_ok(s.tab, tab_b),
                "address range overflow");
        if (s.full) require(range_ok(s.dynK, dyn_b) && range_ok(s.dynV, dyn_b), "dynK/dynV range overflow");

        auto check_dense_out = [&](const void *o, size_t ob, bool is_q, const char *name) {
            if (!is_q) require(!overlap(o, ob, s.Q, q_b), (std::string(name) + " overlaps Q").c_str());
            require(!overlap(o, ob, s.q_clip, qc_b), (std::string(name) + " overlaps q_clip").c_str());
            require(!overlap(o, ob, s.Kr, kv_b), (std::string(name) + " overlaps Kr").c_str());
            require(!overlap(o, ob, s.Vr, kv_b), (std::string(name) + " overlaps Vr").c_str());
            require(!overlap(o, ob, s.k_conv, cv_b), (std::string(name) + " overlaps k_conv").c_str());
            require(!overlap(o, ob, s.v_conv, cv_b), (std::string(name) + " overlaps v_conv").c_str());
            require(!overlap(o, ob, s.R, r_b), (std::string(name) + " overlaps R").c_str());
            require(!overlap(o, ob, s.rel_clip, rc_clip_b), (std::string(name) + " overlaps rel_clip").c_str());
            require(!overlap(o, ob, s.rel_bias, rb_b), (std::string(name) + " overlaps rel_bias").c_str());
            require(!overlap(o, ob, s.mr, mr_b), (std::string(name) + " overlaps mr").c_str());
            if (s.full) {
                require(!overlap(o, ob, s.dynK, dyn_b), (std::string(name) + " overlaps dynK").c_str());
                require(!overlap(o, ob, s.dynV, dyn_b), (std::string(name) + " overlaps dynV").c_str());
            }
        };
        check_dense_out(s.Q, q_b, true, "Q");
        check_dense_out(s.Rc, r_b, false, "Rc");
        check_dense_out(s.tab, tab_b, false, "tab");
        require(!overlap(s.Rc, r_b, s.tab, tab_b), "Rc overlaps tab");

        constexpr size_t KV_ST_SLICE_B = KV_ST_SLICE_F * sizeof(float);
        size_t st_slot_b = 0, k_slot_b = 0, v_slot_b = 0, min_k_h = 0, min_v_h = 0;
        require(s.st_slot_floats >= PROD_ST_SLOT_F && mul_ok(s.st_slot_floats, sizeof(float), st_slot_b),
                "st_slot_floats must cover full production conv_n (19,968 floats)");
        require(mul_ok(static_cast<size_t>(s.k_cap_pos), static_cast<size_t>(KD_REQ), min_k_h) &&
                    mul_ok(static_cast<size_t>(s.vld), static_cast<size_t>(KD_REQ), min_v_h),
                "Kc/Vc element count overflow");
        require(s.k_slot_halves >= min_k_h && s.v_slot_halves >= min_v_h &&
                    mul_ok(s.k_slot_halves, sizeof(Half), k_slot_b) &&
                    mul_ok(s.v_slot_halves, sizeof(Half), v_slot_b),
                "Kc/Vc slot capacity/overflow invalid");

        const int p_max = s.is_ring9 ? swa9::MAX_ATTN_POS : (std::numeric_limits<int>::max() - 1);
        for (int t = 0; t < s.ntok; ++t) {
            const SeqRow &r = s.mr_host[t];
            require(r.pos >= 0 && r.pos <= p_max, "mr_host pos out of range");
            if (is_linear)
                require(r.pos < s.k_cap_pos && r.pos < s.vld, "linear mode mr_host pos exceeds k_cap_pos or vld");
            require(r.st_in && r.st_out && r.Kc && r.Vc, "mr_host null st_in/st_out/Kc/Vc");
            require(aligned_ok(r.st_in, ALIGN_F32) && aligned_ok(r.st_out, ALIGN_F32), "mr_host st_in/st_out misaligned");
            require(aligned_ok(r.Kc, ALIGN_KV) && aligned_ok(r.Vc, ALIGN_KV), "mr_host Kc/Vc must be 32B aligned");
            require(range_ok(r.st_in, st_slot_b) && range_ok(r.st_out, st_slot_b) &&
                        range_ok(r.Kc, k_slot_b) && range_ok(r.Vc, v_slot_b),
                    "mr_host buffer range overflow");
            if (s.full) {
                require(r.tau != nullptr && aligned_ok(r.tau, ALIGN_F32) && range_ok(r.tau, sizeof(float)),
                        "mr_host tau invalid for full layer");
                require(!overlap(s.Q, q_b, r.tau, sizeof(float)) &&
                            !overlap(s.Rc, r_b, r.tau, sizeof(float)) &&
                            !overlap(s.tab, tab_b, r.tau, sizeof(float)),
                        "dense output overlaps tau");
            }
            check_dense_out(r.st_out, st_slot_b, false, "st_out_slot");
            require(!overlap(r.st_out, st_slot_b, s.Rc, r_b) && !overlap(r.st_out, st_slot_b, s.tab, tab_b),
                    "st_out_slot overlaps Rc/tab");
            check_dense_out(r.Kc, k_slot_b, false, "Kc");
            check_dense_out(r.Vc, v_slot_b, false, "Vc");
            require(!overlap(r.Kc, k_slot_b, s.Rc, r_b) && !overlap(r.Kc, k_slot_b, s.tab, tab_b) &&
                        !overlap(r.Vc, v_slot_b, s.Rc, r_b) && !overlap(r.Vc, v_slot_b, s.tab, tab_b) &&
                        !overlap(r.Kc, k_slot_b, r.Vc, v_slot_b),
                    "Kc/Vc overlap with dense outputs or each other");
            require(!overlap(s.Q, q_b, r.st_in, st_slot_b) &&
                        !overlap(s.Rc, r_b, r.st_in, st_slot_b) &&
                        !overlap(s.tab, tab_b, r.st_in, st_slot_b),
                    "dense output overlaps live st_in");

            for (int k = 0; k < t; ++k) {
                const SeqRow &o = s.mr_host[k];
                require(!overlap(r.st_out, st_slot_b, o.st_out, st_slot_b), "participating st_out slots overlap");
                require(!overlap(r.st_in, st_slot_b, o.st_in, st_slot_b), "participating st_in slots overlap");
                require(!overlap(r.Kc, k_slot_b, o.Kc, k_slot_b), "participating Kc slots overlap");
                require(!overlap(r.Vc, v_slot_b, o.Vc, v_slot_b), "participating Vc slots overlap");
                require(!overlap(r.Kc, k_slot_b, o.Vc, v_slot_b) && !overlap(r.Vc, v_slot_b, o.Kc, k_slot_b),
                        "participating Kc/Vc cross-overlap");
            }
        }
        for (int t = 0; t < s.ntok; ++t) {
            const SeqRow &r = s.mr_host[t];
            for (int k = 0; k < s.ntok; ++k) {
                const SeqRow &o = s.mr_host[k];
                require(!overlap(r.st_out, KV_ST_SLICE_B, o.st_in, st_slot_b) &&
                            !overlap(r.st_out, st_slot_b, o.st_in, st_slot_b),
                        "st_out overlaps live full st_in slot");
                require(!overlap(r.st_out, st_slot_b, o.Kc, k_slot_b) &&
                            !overlap(r.st_out, st_slot_b, o.Vc, v_slot_b),
                        "st_out overlaps participating Kc/Vc slot");
                require(!overlap(r.Kc, k_slot_b, o.st_in, st_slot_b) &&
                            !overlap(r.Vc, v_slot_b, o.st_in, st_slot_b),
                        "Kc/Vc overlaps live st_in slot");
                if (s.full) {
                    require(!overlap(r.st_out, st_slot_b, o.tau, sizeof(float)) &&
                                !overlap(r.Kc, k_slot_b, o.tau, sizeof(float)) &&
                                !overlap(r.Vc, v_slot_b, o.tau, sizeof(float)),
                            "SeqRow output overlaps tau");
                }
            }
        }

        Grid g{};
        g.nq = s.ntok * s.nh;
        g.nk = s.ntok * s.nkvh;
        g.nch = bias_segs(s.ext, s.tab_live, WG);
        g.nrt = ceil_div_pos(g.nq, TR);
        g.nsgp = ceil_div_pos(g.nch, S);
        g.nbias = g.nrt * g.nsgp;
        g.nrow = ceil_div_pos(g.nq + 2 * g.nk, NSGW);
        g.ngroups = g.nbias + g.nrow;
        return Plan(s, g);
    }

    const Spec &spec() const noexcept { return s_; }
    const Grid &grid() const noexcept { return g_; }
    bool valid() const noexcept { return valid_; }

private:
    Spec s_{};
    Grid g_{};
    bool valid_ = false;
    Plan(const Spec &s, const Grid &g) noexcept : s_(s), g_(g), valid_(true) {}
};

// ---- Host Emulation (ASan/UBSan bit-exact mirror of WidePrepDirectK<16>, S=2) -----------------------------------

#ifdef INK_AWP_HOST_ONLY

namespace host {

[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}

inline float sg_sum0_host(const float v[LN]) noexcept {
    float a[LN];
    for (int i = 0; i < LN; ++i) a[i] = v[i];
    for (int o = LN / 2; o > 0; o >>= 1) {
        float prev[LN];
        for (int i = 0; i < LN; ++i) prev[i] = a[i];
        for (int i = 0; i < LN; ++i) a[i] = add_f32(prev[i], prev[i ^ o]);
    }
    return a[0];
}

// Exact pure-integer IEEE-754 binary32 -> binary16 RNE (handles subnormal-to-normal carry e.g. 0x387fffff -> 0x0400)
inline uint16_t f32_to_f16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        if (abs_u == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | ((u >> 13) & 0x01FFu));
    }
    if (abs_u > 0x477FEFFFu) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp32 = abs_u >> 23; // in [102, 112]
        const uint32_t shift = 113u - exp32; // in [1, 11]
        const uint32_t rshift = 13u + shift; // in [14, 24]
        const uint32_t sig = 0x00800000u | (abs_u & 0x007FFFFFu);
        uint32_t q = sig >> rshift;
        const uint32_t rem = sig & ((1u << rshift) - 1u);
        const uint32_t half = 1u << (rshift - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t exp = (abs_u >> 23) - 112u;
    const uint32_t man = abs_u & 0x007FFFFFu;
    const uint32_t rem = man & 0x00001FFFu;
    uint32_t h_man = man >> 13;
    if (rem > 0x00001000u || (rem == 0x00001000u && (h_man & 1u))) ++h_man;
    return static_cast<uint16_t>(sign | ((exp << 10) + h_man));
}

// MUT (host test only, always 0 on GPU):
//   1 = skip last segment of bias tile
//   2 = drop tau scaling on full layer
//   3 = write wrong conv state (win[0] instead of win[1])
template <int MUT = 0>
inline void eval_host(const Plan &plan) {
    detail::require(plan.valid(), "eval_host: invalid plan");
    const Spec &s = plan.spec();
    const Grid &gr = plan.grid();

    for (int bt = 0; bt < gr.nbias; ++bt) {
        const int rt = bt / gr.nsgp;
        const int sp = bt % gr.nsgp;
        const int g0 = rt * TR;
        const int g1 = std::min(gr.nq, g0 + TR);
        const int seg0 = sp * S;
        const int seg1 = std::min(gr.nch, seg0 + S);
        const bool is_rc = (sp == 0);

        float rv[TR][LN]{};
        for (int r = 0; r < g1 - g0; ++r) {
            const int g = g0 + r;
            const int t = g / s.nh, hh = g % s.nh;
            float v[LN], v2[LN];
            for (int ln = 0; ln < LN; ++ln) {
                v[ln] = mul_f32(s.R[static_cast<size_t>(g) * LN + ln], s.rel_clip[static_cast<size_t>(hh) * LN + ln]);
                v2[ln] = mul_f32(v[ln], v[ln]);
            }
            float tot = add_f32(0.0f, sg_sum0_host(v2));
            for (int k = 1; k < NSGW; ++k) tot = add_f32(tot, 0.0f);
            const float norm = add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
            const float f = std::clamp(s.rel_clip_thr / norm, 0.0f, 1.0f);
            for (int ln = 0; ln < LN; ++ln) {
                float x = mul_f32(v[ln], f);
                if constexpr (MUT != 2) {
                    if (s.full) x = mul_f32(x, *s.mr_host[t].tau);
                }
                if (is_rc) s.Rc[static_cast<size_t>(g) * LN + ln] = x;
                rv[r][ln] = x;
            }
        }

        const int seg_end = (MUT == 1 && seg1 > seg0) ? (seg1 - 1) : seg1;
        for (int seg = seg0; seg < seg_end; ++seg) {
            for (int sg = 0; sg < NSGW; ++sg) {
                for (int ln = 0; ln < LN; ++ln) {
                    const int dd = seg * WG + sg * LN + ln;
                    const float *b = s.rel_bias + static_cast<size_t>(dd) * LN;
                    for (int r = 0; r < g1 - g0; ++r) {
                        float acc = 0.0f;
                        for (int i = 0; i < LN; ++i) acc = mac_f32(acc, b[i], rv[r][i]);
                        s.tab[static_cast<size_t>(g0 + r) * s.ext + dd] = acc;
                    }
                }
            }
        }
    }

    for (int row = 0; row < gr.nq + 2 * gr.nk; ++row) {
        if (row < gr.nq) {
            const int t = row / s.nh, hh = row % s.nh;
            float *qr = s.Q + static_cast<size_t>(row) * WG;
            float v[NK][LN], tot = 0.0f;
            for (int k = 0; k < NK; ++k) {
                float v2[LN];
                for (int ln = 0; ln < LN; ++ln) {
                    v[k][ln] = mul_f32(qr[ln + LN * k], s.q_clip[static_cast<size_t>(hh) * WG + ln + LN * k]);
                    v2[ln] = mul_f32(v[k][ln], v[k][ln]);
                }
                tot = add_f32(tot, sg_sum0_host(v2));
            }
            const float norm = add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
            const float f = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
            const float tau = s.full ? *s.mr_host[t].tau : 0.0f;
            for (int k = 0; k < NK; ++k)
                for (int ln = 0; ln < LN; ++ln) {
                    float x = mul_f32(v[k][ln], f);
                    if constexpr (MUT != 2) {
                        if (s.full) x = mul_f32(x, tau);
                    }
                    qr[ln + LN * k] = x;
                }
        } else {
            int g = row - gr.nq;
            const bool isv = g >= gr.nk;
            if (isv) g -= gr.nk;
            const int t = g / s.nkvh, hh = g % s.nkvh;
            const float *xr = isv ? s.Vr : s.Kr;
            const float *dyn = s.full ? (isv ? s.dynV : s.dynK) : nullptr;
            const float *cv = isv ? s.v_conv : s.k_conv;
            const int off = isv ? KD_REQ : 0;
            const SeqRow &sr = s.mr_host[t];
            float win[NK][LN][4], v[NK][LN], tot = 0.0f;
            for (int k = 0; k < NK; ++k) {
                float v2[LN];
                for (int ln = 0; ln < LN; ++ln) {
                    const int c = hh * WG + ln + LN * k;
                    const float *si = sr.st_in + static_cast<size_t>(off + c) * CONV_ST;
                    win[k][ln][0] = si[0]; win[k][ln][1] = si[1]; win[k][ln][2] = si[2];
                    win[k][ln][3] = xr[static_cast<size_t>(t) * KD_REQ + c];
                    float sm = 0.0f;
                    for (int i = 0; i < 4; ++i) sm = mac_f32(sm, win[k][ln][i], cv[static_cast<size_t>(c) * 4u + i]);
                    if (dyn) {
                        const float *dt = dyn + static_cast<size_t>(t) * s.nkvh * 4u + hh * 4u;
                        for (int lag = 0; lag < 4; ++lag)
                            sm = add_f32(sm, mul_f32(win[k][ln][3 - lag], dt[lag]));
                    }
                    v[k][ln] = mul_f32(add_f32(win[k][ln][3], sm), s.kv_scale);
                    v2[ln] = mul_f32(v[k][ln], v[k][ln]);
                }
                tot = add_f32(tot, sg_sum0_host(v2));
            }
            float f = 0.0f;
            if (!isv) {
                const float norm = add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
                f = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
            } else {
                f = 1.0f / std::sqrt(add_f32(tot / static_cast<float>(WG), s.eps));
            }
            const int slot = s.is_ring9 ? swa9::ring_slot_mod9(sr.pos) : (sr.pos & s.km);
            for (int k = 0; k < NK; ++k)
                for (int ln = 0; ln < LN; ++ln) {
                    const int c = hh * WG + ln + LN * k;
                    const uint16_t xh = f32_to_f16_rne(mul_f32(v[k][ln], f));
                    if (isv) sr.Vc[static_cast<size_t>(c) * s.vld + slot] = xh;
                    else sr.Kc[static_cast<size_t>(slot) * KD_REQ + c] = xh;
                    float *so = sr.st_out + static_cast<size_t>(off + c) * CONV_ST;
                    so[0] = (MUT == 3) ? win[k][ln][0] : win[k][ln][1];
                    so[1] = win[k][ln][2];
                    so[2] = win[k][ln][3];
                }
        }
    }
}

} // namespace host

#else // ---- Single SYCL Device Kernel: WidePrepDirectK<16> (S=2, 0 SLM, 0 barriers, grf_size<128>) ------------

static_assert(WG == fz::PREP_WG && LN == SG, "ink::awp constant mismatch");

inline float sg_sum0(sycl::sub_group sg, float v) { return sycl::group_broadcast(sg, sg_sum(sg, v), 0); }

inline void qkv_sg_device(const Spec &s, const Grid &g, sycl::sub_group sg, int row, int ln) {
    const SeqRow *mrg = gptr(s.mr);
    if (row < g.nq) {
        const int t = row / NH_REQ, hh = row % NH_REQ;
        float *qr = gptr(s.Q) + static_cast<size_t>(row) * WG;
        const float *qc = gptr(s.q_clip) + static_cast<size_t>(hh) * WG;
        float v[NK], tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = qr[ln + LN * k] * qc[ln + LN * k];
#pragma unroll
        for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        const float f = sycl::clamp(s.qk_clip / norm, 0.0f, 1.0f);
        const float tau = s.full ? (*gptr(mrg[t].tau)) : 0.0f;
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            float x = v[k] * f;
            if (s.full) x = x * tau;
            qr[ln + LN * k] = x;
        }
        return;
    }
    int kv_row = row - g.nq;
    const bool isv = kv_row >= g.nk;
    if (isv) kv_row -= g.nk;
    const int t = kv_row / NKVH_REQ, hh = kv_row % NKVH_REQ;
    const float *xr = gptr(isv ? s.Vr : s.Kr);
    const float *dyn = s.full ? gptr(isv ? s.dynV : s.dynK) : nullptr;
    const float *cv = gptr(isv ? s.v_conv : s.k_conv);
    const int off = isv ? KD_REQ : 0;
    const SeqRow sr = mrg[t];
    const float *st_in = gptr(sr.st_in);
    float *st_out = gptr(sr.st_out);
    float win[NK][4], v[NK], tot = 0.0f;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int c = hh * WG + ln + LN * k;
        fz::conv_win(xr + static_cast<size_t>(t) * KD_REQ, KD_REQ, st_in, off, c, 0, win[k]);
        v[k] = fz::conv_out(win[k], cv, c, dyn ? dyn + static_cast<size_t>(t) * NKVH_REQ * 4 + hh * 4 : nullptr, s.kv_scale);
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
    float f = 0.0f;
    if (!isv) {
        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        f = sycl::clamp(s.qk_clip / norm, 0.0f, 1.0f);
    } else {
        f = 1.0f / sycl::sqrt(tot / static_cast<float>(WG) + s.eps);
    }
    const int slot = s.is_ring9 ? swa9::ring_slot_mod9(sr.pos) : (sr.pos & s.km);
    sycl::half *Kc = gptr(sr.Kc), *Vc = gptr(sr.Vc);
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int c = hh * WG + ln + LN * k;
        const float x = v[k] * f;
        if (isv) Vc[static_cast<size_t>(c) * s.vld + slot] = sycl::half(x);
        else Kc[static_cast<size_t>(slot) * KD_REQ + c] = sycl::half(x);
        fz::conv_save(st_out, off, c, win[k]);
    }
}

template <int TileR>
struct WidePrepDirectK {
    static_assert(TileR == TR, "WidePrepDirectK: production uses TR=16 only");

    Spec s;
    Grid g;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int wg_id = static_cast<int>(it.get_group(0));

        if (wg_id < g.nbias) {
            const int rt = wg_id / g.nsgp;
            const int sp = wg_id % g.nsgp;
            const int g0 = rt * TileR;
            const int g1 = sycl::min(g.nq, g0 + TileR);
            const int seg0 = sp * S;
            const int seg1 = sycl::min(g.nch, seg0 + S);
            const bool is_rc = (sp == 0);

            const float *Rg = gptr(s.R);
            const float *rel_clipg = gptr(s.rel_clip);
            const float *rel_biasg = gptr(s.rel_bias);
            float *Rcg = gptr(s.Rc);
            float *tabg = gptr(s.tab);
            const SeqRow *mrg = gptr(s.mr);

            float bv[LN];
            {
                const int dd0 = seg0 * WG + sg_id * LN + ln;
                const float *b = rel_biasg + static_cast<size_t>(dd0) * LN;
#pragma unroll
                for (int i = 0; i < LN; ++i) bv[i] = b[i];
            }
            float rv[TileR];
#pragma unroll
            for (int r = 0; r < TileR; ++r) {
                rv[r] = 0.0f;
                const int row = g0 + r;
                if (row >= g1) continue;
                const int t = row / NH_REQ, hh = row % NH_REQ;
                const float v = Rg[static_cast<size_t>(row) * LN + ln] * rel_clipg[static_cast<size_t>(hh) * LN + ln];
                float tot = 0.0f;
                tot += sg_sum0(sg, v * v);
#pragma unroll
                for (int k = 1; k < NSGW; ++k) tot += 0.0f;
                const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                const float f = sycl::clamp(s.rel_clip_thr / norm, 0.0f, 1.0f);
                float x = v * f;
                if (s.full) x = x * (*gptr(mrg[t].tau));
                if (is_rc && sg_id == 0) Rcg[static_cast<size_t>(row) * LN + ln] = x;
                rv[r] = x;
            }
            for (int seg = seg0; seg < seg1; ++seg) {
                const int dd = seg * WG + sg_id * LN + ln;
                if (seg != seg0) {
                    const float *b = rel_biasg + static_cast<size_t>(dd) * LN;
#pragma unroll
                    for (int i = 0; i < LN; ++i) bv[i] = b[i];
                }
#pragma unroll
                for (int r = 0; r < TileR; ++r) {
                    if (g0 + r >= g1) break;
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < LN; ++i) acc = mac(acc, bv[i], sycl::group_broadcast(sg, rv[r], i));
                    tabg[static_cast<size_t>(g0 + r) * EXT_REQ + dd] = acc;
                }
            }
            return;
        }
        const int row = (wg_id - g.nbias) * NSGW + sg_id;
        if (row < g.nq + 2 * g.nk) qkv_sg_device(s, g, sg, row, ln);
    }
};

inline sycl::event launch_wide_prep_tr16_s2(sycl::queue &q, const Plan &plan) {
    detail::require(plan.valid(), "launch_wide_prep_tr16_s2: invalid plan");
    const Grid &gr = plan.grid();
    const sycl::nd_range<1> nr(sycl::range<1>(static_cast<size_t>(gr.ngroups) * WG), sycl::range<1>(WG));
    return q.parallel_for(nr, WidePrepDirectK<TR>{plan.spec(), gr});
}

#endif // INK_AWP_HOST_ONLY

} // namespace ink::awp

#endif // defined(INK_WIDE_MULTI) || defined(INK_AWP_HOST_ONLY)
