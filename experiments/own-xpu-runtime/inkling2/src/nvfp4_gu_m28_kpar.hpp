#pragma once
// nvfp4_gu_m28_kpar.hpp: Win #61A-4 — K-Segment & Branch Parallelism Study for M=2..8 NVFP4 SEP_PACK
// moe_gate_up (namespace ink::nvgu_m28).
//
// Evaluates K3/K9 K-segment & branch-split work-group organizations against production incumbent
// slmgu1::XSmall3SlmGu1BarK (K9_9SG: 9 SG16s/WG, 4,608 B SLM, 1-bar for scnt<=4 / 3-bar for scnt=5..8)
// while maintaining strict 0-ULP bit-exactness in BOTH FMA and -DINK_NO_FMA (-ffp-contract=off) builds,
// grf_size<128>, and 0 B private / 0 B spill.
//
// Arms:
//   - Arm::K3_3SG_7K    (0): 3 SG16s/WG (WG=48), 3 consecutive 16-step K-segments/SG, gate+up paired
//       via exact s3_pack<M, 0>. SG 0 folds ((0.0f + s0) + s1) + s2 in SLM slot 0; SGs 1..2 store
//       segments 3..5 and 6..8 into SLM slots 1..6. 7 x 8 x 32 floats = 7,168 B SLM (<= 8 KiB slot),
//       1 SINGLE BARRIER for ALL scnt in 1..8!
//   - Arm::K3_6SG_7K    (1): 6 SG16s/WG (WG=96) = 3 K-chunks x 2 branches (gate/up split across SGs).
//       Each SG runs single-branch s3_pack_1blk<M, 1> (half accumulator registers, 1x weight reads),
//       7,168 B SLM (<= 8 KiB), 1 SINGLE BARRIER for ALL scnt in 1..8!
//   - Arm::K3_6SG_PF4   (2): 6 SG16s/WG (WG=96) = 3 K-chunks x 2 branches with PF=4 code prefetch &
//       L1 prefetch_sep + cross-segment scale payload prefetch (exact 16-step segment resets),
//       7,168 B SLM (<= 8 KiB), 1 SINGLE BARRIER for ALL scnt in 1..8!
//   - Arm::K9_18SG_PF1  (3): 18 SG16s/WG (WG=288) = 9 K-segments x 2 branches (gate/up split across
//       SGs). Single-branch s3_pack_1blk<M, 1>, 9 x 8 x 32 floats = 9,216 B SLM (zero residency loss
//       at 3 WGs/core = 54 SGs/core), 1 SINGLE BARRIER for ALL scnt in 1..8!
//   - Arm::K9_18SG_PF4  (4): 18 SG16s/WG (WG=288) = 9 K-segments x 2 branches with PF=4 code prefetch
//       & L1 prefetch_sep, 9,216 B SLM, 1 SINGLE BARRIER for ALL scnt in 1..8!
//
// Build switch (zero leaked macros):
//   -DINK_NVGU_M28_HOST_ONLY : pure host C++20 (no SYCL) for Tier-0 ASan+UBSan verification.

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

#if defined(INK_NVGU_M28_HOST_ONLY) && !defined(INK_SLMGU1_HOST_ONLY)
#define INK_SLMGU1_HOST_ONLY 1
#define INK_NVGU_M28_OWNS_SLMGU1_HOST 1
#endif

#include "xmx_slm_gu_1bar.hpp"

#ifdef INK_NVGU_M28_OWNS_SLMGU1_HOST
#undef INK_SLMGU1_HOST_ONLY
#undef INK_NVGU_M28_OWNS_SLMGU1_HOST
#endif

#if defined(__clang__)
#define INK_NVGU_M28_UNROLL _Pragma("unroll")
#define INK_NVGU_M28_NOUNROLL _Pragma("nounroll")
#else
#define INK_NVGU_M28_UNROLL
#define INK_NVGU_M28_NOUNROLL
#endif

namespace ink::nvgu_m28 {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF = 128;
inline constexpr int NSEG = nvsp::SLM_GU_NSEG;         // 9
inline constexpr int K3_CHUNKS = 3;                    // 3 chunks x 3 segments = 9
inline constexpr int K3_SEGS_PER_CHUNK = 3;
inline constexpr int K3_SLM_SLOTS = 7;                 // slot 0 = ((0+s0)+s1)+s2; slots 1..6 = s3..s8
inline constexpr int MMAX = nvsp::SLM_MMAX;            // 8
inline constexpr int TILE_MAX = nvsp::SLM_TILE_MAX;    // 16
inline constexpr int COLS_REQ = NSEG * nvsp::SEG * 16; // 2304
inline constexpr int NUM_ARMS = 5;

// Bank-conflict-free dual-branch SLM geometries (32-float row stride = 128 B = 32 Xe2 SLM banks):
//   K3: 7 slots x 8 rows x 32 floats = 1,792 floats = 7,168 B (fits 8 KiB hardware SLM slot!)
//   K9: 9 slots x 8 rows x 32 floats = 2,304 floats = 9,216 B (fits 12/16 KiB slot; 3 WGs/core <= 48 KiB!)
inline constexpr int STRIDE_ROW = 32;
inline constexpr int STRIDE_SLOT = MMAX * STRIDE_ROW; // 256 floats = 1,024 B/slot
inline constexpr size_t SLM_K3_FLOATS = static_cast<size_t>(K3_SLM_SLOTS) * static_cast<size_t>(STRIDE_SLOT);
inline constexpr size_t SLM_K3_BYTES = SLM_K3_FLOATS * sizeof(float);
inline constexpr size_t SLM_K9_FLOATS = static_cast<size_t>(NSEG) * static_cast<size_t>(STRIDE_SLOT);
inline constexpr size_t SLM_K9_BYTES = SLM_K9_FLOATS * sizeof(float);

static_assert(COLS_REQ == 2304, "nvgu_m28: expected cols == 2304");
static_assert(SLM_K3_BYTES == 7168u && SLM_K3_BYTES <= 8192u, "nvgu_m28: K3 SLM must be 7,168 B <= 8 KiB");
static_assert(SLM_K9_BYTES == 9216u, "nvgu_m28: K9_18SG SLM must be 9,216 B");

enum class Arm : int {
    K3_3SG_7K = 0,   // 3 SG16s/WG (WG=48), paired gate+up, 7,168 B SLM, 1 barrier (all scnt=1..8)
    K3_6SG_7K = 1,   // 6 SG16s/WG (WG=96), split gate/up, 7,168 B SLM, 1 barrier, PF=1
    K3_6SG_PF4 = 2,  // 6 SG16s/WG (WG=96), split gate/up, 7,168 B SLM, 1 barrier, PF=4 + L1 pref
    K9_18SG_PF1 = 3, // 18 SG16s/WG (WG=288), split gate/up, 9,216 B SLM, 1 barrier, PF=1
    K9_18SG_PF4 = 4, // 18 SG16s/WG (WG=288), split gate/up, 9,216 B SLM, 1 barrier, PF=4 + L1 pref
};

constexpr bool arm_valid(Arm a) noexcept {
    const int v = static_cast<int>(a);
    return v >= 0 && v < NUM_ARMS;
}

constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::K3_3SG_7K: return "K3_3SG_7K";
    case Arm::K3_6SG_7K: return "K3_6SG_7K";
    case Arm::K3_6SG_PF4: return "K3_6SG_PF4";
    case Arm::K9_18SG_PF1: return "K9_18SG_PF1";
    case Arm::K9_18SG_PF4: return "K9_18SG_PF4";
    }
    return "UNKNOWN";
}

constexpr int arm_wg_sgs(Arm a) noexcept {
    switch (a) {
    case Arm::K3_3SG_7K: return 3;
    case Arm::K3_6SG_7K:
    case Arm::K3_6SG_PF4: return 6;
    case Arm::K9_18SG_PF1:
    case Arm::K9_18SG_PF4: return 18;
    }
    return 0;
}

constexpr size_t slm_slot_idx(int slot, int row, int branch, int ln) noexcept {
    return static_cast<size_t>(slot) * static_cast<size_t>(STRIDE_SLOT) +
           static_cast<size_t>(row) * static_cast<size_t>(STRIDE_ROW) +
           static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln);
}

// ---- Immutable Fail-Closed Plan (reuses nvsp::Small3SlmGuViewArgs + adds arm & WG-grid checks) -----------------

using ViewArgs = nvsp::Small3SlmGuViewArgs;
using Args = nvsp::Small3SlmGuArgs;

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const ViewArgs &a, Arm arm) {
        if (!arm_valid(arm)) throw std::invalid_argument("ink::nvgu_m28::Plan: invalid Arm");
        // Validate every buffer, alignment, geometry, capacity, finite beta/lb, non-overlap via Small3SlmGuPlan
        const nvsp::Small3SlmGuPlan base = nvsp::Small3SlmGuPlan::make(a);
        const int wg_sgs = arm_wg_sgs(arm);
        size_t g1 = 0u, g2 = 0u;
        if (!dt::mul_ok(static_cast<size_t>(a.nff / 16), static_cast<size_t>(wg_sgs), g1) ||
            !dt::mul_ok(g1, static_cast<size_t>(SG_SIZE), g2) || g2 > static_cast<size_t>(INT_MAX)) {
            throw std::invalid_argument("ink::nvgu_m28::Plan: launch grid overflows int");
        }
        return Plan(base, arm);
    }

    static Plan make(const Args &a, Arm arm) {
        return make(ViewArgs{nvsp::CertView::from(a.cert), a.cols, a.nff, a.tiles, a.g, a.P, a.pp, a.p_cap, a.p_rows,
                             a.one, a.escale, a.escale_cap, a.beta, a.lb, a.Hp, a.hpp, a.hp_cap, a.hp_rows},
                    arm);
    }

    const ViewArgs &args() const noexcept { return base_.args(); }
    const nvsp::Small3SlmGuPlan &base_plan() const noexcept { return base_; }
    const nvsp::Geo &geo() const noexcept { return base_.geo(); }
    Arm arm() const noexcept { return arm_; }

  private:
    Plan(const nvsp::Small3SlmGuPlan &base, Arm arm) noexcept : base_(base), arm_(arm) {}
    nvsp::Small3SlmGuPlan base_;
    Arm arm_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan> && !std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host 0-ULP Exact Reference & K3/K9 Emulation (Tier-0 ASan+UBSan) -------------------------------------

namespace host {

// Exact K3 7-slot SLM emulation (verifies ((0+s0)+s1)+s2 + s3..s8 == 0+s0+s1+..+s8 bit-for-bit, incl. -0.0f).
template <class SegEvalFn>
inline void eval_k3_emul(const Plan &p, SegEvalFn &&eval_seg) {
    const ViewArgs &a = p.args();
    const nvsp::Geo &geo = p.geo();
    if (a.tiles <= 0) return;
    const int nt = a.g.ntiles[0];
    const int nrb = a.nff / 16;

    for (int t = 0; t < a.tiles; ++t) {
        if (nt <= 0 || t >= nt) continue;
        const int cnt = a.g.tile_n[t];
        if (cnt <= 0 || cnt > TILE_MAX) continue;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = a.one ? s3p::width_of(MMAX, nvsp::imin(MMAX, cnt))
                                 : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int hp_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : hp_s0;
        if (s0 < 0 || s0 > a.p_rows - p_need) continue;
        if (hp_s0 < 0 || hp_s0 > a.hp_rows - cnt) continue;
        const int raw_e = a.g.tile_exp[t];
        if (a.escale != nullptr && (raw_e < 0 || raw_e >= geo.ne)) continue;
        const int e = slmgu1::host::clamp_expert_host(raw_e, geo.ne);

        for (int rbk = 0; rbk < nrb; ++rbk) {
            std::array<float, SLM_K3_FLOATS> slm{};
            for (int sub = 0; sub < cnt; sub += MMAX) {
                const int scnt = nvsp::imin(MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);

                // Chunk 0: segments 0, 1, 2 folded sequentially from +0.0f into slot 0
                for (int i = 0; i < K3_SEGS_PER_CHUNK; ++i) {
                    std::array<std::array<float, 16>, MMAX> gp{}, up{};
                    eval_seg(e, rbk, i, sub_s0, scnt, gp, up);
                    for (int m = 0; m < scnt; ++m) {
                        for (int ln = 0; ln < 16; ++ln) {
                            const size_t ig = slm_slot_idx(0, m, 0, ln);
                            const size_t iu = slm_slot_idx(0, m, 1, ln);
                            if (i == 0) {
                                slm[ig] = 0.0f + gp[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                                slm[iu] = 0.0f + up[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            } else {
                                slm[ig] = slm[ig] + gp[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                                slm[iu] = slm[iu] + up[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            }
                        }
                    }
                }
                // Chunks 1 & 2: segments 3..8 written individually into slots 1..6
                for (int seg = 3; seg < NSEG; ++seg) {
                    std::array<std::array<float, 16>, MMAX> gp{}, up{};
                    eval_seg(e, rbk, seg, sub_s0, scnt, gp, up);
                    const int slot = seg - 2; // 1..6
                    for (int m = 0; m < scnt; ++m) {
                        for (int ln = 0; ln < 16; ++ln) {
                            slm[slm_slot_idx(slot, m, 0, ln)] = gp[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            slm[slm_slot_idx(slot, m, 1, ln)] = up[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                        }
                    }
                }

                // Single barrier -> strict ascending fold over slots 0..6
                const bool sc = a.escale != nullptr;
                const float es = sc ? a.escale[e] : 1.0f;
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < 16; ++ln) {
                        float tg = slm[slm_slot_idx(0, r, 0, ln)];
                        float tu = slm[slm_slot_idx(0, r, 1, ln)];
                        for (int s = 1; s < K3_SLM_SLOTS; ++s) {
                            tg = tg + slm[slm_slot_idx(s, r, 0, ln)];
                            tu = tu + slm[slm_slot_idx(s, r, 1, ln)];
                        }
                        const float v = nvsp::slm_act_host(tg, tu, es, sc, a.beta, a.lb);
                        uint16_t b0 = 0, b1 = 0, b2 = 0;
                        nvsp::slm_split3_host(v, b0, b1, b2);
                        const size_t off = static_cast<size_t>(hp_s0 + sub + r) * static_cast<size_t>(a.nff) +
                                           static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln);
                        a.Hp[off] = b0;
                        a.Hp[a.hpp + off] = b1;
                        a.Hp[2u * a.hpp + off] = b2;
                    }
                }
            }
        }
    }
}

} // namespace host

// ---- SYCL Device Kernels (grf_size<128>, sub_group_size<16>, 0 B priv / 0 B spill) -----------------------------

#ifndef INK_NVGU_M28_HOST_ONLY

namespace detail {

// DevSGPack policy writing BOTH branches into 7-slot dual-branch SLM (used by K3_3SG_7K).
// If ACCUM_SLOT0 == true, accumulates into slot 0 (`0.0f + val` when FIRST_IN_SLOT0, else `slm + val`).
template <bool ACCUM_SLOT0, bool FIRST_IN_SLOT0>
struct DevSGPackK3Dual : nvsp::DevSGPack {
    sycl::local_accessor<float, 1> slm;
    size_t slot_base;
    int cnt;
    const float *b0_tag;

    nvsp::RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int) const {
        return nvsp::load_row<false>(pay, cap, d, nvsp::SEG, ln);
    }
    static nvsp::Words4 expand(const nvsp::RowWords &g, uint32_t d, int) {
        return nvsp::expand_row<0, false>(g, d, nvsp::SEG);
    }

    template <int M>
    void store(float *dst, typename nvsp::DevSGPack::template C<M> c) const {
        const size_t boff = (dst == b0_tag) ? 0u : 16u;
        INK_NVGU_M28_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                const size_t idx = slot_base + static_cast<size_t>(m) * static_cast<size_t>(STRIDE_ROW) + boff +
                                   static_cast<size_t>(ln);
                const float v = nvsp::slm_lane_el<M>(c, m);
                if constexpr (ACCUM_SLOT0) {
                    if constexpr (FIRST_IN_SLOT0) {
                        slm[idx] = 0.0f + v; // preserves exact (+0.0f) + (-0.0f) == +0.0f
                    } else {
                        slm[idx] = slm[idx] + v;
                    }
                } else {
                    slm[idx] = v;
                }
            }
        }
    }
};

// Single-branch M-row exact 16-step segment body (PF=1, rolled 4-step inner loop matching s3_pack<M, 0>).
// Returns M-row vector `c1 + c23` in exact s3_pack operation order.
template <int M>
inline typename nvsp::DevSGPack::template C<M>
s3_pack_1blk_pf1(const nvsp::DevSGPack &o, const uint8_t *cb, uint32_t d, const uint8_t *pay, size_t cap,
                 int k0, const uint16_t *pa, size_t pp, int cols) {
    using A = typename nvsp::DevSGPack::template A<M>;
    using C = typename nvsp::DevSGPack::template C<M>;
    uint64_t r = nvsp::code_fetch1(cb, k0, o.ln);
    nvsp::Words4 x = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, cap, d, nvsp::SEG, o.ln), d, nvsp::SEG);
    C c1 = o.template zero<M>();
    C c23 = o.template zero<M>();
    for (int b = 0; b < nvsp::SEG; b += nvsp::TP) {
        uint32_t q = x.w[0];
        INK_NVGU_M28_NOUNROLL
        for (int i = 0; i < nvsp::TP; ++i) {
            const int kk = b + i;
            const int kn = s3p::next_pass(k0, kk, nvsp::SEG, 1);
            const uint64_t n = nvsp::code_fetch1(cb, kn, o.ln);
            const nvd_int8 bw = o.bop(nvsp::dev::Raw{r, q & 0xFFu});
            const A x0a = o.template load_a<M>(pa + s3p::a_off(0, pp, 0, cols, kk));
            const A x1a = o.template load_a<M>(pa + s3p::a_off(1, pp, 0, cols, kk));
            const A x2a = o.template load_a<M>(pa + s3p::a_off(2, pp, 0, cols, kk));
            c1 = o.template dpas<M>(x0a, bw, c1);
            c23 = o.template dpas<M>(x1a, bw, c23);
            c23 = o.template dpas<M>(x2a, bw, c23);
            q >>= 8;
            r = n;
        }
        x.w[0] = x.w[1];
        x.w[1] = x.w[2];
        x.w[2] = x.w[3];
    }
    return o.template add<M>(c1, c23);
}

// Single-branch M-row exact 16-step segment body with PF=4 code prefetch & L1 prefetch_sep
// (generalizes xseg_pack_1blk to M in {1, 2, 4, 8} while preserving exact s3_pack DPAS/A-load order).
template <int M>
inline typename nvsp::DevSGPack::template C<M>
s3_pack_1blk_pf4(const nvsp::DevSGPack &o, const uint8_t *cb, uint32_t d, const uint8_t *pay, size_t cap,
                 int k0, const uint16_t *pa, size_t pp, int cols) {
    constexpr int PF = nvsp::PLAIN_PF; // 4
    using A = typename nvsp::DevSGPack::template A<M>;
    using C = typename nvsp::DevSGPack::template C<M>;
    uint64_t r[PF];
    INK_NVGU_M28_UNROLL
    for (int i = 0; i < PF; ++i) r[i] = nvsp::code_fetch1(cb, k0 + i, o.ln);
    nvsp::Words4 x = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, cap, d, nvsp::SEG, o.ln), d, nvsp::SEG);

    C c1 = o.template zero<M>();
    C c23 = o.template zero<M>();
    const int k_end = k0 + nvsp::SEG;
    for (int b = 0; b < nvsp::SEG; b += PF) {
        const int kb = k0 + b;
        const int kn = nvsp::imin(kb + PF, k_end - PF);
        uint64_t n[PF];
        INK_NVGU_M28_UNROLL
        for (int i = 0; i < PF; ++i) n[i] = nvsp::code_fetch1(cb, kn + i, o.ln);
        {
            namespace sx = sycl::ext::oneapi::experimental;
            const int kp = nvsp::imin(kb + nvsp::PLAIN_PD, k_end - PF);
            const uint8_t *cp = cb + static_cast<size_t>(kp & ~(nvsp::TP - 1)) * nvsp::CSB;
            const uint8_t *pfp = (o.ln < 8) ? (cp + static_cast<size_t>(o.ln) * 64u) : (cp + 7u * 64u);
            sx::prefetch(const_cast<uint8_t *>(pfp), 64, sx::properties{sx::prefetch_hint_L1});
        }
        uint32_t q = x.w[0];
        INK_NVGU_M28_UNROLL
        for (int i = 0; i < PF; ++i) {
            const int kk = b + i;
            const nvd_int8 bw = o.bop(nvsp::dev::Raw{r[i], q & 0xFFu});
            const A x0a = o.template load_a<M>(pa + s3p::a_off(0, pp, 0, cols, kk));
            const A x1a = o.template load_a<M>(pa + s3p::a_off(1, pp, 0, cols, kk));
            const A x2a = o.template load_a<M>(pa + s3p::a_off(2, pp, 0, cols, kk));
            c1 = o.template dpas<M>(x0a, bw, c1);
            c23 = o.template dpas<M>(x1a, bw, c23);
            c23 = o.template dpas<M>(x2a, bw, c23);
            q >>= 8;
        }
        INK_NVGU_M28_UNROLL
        for (int i = 0; i < PF; ++i) r[i] = n[i];
        x.w[0] = x.w[1];
        x.w[1] = x.w[2];
        x.w[2] = x.w[3];
    }
    return o.template add<M>(c1, c23);
}

// Store 1-branch M-row segment partial into SLM (with optional slot-0 accumulation for K3 chunk 0).
template <int M, bool ACCUM_SLOT0, bool FIRST_IN_SLOT0>
inline void store_1blk_slm(sycl::local_accessor<float, 1> slm, size_t slot_base, int branch, int ln, int cnt,
                           typename nvsp::DevSGPack::template C<M> c) {
    const size_t boff = static_cast<size_t>(branch) * 16u;
    INK_NVGU_M28_UNROLL
    for (int m = 0; m < M; ++m) {
        if (m < cnt) {
            const size_t idx = slot_base + static_cast<size_t>(m) * static_cast<size_t>(STRIDE_ROW) + boff +
                               static_cast<size_t>(ln);
            const float v = nvsp::slm_lane_el<M>(c, m);
            if constexpr (ACCUM_SLOT0) {
                if constexpr (FIRST_IN_SLOT0) slm[idx] = 0.0f + v;
                else slm[idx] = slm[idx] + v;
            } else {
                slm[idx] = v;
            }
        }
    }
}

// Single-branch 3-segment K3 chunk runner (with cross-segment scale payload prefetch for PF4!).
template <int M, bool USE_PF4>
inline void run_k3_chunk_1blk(const nvsp::DevSGPack &o, const uint8_t *We, const nvsp::LayoutDev &L,
                              int blk, int chunk, int branch, int scnt, const uint16_t *p_row_base,
                              size_t pp, int cols, sycl::local_accessor<float, 1> slm) {
    const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
    const uint8_t *dp = We + L.desc_off + static_cast<size_t>(blk) * static_cast<size_t>(L.ngroups) * 4u;
    const uint8_t *pay = We + L.pay_off;
    const size_t cap = L.pay_cap;
    const int seg0 = chunk * K3_SEGS_PER_CHUNK;

    if (chunk == 0) {
        // Chunk 0: segments 0, 1, 2 -> sequentially accumulated into SLM slot 0 from +0.0f
        INK_NVGU_M28_UNROLL
        for (int i = 0; i < K3_SEGS_PER_CHUNK; ++i) {
            const int seg = i;
            const int k0 = seg * nvsp::SEG;
            const uint32_t d = nvsp::ldg<uint32_t>(dp + static_cast<size_t>(seg) * 4u);
            const uint16_t *pa = p_row_base + static_cast<size_t>(k0) * 16u;
            const auto res = USE_PF4 ? s3_pack_1blk_pf4<M>(o, cb, d, pay, cap, k0, pa, pp, cols)
                                     : s3_pack_1blk_pf1<M>(o, cb, d, pay, cap, k0, pa, pp, cols);
            if (i == 0) store_1blk_slm<M, true, true>(slm, 0u, branch, o.ln, scnt, res);
            else store_1blk_slm<M, true, false>(slm, 0u, branch, o.ln, scnt, res);
        }
    } else {
        // Chunks 1 & 2: segments 3..5 -> slots 1..3; segments 6..8 -> slots 4..6
        for (int i = 0; i < K3_SEGS_PER_CHUNK; ++i) {
            const int seg = seg0 + i;
            const int slot = seg - 2; // 1..6
            const int k0 = seg * nvsp::SEG;
            const uint32_t d = nvsp::ldg<uint32_t>(dp + static_cast<size_t>(seg) * 4u);
            const uint16_t *pa = p_row_base + static_cast<size_t>(k0) * 16u;
            const auto res = USE_PF4 ? s3_pack_1blk_pf4<M>(o, cb, d, pay, cap, k0, pa, pp, cols)
                                     : s3_pack_1blk_pf1<M>(o, cb, d, pay, cap, k0, pa, pp, cols);
            store_1blk_slm<M, false, false>(slm, static_cast<size_t>(slot) * static_cast<size_t>(STRIDE_SLOT),
                                            branch, o.ln, scnt, res);
        }
    }
}

} // namespace detail

// ---- Kernel 0 (Arm::K3_3SG_7K): 3 SG16s/WG (WG=48), paired gate+up, 7,168 B SLM, 1 barrier ---------------------

struct XGuM28K3PairedK {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 7 * 8 * 32 = 1,792 floats = 7,168 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M, bool ACCUM0, bool FIRST0>
    void run_seg_paired(sycl::sub_group sg, int ln, int slot, int seg, int scnt, const uint8_t *We,
                        int blk0, int blk1, const uint16_t *p_row_base) const {
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint32_t d0 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        const int k0 = seg * nvsp::SEG;
        const uint16_t *pa = p_row_base + static_cast<size_t>(k0) * 16u;
        float btag[2];
        const detail::DevSGPackK3Dual<ACCUM0, FIRST0> o{{{sg, ln, cols, 2 * nff}},
                                                        slm,
                                                        static_cast<size_t>(slot) * static_cast<size_t>(STRIDE_SLOT),
                                                        scnt,
                                                        &btag[0]};
        nvsp::s3_pack<M, nvsp::IU_DEF>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, nvsp::SEG,
                                       pa, pp, cols, &btag[0], &btag[1]);
    }

    template <int M>
    void run_chunk(sycl::sub_group sg, int ln, int chunk, int scnt, const uint8_t *We,
                   int blk0, int blk1, const uint16_t *p_row_base) const {
        if (chunk == 0) {
            run_seg_paired<M, true, true>(sg, ln, 0, 0, scnt, We, blk0, blk1, p_row_base);
            run_seg_paired<M, true, false>(sg, ln, 0, 1, scnt, We, blk0, blk1, p_row_base);
            run_seg_paired<M, true, false>(sg, ln, 0, 2, scnt, We, blk0, blk1, p_row_base);
        } else {
            const int seg0 = chunk * K3_SEGS_PER_CHUNK;
            for (int i = 0; i < K3_SEGS_PER_CHUNK; ++i) {
                const int seg = seg0 + i;
                run_seg_paired<M, false, false>(sg, ln, seg - 2, seg, scnt, We, blk0, blk1, p_row_base);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform fail-closed guards before any barrier
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, nvsp::imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int chunk = static_cast<int>(sg.get_group_linear_id()); // 0..2
        const int ln = static_cast<int>(sg.get_local_linear_id());    // 0..15
        const int rbk = static_cast<int>(it.get_group(1));            // 0..nff/16 - 1

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = nvsp::imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);

            {
                const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                const int blk0 = s3p::blkof<0>(nff, rbk, 0);
                const int blk1 = s3p::blkof<0>(nff, rbk, 1);
                const uint16_t *p_row_base = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);
                if (scnt <= 1) run_chunk<1>(sg, ln, chunk, scnt, We, blk0, blk1, p_row_base);
                else if (scnt <= 2) run_chunk<2>(sg, ln, chunk, scnt, We, blk0, blk1, p_row_base);
                else if (scnt <= 4) run_chunk<4>(sg, ln, chunk, scnt, We, blk0, blk1, p_row_base);
                else run_chunk<8>(sg, ln, chunk, scnt, We, blk0, blk1, p_row_base);
            }

            // Single WG-uniform local-space barrier for ALL scnt in 1..8!
            it.barrier(sycl::access::fence_space::local_space);

            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[nvsp::clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
            for (int r = chunk; r < scnt; r += K3_CHUNKS) {
                const size_t rbase = static_cast<size_t>(r) * static_cast<size_t>(STRIDE_ROW) + static_cast<size_t>(ln);
                float tg = slm[rbase];
                float tu = slm[rbase + 16u];
                INK_NVGU_M28_UNROLL
                for (int s = 1; s < K3_SLM_SLOTS; ++s) {
                    const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(STRIDE_SLOT) + rbase;
                    tg = tg + slm[sb];
                    tu = tu + slm[sb + 16u];
                }
                const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
                ink::split3_store(
                    v, Hp + static_cast<size_t>(hp_s0 + sub + r) * static_cast<size_t>(nff) +
                           static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                    hpp);
            }
        }
    }
};

// ---- Kernel 1 & 2 (Arm::K3_6SG_7K & Arm::K3_6SG_PF4): 6 SG16s/WG (WG=96), split gate/up, 7,168 B SLM ----------

template <bool USE_PF4>
struct XGuM28K3Split6K {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 7 * 8 * 32 = 1,792 floats = 7,168 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, nvsp::imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..5
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk = static_cast<int>(it.get_group(1));          // 0..nff/16 - 1
        const int branch = sgi / K3_CHUNKS;                         // 0=gate, 1=up
        const int chunk = sgi % K3_CHUNKS;                          // 0..2

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = nvsp::imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);

            {
                const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                const int blk = s3p::blkof<0>(nff, rbk, branch);
                const uint16_t *p_row_base = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);
                const nvsp::DevSGPack o{{sg, ln, cols, 2 * nff}};
                if (scnt <= 1) detail::run_k3_chunk_1blk<1, USE_PF4>(o, We, L, blk, chunk, branch, scnt, p_row_base, pp, cols, slm);
                else if (scnt <= 2) detail::run_k3_chunk_1blk<2, USE_PF4>(o, We, L, blk, chunk, branch, scnt, p_row_base, pp, cols, slm);
                else if (scnt <= 4) detail::run_k3_chunk_1blk<4, USE_PF4>(o, We, L, blk, chunk, branch, scnt, p_row_base, pp, cols, slm);
                else detail::run_k3_chunk_1blk<8, USE_PF4>(o, We, L, blk, chunk, branch, scnt, p_row_base, pp, cols, slm);
            }

            // Single WG-uniform local-space barrier for ALL scnt in 1..8!
            it.barrier(sycl::access::fence_space::local_space);

            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[nvsp::clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
            for (int r = sgi; r < scnt; r += 6) {
                const size_t rbase = static_cast<size_t>(r) * static_cast<size_t>(STRIDE_ROW) + static_cast<size_t>(ln);
                float tg = slm[rbase];
                float tu = slm[rbase + 16u];
                INK_NVGU_M28_UNROLL
                for (int s = 1; s < K3_SLM_SLOTS; ++s) {
                    const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(STRIDE_SLOT) + rbase;
                    tg = tg + slm[sb];
                    tu = tu + slm[sb + 16u];
                }
                const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
                ink::split3_store(
                    v, Hp + static_cast<size_t>(hp_s0 + sub + r) * static_cast<size_t>(nff) +
                           static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                    hpp);
            }
        }
    }
};

// ---- Kernel 3 & 4 (Arm::K9_18SG_PF1 & Arm::K9_18SG_PF4): 18 SG16s/WG (WG=288), split gate/up, 9,216 B SLM -----

template <bool USE_PF4>
struct XGuM28K9Split18K {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 9 * 8 * 32 = 2,304 floats = 9,216 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_seg(const nvsp::DevSGPack &o, const uint8_t *cb, uint32_t d, const uint8_t *pay, size_t cap,
                 int seg, int branch, int scnt, const uint16_t *pa) const {
        const int k0 = seg * nvsp::SEG;
        const auto res = USE_PF4 ? detail::s3_pack_1blk_pf4<M>(o, cb, d, pay, cap, k0, pa, pp, cols)
                                 : detail::s3_pack_1blk_pf1<M>(o, cb, d, pay, cap, k0, pa, pp, cols);
        detail::store_1blk_slm<M, false, false>(slm, static_cast<size_t>(seg) * static_cast<size_t>(STRIDE_SLOT),
                                                branch, o.ln, scnt, res);
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, nvsp::imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..17
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk = static_cast<int>(it.get_group(1));          // 0..nff/16 - 1
        const int branch = sgi / NSEG;                              // 0=gate, 1=up
        const int seg = sgi % NSEG;                                 // 0..8

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = nvsp::imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);

            {
                const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                const int blk = s3p::blkof<0>(nff, rbk, branch);
                const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
                const uint32_t d = nvsp::ldg<uint32_t>(
                    We + L.desc_off + (static_cast<size_t>(blk) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
                const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols) +
                                     static_cast<size_t>(seg * nvsp::SEG) * 16u;
                const nvsp::DevSGPack o{{sg, ln, cols, 2 * nff}};
                if (scnt <= 1) run_seg<1>(o, cb, d, We + L.pay_off, L.pay_cap, seg, branch, scnt, pa);
                else if (scnt <= 2) run_seg<2>(o, cb, d, We + L.pay_off, L.pay_cap, seg, branch, scnt, pa);
                else if (scnt <= 4) run_seg<4>(o, cb, d, We + L.pay_off, L.pay_cap, seg, branch, scnt, pa);
                else run_seg<8>(o, cb, d, We + L.pay_off, L.pay_cap, seg, branch, scnt, pa);
            }

            // Single WG-uniform local-space barrier for ALL scnt in 1..8!
            it.barrier(sycl::access::fence_space::local_space);

            if (sgi < scnt) {
                float tg = 0.0f;
                float tu = 0.0f;
                const size_t rbase = static_cast<size_t>(sgi) * static_cast<size_t>(STRIDE_ROW) + static_cast<size_t>(ln);
                INK_NVGU_M28_UNROLL
                for (int s = 0; s < NSEG; ++s) {
                    const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(STRIDE_SLOT) + rbase;
                    tg = tg + slm[sb];
                    tu = tu + slm[sb + 16u];
                }
                const bool sc = op.escale != nullptr;
                const float es = sc ? op.escale[nvsp::clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
                const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
                ink::split3_store(
                    v, Hp + static_cast<size_t>(hp_s0 + sub + sgi) * static_cast<size_t>(nff) +
                           static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                    hpp);
            }
        }
    }
};

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &p) {
    static_assert(arm_valid(A), "nvgu_m28::launch_arm: invalid arm");
    if (p.arm() != A) throw std::invalid_argument("ink::nvgu_m28::launch_arm: plan arm mismatch");
    const ViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.nff / 16;
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(a.cert.geo());
    const nvsp::DevGroups g = nvsp::DevGroups::of(a.g);
    const nvsp::dev::ActOp op{a.escale, a.beta, a.lb};

    if constexpr (A == Arm::K3_3SG_7K) {
        constexpr size_t WG = 3u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nrb) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGuM28K3PairedK{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g,
                                           a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K3_6SG_7K) {
        constexpr size_t WG = 6u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nrb) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGuM28K3Split6K<false>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g,
                                                  a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K3_6SG_PF4) {
        constexpr size_t WG = 6u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nrb) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGuM28K3Split6K<true>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g,
                                                 a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K9_18SG_PF1) {
        constexpr size_t WG = 18u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nrb) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGuM28K9Split18K<false>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g,
                                                   a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else {
        constexpr size_t WG = 18u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nrb) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGuM28K9Split18K<true>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g,
                                                  a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    }
}

inline sycl::event launch(sycl::queue &q, const Plan &p) {
    switch (p.arm()) {
    case Arm::K3_3SG_7K: return launch_arm<Arm::K3_3SG_7K>(q, p);
    case Arm::K3_6SG_7K: return launch_arm<Arm::K3_6SG_7K>(q, p);
    case Arm::K3_6SG_PF4: return launch_arm<Arm::K3_6SG_PF4>(q, p);
    case Arm::K9_18SG_PF1: return launch_arm<Arm::K9_18SG_PF1>(q, p);
    case Arm::K9_18SG_PF4: return launch_arm<Arm::K9_18SG_PF4>(q, p);
    }
    throw std::invalid_argument("ink::nvgu_m28::launch: invalid arm");
}

#endif // INK_NVGU_M28_HOST_ONLY

} // namespace ink::nvgu_m28

#undef INK_NVGU_M28_UNROLL
#undef INK_NVGU_M28_NOUNROLL
