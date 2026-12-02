#pragma once
// xmx_slm_gu_1bar.hpp: Mega-Win #56B — 1-Barrier Dual-Branch SLM-Folded NVFP4 Gate|Up (namespace ink::slmgu1).
//
// Motivation:
//   Incumbent nvsp::XSmall3SlmGu (src/xmx_nvfp4_slm.hpp) executes 3 work-group barriers per tile x output strip
//   even when scnt <= 4 (write gate -> bar1 -> read gate -> bar2 -> write up -> bar3 -> read up), costing up to
//   405,504 barriers/step on 1xB70 (and ~100k-200k barriers/step on TP=2/4).
//
// Zero-Extra-SLM 1-Barrier Elimination (0-ULP bit-exact in BOTH FMA and -DINK_NO_FMA, 0 B private, 0 B spill):
//   - Existing SLM budget is EXACTLY 4,608 B = 1,152 floats = 9 segments x 128 floats/segment (<= 8 KiB Xe2 slot).
//   - Whenever WG-uniform scnt <= 4 (covering ~95% of M=2..8 expert tiles!):
//       * BOTH branch 0 (gate) and branch 1 (up) fit SIMULTANEOUSLY in the SAME 4,608 B SLM:
//           9 segments x 4 rows x 2 branches x 16 lanes x 4 B = 4,608 B (ZERO additional SLM!).
//       * Layout: slm_gu_dual_index(seg, row, branch, ln) = seg * 128 + row * 32 + branch * 16 + ln
//         (0 bank conflicts on Xe2 32-bank SLM: gate hits banks 0..15, up hits banks 16..31).
//       * Phase 1 runs the EXISTING nvsp::s3_pack<M, IU> ONCE (zero duplicate weight/activation loads!) with
//         DevSGPackSLMGuDual writing BOTH gate and up directly into SLM (zero up_buf registers live across barrier!).
//       * ONE single local_space barrier replaces THREE barriers!
//       * Phase 2 (parallel across seg < scnt) folds BOTH tg and tu from +0.0f in strict ascending s = 0..8 order,
//         applies exact nvsp::dev::act(tg, tu, es, sc, beta, lb), and stores 3-plane BF16 via ink::split3_store.
//   - Whenever WG-uniform scnt >= 5 (5..8):
//       * Runs the exact existing 3-barrier branch-split path (s3_pack<8, IU> + DevSGPackSLMGu + up_buf[8]) with
//         ZERO regression on high-overlap tiles and full support for degenerate cnt in 9..16 (2 sub-passes).
//
// Host-only mode: define INK_SLMGU1_HOST_ONLY before including (and #undef after). Zero macros are left defined.

#if defined(INK_SLMGU1_HOST_ONLY) && !defined(INK_NVSP_HOST_ONLY)
#define INK_NVSP_HOST_ONLY 1
#define INK_SLMGU1_SET_NVSP_HOST 1
#endif

#include "xmx_nvfp4_slm.hpp"

#ifdef INK_SLMGU1_SET_NVSP_HOST
#undef INK_NVSP_HOST_ONLY
#undef INK_SLMGU1_SET_NVSP_HOST
#endif

#if defined(__clang__)
#define INK_SLMGU1_UNROLL _Pragma("unroll")
#else
#define INK_SLMGU1_UNROLL
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ink::slmgu1 {

// ---- Exact 4,608 B dual-branch SLM geometry (ZERO extra SLM vs nvsp::XSmall3SlmGu) -----------------------------

inline constexpr int NSEG = nvsp::SLM_GU_NSEG;                      // 9
inline constexpr int MMAX = nvsp::SLM_MMAX;                         // 8
inline constexpr int TILE_MAX = nvsp::SLM_TILE_MAX;                 // 16
inline constexpr int DUAL_MAX_ROWS = 4;                             // scnt <= 4 uses 1-barrier dual-branch SLM
inline constexpr int DUAL_STRIDE_ROW = 32;                          // 2 branches x 16 lanes (0 bank conflicts on 32-bank SLM)
inline constexpr int DUAL_STRIDE_SEG = DUAL_MAX_ROWS * DUAL_STRIDE_ROW; // 128 floats = 512 B/seg
inline constexpr size_t SLM_FLOATS = nvsp::SLM_GU_FLOATS;           // 1,152 floats = 4,608 B (UNCHANGED!)
inline constexpr size_t SLM_BYTES = SLM_FLOATS * sizeof(float);     // 4,608 B <= 8 KiB Xe2 hw slot

static_assert(DUAL_STRIDE_SEG == nvsp::SLM_GU_STRIDE_SEG,
              "slmgu1: dual-branch per-segment stride must equal incumbent 128 floats");
static_assert(static_cast<size_t>(NSEG) * static_cast<size_t>(DUAL_STRIDE_SEG) == SLM_FLOATS && SLM_BYTES == 4608u,
              "slmgu1: dual-branch SLM must fit identically inside existing 4,608 B buffer");

// Bank-conflict-free dual-branch SLM float index for scnt <= 4: (seg in 0..8, row in 0..3, branch in 0..1, ln in 0..15).
constexpr size_t slm_gu_dual_index(int seg, int row, int branch, int ln) noexcept {
    return static_cast<size_t>(seg) * static_cast<size_t>(DUAL_STRIDE_SEG) +
           static_cast<size_t>(row) * static_cast<size_t>(DUAL_STRIDE_ROW) +
           static_cast<size_t>(branch) * 16u + static_cast<size_t>(ln);
}

// Re-export plan types so callers can use slmgu1::Plan / slmgu1::ViewArgs directly.
using Plan = nvsp::Small3SlmGuPlan;
using Args = nvsp::Small3SlmGuArgs;
using ViewArgs = nvsp::Small3SlmGuViewArgs;

// ---- Pure-Host 0-ULP Reference & 1-Barrier Emulation (Tier-0 ASan+UBSan) ---------------------------------------

namespace host {

constexpr int clamp_expert_host(int32_t e, int ne) noexcept {
    return (e < 0) ? 0 : (e >= ne ? (ne - 1) : static_cast<int>(e));
}

// Callback contract:
//   eval_seg(int e, int rbk, int seg, int sub_s0, int scnt,
//            std::array<std::array<float, 16>, MMAX> &gate_out,
//            std::array<std::array<float, 16>, MMAX> &up_out)
// computes the exact 16-lane gate (branch 0) and up (branch 1) segment partials for rows 0..scnt-1.

// Exact line-for-line host mirror of incumbent nvsp::XSmall3SlmGu (3-barrier branch-split 4,608 B SLM).
template <class SegEvalFn>
inline void eval_incumbent_ref(const Plan &p, SegEvalFn &&eval_seg) {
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
        const int e = clamp_expert_host(raw_e, geo.ne);

        for (int rbk = 0; rbk < nrb; ++rbk) {
            std::array<float, SLM_FLOATS> slm{};
            for (int sub = 0; sub < cnt; sub += MMAX) {
                const int scnt = nvsp::imin(MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);
                std::array<std::array<std::array<float, 16>, MMAX>, NSEG> up_buf{};

                // Phase 1: write gate into 4,608 B SLM, hold up in per-SG up_buf
                for (int seg = 0; seg < NSEG; ++seg) {
                    std::array<std::array<float, 16>, MMAX> g_part{}, u_part{};
                    eval_seg(e, rbk, seg, sub_s0, scnt, g_part, u_part);
                    for (int m = 0; m < scnt; ++m) {
                        for (int ln = 0; ln < 16; ++ln) {
                            slm[nvsp::slm_gu_index(seg, m, ln)] = g_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)] =
                                u_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                        }
                    }
                }
                // Barrier #1 -> Phase 2a: fold gate
                std::array<std::array<float, 16>, MMAX> tg{};
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < 16; ++ln) {
                        float acc = 0.0f;
                        for (int s = 0; s < NSEG; ++s) acc = acc + slm[nvsp::slm_gu_index(s, r, ln)];
                        tg[static_cast<size_t>(r)][static_cast<size_t>(ln)] = acc;
                    }
                }
                // Barrier #2 -> write up into same 4,608 B SLM
                for (int seg = 0; seg < NSEG; ++seg) {
                    for (int m = 0; m < scnt; ++m) {
                        for (int ln = 0; ln < 16; ++ln) {
                            slm[nvsp::slm_gu_index(seg, m, ln)] =
                                up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)];
                        }
                    }
                }
                // Barrier #3 -> Phase 2b: fold up, apply act, split3_store
                const bool sc = a.escale != nullptr;
                const float es = sc ? a.escale[e] : 1.0f;
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < 16; ++ln) {
                        float tu = 0.0f;
                        for (int s = 0; s < NSEG; ++s) tu = tu + slm[nvsp::slm_gu_index(s, r, ln)];
                        const float v = nvsp::slm_act_host(tg[static_cast<size_t>(r)][static_cast<size_t>(ln)], tu, es, sc,
                                                           a.beta, a.lb);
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

// Exact line-for-line host mirror of XSmall3SlmGu1BarK (1-barrier dual-branch SLM for scnt <= 4,
// exact 3-barrier branch-split SLM for scnt >= 5; identical 4,608 B SLM buffer).
// MUT (host test only; never instantiated on GPU):
//   1 = collide branch 1 (up) onto branch 0 (gate) offset inside dual-branch SLM
//   2 = reverse segment fold order (8 down to 0) in dual-branch path
//   3 = drop segment s == 8 in dual-branch path
//   4 = corrupt row index clamp (row = m & 1) in dual-branch path
template <int MUT = 0, class SegEvalFn>
inline void eval_1bar(const Plan &p, SegEvalFn &&eval_seg, uint64_t *barriers_executed = nullptr) {
    const ViewArgs &a = p.args();
    const nvsp::Geo &geo = p.geo();
    if (a.tiles <= 0) return;
    const int nt = a.g.ntiles[0];
    const int nrb = a.nff / 16;
    uint64_t nbars = 0;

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
        const int e = clamp_expert_host(raw_e, geo.ne);

        for (int rbk = 0; rbk < nrb; ++rbk) {
            std::array<float, SLM_FLOATS> slm{};
            for (int sub = 0; sub < cnt; sub += MMAX) {
                if (sub > 0) ++nbars; // pass boundary barrier for cnt in 9..16
                const int scnt = nvsp::imin(MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);
                const bool sc = a.escale != nullptr;
                const float es = sc ? a.escale[e] : 1.0f;

                if (scnt <= DUAL_MAX_ROWS) {
                    // 1-BARRIER DUAL-BRANCH PATH (scnt in 1..4)
                    for (int seg = 0; seg < NSEG; ++seg) {
                        std::array<std::array<float, 16>, MMAX> g_part{}, u_part{};
                        eval_seg(e, rbk, seg, sub_s0, scnt, g_part, u_part);
                        for (int m = 0; m < scnt; ++m) {
                            const int wm = (MUT == 4) ? (m & 1) : m;
                            for (int ln = 0; ln < 16; ++ln) {
                                slm[slm_gu_dual_index(seg, wm, 0, ln)] =
                                    g_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                                slm[slm_gu_dual_index(seg, wm, (MUT == 1) ? 0 : 1, ln)] =
                                    u_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            }
                        }
                    }
                    ++nbars; // SINGLE local_space barrier!

                    for (int r = 0; r < scnt; ++r) {
                        for (int ln = 0; ln < 16; ++ln) {
                            float tg = 0.0f;
                            float tu = 0.0f;
                            if constexpr (MUT == 2) {
                                for (int s = NSEG - 1; s >= 0; --s) {
                                    tg = tg + slm[slm_gu_dual_index(s, r, 0, ln)];
                                    tu = tu + slm[slm_gu_dual_index(s, r, 1, ln)];
                                }
                            } else {
                                const int slim = (MUT == 3) ? (NSEG - 1) : NSEG;
                                for (int s = 0; s < slim; ++s) {
                                    tg = tg + slm[slm_gu_dual_index(s, r, 0, ln)];
                                    tu = tu + slm[slm_gu_dual_index(s, r, 1, ln)];
                                }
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
                } else {
                    // EXACT 3-BARRIER BRANCH-SPLIT PATH (scnt in 5..8)
                    std::array<std::array<std::array<float, 16>, MMAX>, NSEG> up_buf{};
                    for (int seg = 0; seg < NSEG; ++seg) {
                        std::array<std::array<float, 16>, MMAX> g_part{}, u_part{};
                        eval_seg(e, rbk, seg, sub_s0, scnt, g_part, u_part);
                        for (int m = 0; m < scnt; ++m) {
                            for (int ln = 0; ln < 16; ++ln) {
                                slm[nvsp::slm_gu_index(seg, m, ln)] = g_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                                up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)] =
                                    u_part[static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            }
                        }
                    }
                    ++nbars; // Barrier #1
                    std::array<std::array<float, 16>, MMAX> tg{};
                    for (int r = 0; r < scnt; ++r) {
                        for (int ln = 0; ln < 16; ++ln) {
                            float acc = 0.0f;
                            for (int s = 0; s < NSEG; ++s) acc = acc + slm[nvsp::slm_gu_index(s, r, ln)];
                            tg[static_cast<size_t>(r)][static_cast<size_t>(ln)] = acc;
                        }
                    }
                    ++nbars; // Barrier #2
                    for (int seg = 0; seg < NSEG; ++seg) {
                        for (int m = 0; m < scnt; ++m) {
                            for (int ln = 0; ln < 16; ++ln) {
                                slm[nvsp::slm_gu_index(seg, m, ln)] =
                                    up_buf[static_cast<size_t>(seg)][static_cast<size_t>(m)][static_cast<size_t>(ln)];
                            }
                        }
                    }
                    ++nbars; // Barrier #3
                    for (int r = 0; r < scnt; ++r) {
                        for (int ln = 0; ln < 16; ++ln) {
                            float tu = 0.0f;
                            for (int s = 0; s < NSEG; ++s) tu = tu + slm[nvsp::slm_gu_index(s, r, ln)];
                            const float v = nvsp::slm_act_host(tg[static_cast<size_t>(r)][static_cast<size_t>(ln)], tu, es,
                                                               sc, a.beta, a.lb);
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
    if (barriers_executed) *barriers_executed = nbars;
}

} // namespace host

// ---- SYCL Device Kernel & Launcher (grf_size<128>, sub_group_size<16>, 4,608 B SLM, 0 B priv / 0 B spill) ------

#ifndef INK_SLMGU1_HOST_ONLY

// DevSGPack policy for scnt <= 4: writes BOTH gate (boff=0) and up (boff=16) directly into the 4,608 B SLM!
struct DevSGPackSLMGuDual : nvsp::DevSGPack {
    sycl::local_accessor<float, 1> slm;
    size_t seg_base;
    int cnt;
    const float *b0_tag;

    // Small3SlmGuPlan enforces steps == 9 * SEG (cols == 2304): every segment is full 16-step SEG.
    nvsp::RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int) const {
        return nvsp::load_row<false>(pay, cap, d, nvsp::SEG, ln);
    }
    static nvsp::Words4 expand(const nvsp::RowWords &g, uint32_t d, int) {
        return nvsp::expand_row<0, false>(g, d, nvsp::SEG);
    }

    template <int M>
    void store(float *dst, typename nvsp::DevSGPack::template C<M> c) const {
        const size_t boff = (dst == b0_tag) ? 0u : 16u;
        INK_SLMGU1_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                slm[seg_base + static_cast<size_t>(m) * static_cast<size_t>(DUAL_STRIDE_ROW) + boff +
                    static_cast<size_t>(ln)] = nvsp::slm_lane_el<M>(c, m);
            }
        }
    }
};

// WG-flipped parallel-K SLM-folded NVFP4 gate|up with 1-barrier dual-branch fast path for scnt <= 4
// and exact 3-barrier branch-split path for scnt >= 5 (identical 4,608 B SLM, 144 WI/WG, grf_size<128>).
template <int IU = nvsp::IU_DEF>
struct XSmall3SlmGu1BarK {
    static constexpr int GRF = 128;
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
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int M>
    void run_seg_dual(sycl::sub_group sg, int ln, int seg, int cnt, const uint8_t *We, int blk0, int blk1, int k0,
                      int ns, const uint16_t *pa) const {
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint32_t d0 =
            nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        const uint32_t d1 =
            nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        float btag[2];
        const DevSGPackSLMGuDual o{{{sg, ln, cols, 2 * nff}},
                                   slm,
                                   static_cast<size_t>(seg) * static_cast<size_t>(DUAL_STRIDE_SEG),
                                   cnt,
                                   &btag[0]};
        nvsp::s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, ns, pa, pp, cols, &btag[0], &btag[1]);
    }

    void run_seg_split8(sycl::sub_group sg, int ln, int seg, int cnt, const uint8_t *We, int blk0, int blk1, int k0,
                        int ns, const uint16_t *pa, float *up_buf) const {
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
        const uint32_t d0 =
            nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        const uint32_t d1 =
            nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
        float btag[2];
        const nvsp::DevSGPackSLMGu o{{{sg, ln, cols, 2 * nff}},
                                     slm,
                                     static_cast<size_t>(seg) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_SEG),
                                     cnt,
                                     &btag[0],
                                     up_buf};
        nvsp::s3_pack<MMAX, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, ns, pa, pp, cols, &btag[0], &btag[1]);
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (identical to nvsp::XSmall3SlmGu; deadlock-free)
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
        const int seg = static_cast<int>(sg.get_group_linear_id()); // 0..8
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk = static_cast<int>(it.get_group(1));          // 0..nff/16 - 1
        const size_t seg_base = static_cast<size_t>(seg) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_SEG);

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = nvsp::imin(MMAX, cnt - sub); // 100% WG-uniform
            const int sub_s0 = one ? 0 : (s0 + sub);

            if (scnt <= DUAL_MAX_ROWS) {
                // ---- Fast Path (scnt in 1..4): BOTH gate & up in 4,608 B SLM -> 1 SINGLE BARRIER! ----
                {
                    const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                    const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                    const int blk0 = s3p::blkof<0>(nff, rbk, 0);
                    const int blk1 = s3p::blkof<0>(nff, rbk, 1);
                    const int k0 = seg * nvsp::SEG;
                    constexpr int ns = nvsp::SEG;
                    const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols) + static_cast<size_t>(k0) * 16u;
                    if (scnt <= 1) run_seg_dual<1>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                    else if (scnt <= 2) run_seg_dual<2>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                    else run_seg_dual<4>(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa);
                }

                // Single WG-uniform local-space barrier (all 9 SGs wrote BOTH gate and up into 4,608 B SLM)
                it.barrier(sycl::access::fence_space::local_space);

                if (seg < scnt) {
                    float tg = 0.0f;
                    float tu = 0.0f;
                    const size_t rbase = static_cast<size_t>(seg) * static_cast<size_t>(DUAL_STRIDE_ROW) + static_cast<size_t>(ln);
                    INK_SLMGU1_UNROLL
                    for (int s = 0; s < NSEG; ++s) {
                        const size_t sb = static_cast<size_t>(s) * static_cast<size_t>(DUAL_STRIDE_SEG) + rbase;
                        tg = tg + slm[sb];
                        tu = tu + slm[sb + 16u];
                    }
                    const bool sc = op.escale != nullptr;
                    const float es = sc ? op.escale[nvsp::clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
                    const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
                    ink::split3_store(
                        v, Hp + static_cast<size_t>(hp_s0 + sub + seg) * static_cast<size_t>(nff) +
                               static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                        hpp);
                }
            } else {
                // ---- High-Overlap Path (scnt in 5..8): Exact 3-barrier branch-split 4,608 B SLM ----
                float up_buf[MMAX] = {};
                {
                    const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                    const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                    const int blk0 = s3p::blkof<0>(nff, rbk, 0);
                    const int blk1 = s3p::blkof<0>(nff, rbk, 1);
                    const int k0 = seg * nvsp::SEG;
                    constexpr int ns = nvsp::SEG;
                    const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols) + static_cast<size_t>(k0) * 16u;
                    run_seg_split8(sg, ln, seg, scnt, We, blk0, blk1, k0, ns, pa, up_buf);
                }

                // Barrier #1 (WG-uniform): all 9 SGs wrote gate into 4,608 B SLM
                it.barrier(sycl::access::fence_space::local_space);

                float tg = 0.0f;
                const size_t rbase = static_cast<size_t>(seg) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_ROW) + static_cast<size_t>(ln);
                if (seg < scnt) {
                    INK_SLMGU1_UNROLL
                    for (int s = 0; s < NSEG; ++s) {
                        tg = tg + slm[static_cast<size_t>(s) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_SEG) + rbase];
                    }
                }

                // Barrier #2 (WG-uniform): all SGs finished reading gate before reusing SLM for up
                it.barrier(sycl::access::fence_space::local_space);

                INK_SLMGU1_UNROLL
                for (int m = 0; m < MMAX; ++m) {
                    if (m < scnt) {
                        slm[seg_base + static_cast<size_t>(m) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_ROW) +
                            static_cast<size_t>(ln)] = up_buf[m];
                    }
                }

                // Barrier #3 (WG-uniform): all 9 SGs wrote up into 4,608 B SLM
                it.barrier(sycl::access::fence_space::local_space);

                if (seg < scnt) {
                    float tu = 0.0f;
                    INK_SLMGU1_UNROLL
                    for (int s = 0; s < NSEG; ++s) {
                        tu = tu + slm[static_cast<size_t>(s) * static_cast<size_t>(nvsp::SLM_GU_STRIDE_SEG) + rbase];
                    }
                    const bool sc = op.escale != nullptr;
                    const float es = sc ? op.escale[nvsp::clamp_expert(g.tile_exp[t], L.ne)] : 1.0f;
                    const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
                    ink::split3_store(
                        v, Hp + static_cast<size_t>(hp_s0 + sub + seg) * static_cast<size_t>(nff) +
                               static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                        hpp);
                }
            }
        }
    }
};

template <int IU = nvsp::IU_DEF>
inline sycl::event launch(sycl::queue &q, const Plan &p) {
    const ViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nrb = a.nff / 16;
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(a.cert.geo());
    const nvsp::DevGroups g = nvsp::DevGroups::of(a.g);
    const nvsp::dev::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(SLM_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.tiles),
                                             static_cast<size_t>(nrb) * static_cast<size_t>(NSEG) * 16u),
                              sycl::range<2>(1u, static_cast<size_t>(NSEG) * 16u)),
            XSmall3SlmGu1BarK<IU>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp,
                                 slm});
    });
}

#endif // INK_SLMGU1_HOST_ONLY

} // namespace ink::slmgu1

#undef INK_SLMGU1_UNROLL
