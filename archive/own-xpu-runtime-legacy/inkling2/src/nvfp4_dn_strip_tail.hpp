#pragma once
// nvfp4_dn_strip_tail.hpp: Win #62A-1 — Strip-Tail Grouped NVFP4 MoE Down Kernel (namespace ink::nvdn_st).
//
// Replaces XSmall3SlmDn (src/xmx_nvfp4_slm.hpp) at M = 5..8 on TP=4 n_ff-split widths (nff_loc in {256, 320})
// while preserving strict 0-ULP bit-exactness in BOTH FMA and -DINK_NO_FMA builds, 0 B private memory, and
// 0 B register spill at grf_size<128>, sub_group_size<16>:
//
//   - Arm A (nff_loc = 256, NFULL=1, TAIL_STEPS=0, STRIPS=2):
//       WG=32 (2 SG16s/WG), 0 B SLM, 0 barriers. Each SG owns one full 16-step K segment of one 32-channel
//       strip and directly writes the exact +0.0f-folded FP32 result into flat Y[orig_slot * ldy + col].
//
//   - Arm B (nff_loc = 320, NFULL=1, TAIL_STEPS=4, STRIPS=2):
//       WG=48 (3 SG16s/WG: 2 full-segment owner SGs retaining seg-0 in SROA registers + 1 shared tail SG
//       computing both strips' 4-step tails = 8 steps into 2,048 B SLM), 1 barrier per live subtile.
//       Eliminates XSmall3SlmDn<2>'s 2-SG/WG occupancy throttle (32 -> 48 SGs/core) and cuts launched SGs by 25%,
//       with zero tail-SG critical-path wait (8 tail steps finish ahead of 16 full-segment steps).
//
// Screened and intentionally excluded (honest Tier-1 Card-0 cold-L2 ABBA):
//   - nff_loc = 576 (TP=2, STRIPS in {2,3,4}): incumbent XSmall3SlmDn<3> (WG=48, 3 SGs/WG) already saturates B70
//     DRAM on REAL_ZIPF (~473 GB/s); StripTail lost -4..-55 us (S2) and -95..-217 us (S3/S4) on REAL_ZIPF.
//   - nff_loc = 320 STRIPS in {3,4}: strictly dominated by STRIPS=2 (+60..+175 us faster on REAL_ZIPF).
//   - nff_loc = 256 STRIPS in {1,4,8}: strictly dominated by STRIPS=2 on REAL_ZIPF M=5..8.
//
// Bit-exactness (0-ULP in BOTH FMA and -DINK_NO_FMA builds):
//   - Runs nvsp::s3_pack<M, IU> unchanged inside every segment (identical SEP_PACK scale expansion,
//     DecPP, dpas_m<M>, and c1 + c23 fold).
//   - Preserves strict ascending segment fold from +0.0f: (0.0f + seg0) [+ tail], matching XSmall3SlmDn
//     and Small3S + segmented combine bit-for-bit (including IEEE-754 signed zero).
//   - Preserves exact expert grouping, original slot indices, fail-closed bounds guards, and flat Y
//     output layout directly compatible with standalone tp2_combine / ffn_tail.

#include "xmx_nvfp4_slm.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__clang__)
#define INK_NVDN_ST_UNROLL _Pragma("unroll")
#define INK_NVDN_ST_NOUNROLL _Pragma("nounroll")
#else
#define INK_NVDN_ST_UNROLL
#define INK_NVDN_ST_NOUNROLL
#endif

namespace ink::nvdn_st {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF = 128;
inline constexpr int MMAX = nvsp::SLM_MMAX;            // 8
inline constexpr int TILE_MAX = nvsp::SLM_TILE_MAX;    // 16
inline constexpr int STRIDE_ROW = nvsp::SLM_STRIDE_ROW; // 32 floats (2 branches x 16 lanes, 0 bank conflicts)
inline constexpr int STRIDE_SEG = nvsp::SLM_STRIDE_SEG; // 256 floats = 1,024 B per tail strip slot
inline constexpr int WIN_STRIPS = 2;                    // Winning strip grouping for both nff=256 and nff=320

using Args = nvsp::Small3SlmDnArgs;
using ViewArgs = nvsp::Small3SlmDnViewArgs;

constexpr int nfull_of(int cols) noexcept {
    return (cols / 16) / nvsp::SEG;
}
constexpr int tail_steps_of(int cols) noexcept {
    return (cols / 16) % nvsp::SEG;
}
constexpr bool width_ok(int cols) noexcept {
    return cols == 256 || cols == 320;
}
constexpr int nsg_of(int nfull, int tail_steps, int strips) noexcept {
    return (tail_steps == 0) ? strips : (nfull * strips + 1);
}
constexpr size_t slm_floats_of(int nfull, int tail_steps, int strips) noexcept {
    return (tail_steps == 0) ? 0u : static_cast<size_t>(nfull * strips) * static_cast<size_t>(STRIDE_SEG);
}
constexpr size_t slm_bytes_of(int nfull, int tail_steps, int strips) noexcept {
    return slm_floats_of(nfull, tail_steps, strips) * sizeof(float);
}
constexpr bool shape_ok(int cols, int E) noexcept {
    return width_ok(cols) && E > 0 && (E % (32 * WIN_STRIPS)) == 0;
}

static_assert(slm_bytes_of(1, 0, WIN_STRIPS) == 0u, "256 arm must use 0 B SLM");
static_assert(slm_bytes_of(1, 4, WIN_STRIPS) == 2048u, "320 STRIPS=2 arm must use 2,048 B SLM");

// ---- Immutable host-validated Plan (mirrors nvsp::Small3SlmDnPlan) ---------------------------------------------

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const ViewArgs &a) {
        using nvsp::detail::require;
        require(a.cert.arm() == nvsp::Arm::SEP_PACK, "nvdn_st requires Arm::SEP_PACK certificate");
        require(shape_ok(a.cols, a.E), "nvdn_st: cols in {256, 320} and E % 64 == 0 required");
        nvsp::detail::cert_view_ok(a.cert, a.E, a.cols);
        require(nvsp::a_ok(a.P, a.pp, a.cols), "nvdn_st: P block-read alignment (nvd::a_ok)");
        nvsp::detail::tiles_ok(a.g, a.tiles);
        size_t slb = 0;
        require(a.slots && nvsp::detail::aligned(a.slots, 4) && a.slots_cap >= 1u &&
                    nvsp::detail::bytes_of<int32_t>(a.slots_cap, slb) && dt::range_ok(a.slots, slb),
                "nvdn_st: slots missing / misaligned / capacity");
        require(a.p_rows >= 1 && (!a.one || a.p_rows >= MMAX), "nvdn_st: P rows (one requires >= 8)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok(static_cast<size_t>(a.p_rows), static_cast<size_t>(a.cols), prow) && a.pp >= prow,
                "nvdn_st: P part stride < rows * cols");
        require(dt::mul_ok(a.pp, 2u, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap,
                "nvdn_st: P capacity");
        require(nvsp::detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb),
                "nvdn_st: P address range overflow");
        require(a.Y && nvsp::detail::aligned(a.Y, 16) && a.ldy == a.E && a.y_rows >= 1,
                "nvdn_st: Y alignment / ldy == E / y_rows");
        size_t yneed = 0, yb = 0;
        require(dt::mul_ok(static_cast<size_t>(a.y_rows), static_cast<size_t>(a.E), yneed),
                "nvdn_st: Y size overflow");
        require(yneed <= a.y_cap && nvsp::detail::bytes_of<float>(a.y_cap, yb) && dt::range_ok(a.Y, yb),
                "nvdn_st: Y capacity / range");
        require(!dt::overlap(a.Y, yb, a.cert.W(), a.cert.geo().tensor_bytes) &&
                    !dt::overlap(a.Y, yb, a.P, pb) &&
                    !dt::overlap(a.Y, yb, a.slots, slb) &&
                    !nvsp::detail::tiles_overlap(a.g, a.Y, yb),
                "nvdn_st: Y overlaps a read buffer");
        const int nfull = nfull_of(a.cols);
        const int tail = tail_steps_of(a.cols);
        const int nsg = nsg_of(nfull, tail, WIN_STRIPS);
        const int nwg1 = (a.E / 32) / WIN_STRIPS;
        size_t g1 = 0, g2 = 0;
        require(static_cast<size_t>(a.tiles) <= static_cast<size_t>(INT_MAX) &&
                    dt::mul_ok(static_cast<size_t>(nwg1), static_cast<size_t>(nsg), g1) &&
                    dt::mul_ok(g1, static_cast<size_t>(SG_SIZE), g2) && g2 <= static_cast<size_t>(INT_MAX),
                "nvdn_st: grid overflows int");
        return Plan(a);
    }

    static Plan make(const Args &a) {
        return make(ViewArgs{nvsp::CertView::from(a.cert), a.cols, a.E, a.tiles, a.g, a.slots, a.slots_cap,
                             a.P, a.pp, a.p_cap, a.p_rows, a.one, a.Y, a.ldy, a.y_rows, a.y_cap});
    }

    static Plan from_slm_dn(const nvsp::Small3SlmDnPlan &p) {
        return make(p.args());
    }

    const ViewArgs &args() const noexcept { return a_; }
    int strips() const noexcept { return WIN_STRIPS; }
    int nfull() const noexcept { return nfull_of(a_.cols); }
    int tail_steps() const noexcept { return tail_steps_of(a_.cols); }

  private:
    explicit Plan(const ViewArgs &a) noexcept : a_(a) {}
    const ViewArgs a_;
};

static_assert(!std::is_default_constructible_v<Plan> && !std::is_copy_assignable_v<Plan>,
              "ink::nvdn_st::Plan must be immutable");

#ifndef INK_NVSP_HOST_ONLY

namespace detail {

// Direct-write policy for NFULL=1, TAIL_STEPS=0 (nff_loc = 256): 0 B SLM, 0 barriers, exact +0.0f fold.
struct DevSGPackDirect : nvsp::DevSGPack {
    const int32_t *slots;
    int slot_base;
    int cnt;
    int y_rows;
    int ldy;
    int rbk;
    float *Y;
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
        const size_t col_off = static_cast<size_t>(rbk) * 32u + boff + static_cast<size_t>(ln);
        INK_NVDN_ST_UNROLL
        for (int m = 0; m < M; ++m) {
            if (M == 1 || M == 2 || m < cnt) {
                const int32_t orig_slot = slots[slot_base + m];
                if (orig_slot >= 0 && orig_slot < y_rows) {
                    Y[static_cast<size_t>(orig_slot) * static_cast<size_t>(ldy) + col_off] =
                        0.0f + nvsp::slm_lane_el<M>(c, m);
                }
            }
        }
    }
};

// Full-segment owner policy for NFULL=1, TAIL_STEPS=4 (nff_loc = 320):
// stores branch 0/1 directly into SROA-scalarized register arrays acc0[0..M-1], acc1[0..M-1] (0 B priv / 0 B spill).
struct DevSGPackFullOwner : nvsp::DevSGPack {
    const float *b0_tag;
    float *acc0;
    float *acc1;

    nvsp::RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int) const {
        return nvsp::load_row<false>(pay, cap, d, nvsp::SEG, ln);
    }
    static nvsp::Words4 expand(const nvsp::RowWords &g, uint32_t d, int) {
        return nvsp::expand_row<0, false>(g, d, nvsp::SEG);
    }

    template <int M>
    void store(float *dst, typename nvsp::DevSGPack::template C<M> c) const {
        if (dst == b0_tag) {
            INK_NVDN_ST_UNROLL
            for (int m = 0; m < M; ++m) acc0[m] = nvsp::slm_lane_el<M>(c, m);
        } else {
            INK_NVDN_ST_UNROLL
            for (int m = 0; m < M; ++m) acc1[m] = nvsp::slm_lane_el<M>(c, m);
        }
    }
};

// Shared tail-SG policy (compile-time ns == TAIL_STEPS, ALLOW_NS4 = true) storing directly to AS(3) SLM.
template <int TAIL_STEPS>
struct DevSGPackTail : nvsp::DevSGPack {
    sycl::local_accessor<float, 1> slm;
    size_t slm_base;
    int cnt;
    const float *b0_tag;

    nvsp::RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int) const {
        return nvsp::load_row<true>(pay, cap, d, TAIL_STEPS, ln);
    }
    static nvsp::Words4 expand(const nvsp::RowWords &g, uint32_t d, int) {
        return nvsp::expand_row<0, true>(g, d, TAIL_STEPS);
    }

    template <int M>
    void store(float *dst, typename nvsp::DevSGPack::template C<M> c) const {
        const size_t boff = (dst == b0_tag) ? 0u : 16u;
        INK_NVDN_ST_UNROLL
        for (int m = 0; m < M; ++m) {
            if (M == 1 || M == 2 || m < cnt) {
                slm[slm_base + static_cast<size_t>(m) * STRIDE_ROW + boff + static_cast<size_t>(ln)] =
                    nvsp::slm_lane_el<M>(c, m);
            }
        }
    }
};

} // namespace detail

// Primary template: Arm B — NFULL=1, TAIL_STEPS=4, STRIPS=2 (nff_loc = 320, WG=48, 2,048 B SLM, 1 barrier, GRF128).
template <int NFULL, int TAIL_STEPS, int STRIPS = WIN_STRIPS, int IU = nvsp::IU_DEF>
struct XSmall3SlmDnStripTail {
    static_assert(NFULL == 1 && TAIL_STEPS == 4 && STRIPS == WIN_STRIPS,
                  "XSmall3SlmDnStripTail: only winning Arm B <1, 4, 2> is enabled");

    static constexpr int N_SG = NFULL * STRIPS + 1; // 3 SGs (WG=48)
    static constexpr int TAIL_K0 = NFULL * nvsp::SEG; // 16
    static constexpr size_t SLM_FLOATS = slm_floats_of(NFULL, TAIL_STEPS, STRIPS); // 512 floats = 2,048 B

    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, E, p_rows, slots_lim, y_rows, ldy;
    nvsp::DevGroups g;
    const int32_t *slots;
    const uint16_t *P;
    size_t pp;
    bool one;
    float *Y;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_full(sycl::sub_group sg, int ln, int strip, int rbk0,
                  const uint8_t *We, int sub_s0, float *acc0, float *acc1) const {
        const int rbk = rbk0 + strip;
        const int blk0 = s3p::blkof<1>(cols, rbk, 0);
        const int blk1 = s3p::blkof<1>(cols, rbk, 1);
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint32_t d0 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups)) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups)) * 4u);
        const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);
        float btag[2];
        const detail::DevSGPackFullOwner o{{{sg, ln, cols, E}}, &btag[0], acc0, acc1};
        nvsp::s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, 0, nvsp::SEG,
                             pa, pp, cols, &btag[0], &btag[1]);
    }

    template <int M>
    void run_tails(sycl::sub_group sg, int ln, int rbk0, int cnt, const uint8_t *We, int sub_s0) const {
        const uint16_t *pa_tail =
            P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols) + static_cast<size_t>(TAIL_K0) * 16u;
        INK_NVDN_ST_NOUNROLL
        for (int s = 0; s < STRIPS; ++s) {
            const int rbk = rbk0 + s;
            const int blk0 = s3p::blkof<1>(cols, rbk, 0);
            const int blk1 = s3p::blkof<1>(cols, rbk, 1);
            const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * nvsp::CSB;
            const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * nvsp::CSB;
            const uint32_t d0 = nvsp::ldg<uint32_t>(
                We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + 1u) * 4u);
            const uint32_t d1 = nvsp::ldg<uint32_t>(
                We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + 1u) * 4u);
            const size_t slm_base = static_cast<size_t>(s) * static_cast<size_t>(STRIDE_SEG);
            float btag[2];
            const detail::DevSGPackTail<TAIL_STEPS> o{{{sg, ln, cols, E}}, slm, slm_base, cnt, &btag[0]};
            nvsp::s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, TAIL_K0, TAIL_STEPS,
                                 pa_tail, pp, cols, &btag[0], &btag[1]);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform metadata guards before any barrier (deadlock-free; supports cnt in [1, 16])
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > TILE_MAX) return;
        const int last_sub = (cnt > MMAX) ? MMAX : 0;
        const int p_need = one ? s3p::width_of(MMAX, nvsp::imin(MMAX, cnt))
                               : (last_sub + s3p::width_of(MMAX, cnt - last_sub));
        const int slot_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : slot_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..2
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int rbk0 = static_cast<int>(it.get_group(1)) * STRIPS;

        for (int sub = 0; sub < cnt; sub += MMAX) {
            if (sub > 0) it.barrier(sycl::access::fence_space::local_space);
            const int scnt = nvsp::imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            float acc0[MMAX] = {};
            float acc1[MMAX] = {};

            // Phase 1 (disjoint live range from Phase 2 slots/Y)
            {
                const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
                const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
                if (sgi < STRIPS) {
                    if (scnt <= 1) run_full<1>(sg, ln, sgi, rbk0, We, sub_s0, acc0, acc1);
                    else if (scnt <= 2) run_full<2>(sg, ln, sgi, rbk0, We, sub_s0, acc0, acc1);
                    else if (scnt <= 4) run_full<4>(sg, ln, sgi, rbk0, We, sub_s0, acc0, acc1);
                    else run_full<8>(sg, ln, sgi, rbk0, We, sub_s0, acc0, acc1);
                } else {
                    if (scnt <= 1) run_tails<1>(sg, ln, rbk0, scnt, We, sub_s0);
                    else if (scnt <= 2) run_tails<2>(sg, ln, rbk0, scnt, We, sub_s0);
                    else if (scnt <= 4) run_tails<4>(sg, ln, rbk0, scnt, We, sub_s0);
                    else run_tails<8>(sg, ln, rbk0, scnt, We, sub_s0);
                }
            }

            // 1 WG-uniform SLM barrier per live subtile
            it.barrier(sycl::access::fence_space::local_space);

            // Phase 2 (disjoint live range): 2 owner SGs fold (0.0f + seg0) + tail and write flat Y
            if (sgi < STRIPS) {
                const int rbk = rbk0 + sgi;
                const size_t tail_slot = static_cast<size_t>(sgi) * static_cast<size_t>(STRIDE_SEG);
                const size_t col_off = static_cast<size_t>(rbk) * 32u + static_cast<size_t>(ln);
                const int slot_base = slot_s0 + sub;

                INK_NVDN_ST_UNROLL
                for (int m = 0; m < MMAX; ++m) {
                    if (m < scnt) {
                        const size_t tb = tail_slot + static_cast<size_t>(m) * STRIDE_ROW + static_cast<size_t>(ln);
                        const float y0 = (0.0f + acc0[m]) + slm[tb];
                        const float y1 = (0.0f + acc1[m]) + slm[tb + 16u];
                        const int32_t orig_slot = slots[slot_base + m];
                        if (orig_slot >= 0 && orig_slot < y_rows) {
                            float *yo = Y + static_cast<size_t>(orig_slot) * static_cast<size_t>(ldy) + col_off;
                            yo[0] = y0;
                            yo[16] = y1;
                        }
                    }
                }
            }
        }
    }
};

// Partial specialization: Arm A — NFULL=1, TAIL_STEPS=0, STRIPS=2 (nff_loc = 256, WG=32, 0 B SLM, 0 barriers, GRF128).
template <int STRIPS, int IU>
struct XSmall3SlmDnStripTail<1, 0, STRIPS, IU> {
    static_assert(STRIPS == WIN_STRIPS, "XSmall3SlmDnStripTail<1,0>: only winning Arm A <1, 0, 2> is enabled");

    static constexpr int N_SG = STRIPS;
    static constexpr size_t SLM_FLOATS = 0u;

    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, E, p_rows, slots_lim, y_rows, ldy;
    nvsp::DevGroups g;
    const int32_t *slots;
    const uint16_t *P;
    size_t pp;
    bool one;
    float *Y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_subtile(sycl::sub_group sg, int ln, int rbk, const uint8_t *We,
                     int sub_s0, int slot_base, int scnt) const {
        const int blk0 = s3p::blkof<1>(cols, rbk, 0);
        const int blk1 = s3p::blkof<1>(cols, rbk, 1);
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint32_t d0 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups)) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(
            We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups)) * 4u);
        const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(cols);
        float btag[2];
        const detail::DevSGPackDirect o{{{sg, ln, cols, E}}, slots, slot_base, scnt, y_rows, ldy, rbk, Y, &btag[0]};
        nvsp::s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, 0, nvsp::SEG,
                             pa, pp, cols, &btag[0], &btag[1]);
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
        const int slot_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : slot_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int rbk = static_cast<int>(it.get_group(1)) * STRIPS + sgi;
        const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
        const uint8_t *We = W + static_cast<size_t>(e) * L.estride;

        for (int sub = 0; sub < cnt; sub += MMAX) {
            const int scnt = nvsp::imin(MMAX, cnt - sub);
            const int sub_s0 = one ? 0 : (s0 + sub);
            const int slot_base = slot_s0 + sub;
            if (scnt <= 1) run_subtile<1>(sg, ln, rbk, We, sub_s0, slot_base, scnt);
            else if (scnt <= 2) run_subtile<2>(sg, ln, rbk, We, sub_s0, slot_base, scnt);
            else if (scnt <= 4) run_subtile<4>(sg, ln, rbk, We, sub_s0, slot_base, scnt);
            else run_subtile<8>(sg, ln, rbk, We, sub_s0, slot_base, scnt);
        }
    }
};

// ---- Typed & dispatched launchers ------------------------------------------------------------------------------

template <int NFULL, int TAIL_STEPS, int STRIPS = WIN_STRIPS, int IU = nvsp::IU_DEF>
inline sycl::event launch_exact(sycl::queue &q, const Plan &p) {
    if (p.nfull() != NFULL || p.tail_steps() != TAIL_STEPS || p.strips() != STRIPS) {
        throw std::invalid_argument("ink::nvdn_st::launch_exact: plan geometry mismatch");
    }
    const ViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int nwg1 = (a.E / 32) / STRIPS;
    constexpr int N_SG = nsg_of(NFULL, TAIL_STEPS, STRIPS);
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(a.cert.geo());
    const nvsp::DevGroups g = nvsp::DevGroups::of(a.g);
    const int slots_lim = static_cast<int>(std::min<size_t>(a.slots_cap, static_cast<size_t>(INT_MAX)));
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(a.tiles), static_cast<size_t>(nwg1) * static_cast<size_t>(N_SG) * SG_SIZE),
        sycl::range<2>(1u, static_cast<size_t>(N_SG) * SG_SIZE));

    if constexpr (TAIL_STEPS == 0) {
        return q.submit([&](sycl::handler &h) {
            h.parallel_for(ndr, XSmall3SlmDnStripTail<NFULL, TAIL_STEPS, STRIPS, IU>{
                                    a.cert.W(), L, a.cols, a.E, a.p_rows, slots_lim, a.y_rows, a.ldy,
                                    g, a.slots, a.P, a.pp, a.one, a.Y});
        });
    } else {
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(slm_floats_of(NFULL, TAIL_STEPS, STRIPS), h);
            h.parallel_for(ndr, XSmall3SlmDnStripTail<NFULL, TAIL_STEPS, STRIPS, IU>{
                                    a.cert.W(), L, a.cols, a.E, a.p_rows, slots_lim, a.y_rows, a.ldy,
                                    g, a.slots, a.P, a.pp, a.one, a.Y, slm});
        });
    }
}

template <int IU = nvsp::IU_DEF>
inline sycl::event launch(sycl::queue &q, const Plan &p) {
    if (p.nfull() == 1 && p.tail_steps() == 0) return launch_exact<1, 0, WIN_STRIPS, IU>(q, p);
    if (p.nfull() == 1 && p.tail_steps() == 4) return launch_exact<1, 4, WIN_STRIPS, IU>(q, p);
    throw std::invalid_argument("ink::nvdn_st::launch: unsupported (nfull, tail_steps)");
}

#endif // INK_NVSP_HOST_ONLY

} // namespace ink::nvdn_st

#undef INK_NVDN_ST_UNROLL
#undef INK_NVDN_ST_NOUNROLL
