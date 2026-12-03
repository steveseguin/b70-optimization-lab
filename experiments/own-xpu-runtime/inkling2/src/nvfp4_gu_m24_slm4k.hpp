#pragma once
// nvfp4_gu_m24_slm4k.hpp: Win #61A-4 Phase 2 — <=4 KiB / <=2 KiB SLM + M<=4 Specialized K3/K9 Arms
// for M=2..4 NVFP4 SEP_PACK moe_gate_up (namespace ink::nvgu_m24).
//
// Motivation from Phase 1 (280-cell Card-0 cold-L2 ABBA):
//   - K3_6SG_7K (8 KiB SLM slot -> 8 WGs/core = 48 SGs/core) beat incumbent slmgu1::XSmall3SlmGu1BarK
//     by +96.5 us (+7.91%, 16/16) at (320, REAL_ZIPF, M=2), +83.1 us (+7.44%, 16/16) at (320, HEAVY, M=2),
//     +43.3 us (+3.90%, 16/16) at (256, HEAVY, M=3), and +19.7 us (+2.04%, 16/16) at (256, REAL_ZIPF, M=2),
//     whenever active WGs sat in (224, 320] (past slmgu1's 7 WGs/core = 224 WGs/wave ceiling).
//   - Meanwhile K3_3SG_7K (8 KiB SLM slot -> 8 WGs/core = 24 SGs/core = 37.5% occupancy!) was SLM-throttled.
//   - At M <= 4 (cnt <= 4 guaranteed!), eliminating the M=8 3-barrier path shrinks SLM to <= 4 KiB
//     (3,584 B for K3; 2,304 B for K9 M<=2; 1,792 B for K3 M<=2), unlocking 16..21 WGs/core on Xe2!
//
// Arms (all grf_size<128>, 0 B priv / 0 B spill, 1 barrier, strict 0-ULP vs slmgu1 FMA & -DINK_NO_FMA):
//   - Arm::K3_3SG_4K  (0): 3 SG16s/WG (WG=48), paired gate+up, 3,584 B (<=4 KiB) SLM, cnt <= 4
//   - Arm::K3_6SG_4K  (1): 6 SG16s/WG (WG=96), split gate/up,  3,584 B (<=4 KiB) SLM, cnt <= 4
//   - Arm::K9_9SG_M24 (2): 9 SG16s/WG (WG=144), paired gate+up, 4,608 B SLM, 1-bar ONLY (no M=8/3-bar code), cnt <= 4
//   - Arm::K3_3SG_2K  (3): 3 SG16s/WG (WG=48), paired gate+up, 1,792 B (<=2 KiB) SLM, cnt <= 2 (M==2)
//   - Arm::K9_9SG_2K  (4): 9 SG16s/WG (WG=144), paired gate+up, 2,304 B (<=4 KiB) SLM, 1-bar ONLY, cnt <= 2 (M==2)

#include "xmx_slm_gu_1bar.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if defined(__clang__)
#define INK_NVGU_M24_UNROLL _Pragma("unroll")
#define INK_NVGU_M24_NOUNROLL _Pragma("nounroll")
#else
#define INK_NVGU_M24_UNROLL
#define INK_NVGU_M24_NOUNROLL
#endif

namespace ink::nvgu_m24 {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF = 128;
inline constexpr int NSEG = 9;
inline constexpr int K3_CHUNKS = 3;
inline constexpr int K3_SLM_SLOTS = 7;
inline constexpr int STRIDE_ROW = 32; // 2 branches x 16 lanes (0 bank conflicts)
inline constexpr int NUM_ARMS = 5;

inline constexpr size_t SLM_K3_4K_FLOATS = static_cast<size_t>(K3_SLM_SLOTS) * 4u * 32u; // 896 floats = 3,584 B <= 4 KiB
inline constexpr size_t SLM_K3_2K_FLOATS = static_cast<size_t>(K3_SLM_SLOTS) * 2u * 32u; // 448 floats = 1,792 B <= 2 KiB
inline constexpr size_t SLM_K9_4K_FLOATS = static_cast<size_t>(NSEG) * 4u * 32u;         // 1,152 floats = 4,608 B
inline constexpr size_t SLM_K9_2K_FLOATS = static_cast<size_t>(NSEG) * 2u * 32u;         // 576 floats = 2,304 B <= 4 KiB

static_assert(SLM_K3_4K_FLOATS * 4u == 3584u && SLM_K3_4K_FLOATS * 4u <= 4096u);
static_assert(SLM_K3_2K_FLOATS * 4u == 1792u && SLM_K3_2K_FLOATS * 4u <= 2048u);
static_assert(SLM_K9_2K_FLOATS * 4u == 2304u && SLM_K9_2K_FLOATS * 4u <= 4096u);

enum class Arm : int {
    K3_3SG_4K = 0,
    K3_6SG_4K = 1,
    K9_9SG_M24 = 2,
    K3_3SG_2K = 3,
    K9_9SG_2K = 4,
};

constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::K3_3SG_4K: return "K3_3SG_4K";
    case Arm::K3_6SG_4K: return "K3_6SG_4K";
    case Arm::K9_9SG_M24: return "K9_9SG_M24";
    case Arm::K3_3SG_2K: return "K3_3SG_2K";
    case Arm::K9_9SG_2K: return "K9_9SG_2K";
    }
    return "?";
}

constexpr int arm_max_cnt(Arm a) noexcept {
    return (a == Arm::K3_3SG_2K || a == Arm::K9_9SG_2K) ? 2 : 4;
}

namespace detail {

// Block-read A-load policy for M in {1, 2, 4}: uses s3p::load_rows<M> (sub-group block reads directly from
// const uint16_t *) for all widths, avoiding s3p::load_jm<4>'s uint16_t* -> bfloat16* cast (nvd::a_ok enforced).
struct DevSGPackBlockRead : nvsp::DevSGPack {
    template <int M>
    typename nvsp::DevSGPack::template A<M> load_a(const uint16_t *p) const {
        return s3p::load_rows<M>(sg, p, cols);
    }
};

template <int MAX_ROWS, bool ACCUM0, bool FIRST0>
struct DevSGPackK3Small : DevSGPackBlockRead {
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
        INK_NVGU_M24_UNROLL
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                const size_t idx = slot_base + static_cast<size_t>(m) * STRIDE_ROW + boff + static_cast<size_t>(ln);
                const float v = nvsp::slm_lane_el<M>(c, m);
                if constexpr (ACCUM0) {
                    if constexpr (FIRST0) slm[idx] = 0.0f + v;
                    else slm[idx] = slm[idx] + v;
                } else {
                    slm[idx] = v;
                }
            }
        }
    }
};

template <int M>
inline typename nvsp::DevSGPack::template C<M>
s3_pack_1blk_pf1(const DevSGPackBlockRead &o, const uint8_t *cb, uint32_t d, const uint8_t *pay, size_t cap,
                 int k0, const uint16_t *pa, size_t pp, int cols) {
    using A = typename nvsp::DevSGPack::template A<M>;
    using C = typename nvsp::DevSGPack::template C<M>;
    uint64_t r = nvsp::code_fetch1(cb, k0, o.ln);
    nvsp::Words4 x = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, cap, d, nvsp::SEG, o.ln), d, nvsp::SEG);
    C c1 = o.template zero<M>();
    C c23 = o.template zero<M>();
    for (int b = 0; b < nvsp::SEG; b += nvsp::TP) {
        uint32_t q = x.w[0];
        INK_NVGU_M24_NOUNROLL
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
        x.w[0] = x.w[1]; x.w[1] = x.w[2]; x.w[2] = x.w[3];
    }
    return o.template add<M>(c1, c23);
}

template <int M, bool ACCUM0, bool FIRST0>
inline void store_1blk_small(sycl::local_accessor<float, 1> slm, size_t slot_base, int branch, int ln, int cnt,
                             typename nvsp::DevSGPack::template C<M> c) {
    const size_t boff = static_cast<size_t>(branch) * 16u;
    INK_NVGU_M24_UNROLL
    for (int m = 0; m < M; ++m) {
        if (m < cnt) {
            const size_t idx = slot_base + static_cast<size_t>(m) * STRIDE_ROW + boff + static_cast<size_t>(ln);
            const float v = nvsp::slm_lane_el<M>(c, m);
            if constexpr (ACCUM0) {
                if constexpr (FIRST0) slm[idx] = 0.0f + v;
                else slm[idx] = slm[idx] + v;
            } else {
                slm[idx] = v;
            }
        }
    }
}

} // namespace detail

// K3_3SG specialized for MAX_ROWS in {2, 4} (1,792 B <= 2 KiB or 3,584 B <= 4 KiB SLM, 1 barrier, 0 M=8 bloat!)
template <int MAX_ROWS>
struct XGuM24K3PairedSmallK {
    static_assert(MAX_ROWS == 2 || MAX_ROWS == 4);
    static constexpr size_t STRIDE_SLOT = static_cast<size_t>(MAX_ROWS) * STRIDE_ROW;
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
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M, bool ACCUM0, bool FIRST0>
    void run_seg(sycl::sub_group sg, int ln, int slot, int seg, int cnt, const uint8_t *We,
                 int blk0, int blk1, const uint16_t *p_row_base) const {
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint32_t d0 = nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk0) * L.ngroups + seg) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk1) * L.ngroups + seg) * 4u);
        const int k0 = seg * nvsp::SEG;
        const uint16_t *pa = p_row_base + static_cast<size_t>(k0) * 16u;
        float btag[2];
        const detail::DevSGPackK3Small<MAX_ROWS, ACCUM0, FIRST0> o{{{{sg, ln, cols, 2 * nff}}},
                                                                   slm,
                                                                   static_cast<size_t>(slot) * STRIDE_SLOT,
                                                                   cnt,
                                                                   &btag[0]};
        nvsp::s3_pack<M, nvsp::IU_DEF>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, k0, nvsp::SEG,
                                       pa, pp, cols, &btag[0], &btag[1]);
    }

    template <int M>
    void run_chunk(sycl::sub_group sg, int ln, int chunk, int cnt, const uint8_t *We,
                   int blk0, int blk1, const uint16_t *p_row_base) const {
        if (chunk == 0) {
            run_seg<M, true, true>(sg, ln, 0, 0, cnt, We, blk0, blk1, p_row_base);
            run_seg<M, true, false>(sg, ln, 0, 1, cnt, We, blk0, blk1, p_row_base);
            run_seg<M, true, false>(sg, ln, 0, 2, cnt, We, blk0, blk1, p_row_base);
        } else {
            const int seg0 = chunk * 3;
            for (int i = 0; i < 3; ++i) {
                const int seg = seg0 + i;
                run_seg<M, false, false>(sg, ln, seg - 2, seg, cnt, We, blk0, blk1, p_row_base);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > MAX_ROWS) return;
        const int p_need = s3p::width_of(nvsp::SLM_MMAX, cnt);
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int chunk = static_cast<int>(sg.get_group_linear_id()); // 0..2
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int rbk = static_cast<int>(it.get_group(1));

        {
            const int e = nvsp::clamp_expert(raw_e, L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const int blk0 = s3p::blkof<0>(nff, rbk, 0);
            const int blk1 = s3p::blkof<0>(nff, rbk, 1);
            const uint16_t *p_row_base = P + static_cast<size_t>(s0) * static_cast<size_t>(cols);
            if (cnt <= 1) run_chunk<1>(sg, ln, chunk, cnt, We, blk0, blk1, p_row_base);
            else if (cnt <= 2) run_chunk<2>(sg, ln, chunk, cnt, We, blk0, blk1, p_row_base);
            else {
                if constexpr (MAX_ROWS == 4) run_chunk<4>(sg, ln, chunk, cnt, We, blk0, blk1, p_row_base);
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        const bool sc = op.escale != nullptr;
        const float es = sc ? op.escale[nvsp::clamp_expert(raw_e, L.ne)] : 1.0f;
        for (int r = chunk; r < cnt; r += K3_CHUNKS) {
            const size_t rbase = static_cast<size_t>(r) * STRIDE_ROW + static_cast<size_t>(ln);
            float tg = slm[rbase];
            float tu = slm[rbase + 16u];
            INK_NVGU_M24_UNROLL
            for (int s = 1; s < K3_SLM_SLOTS; ++s) {
                const size_t sb = static_cast<size_t>(s) * STRIDE_SLOT + rbase;
                tg = tg + slm[sb];
                tu = tu + slm[sb + 16u];
            }
            const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
            ink::split3_store(v, Hp + static_cast<size_t>(hp_s0 + r) * nff + static_cast<size_t>(rbk) * 16u + ln, hpp);
        }
    }
};

// K3_6SG specialized for MAX_ROWS == 4 (3,584 B <= 4 KiB SLM -> 10 WGs/core = 60/64 SGs even at 64 KiB SLM!)
struct XGuM24K3Split6SmallK {
    static constexpr size_t STRIDE_SLOT = 4u * STRIDE_ROW;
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
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_chunk(const detail::DevSGPackBlockRead &o, const uint8_t *We, int blk, int chunk, int branch, int cnt,
                   const uint16_t *p_row_base) const {
        const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint8_t *dp = We + L.desc_off + static_cast<size_t>(blk) * static_cast<size_t>(L.ngroups) * 4u;
        const uint8_t *pay = We + L.pay_off;
        const size_t cap = L.pay_cap;
        if (chunk == 0) {
            INK_NVGU_M24_UNROLL
            for (int i = 0; i < 3; ++i) {
                const uint32_t d = nvsp::ldg<uint32_t>(dp + static_cast<size_t>(i) * 4u);
                const int k0 = i * nvsp::SEG;
                const auto res = detail::s3_pack_1blk_pf1<M>(o, cb, d, pay, cap, k0, p_row_base + static_cast<size_t>(k0) * 16u, pp, cols);
                if (i == 0) detail::store_1blk_small<M, true, true>(slm, 0u, branch, o.ln, cnt, res);
                else detail::store_1blk_small<M, true, false>(slm, 0u, branch, o.ln, cnt, res);
            }
        } else {
            const int seg0 = chunk * 3;
            for (int i = 0; i < 3; ++i) {
                const int seg = seg0 + i;
                const uint32_t d = nvsp::ldg<uint32_t>(dp + static_cast<size_t>(seg) * 4u);
                const int k0 = seg * nvsp::SEG;
                const auto res = detail::s3_pack_1blk_pf1<M>(o, cb, d, pay, cap, k0, p_row_base + static_cast<size_t>(k0) * 16u, pp, cols);
                detail::store_1blk_small<M, false, false>(slm, static_cast<size_t>(seg - 2) * STRIDE_SLOT, branch, o.ln, cnt, res);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > 4) return;
        const int p_need = s3p::width_of(nvsp::SLM_MMAX, cnt);
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..5
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int rbk = static_cast<int>(it.get_group(1));
        const int branch = sgi / 3;
        const int chunk = sgi % 3;

        {
            const int e = nvsp::clamp_expert(raw_e, L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const int blk = s3p::blkof<0>(nff, rbk, branch);
            const uint16_t *p_row_base = P + static_cast<size_t>(s0) * static_cast<size_t>(cols);
            const detail::DevSGPackBlockRead o{{{sg, ln, cols, 2 * nff}}};
            if (cnt <= 1) run_chunk<1>(o, We, blk, chunk, branch, cnt, p_row_base);
            else if (cnt <= 2) run_chunk<2>(o, We, blk, chunk, branch, cnt, p_row_base);
            else run_chunk<4>(o, We, blk, chunk, branch, cnt, p_row_base);
        }

        it.barrier(sycl::access::fence_space::local_space);

        if (sgi < cnt) {
            const size_t rbase = static_cast<size_t>(sgi) * STRIDE_ROW + static_cast<size_t>(ln);
            float tg = slm[rbase];
            float tu = slm[rbase + 16u];
            INK_NVGU_M24_UNROLL
            for (int s = 1; s < K3_SLM_SLOTS; ++s) {
                const size_t sb = static_cast<size_t>(s) * STRIDE_SLOT + rbase;
                tg = tg + slm[sb];
                tu = tu + slm[sb + 16u];
            }
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[nvsp::clamp_expert(raw_e, L.ne)] : 1.0f;
            const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
            ink::split3_store(v, Hp + static_cast<size_t>(hp_s0 + sgi) * nff + static_cast<size_t>(rbk) * 16u + ln, hpp);
        }
    }
};

// K9_9SG specialized for MAX_ROWS in {2, 4} (1-barrier ONLY, ZERO M=8 / 3-bar / up_buf[8] dead code!)
template <int MAX_ROWS>
struct XGuM24K9PairedSmallK {
    static_assert(MAX_ROWS == 2 || MAX_ROWS == 4);
    static constexpr size_t STRIDE_SEG = static_cast<size_t>(MAX_ROWS) * STRIDE_ROW;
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
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    template <int M>
    void run_seg(sycl::sub_group sg, int ln, int seg, int cnt, const uint8_t *We, int blk0, int blk1,
                 const uint16_t *pa) const {
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * nvsp::CSB;
        const uint32_t d0 = nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk0) * L.ngroups + seg) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(We + L.desc_off + (static_cast<size_t>(blk1) * L.ngroups + seg) * 4u);
        float btag[2];
        const detail::DevSGPackK3Small<MAX_ROWS, false, false> o{{{{sg, ln, cols, 2 * nff}}},
                                                                 slm,
                                                                 static_cast<size_t>(seg) * STRIDE_SEG,
                                                                 cnt,
                                                                 &btag[0]};
        nvsp::s3_pack<M, nvsp::IU_DEF>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, seg * nvsp::SEG, nvsp::SEG,
                                       pa, pp, cols, &btag[0], &btag[1]);
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > MAX_ROWS) return;
        const int p_need = s3p::width_of(nvsp::SLM_MMAX, cnt);
        const int hp_s0 = g.tile_s0[t];
        const int s0 = one ? 0 : hp_s0;
        if (s0 < 0 || s0 > p_rows - p_need) return;
        if (hp_s0 < 0 || hp_s0 > hp_rows - cnt) return;
        const int raw_e = g.tile_exp[t];
        if (op.escale != nullptr && (raw_e < 0 || raw_e >= L.ne)) return;

        const auto sg = it.get_sub_group();
        const int seg = static_cast<int>(sg.get_group_linear_id()); // 0..8
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int rbk = static_cast<int>(it.get_group(1));

        {
            const int e = nvsp::clamp_expert(raw_e, L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const int blk0 = s3p::blkof<0>(nff, rbk, 0);
            const int blk1 = s3p::blkof<0>(nff, rbk, 1);
            const uint16_t *pa = P + static_cast<size_t>(s0) * cols + static_cast<size_t>(seg * nvsp::SEG) * 16u;
            if (cnt <= 1) run_seg<1>(sg, ln, seg, cnt, We, blk0, blk1, pa);
            else if (cnt <= 2) run_seg<2>(sg, ln, seg, cnt, We, blk0, blk1, pa);
            else {
                if constexpr (MAX_ROWS == 4) run_seg<4>(sg, ln, seg, cnt, We, blk0, blk1, pa);
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        if (seg < cnt) {
            float tg = 0.0f, tu = 0.0f;
            const size_t rbase = static_cast<size_t>(seg) * STRIDE_ROW + static_cast<size_t>(ln);
            INK_NVGU_M24_UNROLL
            for (int s = 0; s < NSEG; ++s) {
                const size_t sb = static_cast<size_t>(s) * STRIDE_SEG + rbase;
                tg = tg + slm[sb];
                tu = tu + slm[sb + 16u];
            }
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[nvsp::clamp_expert(raw_e, L.ne)] : 1.0f;
            const float v = nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb);
            ink::split3_store(v, Hp + static_cast<size_t>(hp_s0 + seg) * nff + static_cast<size_t>(rbk) * 16u + ln, hpp);
        }
    }
};

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const slmgu1::Plan &p) {
    const slmgu1::ViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    if (!nvd::a_ok(a.P, a.pp, a.cols))
        throw std::invalid_argument("nvgu_m24::launch_arm: P/pp/cols misaligned for sub-group block reads");
    const int nrb = a.nff / 16;
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(a.cert.geo());
    const nvsp::DevGroups g = nvsp::DevGroups::of(a.g);
    const nvsp::dev::ActOp op{a.escale, a.beta, a.lb};
    if constexpr (A == Arm::K3_3SG_4K) {
        constexpr size_t WG = 3u * SG_SIZE;
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_4K_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(a.tiles, static_cast<size_t>(nrb) * WG), sycl::range<2>(1u, WG)),
                           XGuM24K3PairedSmallK<4>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K3_6SG_4K) {
        constexpr size_t WG = 6u * SG_SIZE;
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_4K_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(a.tiles, static_cast<size_t>(nrb) * WG), sycl::range<2>(1u, WG)),
                           XGuM24K3Split6SmallK{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K9_9SG_M24) {
        constexpr size_t WG = 9u * SG_SIZE;
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_4K_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(a.tiles, static_cast<size_t>(nrb) * WG), sycl::range<2>(1u, WG)),
                           XGuM24K9PairedSmallK<4>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else if constexpr (A == Arm::K3_3SG_2K) {
        constexpr size_t WG = 3u * SG_SIZE;
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K3_2K_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(a.tiles, static_cast<size_t>(nrb) * WG), sycl::range<2>(1u, WG)),
                           XGuM24K3PairedSmallK<2>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    } else {
        constexpr size_t WG = 9u * SG_SIZE;
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_2K_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(a.tiles, static_cast<size_t>(nrb) * WG), sycl::range<2>(1u, WG)),
                           XGuM24K9PairedSmallK<2>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, slm});
        });
    }
}

inline sycl::event launch(sycl::queue &q, const slmgu1::Plan &p, Arm arm) {
    switch (arm) {
    case Arm::K3_3SG_4K: return launch_arm<Arm::K3_3SG_4K>(q, p);
    case Arm::K3_6SG_4K: return launch_arm<Arm::K3_6SG_4K>(q, p);
    case Arm::K9_9SG_M24: return launch_arm<Arm::K9_9SG_M24>(q, p);
    case Arm::K3_3SG_2K: return launch_arm<Arm::K3_3SG_2K>(q, p);
    case Arm::K9_9SG_2K: return launch_arm<Arm::K9_9SG_2K>(q, p);
    }
    throw std::invalid_argument("nvgu_m24::launch: invalid arm");
}

} // namespace ink::nvgu_m24

#undef INK_NVGU_M24_UNROLL
#undef INK_NVGU_M24_NOUNROLL
