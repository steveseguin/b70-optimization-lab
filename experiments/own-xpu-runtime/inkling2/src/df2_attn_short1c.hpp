#pragma once
// df2_attn_short1c.hpp: Win #61C-3 — Single-Chunk Short-Context DFlash2 Attention Specialization.
// Namespace: ink::df2a1c
//
// Targets short-context DFlash2 attention when `nk <= 320 && plan.span() == CH` (retaining RH=8 and
// the existing CH=32 (nk <= 128) / CH=64 (128 < nk <= 320) threshold):
//   - Eliminates 4,096 B Q-staging SLM (`qs`), 96 B running-state SLM (`rs`), and the initial WG barrier.
//   - Loads scaled Q directly into `qv[RH]` at use via coalesced L1-cached reads (SG-uniform row + ln).
//   - Softmax subgroup (1 row per SG16) starts from known initial state (`mo = -INFINITY`, `l = 0`, `f = 0`),
//     writing `pM` and `pL` directly from lane 0 without touching `rs`.
//   - Preserves exact 0-ULP parity with `ink::df2fast::AttnSpanFastK<CH, 8, USE_FMA>` on `pO/pM/pL` and
//     final FP16 `ah` in BOTH FMA and `-DINK_NO_FMA` (`-ffp-contract=off`):
//       * dimension-split Q.K fold (`DK_SPLIT = 128 / CH`)
//       * SG16 max/sum + first-chunk `sycl::max(-INFINITY, m)` / `0.0f + su`
//       * ascending P.V recurrence + `p_val != 0.0f` zero-probability NaN/Inf mask
//   - Budget: `grf_size<128>`, `0 B priv / 0 B spill`, `4,096 B` SLM (`ps[WG * RH]`), 2 local-space WG barriers
//     (down from 8,288 B SLM and 3 WG barriers).
//
// Host-only mode: define INK_DF2A1C_HOST_ONLY before including (no SYCL headers included). Zero macros leaked.

#if defined(INK_DF2A1C_HOST_ONLY) && !defined(INK_DF2FAST_HOST_ONLY)
#define INK_DF2FAST_HOST_ONLY 1
#define INK_DF2A1C_SET_FAST_HOST 1
#endif

#include "dflash2_fast.hpp"

#ifdef INK_DF2A1C_SET_FAST_HOST
#undef INK_DF2FAST_HOST_ONLY
#undef INK_DF2A1C_SET_FAST_HOST
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::df2a1c {

inline constexpr int SG_SIZE = df2fast::SG_SIZE;             // 16
inline constexpr int GRF_SIZE = df2fast::GRF_SIZE;           // 128
inline constexpr int SLOTS = df2fast::SLOTS;                 // 8
inline constexpr int HQ = df2fast::HQ;                       // 32
inline constexpr int HKV = df2fast::HKV;                     // 8
inline constexpr int HD = df2fast::HD;                       // 128
inline constexpr int G_RATIO = df2fast::G_RATIO;             // 4
inline constexpr int NR = df2fast::NR;                       // 32
inline constexpr int RH_FIXED = 8;                           // 8 rows/WG (NRH = 4)
inline constexpr int NK_MAX_SHORT1C = 320;                   // dispatch ceiling
inline constexpr bool DEFAULT_USE_FMA = df2fast::DEFAULT_USE_FMA;

constexpr bool short1c_ch_ok(int ch) noexcept { return ch == 32 || ch == 64; }
constexpr int short1c_choose_ch(int64_t nk) noexcept { return (nk <= 128) ? 32 : 64; }

// ---- Immutable Fail-Closed Plan: Strictly enforces nk <= 320, RH == 8, CH in {32, 64}, span == CH --------------

class AttnShort1cPlan {
  public:
    AttnShort1cPlan() = delete;
    AttnShort1cPlan(const AttnShort1cPlan &) = default;
    AttnShort1cPlan(AttnShort1cPlan &&) = default;
    AttnShort1cPlan &operator=(const AttnShort1cPlan &) = delete;
    AttnShort1cPlan &operator=(AttnShort1cPlan &&) = delete;

    static bool validate(const df2fast::AttnFastPlanInput &in, const char **why = nullptr,
                         bool require_ah = false) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        // Resolve ch=0 using the exact production threshold (<=128 -> 32, <=320 -> 64) before base validation.
        df2fast::AttnFastPlanInput adj = in;
        if (adj.P0 < 0 || adj.P0 > INT_MAX - SLOTS) return fail("P0 must be in [0, INT_MAX - 8]");
        if (adj.win <= 0) return fail("win must be positive");
        const int64_t lo64 = std::max<int64_t>(0, static_cast<int64_t>(adj.P0) - static_cast<int64_t>(adj.win) + 1);
        const int64_t nctx64 = static_cast<int64_t>(adj.P0) - lo64;
        const int64_t nk64 = nctx64 + SLOTS;
        if (nk64 > NK_MAX_SHORT1C) return fail("AttnShort1c requires nk <= 320");
        if (adj.rh != RH_FIXED) return fail("AttnShort1c requires rh == 8");
        if (adj.ch == 0) adj.ch = short1c_choose_ch(nk64);
        if (!short1c_ch_ok(adj.ch)) return fail("AttnShort1c requires ch in {32, 64}");

        if (!df2fast::AttnFastPlan::validate(adj, why, require_ah)) return false;

        // Verify single-chunk-per-WG invariant: span == CH (i.e. mult == 1, nk <= CH * nch_cap).
        const int64_t ch_cap = static_cast<int64_t>(adj.ch) * static_cast<int64_t>(adj.nch_cap);
        if (nk64 > ch_cap) return fail("AttnShort1c requires plan.span() == CH (nk <= CH * nch_cap)");
        return true;
    }

    static AttnShort1cPlan make(const df2fast::AttnFastPlanInput &in, bool require_ah = false) {
        const char *why = nullptr;
        if (!validate(in, &why, require_ah)) {
            throw std::invalid_argument(std::string("ink::df2a1c::AttnShort1cPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        df2fast::AttnFastPlanInput adj = in;
        if (adj.ch == 0) {
            const int64_t lo64 =
                std::max<int64_t>(0, static_cast<int64_t>(adj.P0) - static_cast<int64_t>(adj.win) + 1);
            const int64_t nk64 = (static_cast<int64_t>(adj.P0) - lo64) + SLOTS;
            adj.ch = short1c_choose_ch(nk64);
        }
        return AttnShort1cPlan(df2fast::AttnFastPlan::make(adj, require_ah));
    }

    const df2fast::AttnFastPlan &base() const noexcept { return base_; }
    int64_t P0() const noexcept { return base_.P0(); }
    int64_t win() const noexcept { return base_.win(); }
    int64_t lo() const noexcept { return base_.lo(); }
    int64_t nctx() const noexcept { return base_.nctx(); }
    int64_t nk() const noexcept { return base_.nk(); }
    int64_t km() const noexcept { return base_.km(); }
    int kd() const noexcept { return base_.kd(); }
    int ch() const noexcept { return base_.ch(); }
    int rh() const noexcept { return base_.rh(); }
    int nrh() const noexcept { return base_.nrh(); }
    int64_t span() const noexcept { return base_.span(); }
    int nch() const noexcept { return base_.nch(); }
    bool use_fma() const noexcept { return base_.use_fma(); }
    float scale() const noexcept { return base_.scale(); }
    size_t ngroups() const noexcept { return base_.ngroups(); }
    size_t slm_bytes() const noexcept {
        // Strictly ps[WG * RH] = 128 * 8 * 4 = 4,096 B (ZERO qs, ZERO rs!).
        return static_cast<size_t>(HD * RH_FIXED) * sizeof(float);
    }

    const float *q() const noexcept { return base_.q(); }
    const float *k() const noexcept { return base_.k(); }
    const float *v() const noexcept { return base_.v(); }
    const uint16_t *K() const noexcept { return base_.K(); }
    const uint16_t *Vv() const noexcept { return base_.Vv(); }
    float *pO() const noexcept { return base_.pO(); }
    float *pM() const noexcept { return base_.pM(); }
    float *pL() const noexcept { return base_.pL(); }
    uint16_t *ah() const noexcept { return base_.ah(); }

  private:
    explicit AttnShort1cPlan(const df2fast::AttnFastPlan &b) noexcept : base_(b) {}
    df2fast::AttnFastPlan base_;
};

static_assert(!std::is_default_constructible_v<AttnShort1cPlan> &&
                  !std::is_copy_assignable_v<AttnShort1cPlan> &&
                  !std::is_move_assignable_v<AttnShort1cPlan>,
              "AttnShort1cPlan must be immutable");

// ---- Exact Host Reference (mirrors single-chunk specialization op-for-op) --------------------------------------

namespace detail {

template <int CH, bool USE_FMA>
inline void attn_short1c_host_impl(const AttnShort1cPlan &plan) noexcept {
    static_assert(short1c_ch_ok(CH), "attn_short1c_host_impl: CH must be 32 or 64");
    constexpr int RH = RH_FIXED;
    constexpr int NRH = NR / RH;
    constexpr int WG = HD;
    constexpr int DK_SPLIT = WG / CH;
    constexpr int D_PER_SG = HD / DK_SPLIT;
    constexpr int KEYS_PER_LANE = CH / SG_SIZE;

    const float *q = plan.q();
    const float *k = plan.k();
    const float *v = plan.v();
    const uint16_t *K = plan.K();
    const uint16_t *Vv = plan.Vv();
    float *pO = plan.pO();
    float *pM = plan.pM();
    float *pL = plan.pL();

    const int64_t P0 = plan.P0();
    const int64_t win = plan.win();
    const int64_t lo = plan.lo();
    const int64_t nctx = plan.nctx();
    const int64_t nk = plan.nk();
    const int64_t km = plan.km();
    const int kd = plan.kd();
    const int nch = plan.nch();
    const float scale = plan.scale();

    const size_t ng = plan.ngroups();
    float ps[DK_SPLIT * RH * CH];
    float acc[HD][RH];

    for (size_t gi = 0; gi < ng; ++gi) {
        const int rh = static_cast<int>(gi % static_cast<size_t>(NRH));
        const int tmp = static_cast<int>(gi / static_cast<size_t>(NRH));
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;

        const int64_t sb = static_cast<int64_t>(c) * static_cast<int64_t>(CH);
        const int64_t j1 = std::min(nk, sb + static_cast<int64_t>(CH));
        const int nkc = static_cast<int>(j1 - sb);

        // 1. Q.K scores (load scaled Q directly at use)
        for (int kg = 0; kg < CH / SG_SIZE; ++kg) {
            for (int ds = 0; ds < DK_SPLIT; ++ds) {
                const int d_start = ds * D_PER_SG;
                const int d_end = d_start + D_PER_SG;
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int kk = kg * SG_SIZE + ln;
                    const int64_t j = sb + static_cast<int64_t>(std::min(kk, nkc - 1));
                    const bool cache = (j < nctx);

                    float sv[RH]{};
                    for (int d0 = d_start; d0 < d_end; d0 += SG_SIZE) {
                        float kv[SG_SIZE];
                        if (cache) {
                            const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                            const uint16_t *kp = K + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                            for (int w = 0; w < SG_SIZE; ++w) kv[w] = dspreg::f16_to_f32(kp[d0 + w]);
                        } else {
                            const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                            for (int w = 0; w < SG_SIZE; ++w) kv[w] = kf[d0 + w];
                        }
                        for (int u = 0; u < SG_SIZE; ++u) {
                            for (int r = 0; r < RH; ++r) {
                                const int rg = r_base + r;
                                const size_t q_off =
                                    (static_cast<size_t>(rg / G_RATIO) * HQ +
                                     static_cast<size_t>(kvh * G_RATIO + (rg % G_RATIO))) *
                                        HD +
                                    static_cast<size_t>(d0 + u);
                                const float q_val = q[q_off] * scale;
                                sv[r] = df2fast::detail::host_mac<USE_FMA>(q_val, kv[u], sv[r]);
                            }
                        }
                    }

                    const bool valid_key = (kk < nkc);
                    const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
                    const bool is_cached = valid_key && (j_raw64 < nctx);
                    const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
                    for (int r = 0; r < RH; ++r) {
                        const int slot = (r_base + r) / G_RATIO;
                        const bool swa_masked = is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                        const bool keep = valid_key && !swa_masked;
                        const float mv = (ds == 0) ? -std::numeric_limits<float>::infinity() : 0.0f;
                        ps[(ds * RH + r) * CH + kk] = keep ? sv[r] : mv;
                    }
                }
            }
        }

        // 2. Single-chunk softmax -> direct pM/pL store
        for (int r = 0; r < RH; ++r) {
            float s_row[CH];
            float m = -std::numeric_limits<float>::infinity();
            for (int ln = 0; ln < SG_SIZE; ++ln) {
                float lm = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < KEYS_PER_LANE; ++t) {
                    const int i = ln + t * SG_SIZE;
                    float val = ps[r * CH + i];
                    if constexpr (DK_SPLIT == 2) {
                        val = val + ps[(RH + r) * CH + i];
                    } else if constexpr (DK_SPLIT == 4) {
                        const float s01 = val + ps[(RH + r) * CH + i];
                        const float s23 = ps[(2 * RH + r) * CH + i] + ps[(3 * RH + r) * CH + i];
                        val = s01 + s23;
                    }
                    s_row[i] = val;
                    lm = std::max(lm, val);
                }
                m = std::max(m, lm);
            }
            const float mn = std::max(-std::numeric_limits<float>::infinity(), m);
            float lane_su[SG_SIZE];
            for (int ln = 0; ln < SG_SIZE; ++ln) {
                float lsu = 0.0f;
                for (int t = 0; t < KEYS_PER_LANE; ++t) {
                    const int i = ln + t * SG_SIZE;
                    const float pv =
                        (mn > -std::numeric_limits<float>::infinity()) ? std::exp(s_row[i] - mn) : 0.0f;
                    ps[r * CH + i] = pv;
                    lsu = lsu + pv;
                }
                lane_su[ln] = lsu;
            }
            for (int off = 1; off < SG_SIZE; off <<= 1) {
                float next[SG_SIZE];
                for (int ln = 0; ln < SG_SIZE; ++ln) next[ln] = lane_su[ln] + lane_su[ln ^ off];
                for (int ln = 0; ln < SG_SIZE; ++ln) lane_su[ln] = next[ln];
            }
            const int rg = r_base + r;
            const size_t ml_idx =
                (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c);
            pM[ml_idx] = mn;
            pL[ml_idx] = 0.0f + lane_su[0];
        }

        // 3. Ascending P.V from +0.0f
        for (int dd = 0; dd < HD; ++dd) {
            for (int r = 0; r < RH; ++r) acc[dd][r] = 0.0f;
            for (int k0 = 0; k0 < nkc; k0 += SG_SIZE) {
                const int blk_len = std::min(SG_SIZE, nkc - k0);
                for (int u = 0; u < blk_len; ++u) {
                    const int64_t j = sb + static_cast<int64_t>(k0 + u);
                    float vv = 0.0f;
                    if (j < nctx) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        vv = dspreg::f16_to_f32(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + dd]);
                    } else {
                        vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + dd];
                    }
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = ps[r * CH + k0 + u];
                        const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                        acc[dd][r] = df2fast::detail::host_mac<USE_FMA>(p_val, v_m, acc[dd][r]);
                    }
                }
            }
        }

        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            const size_t base =
                (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c);
            for (int dd = 0; dd < HD; ++dd) {
                pO[base * HD + dd] = acc[dd][r];
            }
        }
    }
}

} // namespace detail

inline void attn_short1c_host(const AttnShort1cPlan &plan) {
    auto dispatch_fma = [&](auto ch_tag) {
        constexpr int CH = decltype(ch_tag)::value;
        if (plan.use_fma()) detail::attn_short1c_host_impl<CH, true>(plan);
        else detail::attn_short1c_host_impl<CH, false>(plan);
    };
    if (plan.ch() == 32) dispatch_fma(std::integral_constant<int, 32>{});
    else if (plan.ch() == 64) dispatch_fma(std::integral_constant<int, 64>{});
    else throw std::invalid_argument("ink::df2a1c::attn_short1c_host: unsupported CH");
}

// ---- SYCL Device Kernel (4,096 B SLM, 2 local-space WG barriers, grf_size<128>, 0 B priv / 0 B spill) ----------

#ifndef INK_DF2A1C_HOST_ONLY

template <int CH, bool USE_FMA = DEFAULT_USE_FMA>
struct AttnSpanShort1cK {
    static constexpr int RH = RH_FIXED;
    static constexpr int G = G_RATIO;
    static constexpr int NRH = NR / RH;
    static constexpr int WG = HD;
    static constexpr int NSG = WG / SG_SIZE;
    static constexpr int DK_SPLIT = WG / CH;
    static constexpr int D_PER_SG = HD / DK_SPLIT;
    static constexpr int KEYS_PER_LANE = CH / SG_SIZE;
    static_assert(short1c_ch_ok(CH) && RH == 8 && G == 4 && NSG == RH && (WG == HD) &&
                      (WG % CH == 0) && (CH % SG_SIZE == 0) && (HD % DK_SPLIT == 0) &&
                      (D_PER_SG % SG_SIZE == 0),
                  "AttnSpanShort1cK: geometry mismatch");

    const float *q;
    const float *k;
    const float *v;
    const sycl::half *K;
    const sycl::half *Vv;
    int64_t P0;
    int64_t win;
    int64_t lo;
    int64_t nctx;
    int64_t nk;
    int64_t km;
    int kd;
    int nch;
    float scale;
    float *pO;
    float *pM;
    float *pL;
    sycl::local_accessor<float, 1> ps; // [DK_SPLIT * RH * CH] == [WG * RH] == 4,096 B ONLY

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % NRH;
        const int tmp = gi / NRH;
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const int64_t sb = static_cast<int64_t>(c) * static_cast<int64_t>(CH);
        const int64_t j1 = (sb + static_cast<int64_t>(CH) < nk) ? (sb + static_cast<int64_t>(CH)) : nk;
        const int nkc = static_cast<int>(j1 - sb);

        // 1. Q.K scores: DK_SPLIT sub-groups split HD=128 per 16-key group (0 idle SGs, direct scaled Q load).
        {
            const int kg = sgi / DK_SPLIT;
            const int ds = sgi % DK_SPLIT;
            const int kk = kg * SG_SIZE + ln;
            const int d_start = ds * D_PER_SG;
            const int d_end = d_start + D_PER_SG;
            const int64_t j = sb + static_cast<int64_t>(sycl::min(kk, nkc - 1));
            const bool all_cached = (sb + static_cast<int64_t>(nkc) <= nctx);
            const bool cache = all_cached || (j < nctx);

            // RH=8, G=4: rows r=0..3 belong to slot (2*rh), heads kvh*4+0..3; rows r=4..7 to slot (2*rh+1).
            const float *q_s0 =
                q + (static_cast<size_t>(2 * rh) * HQ + static_cast<size_t>(kvh * G)) * static_cast<size_t>(HD);
            const float *q_s1 = q_s0 + static_cast<size_t>(HQ) * static_cast<size_t>(HD);

            float sv[RH];
#pragma unroll
            for (int r = 0; r < RH; ++r) sv[r] = 0.0f;

            for (int d0 = d_start; d0 < d_end; d0 += SG_SIZE) {
                float kv[SG_SIZE];
                if (cache) {
                    const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                    const sycl::half *kp = K + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                             sycl::access::decorated::no>(kp + d0);
                    sycl::vec<sycl::half, 8> h0, h1;
                    h0.load(0, mp);
                    h1.load(1, mp);
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        kv[w] = static_cast<float>(h0[w]);
                        kv[8 + w] = static_cast<float>(h1[w]);
                    }
                } else {
                    const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
#pragma unroll
                    for (int w = 0; w < SG_SIZE; ++w) kv[w] = kf[d0 + w];
                }

                // Converged across all 16 lanes: direct coalesced scaled Q load (replaces qs SLM staging!).
                const size_t dl = static_cast<size_t>(d0 + ln);
                float qv[RH];
#pragma unroll
                for (int r = 0; r < G; ++r) {
                    qv[r] = q_s0[static_cast<size_t>(r) * HD + dl] * scale;
                    qv[G + r] = q_s1[static_cast<size_t>(r) * HD + dl] * scale;
                }
#pragma unroll
                for (int u = 0; u < SG_SIZE; ++u) {
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                        if constexpr (USE_FMA) sv[r] = sycl::fma(q_val, kv[u], sv[r]);
                        else sv[r] = sv[r] + (q_val * kv[u]);
                    }
                }
            }

            // Exact per-query SWA-2048 cutoff in int64 (zero signed overflow on padded lanes).
            const bool valid_key = (kk < nkc);
            const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
            const bool is_cached = valid_key && (j_raw64 < nctx);
            const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
            const float mv = (ds == 0) ? -INFINITY : 0.0f;
#pragma unroll
            for (int r = 0; r < RH; ++r) {
                const int slot = (r_base + r) / G;
                const bool swa_masked = is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                const bool keep = valid_key && !swa_masked;
                ps[(ds * RH + r) * CH + kk] = keep ? sv[r] : mv;
            }
        }

        // Barrier 1 of 2 (local_space only: ps in SLM)
        it.barrier(sycl::access::fence_space::local_space);

        // 2. Single-chunk softmax + D-split score fold (RH == NSG == 8: exactly row r = sgi per SG16).
        {
            const int r = sgi;
            float s_reg[KEYS_PER_LANE];
            float m = -INFINITY;
#pragma unroll
            for (int t = 0; t < KEYS_PER_LANE; ++t) {
                const int i = ln + t * SG_SIZE;
                float val = ps[r * CH + i];
                if constexpr (DK_SPLIT == 2) {
                    val = val + ps[(RH + r) * CH + i];
                } else if constexpr (DK_SPLIT == 4) {
                    const float s01 = val + ps[(RH + r) * CH + i];
                    const float s23 = ps[(2 * RH + r) * CH + i] + ps[(3 * RH + r) * CH + i];
                    val = s01 + s23;
                }
                s_reg[t] = val;
                m = sycl::max(m, val);
            }
            m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
            const float mn = sycl::max(-INFINITY, m);
            float su = 0.0f;
#pragma unroll
            for (int t = 0; t < KEYS_PER_LANE; ++t) {
                const int i = ln + t * SG_SIZE;
                const float pv = (mn > -INFINITY) ? sycl::exp(s_reg[t] - mn) : 0.0f;
                ps[r * CH + i] = pv;
                su = su + pv;
            }
            su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
            if (ln == 0) {
                const int rg = r_base + r;
                const size_t ml_idx =
                    (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                    static_cast<size_t>(c);
                pM[ml_idx] = mn;
                pL[ml_idx] = 0.0f + su;
            }
        }

        // Barrier 2 of 2 (local_space only: ps in SLM)
        it.barrier(sycl::access::fence_space::local_space);

        // 3. Ascending P.V for dimension li across RH rows from +0.0f (guard p_val != 0.0f for NaN/Inf safety).
        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;

        for (int k0 = 0; k0 < nkc; k0 += SG_SIZE) {
            float pv[RH];
#pragma unroll
            for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
            const int blk_len = sycl::min(SG_SIZE, nkc - k0);
            if (blk_len == SG_SIZE) {
                const bool blk_cached = (sb + static_cast<int64_t>(k0 + SG_SIZE) <= nctx);
#pragma unroll 4
                for (int u = 0; u < SG_SIZE; ++u) {
                    const int64_t j = sb + static_cast<int64_t>(k0 + u);
                    float vv = 0.0f;
                    if (blk_cached || j < nctx) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        vv = static_cast<float>(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + li]);
                    } else {
                        vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                    }
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                        const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                        if constexpr (USE_FMA) acc[r] = sycl::fma(p_val, v_m, acc[r]);
                        else acc[r] = acc[r] + (p_val * v_m);
                    }
                }
            } else {
                for (int u = 0; u < blk_len; ++u) {
                    const int64_t j = sb + static_cast<int64_t>(k0 + u);
                    float vv = 0.0f;
                    if (j < nctx) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        vv = static_cast<float>(Vv[ring_slot * static_cast<size_t>(kd) + kvh * HD + li]);
                    } else {
                        vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                    }
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                        const float v_m = (p_val != 0.0f) ? vv : 0.0f;
                        if constexpr (USE_FMA) acc[r] = sycl::fma(p_val, v_m, acc[r]);
                        else acc[r] = acc[r] + (p_val * v_m);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            pO[((static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c)) *
                   HD +
               li] = acc[r];
        }
    }
};

template <int CH, bool USE_FMA = DEFAULT_USE_FMA>
inline sycl::event launch_attn_short1c_cfg(sycl::queue &q, const AttnShort1cPlan &plan) {
    if (plan.ch() != CH || plan.use_fma() != USE_FMA) {
        throw std::invalid_argument("ink::df2a1c::launch_attn_short1c_cfg: plan config mismatch");
    }
    using KTy = AttnSpanShort1cK<CH, USE_FMA>;
    const size_t ng = plan.ngroups();
    return q.submit([&](sycl::handler &hd) {
        sycl::local_accessor<float, 1> ps(KTy::WG * KTy::RH, hd);
        hd.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(ng * KTy::WG), sycl::range<1>(KTy::WG)),
            KTy{plan.q(), plan.k(), plan.v(), reinterpret_cast<const sycl::half *>(plan.K()),
                reinterpret_cast<const sycl::half *>(plan.Vv()), plan.P0(), plan.win(), plan.lo(), plan.nctx(),
                plan.nk(), plan.km(), plan.kd(), plan.nch(), plan.scale(), plan.pO(), plan.pM(), plan.pL(), ps});
    });
}

inline sycl::event launch_attn_short1c(sycl::queue &q, const AttnShort1cPlan &plan) {
    if (plan.use_fma() != DEFAULT_USE_FMA) {
        throw std::invalid_argument("ink::df2a1c::launch_attn_short1c: use_fma mismatch with build mode");
    }
    if (plan.ch() == 32) return launch_attn_short1c_cfg<32, DEFAULT_USE_FMA>(q, plan);
    if (plan.ch() == 64) return launch_attn_short1c_cfg<64, DEFAULT_USE_FMA>(q, plan);
    throw std::invalid_argument("ink::df2a1c::launch_attn_short1c: CH must be 32 or 64");
}

#endif // INK_DF2A1C_HOST_ONLY

} // namespace ink::df2a1c
