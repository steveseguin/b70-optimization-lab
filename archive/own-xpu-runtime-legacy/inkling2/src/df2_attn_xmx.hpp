#pragma once
// df2_attn_xmx.hpp: Round 22-A Tier-1 Prototype — Long-Context Coalesced XMX FP16-DPAS Attention (`ink::df2ax`)
// for Inkling-2-Mini-DFlash2 (`nk > 320`, especially `nk = 512..2055`).
//
// Why incumbent `AttnSpanK<2>` (RH=16, NRH=2) only achieves ~67 GB/s at nk=2055 (625 us/round):
//   1. Lane `ln` owns key `kk`, so global K/V loads are strided by kd*2 = 2,048 B -> 31/32 cache-line waste.
//   2. NRH=2 splits NR=32 rows across 2 WGs, reading the entire 42.1 MB KV cache TWICE per round.
//
// `AttnSpanXmxK<CH, USE_FMA>` (`RH=32, NRH=1`, `WG=128 = 8 SG16s`, `grf_size<128>`, 0 spills):
//   1. ONE WG owns ALL NR=32 query rows per (kvh, c) -> reads K and V ONCE (halves KV bandwidth!).
//   2. 100% coalesced 256-byte SG16 global K & V loads (`vec<uint16_t, 8>::load` = 16 B/lane contiguous) staged
//      into reused SLM `kv_s[CH][65]` (65 dwords/key, odd stride -> 0 bank conflicts on Q.K and P.V reads!).
//   3. Direct native Xe2 SG16 FP16 DPAS (`intel_sub_group_f16_f16_matrix_mad_k16`) for BOTH Q.K and P.V
//      (avoids `joint_matrix` IGC register bloat; peak ~60-68 GRFs out of 128 -> 0 spills).
//   4. Exact int64 SWA-2048 per-slot masking `(P0 + slot) - kp >= win` AND guaranteed ring-wrap QNaN/+Inf
//      poison immunity on the boundary 16-key step (`sb == 0 && k0 == 0 && lo <= P0 + 7 - win`).
//   5. Exact same `pO`, `pM`, `pL` partial layout as `AttnSpanK` & `AttnSpanFastK` (drop-in for `AttnCombK`).
//
// Host-only mode: define INK_DF2AX_HOST_ONLY before including (no SYCL headers included). Zero macros leaked.

#ifdef INK_DF2AX_HOST_ONLY
#ifndef INK_DSPREG_HOST_ONLY
#define INK_DSPREG_HOST_ONLY 1
#define INK_DF2AX_TEMP_DSPREG_HOST_ONLY 1
#endif
#endif

#include "dspark_ffn_reg.hpp"

#ifdef INK_DF2AX_TEMP_DSPREG_HOST_ONLY
#undef INK_DSPREG_HOST_ONLY
#undef INK_DF2AX_TEMP_DSPREG_HOST_ONLY
#endif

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

#ifndef INK_DF2AX_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::df2ax {

inline constexpr int SG_SIZE = 16;
inline constexpr int WG_SG = 8;
inline constexpr int WG_ITEMS = WG_SG * SG_SIZE; // 128
inline constexpr int GRF_SIZE = 128;

inline constexpr int SLOTS = 8;                  // B = 8 (1 anchor + 7 draft slots)
inline constexpr int HQ = 32;
inline constexpr int HKV = 8;
inline constexpr int HD = 128;
inline constexpr int G_RATIO = HQ / HKV;         // 4
inline constexpr int NR = SLOTS * G_RATIO;       // 32 query rows per KV head (ALL in ONE WG!)
inline constexpr int WIN_DEFAULT = 2048;
inline constexpr int RING_DEFAULT = 4096;
inline constexpr int NCH_MAX = 1024;

// Bank-conflict-free padded key stride in SLM: 130 halfs = 65 uint32_t dwords (odd -> gcd(65, 32) = 1!).
inline constexpr int HD_PAD_H = HD + 2;          // 130 halfs
inline constexpr int HD_PAD_W = HD_PAD_H / 2;    // 65 dwords (odd)

inline constexpr size_t ALIGN_F32 = 4;
inline constexpr size_t ALIGN_H16_VEC = 16;      // Required for 16-byte vec<half, 8> K/V ring loads

#ifdef INK_NO_FMA
inline constexpr bool DEFAULT_USE_FMA = false;
#else
inline constexpr bool DEFAULT_USE_FMA = true;
#endif

constexpr bool ch_ok(int ch) noexcept { return ch == 32 || ch == 64; }

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
}
inline bool mul4_ok(size_t a, size_t b, size_t c, size_t d, size_t &out) noexcept {
    size_t abc = 0;
    return mul3_ok(a, b, c, abc) && mul_ok(abc, d, out);
}
inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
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
inline bool is_pow2(size_t v) noexcept { return v != 0 && (v & (v - 1u)) == 0; }

template <bool USE_FMA>
inline float host_mac(float a, float b, float acc) noexcept {
    if constexpr (USE_FMA) return std::fma(a, b, acc);
    else {
        const float prod = a * b;
        return acc + prod;
    }
}

} // namespace detail

// ---- Immutable fail-closed AttnXmxPlan -------------------------------------------------------------------------

struct AttnXmxPlanInput {
    int P0 = -1;                  // Anchor position >= 0
    int win = WIN_DEFAULT;        // Sliding window size > 0 (2048)
    int km = RING_DEFAULT - 1;    // Ring mask (ring_slots - 1; ring_slots must be power of 2 >= nctx)
    int ch = 64;                  // Chunk size: 32 or 64
    int nch_cap = 0;              // Allocated chunk capacity of pO/pM/pL (1..NCH_MAX)
    bool use_fma = DEFAULT_USE_FMA;

    const float *q = nullptr;     // [B][HQ][HD]
    size_t q_elems = 0;
    const float *k = nullptr;     // [B][HKV][HD]
    size_t k_elems = 0;
    const float *v = nullptr;     // [B][HKV][HD]
    size_t v_elems = 0;

    const uint16_t *K = nullptr;  // [ring_slots][HKV * HD] FP16 (16-byte aligned)
    size_t K_elems = 0;
    const uint16_t *Vv = nullptr; // [ring_slots][HKV * HD] FP16 (16-byte aligned)
    size_t Vv_elems = 0;

    float *pO = nullptr;          // [HKV][NR][nch_cap][HD]
    size_t pO_elems = 0;
    float *pM = nullptr;          // [HKV][NR][nch_cap]
    size_t pM_elems = 0;
    float *pL = nullptr;          // [HKV][NR][nch_cap]
    size_t pL_elems = 0;
};

class AttnXmxPlan {
public:
    AttnXmxPlan() = delete;
    AttnXmxPlan(const AttnXmxPlan &) = default;
    AttnXmxPlan(AttnXmxPlan &&) = default;
    AttnXmxPlan &operator=(const AttnXmxPlan &) = delete;
    AttnXmxPlan &operator=(AttnXmxPlan &&) = delete;

    static bool validate(const AttnXmxPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (in.P0 < 0 || in.P0 > INT_MAX - SLOTS) return fail("P0 must be in [0, INT_MAX - 8]");
        if (in.win <= 0) return fail("win must be positive");
        if (in.km < 0) return fail("km must be non-negative");
        const size_t ring_slots = static_cast<size_t>(in.km) + 1u;
        if (!detail::is_pow2(ring_slots)) return fail("km + 1 (ring_slots) must be a power of 2");
        if (!ch_ok(in.ch)) return fail("ch must be 32 or 64");
        if (in.nch_cap < 1 || in.nch_cap > NCH_MAX) return fail("nch_cap must be in [1, NCH_MAX]");

        const int64_t lo64 = std::max<int64_t>(0, static_cast<int64_t>(in.P0) - static_cast<int64_t>(in.win) + 1);
        const int64_t nctx64 = static_cast<int64_t>(in.P0) - lo64;
        const int64_t nk64 = nctx64 + SLOTS;
        if (nctx64 < 0 || nk64 > static_cast<int64_t>(INT_MAX)) return fail("nk overflow");
        if (nctx64 > 0 && static_cast<size_t>(nctx64) > ring_slots) return fail("ring_slots smaller than nctx");

        const int64_t ch_cap = static_cast<int64_t>(in.ch) * static_cast<int64_t>(in.nch_cap);
        const int64_t mult = std::max<int64_t>(1, (nk64 + ch_cap - 1) / ch_cap);
        if (mult > (std::numeric_limits<int64_t>::max() / in.ch)) return fail("span overflow");
        const int64_t span64 = mult * static_cast<int64_t>(in.ch);
        if (span64 > (std::numeric_limits<int64_t>::max() / static_cast<int64_t>(in.nch_cap + 1))) {
            return fail("span * nch overflow");
        }
        const int nch = static_cast<int>((nk64 + span64 - 1) / span64);
        if (nch < 1 || nch > in.nch_cap) return fail("computed nch out of range");

        size_t total_wi = 0;
        if (!detail::mul3_ok(static_cast<size_t>(HKV), static_cast<size_t>(nch), static_cast<size_t>(WG_ITEMS),
                             total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }

        if (!in.q || !in.k || !in.v || !in.K || !in.Vv || !in.pO || !in.pM || !in.pL) {
            return fail("required buffer pointer is null");
        }
        if (!detail::aligned_ok(in.q, ALIGN_F32) || !detail::aligned_ok(in.k, ALIGN_F32) ||
            !detail::aligned_ok(in.v, ALIGN_F32) || !detail::aligned_ok(in.pO, ALIGN_F32) ||
            !detail::aligned_ok(in.pM, ALIGN_F32) || !detail::aligned_ok(in.pL, ALIGN_F32)) {
            return fail("FP32 buffer pointer misaligned (need 4-byte alignment)");
        }
        if (!detail::aligned_ok(in.K, ALIGN_H16_VEC) || !detail::aligned_ok(in.Vv, ALIGN_H16_VEC)) {
            return fail("K and Vv ring pointers must be 16-byte aligned");
        }

        const size_t q_need = static_cast<size_t>(SLOTS) * HQ * HD;
        const size_t kv_need = static_cast<size_t>(SLOTS) * HKV * HD;
        size_t ring_need = 0;
        if (!detail::mul_ok(ring_slots, static_cast<size_t>(HKV * HD), ring_need)) {
            return fail("ring buffer size overflow");
        }
        size_t pO_need = 0, pML_need = 0;
        if (!detail::mul4_ok(static_cast<size_t>(HKV), static_cast<size_t>(NR), static_cast<size_t>(nch),
                             static_cast<size_t>(HD), pO_need) ||
            !detail::mul3_ok(static_cast<size_t>(HKV), static_cast<size_t>(NR), static_cast<size_t>(nch), pML_need)) {
            return fail("partial buffer size overflow");
        }

        if (in.q_elems < q_need) return fail("q_elems smaller than B * HQ * HD");
        if (in.k_elems < kv_need) return fail("k_elems smaller than B * HKV * HD");
        if (in.v_elems < kv_need) return fail("v_elems smaller than B * HKV * HD");
        if (nctx64 > 0 && in.K_elems < ring_need) return fail("K_elems smaller than ring_slots * HKV * HD");
        if (nctx64 > 0 && in.Vv_elems < ring_need) return fail("Vv_elems smaller than ring_slots * HKV * HD");
        if (in.pO_elems < pO_need) return fail("pO_elems smaller than HKV * NR * nch * HD");
        if (in.pM_elems < pML_need) return fail("pM_elems smaller than HKV * NR * nch");
        if (in.pL_elems < pML_need) return fail("pL_elems smaller than HKV * NR * nch");

        size_t q_b = 0, k_b = 0, v_b = 0, K_b = 0, Vv_b = 0, pO_b = 0, pM_b = 0, pL_b = 0;
        if (!detail::mul_ok(in.q_elems, sizeof(float), q_b) ||
            !detail::mul_ok(in.k_elems, sizeof(float), k_b) ||
            !detail::mul_ok(in.v_elems, sizeof(float), v_b) ||
            !detail::mul_ok(in.K_elems, sizeof(uint16_t), K_b) ||
            !detail::mul_ok(in.Vv_elems, sizeof(uint16_t), Vv_b) ||
            !detail::mul_ok(in.pO_elems, sizeof(float), pO_b) ||
            !detail::mul_ok(in.pM_elems, sizeof(float), pM_b) ||
            !detail::mul_ok(in.pL_elems, sizeof(float), pL_b)) {
            return fail("buffer byte capacity overflow");
        }
        if (!detail::range_ok(in.q, q_b) || !detail::range_ok(in.k, k_b) || !detail::range_ok(in.v, v_b) ||
            !detail::range_ok(in.K, K_b) || !detail::range_ok(in.Vv, Vv_b) ||
            !detail::range_ok(in.pO, pO_b) || !detail::range_ok(in.pM, pM_b) || !detail::range_ok(in.pL, pL_b)) {
            return fail("buffer extent overflows address space");
        }

        const void *outs[3] = {in.pO, in.pM, in.pL};
        const size_t out_bs[3] = {pO_b, pM_b, pL_b};
        const void *ins[5] = {in.q, in.k, in.v, in.K, in.Vv};
        const size_t in_bs[5] = {q_b, k_b, v_b, K_b, Vv_b};
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (detail::ranges_overlap(outs[a], out_bs[a], outs[b], out_bs[b])) {
                    return fail("partial output buffers (pO/pM/pL) overlap each other");
                }
            }
            for (int c = 0; c < 5; ++c) {
                if (detail::ranges_overlap(outs[a], out_bs[a], ins[c], in_bs[c])) {
                    return fail("partial output buffer overlaps input buffer");
                }
            }
        }
        return true;
    }

    static AttnXmxPlan make(const AttnXmxPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2ax::AttnXmxPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return AttnXmxPlan(in);
    }

    int64_t P0() const noexcept { return static_cast<int64_t>(in_.P0); }
    int64_t win() const noexcept { return static_cast<int64_t>(in_.win); }
    int64_t lo() const noexcept { return lo_; }
    int64_t nctx() const noexcept { return nctx_; }
    int64_t nk() const noexcept { return nk_; }
    int64_t km() const noexcept { return static_cast<int64_t>(in_.km); }
    int kd() const noexcept { return HKV * HD; }
    int ch() const noexcept { return in_.ch; }
    int64_t span() const noexcept { return span_; }
    int nch() const noexcept { return nch_; }
    bool use_fma() const noexcept { return in_.use_fma; }
    float scale() const noexcept { return scale_; }
    size_t ngroups() const noexcept { return static_cast<size_t>(HKV) * static_cast<size_t>(nch_); }
    size_t slm_bytes() const noexcept {
        // qs[NR*HD] u16 + kv_s[CH*HD_PAD_W] u32 + ps[NR*CH] f32 + ph[NR*CH] u16 + rs[3*NR] f32
        return static_cast<size_t>(NR * HD) * sizeof(uint16_t) +
               static_cast<size_t>(in_.ch * HD_PAD_W) * sizeof(uint32_t) +
               static_cast<size_t>(NR * in_.ch) * sizeof(float) +
               static_cast<size_t>(NR * in_.ch) * sizeof(uint16_t) +
               static_cast<size_t>(3 * NR) * sizeof(float);
    }

    const float *q() const noexcept { return in_.q; }
    const float *k() const noexcept { return in_.k; }
    const float *v() const noexcept { return in_.v; }
    const uint16_t *K() const noexcept { return in_.K; }
    const uint16_t *Vv() const noexcept { return in_.Vv; }
    float *pO() const noexcept { return in_.pO; }
    float *pM() const noexcept { return in_.pM; }
    float *pL() const noexcept { return in_.pL; }

private:
    explicit AttnXmxPlan(const AttnXmxPlanInput &in) noexcept : in_(in) {
        const int64_t p0_64 = static_cast<int64_t>(in.P0);
        const int64_t win_64 = static_cast<int64_t>(in.win);
        lo_ = std::max<int64_t>(0, p0_64 - win_64 + 1);
        nctx_ = p0_64 - lo_;
        nk_ = nctx_ + SLOTS;
        const int64_t ch_cap = static_cast<int64_t>(in.ch) * static_cast<int64_t>(in.nch_cap);
        const int64_t mult = std::max<int64_t>(1, (nk_ + ch_cap - 1) / ch_cap);
        span_ = mult * static_cast<int64_t>(in.ch);
        nch_ = static_cast<int>((nk_ + span_ - 1) / span_);
        scale_ = 1.0f / std::sqrt(static_cast<float>(HD));
    }

    AttnXmxPlanInput in_;
    int64_t lo_ = 0;
    int64_t nctx_ = 0;
    int64_t nk_ = 0;
    int64_t span_ = 0;
    int nch_ = 0;
    float scale_ = 0.0f;
};

// ---- Exact Host Emulation of AttnSpanXmxK<CH, USE_FMA> ---------------------------------------------------------

namespace detail {

template <int CH, bool USE_FMA>
inline void attn_span_xmx_host_impl(const AttnXmxPlan &plan) noexcept {
    static_assert(ch_ok(CH), "attn_span_xmx_host_impl: CH must be 32 or 64");
    constexpr int KT_PER_SG = CH / 32; // 1 for CH=32, 2 for CH=64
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
    const int64_t span = plan.span();
    const int nch = plan.nch();
    const float scale = plan.scale();

    uint16_t qs[NR * HD];
    uint32_t kv_s[CH * HD_PAD_W];
    float ps[NR * CH];
    uint16_t ph[NR * CH];
    float rs[3 * NR];
    float o_acc[NR][HD];

    const size_t ng = plan.ngroups();
    for (size_t gi = 0; gi < ng; ++gi) {
        const int kvh = static_cast<int>(gi / static_cast<size_t>(nch));
        const int c = static_cast<int>(gi % static_cast<size_t>(nch));

        // 1. Pre-scale Q to FP16 in SLM & init softmax / output accumulators.
        for (int r = 0; r < NR; ++r) {
            const size_t q_row =
                (static_cast<size_t>(r / G_RATIO) * HQ + static_cast<size_t>(kvh * G_RATIO + (r % G_RATIO))) * HD;
            for (int d = 0; d < HD; ++d) {
                qs[r * HD + d] = ink::dspreg::f32_to_f16_bits(q[q_row + d] * scale);
                o_acc[r][d] = 0.0f;
            }
            rs[r] = -std::numeric_limits<float>::infinity();
            rs[NR + r] = 0.0f;
            rs[2 * NR + r] = 0.0f;
        }

        const int64_t j0 = static_cast<int64_t>(c) * span;
        const int64_t j1 = std::min(nk, j0 + span);

        for (int64_t sb = j0; sb < j1; sb += CH) {
            const int nkc = static_cast<int>(std::min<int64_t>(CH, j1 - sb));

            // 2. Stage K[sb..sb+CH-1] into bank-conflict-free kv_s[CH][HD_PAD_W].
            for (int kk = 0; kk < CH; ++kk) {
                uint32_t *dst = kv_s + kk * HD_PAD_W;
                if (kk < nkc) {
                    const int64_t j = sb + static_cast<int64_t>(kk);
                    if (j < nctx) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        const uint16_t *kp = K + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                        for (int w = 0; w < HD / 2; ++w) {
                            dst[w] = ink::dspreg::pack_f16_pair(kp[2 * w], kp[2 * w + 1]);
                        }
                    } else {
                        const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                        for (int w = 0; w < HD / 2; ++w) {
                            dst[w] = ink::dspreg::pack_f16_pair(ink::dspreg::f32_to_f16_bits(kf[2 * w]),
                                                                ink::dspreg::f32_to_f16_bits(kf[2 * w + 1]));
                        }
                    }
                } else {
                    for (int w = 0; w < HD / 2; ++w) dst[w] = 0u;
                }
                dst[HD / 2] = 0u;
            }

            // 3. Q.K via FP16 DPAS 8x16x16 + exact int64 SWA-2048 per-slot masking.
            for (int sgi = 0; sgi < WG_SG; ++sgi) {
                const int rt = sgi >> 1;                // 0..3 -> rows 8*rt .. 8*rt+7
                const int kt_base = (sgi & 1) * KT_PER_SG;
                for (int kti = 0; kti < KT_PER_SG; ++kti) {
                    const int kt = kt_base + kti;
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int kk = 16 * kt + ln;
                        float sv[8]{};
                        for (int d0 = 0; d0 < HD; d0 += 16) {
                            uint32_t bw[8];
                            for (int k2 = 0; k2 < 8; ++k2) {
                                bw[k2] = kv_s[kk * HD_PAD_W + (d0 / 2) + k2];
                            }
                            for (int r = 0; r < 8; ++r) {
                                sv[r] = ink::dspreg::detail::host_dpas_dot16(qs + (8 * rt + r) * HD + d0, bw, sv[r]);
                            }
                        }
                        const bool valid_key = (kk < nkc);
                        const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
                        const bool is_cached = valid_key && (j_raw64 < nctx);
                        const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
                        for (int r = 0; r < 8; ++r) {
                            const int rg = 8 * rt + r;
                            const int slot = rg / G_RATIO;
                            const bool swa_masked =
                                is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                            ps[rg * CH + kk] =
                                (valid_key && !swa_masked) ? sv[r] : -std::numeric_limits<float>::infinity();
                        }
                    }
                }
            }

            // 4a. Stage V[sb..sb+CH-1] into kv_s[CH][HD_PAD_W] (K is dead).
            for (int kk = 0; kk < CH; ++kk) {
                uint32_t *dst = kv_s + kk * HD_PAD_W;
                if (kk < nkc) {
                    const int64_t j = sb + static_cast<int64_t>(kk);
                    if (j < nctx) {
                        const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                        const uint16_t *vp = Vv + ring_slot * static_cast<size_t>(kd) + kvh * HD;
                        for (int w = 0; w < HD / 2; ++w) {
                            dst[w] = ink::dspreg::pack_f16_pair(vp[2 * w], vp[2 * w + 1]);
                        }
                    } else {
                        const float *vf = v + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                        for (int w = 0; w < HD / 2; ++w) {
                            dst[w] = ink::dspreg::pack_f16_pair(ink::dspreg::f32_to_f16_bits(vf[2 * w]),
                                                                ink::dspreg::f32_to_f16_bits(vf[2 * w + 1]));
                        }
                    }
                } else {
                    for (int w = 0; w < HD / 2; ++w) dst[w] = 0u;
                }
                dst[HD / 2] = 0u;
            }

            // 4b. Softmax over NR=32 rows -> FP16 ph[NR][CH] + running max/sum/rescale in rs.
            for (int r = 0; r < NR; ++r) {
                float m = -std::numeric_limits<float>::infinity();
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    float lm = -std::numeric_limits<float>::infinity();
                    for (int t = 0; t < KEYS_PER_LANE; ++t) {
                        lm = std::max(lm, ps[r * CH + ln + t * SG_SIZE]);
                    }
                    m = std::max(m, lm);
                }
                const float mo = rs[r];
                const float mn = std::max(mo, m);
                float lane_su[SG_SIZE];
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    float lsu = 0.0f;
                    for (int t = 0; t < KEYS_PER_LANE; ++t) {
                        const int i = ln + t * SG_SIZE;
                        const float pv_f = (mn > -std::numeric_limits<float>::infinity())
                                               ? std::exp(ps[r * CH + i] - mn)
                                               : 0.0f;
                        const uint16_t pv_h = ink::dspreg::f32_to_f16_bits(pv_f);
                        ph[r * CH + i] = pv_h;
                        lsu = lsu + ink::dspreg::f16_to_f32(pv_h);
                    }
                    lane_su[ln] = lsu;
                }
                for (int off = 1; off < SG_SIZE; off <<= 1) {
                    float next[SG_SIZE];
                    for (int ln = 0; ln < SG_SIZE; ++ln) next[ln] = lane_su[ln] + lane_su[ln ^ off];
                    for (int ln = 0; ln < SG_SIZE; ++ln) lane_su[ln] = next[ln];
                }
                const float su = lane_su[0];
                const float f = (mo > -std::numeric_limits<float>::infinity() &&
                                 mn > -std::numeric_limits<float>::infinity())
                                    ? std::exp(mo - mn)
                                    : 0.0f;
                rs[r] = mn;
                rs[NR + r] = rs[NR + r] * f + su;
                rs[2 * NR + r] = f;
            }

            // 5. P.V via FP16 DPAS 8x16x16 (with exact guarded scalar fallback on SWA boundary step).
            for (int r = 0; r < NR; ++r) {
                const float f = rs[2 * NR + r];
                for (int d = 0; d < HD; ++d) o_acc[r][d] = o_acc[r][d] * f;
            }
            for (int k0 = 0; k0 < nkc; k0 += 16) {
                const bool has_swa_masked =
                    (sb + static_cast<int64_t>(k0) < nctx) &&
                    ((lo + sb + static_cast<int64_t>(k0)) <= (P0 + static_cast<int64_t>(SLOTS - 1) - win));
                for (int sgi = 0; sgi < WG_SG; ++sgi) {
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int d = 16 * sgi + ln;
                        const int w_idx = 8 * sgi + (ln >> 1);
                        const bool hi_half = ((ln & 1) != 0);
                        if (has_swa_masked) {
                            for (int u = 0; u < 16; ++u) {
                                const uint32_t vw = kv_s[(k0 + u) * HD_PAD_W + w_idx];
                                const uint16_t vh = static_cast<uint16_t>(hi_half ? (vw >> 16) : (vw & 0xFFFFu));
                                const float vv = ink::dspreg::f16_to_f32(vh);
                                for (int r = 0; r < NR; ++r) {
                                    const float pv = ink::dspreg::f16_to_f32(ph[r * CH + k0 + u]);
                                    const float vm = (pv != 0.0f) ? vv : 0.0f;
                                    o_acc[r][d] = host_mac<USE_FMA>(pv, vm, o_acc[r][d]);
                                }
                            }
                        } else {
                            uint32_t bw[8];
                            for (int k2 = 0; k2 < 8; ++k2) {
                                const uint32_t we = kv_s[(k0 + 2 * k2) * HD_PAD_W + w_idx];
                                const uint32_t wo = kv_s[(k0 + 2 * k2 + 1) * HD_PAD_W + w_idx];
                                const uint16_t ve = static_cast<uint16_t>(hi_half ? (we >> 16) : (we & 0xFFFFu));
                                const uint16_t vo = static_cast<uint16_t>(hi_half ? (wo >> 16) : (wo & 0xFFFFu));
                                bw[k2] = ink::dspreg::pack_f16_pair(ve, vo);
                            }
                            for (int r = 0; r < NR; ++r) {
                                o_acc[r][d] = ink::dspreg::detail::host_dpas_dot16(ph + r * CH + k0, bw, o_acc[r][d]);
                            }
                        }
                    }
                }
            }
        }

        // 6. Store partials pO, pM, pL in exact AttnCombK layout.
        for (int r = 0; r < NR; ++r) {
            const size_t base =
                (static_cast<size_t>(kvh) * NR + static_cast<size_t>(r)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c);
            for (int d = 0; d < HD; ++d) pO[base * HD + d] = o_acc[r][d];
            pM[base] = rs[r];
            pL[base] = rs[NR + r];
        }
    }
}

} // namespace detail

inline void attn_span_xmx_host(const AttnXmxPlan &plan) {
    auto dispatch_fma = [&](auto ch_tag) {
        constexpr int CH = decltype(ch_tag)::value;
        if (plan.use_fma()) detail::attn_span_xmx_host_impl<CH, true>(plan);
        else detail::attn_span_xmx_host_impl<CH, false>(plan);
    };
    if (plan.ch() == 32) dispatch_fma(std::integral_constant<int, 32>{});
    else if (plan.ch() == 64) dispatch_fma(std::integral_constant<int, 64>{});
    else throw std::invalid_argument("ink::df2ax::attn_span_xmx_host: unsupported CH");
}

// ---- SYCL Device Kernel (`grf_size<128>`, `reqd_sub_group_size(16)`, 0 spills) ---------------------------------

#ifndef INK_DF2AX_HOST_ONLY

template <int CH, bool USE_FMA = DEFAULT_USE_FMA>
struct AttnSpanXmxK {
    static_assert(ch_ok(CH), "ink::df2ax::AttnSpanXmxK: CH must be 32 or 64");
    static constexpr int KT_PER_SG = CH / 32;      // 1 for CH=32, 2 for CH=64
    static constexpr int KEYS_PER_SG = CH / WG_SG; // 4 for CH=32, 8 for CH=64
    static constexpr int GRF = GRF_SIZE;

    const float *q;
    const float *k;
    const float *v;
    const uint16_t *K;
    const uint16_t *Vv;
    int64_t P0;
    int64_t win;
    int64_t lo;
    int64_t nctx;
    int64_t nk;
    int64_t km;
    int kd;
    int64_t span;
    int nch;
    float scale;
    float *pO;
    float *pM;
    float *pL;

    sycl::local_accessor<uint16_t, 1> qs;   // [NR * HD]
    sycl::local_accessor<uint32_t, 1> kv_s; // [CH * HD_PAD_W] (reused for K then V!)
    sycl::local_accessor<float, 1> ps;      // [NR * CH]
    sycl::local_accessor<uint16_t, 1> ph;   // [NR * CH]
    sycl::local_accessor<float, 1> rs;      // [3 * NR]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    // Coalesced 256-byte SG16 global load of KEYS_PER_SG keys into kv_s[CH][HD_PAD_W].
    // Uses sycl::vec::load on global_ptr<const uint16_t> (zero strict-aliasing casts; 0 bank conflicts on Q.K & P.V reads).
    inline void stage_kv_chunk(int kvh, int64_t sb, int nkc, int sgi, int ln,
                               const uint16_t *ring, const float *blk) const {
        using U16V8 = sycl::vec<uint16_t, 8>;
        using HV8 = sycl::vec<sycl::half, 8>;
        using U4 = sycl::vec<uint32_t, 4>;
#pragma unroll
        for (int step = 0; step < KEYS_PER_SG; ++step) {
            const int kk = step * WG_SG + sgi;
            const int base = kk * HD_PAD_W + 4 * ln;
            if (kk < nkc) {
                const int64_t j = sb + static_cast<int64_t>(kk);
                if (j < nctx) {
                    const size_t ring_slot = static_cast<size_t>((lo + j) & km);
                    const uint16_t *rp = ring + ring_slot * static_cast<size_t>(kd) + kvh * HD + 8 * ln;
                    const auto gp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                             sycl::access::decorated::no>(rp);
                    U16V8 u8;
                    u8.load(0, gp);
                    const U4 u4 = sycl::bit_cast<U4>(u8);
                    kv_s[base + 0] = u4[0];
                    kv_s[base + 1] = u4[1];
                    kv_s[base + 2] = u4[2];
                    kv_s[base + 3] = u4[3];
                } else {
                    const float *fp = blk + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD + 8 * ln;
                    HV8 h8;
#pragma unroll
                    for (int u = 0; u < 8; ++u) h8[u] = static_cast<sycl::half>(fp[u]);
                    const U4 u4 = sycl::bit_cast<U4>(h8);
                    kv_s[base + 0] = u4[0];
                    kv_s[base + 1] = u4[1];
                    kv_s[base + 2] = u4[2];
                    kv_s[base + 3] = u4[3];
                }
            } else {
                kv_s[base + 0] = 0u;
                kv_s[base + 1] = 0u;
                kv_s[base + 2] = 0u;
                kv_s[base + 3] = 0u;
            }
        }
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / nch;
        const int c = gi % nch;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        // 1. Pre-scale Q [32][128] -> FP16 in SLM.
        for (int i = li; i < NR * HD; i += WG_ITEMS) {
            const int r = i / HD;
            const int d = i % HD;
            const float qv = q[(static_cast<size_t>(r / G_RATIO) * HQ +
                                static_cast<size_t>(kvh * G_RATIO + (r % G_RATIO))) * HD + d] * scale;
            qs[i] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(qv));
        }
        if (li < NR) {
            rs[li] = -INFINITY;
            rs[NR + li] = 0.0f;
            rs[2 * NR + li] = 0.0f;
        }

        // Persistent FP32 output accumulators for all 32 rows (4 x Float8 = 32 GRFs).
        ink::dspreg::detail::Float8 o_acc[4];
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
            o_acc[rt] = ink::dspreg::detail::Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        const int64_t j0 = static_cast<int64_t>(c) * span;
        const int64_t j1 = sycl::min(nk, j0 + span);

        for (int64_t sb = j0; sb < j1; sb += CH) {
            const int nkc = static_cast<int>(sycl::min(static_cast<int64_t>(CH), j1 - sb));

            // Ensure previous iteration's P.V finished reading kv_s before we stage next K.
            if (sb > j0) it.barrier(sycl::access::fence_space::local_space);

            // 2. Coalesced K load into kv_s[CH][HD_PAD_W].
            stage_kv_chunk(kvh, sb, nkc, sgi, ln, K, k);
            it.barrier(sycl::access::fence_space::local_space);

            // 3. Q.K via native Xe2 FP16 DPAS 8x16x16 + exact int64 SWA-2048 per-slot masking.
            {
                const int rt = sgi >> 1;                // 0..3 -> rows 8*rt .. 8*rt+7
                const int kt_base = (sgi & 1) * KT_PER_SG;
                ink::dspreg::detail::Float8 sv[KT_PER_SG];
#pragma unroll
                for (int kti = 0; kti < KT_PER_SG; ++kti) {
                    sv[kti] = ink::dspreg::detail::Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                }
                for (int d0 = 0; d0 < HD; d0 += 16) {
                    ink::dspreg::detail::Short8 a;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        a[r] = static_cast<short>(qs[(8 * rt + r) * HD + d0 + ln]);
                    }
                    const int d0_w = d0 >> 1;
#pragma unroll
                    for (int kti = 0; kti < KT_PER_SG; ++kti) {
                        const int kk = 16 * (kt_base + kti) + ln;
                        ink::dspreg::detail::Int8 b;
#pragma unroll
                        for (int k2 = 0; k2 < 8; ++k2) {
                            b[k2] = static_cast<int>(kv_s[kk * HD_PAD_W + d0_w + k2]);
                        }
                        sv[kti] = ink::dspreg::detail::dpas_f16_8x16x16(a, b, sv[kti]);
                    }
                }
#pragma unroll
                for (int kti = 0; kti < KT_PER_SG; ++kti) {
                    const int kk = 16 * (kt_base + kti) + ln;
                    const bool valid_key = (kk < nkc);
                    const int64_t j_raw64 = sb + static_cast<int64_t>(kk);
                    const bool is_cached = valid_key && (j_raw64 < nctx);
                    const int64_t kp_pos = is_cached ? (lo + j_raw64) : 0;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rg = 8 * rt + r;
                        const int slot = rg / G_RATIO;
                        const bool swa_masked =
                            is_cached && ((P0 + static_cast<int64_t>(slot) - kp_pos) >= win);
                        ps[rg * CH + kk] = (valid_key && !swa_masked) ? sv[kti][r] : -INFINITY;
                    }
                }
            }

            it.barrier(sycl::access::fence_space::local_space);

            // 4a. Coalesced V load into kv_s[CH][HD_PAD_W] (K is dead; overlaps global latency with softmax!).
            stage_kv_chunk(kvh, sb, nkc, sgi, ln, Vv, v);

            // 4b. Softmax over NR=32 rows (4 rows per SG16) -> FP16 ph[NR][CH] + rs.
            for (int r = sgi; r < NR; r += WG_SG) {
                float m = -INFINITY;
#pragma unroll
                for (int i = ln; i < CH; i += SG_SIZE) m = sycl::max(m, ps[r * CH + i]);
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = rs[r];
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
#pragma unroll
                for (int i = ln; i < CH; i += SG_SIZE) {
                    const float pv_f = (mn > -INFINITY) ? sycl::exp(ps[r * CH + i] - mn) : 0.0f;
                    const sycl::half pv_h = static_cast<sycl::half>(pv_f);
                    ph[r * CH + i] = sycl::bit_cast<uint16_t>(pv_h);
                    su = su + static_cast<float>(pv_h);
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                if (ln == 0) {
                    const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                    rs[r] = mn;
                    rs[NR + r] = rs[NR + r] * f + su;
                    rs[2 * NR + r] = f;
                }
            }

            it.barrier(sycl::access::fence_space::local_space);

            // 5. Rescale running O accumulators and accumulate P.V via FP16 DPAS 8x16x16.
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    o_acc[rt][r] = o_acc[rt][r] * rs[2 * NR + 8 * rt + r];
                }
            }

            const int w_idx = 8 * sgi + (ln >> 1);
            const bool hi_half = ((ln & 1) != 0);
            for (int k0 = 0; k0 < nkc; k0 += 16) {
                const bool has_swa_masked =
                    (sb + static_cast<int64_t>(k0) < nctx) &&
                    ((lo + sb + static_cast<int64_t>(k0)) <= (P0 + static_cast<int64_t>(SLOTS - 1) - win));
                if (has_swa_masked) {
                    // Exact QNaN/+Inf poison-immune path for SWA boundary step (at most 16 keys in WG c=0).
                    for (int u = 0; u < 16; ++u) {
                        const uint32_t vw = kv_s[(k0 + u) * HD_PAD_W + w_idx];
                        const uint16_t vh = static_cast<uint16_t>(hi_half ? (vw >> 16) : (vw & 0xFFFFu));
                        const float vv = static_cast<float>(sycl::bit_cast<sycl::half>(vh));
#pragma unroll
                        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float pv = static_cast<float>(sycl::bit_cast<sycl::half>(
                                    ph[(8 * rt + r) * CH + k0 + u]));
                                const float vm = (pv != 0.0f) ? vv : 0.0f;
                                if constexpr (USE_FMA) o_acc[rt][r] = sycl::fma(pv, vm, o_acc[rt][r]);
                                else o_acc[rt][r] = o_acc[rt][r] + pv * vm;
                            }
                        }
                    }
                } else {
                    // Pure XMX FP16 DPAS: load B once (16 keys x 16 dims) and reuse across all 4 row-tiles (32 rows!).
                    ink::dspreg::detail::Int8 b;
#pragma unroll
                    for (int k2 = 0; k2 < 8; ++k2) {
                        const uint32_t we = kv_s[(k0 + 2 * k2) * HD_PAD_W + w_idx];
                        const uint32_t wo = kv_s[(k0 + 2 * k2 + 1) * HD_PAD_W + w_idx];
                        const uint32_t ve = hi_half ? (we >> 16) : (we & 0xFFFFu);
                        const uint32_t vo = hi_half ? (wo >> 16) : (wo & 0xFFFFu);
                        b[k2] = static_cast<int>(ve | (vo << 16));
                    }
#pragma unroll
                    for (int rt = 0; rt < 4; ++rt) {
                        ink::dspreg::detail::Short8 a;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            a[r] = static_cast<short>(ph[(8 * rt + r) * CH + k0 + ln]);
                        }
                        o_acc[rt] = ink::dspreg::detail::dpas_f16_8x16x16(a, b, o_acc[rt]);
                    }
                }
            }
        }

        // 6. Coalesced store of pO [HKV][NR][nch][HD], pM, pL.
        const int d = 16 * sgi + ln;
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rg = 8 * rt + r;
                const size_t base =
                    (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                    static_cast<size_t>(c);
                pO[base * HD + d] = o_acc[rt][r];
            }
        }
        if (li < NR) {
            const size_t base =
                (static_cast<size_t>(kvh) * NR + static_cast<size_t>(li)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c);
            pM[base] = rs[li];
            pL[base] = rs[NR + li];
        }
    }
};

template <int CH, bool USE_FMA = DEFAULT_USE_FMA>
inline sycl::event launch_attn_span_xmx_cfg(sycl::queue &q, const AttnXmxPlan &plan) {
    if (plan.ch() != CH || plan.use_fma() != USE_FMA) {
        throw std::invalid_argument("ink::df2ax::launch_attn_span_xmx_cfg: plan CH or use_fma mismatch");
    }
    const size_t global_wi = plan.ngroups() * static_cast<size_t>(WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint16_t, 1> qs(NR * HD, h);
        sycl::local_accessor<uint32_t, 1> kv_s(CH * HD_PAD_W, h);
        sycl::local_accessor<float, 1> ps(NR * CH, h);
        sycl::local_accessor<uint16_t, 1> ph(NR * CH, h);
        sycl::local_accessor<float, 1> rs(3 * NR, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(WG_ITEMS)),
            AttnSpanXmxK<CH, USE_FMA>{plan.q(), plan.k(), plan.v(), plan.K(), plan.Vv(),
                                      plan.P0(), plan.win(), plan.lo(), plan.nctx(), plan.nk(), plan.km(),
                                      plan.kd(), plan.span(), plan.nch(), plan.scale(),
                                      plan.pO(), plan.pM(), plan.pL(),
                                      qs, kv_s, ps, ph, rs});
    });
}

#endif // INK_DF2AX_HOST_ONLY

} // namespace ink::df2ax
