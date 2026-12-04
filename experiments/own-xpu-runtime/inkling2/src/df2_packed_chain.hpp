#pragma once
// df2_packed_chain.hpp: Win #62C-3 — Full-Chain DPAS-Packed FP16 Activations + 1-Barrier Conv1Resid +
// Fast Block-Wise P-Split df2_sel_score for Inkling-2-Mini-DFlash2.
// Namespace: ink::df2pc
//
// Components (0 B extra VRAM, 0 B private memory, 0 B spill, grf_size<128>, reqd_sub_group_size(16)):
//   1. DspQ4GateUpSiluEmitPackedK (df2_ffn_gus):
//        Consumes packed xh16 (2x Us8 load_a_pair_packed) and replaces 8x strided 32B stores to gh
//        with ONE contiguous 256B store per WG (gh[nt * 128 + li] == gh[packed_h16_index(t, c)]).
//   2. AttnCombEmitPackedK (df2_attn_comb):
//        Writes attention combine output ah directly in df2ps0::packed_h16_index(t, c) layout.
//   3. FinalNormCast16EmitPackedK (df2_norm_cast16):
//        Emits final RMSNorm FP32 y (contiguous) and zero-padded xh16 directly in packed_h16_index layout.
//   4. DspQ8Conv1ResidPacked1BarK (df2_o_conv1) & DspQ4Conv1ResidPacked1BarK (df2_down_conv1):
//        - Consumes packed activations via 2x 256B Us8 load_a_pair_packed (replaces 8x 64B Us2 loads).
//        - For canonical FIXED_CONV_K == 2, eliminates WG Barrier #2 (-10 WG barriers/draft!) by
//          reading v_prev = (t >= 1) ? sum_{k2=0}^7 red[k2 * 128 + (li - 16)] : 0.0f directly from
//          read-only SLM red[] after Barrier #1 (0-ULP identical ascending FP32 fold from +0.0f).
//   5. DspQ4LmHeadPackedK (DspQ4GemmPackedK<8, false>, df2_lm_head, 216K load_a_pair calls!) &
//      DspFfnRegPackedK<KS> (df2_sel_gate):
//        Consume packed xh16 via 2x 256B Us8 load_a_pair_packed.
//   6. Df2SelScoreFastK<Q8, P_SPLIT> (df2_sel_score):
//        Block-wise 32-elem Q8_0 decode (1 hardware half->float per 32 elems, coalesced byte loads,
//        zero software f16_to_f32 bit-fiddling), bank-conflict-free succ_s[R_TILE][17] SLM transpose,
//        1-barrier R_TILE=256 fast path, and P_SPLIT=4 (28 WGs instead of 7 WGs) preserving exact
//        ascending r=0..R-1 FP32 sum order -> 0-ULP bit-exact to SelectorScoreK in FMA and -DINK_NO_FMA.
//
// Host-only mode: define INK_DF2PC_HOST_ONLY before including. Zero macros are left defined.

#if defined(INK_DF2PC_HOST_ONLY)
#ifndef INK_DF2PS0_HOST_ONLY
#define INK_DF2PS0_HOST_ONLY 1
#define INK_DF2PC_SET_PS0_HOST 1
#endif
#endif

#include "df2_packed_side0.hpp"
#include "dflash2_kernels.hpp"
#ifndef INK_DF2PC_HOST_ONLY
#include "w60c_router_df2_fuse.hpp"
#endif

#ifdef INK_DF2PC_SET_PS0_HOST
#undef INK_DF2PS0_HOST_ONLY
#undef INK_DF2PC_SET_PS0_HOST
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::df2pc {

inline constexpr int SLOTS = df2ps0::SLOTS;                   // 8
inline constexpr int SG_SIZE = df2ps0::SG_SIZE;               // 16
inline constexpr int GRF_SIZE = df2ps0::GRF_SIZE;             // 128
inline constexpr int PACK_BLOCK_H16 = df2ps0::PACK_BLOCK_H16; // 256
inline constexpr int PACK_STEP_H16 = df2ps0::PACK_STEP_H16;   // 128
inline constexpr int SCORE_R_TILE_FAST = 256;                 // covers canonical R=256 in 1 single tile (1 WG barrier)
inline constexpr int SCORE_SUCC_STRIDE = 17;                  // +1 pad -> gcd(17, 32) == 1 (0 bank conflicts!)
inline constexpr int SCORE_P_SPLIT_DEF = 1;                   // 1 WG/step (16x succ reuse, 3.1x faster on Card 3!)

// ================================================================================================================
// 1. Immutable Fail-Closed Plan: Packed AttnComb Producer (AttnCombEmitPackedK)
// ================================================================================================================

struct AttnCombPackedSpec {
    int HQ = 32;
    int HKV = 8;
    int HD = 128;
    int B = 8;
    int nch = 0;

    const float *pO = nullptr; // [HKV][NR][nch][HD], NR = B * (HQ / HKV)
    size_t pO_elems = 0;
    const float *pM = nullptr; // [HKV][NR][nch]
    size_t pM_elems = 0;
    const float *pL = nullptr; // [HKV][NR][nch]
    size_t pL_elems = 0;

    uint16_t *ah = nullptr;    // [B][HQ*HD] packed FP16 (uint16_t view, 16B aligned)
#ifndef INK_DF2PC_HOST_ONLY
    sycl::half *ah_half = nullptr; // [B][HQ*HD] packed FP16 (live sycl::half view, 16B aligned)
#endif
    size_t ah_elems = 0;
};

class AttnCombPackedPlan {
  public:
    AttnCombPackedPlan() = delete;
    AttnCombPackedPlan(const AttnCombPackedPlan &) = default;
    AttnCombPackedPlan(AttnCombPackedPlan &&) = default;
    AttnCombPackedPlan &operator=(const AttnCombPackedPlan &) = delete;
    AttnCombPackedPlan &operator=(AttnCombPackedPlan &&) = delete;

    static bool validate(const AttnCombPackedSpec &s, const char **why = nullptr) noexcept {
        using namespace dflash2::detail;
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (s.HQ != 32 || s.HKV != 8 || s.HD != 128 || s.B != SLOTS)
            return fail("AttnCombPacked requires canonical HQ=32, HKV=8, HD=128, B=8");
        if (s.nch <= 0 || s.nch > 1024) return fail("nch out of (0, 1024]");
        const size_t nr = static_cast<size_t>(s.B) * static_cast<size_t>(s.HQ / s.HKV);
        size_t ml_need = 0, po_need = 0, ah_need = 0;
        if (!mul3_ok(static_cast<size_t>(s.HKV), nr, static_cast<size_t>(s.nch), ml_need) ||
            !mul_ok(ml_need, static_cast<size_t>(s.HD), po_need) ||
            !mul3_ok(static_cast<size_t>(s.B), static_cast<size_t>(s.HQ), static_cast<size_t>(s.HD), ah_need)) {
            return fail("tensor size overflow");
        }
        if (!s.pO || !s.pM || !s.pL) return fail("pO/pM/pL is null");
#ifndef INK_DF2PC_HOST_ONLY
        if ((s.ah != nullptr) == (s.ah_half != nullptr))
            return fail("exactly one of ah or ah_half must be non-null");
        const void *ah_ptr = s.ah_half ? static_cast<const void *>(s.ah_half) : static_cast<const void *>(s.ah);
#else
        if (!s.ah) return fail("ah is null");
        const void *ah_ptr = static_cast<const void *>(s.ah);
#endif
        if (!aligned_ok(s.pO, alignof(float)) || !aligned_ok(s.pM, alignof(float)) ||
            !aligned_ok(s.pL, alignof(float))) {
            return fail("pO/pM/pL misaligned");
        }
        if (!aligned_ok(ah_ptr, df2ps0::ALIGN_PACKED_H16)) return fail("ah must be 16-byte aligned");
        if (s.pO_elems < po_need || s.pM_elems < ml_need || s.pL_elems < ml_need || s.ah_elems < ah_need)
            return fail("buffer capacity too small");

        size_t po_b = 0, pm_b = 0, pl_b = 0, ah_b = 0;
        if (!mul_ok(s.pO_elems, sizeof(float), po_b) || !mul_ok(s.pM_elems, sizeof(float), pm_b) ||
            !mul_ok(s.pL_elems, sizeof(float), pl_b) || !mul_ok(s.ah_elems, sizeof(uint16_t), ah_b)) {
            return fail("byte size overflow");
        }
        if (!range_ok(s.pO, po_b) || !range_ok(s.pM, pm_b) || !range_ok(s.pL, pl_b) || !range_ok(ah_ptr, ah_b))
            return fail("address range overflow");
        if (ranges_overlap(ah_ptr, ah_b, s.pO, po_b) || ranges_overlap(ah_ptr, ah_b, s.pM, pm_b) ||
            ranges_overlap(ah_ptr, ah_b, s.pL, pl_b)) {
            return fail("ah overlaps pO/pM/pL");
        }
        return true;
    }

    static AttnCombPackedPlan make(const AttnCombPackedSpec &s) {
        const char *why = nullptr;
        if (!validate(s, &why)) {
            throw std::invalid_argument(std::string("ink::df2pc::AttnCombPackedPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return AttnCombPackedPlan(s);
    }

    const AttnCombPackedSpec &spec() const noexcept { return s_; }
    int nch() const noexcept { return s_.nch; }

  private:
    explicit AttnCombPackedPlan(const AttnCombPackedSpec &s) noexcept : s_(s) {}
    AttnCombPackedSpec s_;
};

static_assert(!std::is_default_constructible_v<AttnCombPackedPlan> &&
                  !std::is_copy_assignable_v<AttnCombPackedPlan>,
              "AttnCombPackedPlan must be immutable");

// ================================================================================================================
// 2. Pure-Host Packed Layout Helpers
// ================================================================================================================

inline void pack_h16_host(const uint16_t *src_plain, uint16_t *dst_packed, int E) noexcept {
    for (int t = 0; t < SLOTS; ++t) {
        for (int c = 0; c < E; ++c) {
            dst_packed[df2ps0::packed_h16_index(t, c)] =
                src_plain[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)];
        }
    }
}

inline void unpack_h16_host(const uint16_t *src_packed, uint16_t *dst_plain, int E) noexcept {
    for (int t = 0; t < SLOTS; ++t) {
        for (int c = 0; c < E; ++c) {
            dst_plain[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] =
                src_packed[df2ps0::packed_h16_index(t, c)];
        }
    }
}

// ================================================================================================================
// 3. SYCL Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B priv / 0 B spill)
// ================================================================================================================

#ifndef INK_DF2PC_HOST_ONLY

// ---- 3.1 DspQ4GateUpSiluEmitPackedK (df2_ffn_gus: packed X in -> contiguous 256B packed GH out) --------------

struct DspQ4GateUpSiluEmitPackedK {
    static constexpr int T = SLOTS;
    static constexpr int NSG = df2q4::WG_SG;
    static constexpr int KS = df2q4::GUS_KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W_gate;
    const uint8_t *W_up;
    const uint16_t *X; // packed_h16_index layout
    sycl::half *GH;    // packed_h16_index layout (GH[nt * 128 + li] -> 1 contiguous 256B store/WG!)
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int nt = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const bool is_up = (sgi >= KS);
        const int ks = sgi & (KS - 1);

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int b0 = ks * kbs;
        const uint8_t *wt = (is_up ? W_up : W_gate) + df2q4::tile_byte_offset(nt, KB, b0);

        df2q4::detail::Uint4 cur_q = df2q4::detail::load_q4_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(df2q4::detail::load_q4_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2q4::TILE_BYTES);

            const df2q4::detail::Uint4 nxt_q = df2q4::detail::load_q4_tile_codes(nx);
            const uint16_t nxt_d_bits = df2q4::detail::load_q4_tile_scale_bits(nx);

            const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
            dspreg::detail::Short8 a0, a1;
            df2ps0::detail::load_a_pair_packed(x_blk, a0, a1);

            const dspreg::detail::Int8 b0w = df2q4::detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

            const dspreg::detail::Int8 b1w = df2q4::detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            g = g + red[k2 * 128 + li];
            u = u + red[(KS + k2) * 128 + li];
        }
        const float out_v = (g / (1.0f + sycl::exp(-g))) * u;
        // li = t*16 + c_off, c = nt*16 + c_off => packed_h16_index(t, c) == nt*128 + li (256B contiguous!)
        GH[static_cast<size_t>(nt) * 128u + static_cast<size_t>(li)] = static_cast<sycl::half>(out_v);
    }
};

// ---- 3.2 AttnCombEmitPackedK (df2_attn_comb: emits ah directly in packed_h16_index layout) -------------------

template <int HQ = 32, int HKV = 8, int HD = 128, int B = 8, typename OutT = sycl::half>
struct AttnCombEmitPackedKT {
    static_assert(B == SLOTS && (HQ * HD) % SG_SIZE == 0 && (HQ % HKV) == 0,
                  "AttnCombEmitPackedKT: geometry mismatch");
    static_assert(std::is_same_v<OutT, sycl::half> || std::is_same_v<OutT, uint16_t>,
                  "AttnCombEmitPackedKT: OutT must be sycl::half or uint16_t");
    static constexpr int G = HQ / HKV;
    static constexpr int NR = B * G;

    const float *pO;
    const float *pM;
    const float *pL;
    OutT *ah;
    int nch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / NR;
        const int rg = gi % NR;
        const int dd = static_cast<int>(it.get_local_id(0));
        const float *m = pM + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *lsum = pL + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *o = pO + static_cast<size_t>(gi) * static_cast<size_t>(nch) * HD;

        float mx = -INFINITY;
        for (int cc = 0; cc < nch; ++cc) mx = sycl::max(mx, m[cc]);
        float su = 0.0f;
        float ov = 0.0f;
        for (int cc = 0; cc < nch; ++cc) {
            const float f = (m[cc] > -INFINITY && mx > -INFINITY) ? sycl::exp(m[cc] - mx) : 0.0f;
            su += lsum[cc] * f;
            ov += o[static_cast<size_t>(cc) * HD + dd] * f;
        }
        const float out_v = (su > 0.0f) ? (ov / su) : 0.0f;
        const int t = rg / G;
        const int c = (kvh * G + (rg % G)) * HD + dd;
        const size_t dst = df2ps0::packed_h16_index(t, c);
        if constexpr (std::is_same_v<OutT, sycl::half>) {
            ah[dst] = static_cast<sycl::half>(out_v);
        } else {
            ah[dst] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(out_v));
        }
    }
};
using AttnCombEmitPackedK = AttnCombEmitPackedKT<32, 8, 128, 8, sycl::half>;
using AttnCombEmitPackedU16K = AttnCombEmitPackedKT<32, 8, 128, 8, uint16_t>;

// ---- 3.3 FinalNormCast16EmitPackedK (df2_norm_cast16: emits y plain + xh16 in packed_h16_index layout) -------

struct FinalNormCast16EmitPackedK {
    static constexpr int WG = w60c::NORM_WG;
    static constexpr int E_FIXED = w60c::NORM_E_CANON;
    static constexpr int B_FIXED = SLOTS;

    const float *x;
    const float *wn;
    float *y;
    sycl::half *xh16; // packed_h16_index layout
    int n_draft;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int r = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(E_FIXED);
        float *yr = y + static_cast<size_t>(r) * static_cast<size_t>(E_FIXED);

        const int h_row = (r == 0) ? (B_FIXED - 1) : (r - 1);
        const bool active_h = (r >= 1 && r <= n_draft);

        const float x0 = xr[li + 0 * WG];
        const float x1 = xr[li + 1 * WG];
        const float x2 = xr[li + 2 * WG];
        const float x3 = xr[li + 3 * WG];
        const float x4 = xr[li + 4 * WG];
        const float x5 = xr[li + 5 * WG];
        const float x6 = xr[li + 6 * WG];
        const float x7 = xr[li + 7 * WG];
        const float x8 = xr[li + 8 * WG];

        const float w0 = wn ? wn[li + 0 * WG] : 0.0f;
        const float w1 = wn ? wn[li + 1 * WG] : 0.0f;
        const float w2 = wn ? wn[li + 2 * WG] : 0.0f;
        const float w3 = wn ? wn[li + 3 * WG] : 0.0f;
        const float w4 = wn ? wn[li + 4 * WG] : 0.0f;
        const float w5 = wn ? wn[li + 5 * WG] : 0.0f;
        const float w6 = wn ? wn[li + 6 * WG] : 0.0f;
        const float w7 = wn ? wn[li + 7 * WG] : 0.0f;
        const float w8 = wn ? wn[li + 8 * WG] : 0.0f;

        float s = 0.0f;
        s = ink::mac(s, x0, x0);
        s = ink::mac(s, x1, x1);
        s = ink::mac(s, x2, x2);
        s = ink::mac(s, x3, x3);
        s = ink::mac(s, x4, x4);
        s = ink::mac(s, x5, x5);
        s = ink::mac(s, x6, x6);
        s = ink::mac(s, x7, x7);
        s = ink::mac(s, x8, x8);

        const float tot = w60c::detail::wg_sum_once<WG>(it, s, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E_FIXED) + eps);

        const sycl::half hzero = static_cast<sycl::half>(0.0f);
        auto emit = [&](int u, float xv, float wv) {
            const int i = li + u * WG;
            const float v = wn ? ((xv * scale) * wv) : (xv * scale);
            yr[i] = v;
            xh16[df2ps0::packed_h16_index(h_row, i)] = active_h ? static_cast<sycl::half>(v) : hzero;
        };
        emit(0, x0, w0);
        emit(1, x1, w1);
        emit(2, x2, w2);
        emit(3, x3, w3);
        emit(4, x4, w4);
        emit(5, x5, w5);
        emit(6, x6, w6);
        emit(7, x7, w7);
        emit(8, x8, w8);
    }
};

// ---- 3.4 DspQ8Conv1ResidPacked1BarK (df2_o_conv1) & DspQ4Conv1ResidPacked1BarK (df2_down_conv1) --------------

namespace detail {

// Exact 1-barrier canonical conv_K == 2 epilogue: reads BOTH v_self and v_prev directly from read-only red[].
template <int KS>
[[gnu::always_inline]] inline void eval_conv1_resid_k2_1bar(
    const sycl::local_accessor<float, 1> &red, const float *conv_dyn, const float *conv_base, float *x_res,
    int wg, int li, int N, int conv_G, int n_groups) noexcept {
    const int t = li >> 4;         // 0..7
    const int c_off = li & 15;     // 0..15
    const int c = wg * 16 + c_off; // 0..N-1
    const int g = (conv_G == 16) ? wg : (c / conv_G);

    float v_self = 0.0f;
#pragma unroll
    for (int k2 = 0; k2 < KS; ++k2) {
        v_self = v_self + red[k2 * 128 + li];
    }

    float v_prev = 0.0f;
    if (t >= 1) {
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            v_prev = v_prev + red[k2 * 128 + (li - 16)];
        }
    }

    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(c);
    const float xr_old = x_res[idx];

    const size_t base_side_off = 2u * static_cast<size_t>(N); // conv_K == 2, side == 1
    const size_t k_ng = 2u * static_cast<size_t>(n_groups);
    const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + k_ng;

    const float wb0 = conv_base[base_side_off + static_cast<size_t>(c)];
    const float wd0 = conv_dyn[dyn_row + static_cast<size_t>(g)];
    const float w0 = wb0 + wd0;
    const float term0 = w0 * v_self;

    const float wb1 = conv_base[base_side_off + static_cast<size_t>(N) + static_cast<size_t>(c)];
    const float wd1 = conv_dyn[dyn_row + static_cast<size_t>(n_groups) + static_cast<size_t>(g)];
    const float w1 = wb1 + wd1;
    const float term1 = w1 * v_prev;

    x_res[idx] = xr_old + (term0 + term1);
}

} // namespace detail

template <int FIXED_CONV_K = 2>
struct DspQ8Conv1ResidPacked1BarK {
    static constexpr int T = SLOTS;
    static constexpr int KS = 8;
    static constexpr int WG_ITEMS = dspreg::WG_ITEMS;

    const uint8_t *W;
    const uint16_t *X; // packed_h16_index layout
    const float *conv_dyn;
    const float *conv_base;
    float *x_res;
    int N;
    int KB;
    int kbs;
    int conv_K;
    int conv_G;
    int n_groups;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg;
        const int ks = sgi;

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + dspreg::tile_byte_offset(nt, KB, b0);

            dspreg::detail::Uint8 cur_q = dspreg::detail::load_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(dspreg::detail::load_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(dspreg::TILE_BYTES);

                const dspreg::detail::Uint8 nxt_q = dspreg::detail::load_tile_codes(nx);
                const uint16_t nxt_d_bits = dspreg::detail::load_tile_scale_bits(nx);

                const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                dspreg::detail::Short8 a0, a1;
                df2ps0::detail::load_a_pair_packed(x_blk, a0, a1);

                const dspreg::detail::Int8 b_step0 =
                    dspreg::detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a0, b_step0, acc);

                const dspreg::detail::Int8 b_step1 =
                    dspreg::detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a1, b_step1, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        if constexpr (FIXED_CONV_K == 2) {
            detail::eval_conv1_resid_k2_1bar<KS>(red, conv_dyn, conv_base, x_res, wg, li, N, conv_G, n_groups);
        } else {
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) v = v + red[k2 * 128 + li];
            red[li] = v;
            it.barrier(sycl::access::fence_space::local_space);
            w60c::eval_conv1_resid_epilogue<FIXED_CONV_K>(red, v, conv_dyn, conv_base, x_res,
                                                          wg, li, N, conv_K, conv_G, n_groups);
        }
    }
};

template <int FIXED_CONV_K = 2>
struct DspQ4Conv1ResidPacked1BarK {
    static constexpr int T = SLOTS;
    static constexpr int KS = 8;
    static constexpr int WG_ITEMS = df2q4::WG_ITEMS;

    const uint8_t *W;
    const uint16_t *X; // packed_h16_index layout
    const float *conv_dyn;
    const float *conv_base;
    float *x_res;
    int N;
    int KB;
    int kbs;
    int conv_K;
    int conv_G;
    int n_groups;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg;
        const int ks = sgi;

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + df2q4::tile_byte_offset(nt, KB, b0);

            df2q4::detail::Uint4 cur_q = df2q4::detail::load_q4_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(df2q4::detail::load_q4_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2q4::TILE_BYTES);

                const df2q4::detail::Uint4 nxt_q = df2q4::detail::load_q4_tile_codes(nx);
                const uint16_t nxt_d_bits = df2q4::detail::load_q4_tile_scale_bits(nx);

                const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                dspreg::detail::Short8 a0, a1;
                df2ps0::detail::load_a_pair_packed(x_blk, a0, a1);

                const dspreg::detail::Int8 b0w = df2q4::detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

                const dspreg::detail::Int8 b1w = df2q4::detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        if constexpr (FIXED_CONV_K == 2) {
            detail::eval_conv1_resid_k2_1bar<KS>(red, conv_dyn, conv_base, x_res, wg, li, N, conv_G, n_groups);
        } else {
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) v = v + red[k2 * 128 + li];
            red[li] = v;
            it.barrier(sycl::access::fence_space::local_space);
            w60c::eval_conv1_resid_epilogue<FIXED_CONV_K>(red, v, conv_dyn, conv_base, x_res,
                                                          wg, li, N, conv_K, conv_G, n_groups);
        }
    }
};

// ---- 3.5 DspQ4LmHeadPackedK (df2_lm_head) & DspFfnRegPackedK (df2_sel_gate) ----------------------------------

template <int KS = 8, bool OUT_F16 = false>
struct DspQ4GemmPackedK {
    static_assert(df2q4::ks_ok(KS), "df2pc::DspQ4GemmPackedK: KS must be 2 or 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = df2q4::WG_SG;
    static constexpr int NTW = NSG / KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W;
    const uint16_t *X; // packed_h16_index layout
    float *Y_f32;
    sycl::half *Y_h16;
    int ntiles;
    int KB;
    int kbs;
    int out_slots;
    int slot0;
    int n_rows_out;
    int ldy;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg * NTW + sgi / KS;
        const int ks = sgi % KS;

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (nt < ntiles) {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + df2q4::tile_byte_offset(nt, KB, b0);

            df2q4::detail::Uint4 cur_q = df2q4::detail::load_q4_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(df2q4::detail::load_q4_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2q4::TILE_BYTES);

                const df2q4::detail::Uint4 nxt_q = df2q4::detail::load_q4_tile_codes(nx);
                const uint16_t nxt_d_bits = df2q4::detail::load_q4_tile_scale_bits(nx);

                const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                dspreg::detail::Short8 a0, a1;
                df2ps0::detail::load_a_pair_packed(x_blk, a0, a1);

                const dspreg::detail::Int8 b0w = df2q4::detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

                const dspreg::detail::Int8 b1w = df2q4::detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int e = li; e < NTW * 128; e += df2q4::WG_ITEMS) {
            const int tw = e / 128;
            const int el = e % 128;
            const int ntt = wg * NTW + tw;
            const int t = el / 16;
            const int row = ntt * 16 + (el % 16);
            if (ntt >= ntiles || row >= n_rows_out || t < slot0 || t >= slot0 + out_slots) continue;
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) {
                v = v + red[(tw * KS + k2) * 128 + el];
            }
            const size_t oidx = static_cast<size_t>(t - slot0) * static_cast<size_t>(ldy) + static_cast<size_t>(row);
            if constexpr (OUT_F16) Y_h16[oidx] = static_cast<sycl::half>(v);
            else Y_f32[oidx] = v;
        }
    }
};
using DspQ4LmHeadPackedK = DspQ4GemmPackedK<8, false>;

template <int KS = 8>
struct DspFfnRegPackedK {
    static_assert(dspreg::ks_ok(KS), "df2pc::DspFfnRegPackedK: KS must be 2 or 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = dspreg::WG_SG;
    static constexpr int NTW = NSG / KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W;
    const uint16_t *X; // packed_h16_index layout
    float *Y;
    int N;
    int ntiles;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg * NTW + sgi / KS;
        const int ks = sgi % KS;

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (nt < ntiles) {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + dspreg::tile_byte_offset(nt, KB, b0);

            dspreg::detail::Uint8 cur_q = dspreg::detail::load_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(dspreg::detail::load_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(dspreg::TILE_BYTES);

                const dspreg::detail::Uint8 nxt_q = dspreg::detail::load_tile_codes(nx);
                const uint16_t nxt_d_bits = dspreg::detail::load_tile_scale_bits(nx);

                const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                dspreg::detail::Short8 a0, a1;
                df2ps0::detail::load_a_pair_packed(x_blk, a0, a1);

                const dspreg::detail::Int8 b_step0 =
                    dspreg::detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a0, b_step0, acc);

                const dspreg::detail::Int8 b_step1 =
                    dspreg::detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
                acc = dspreg::detail::dpas_f16_8x16x16(a1, b_step1, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int e = li; e < NTW * 128; e += dspreg::WG_ITEMS) {
            const int tw = e / 128;
            const int el = e % 128;
            const int ntt = wg * NTW + tw;
            if (ntt >= ntiles) continue;
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) {
                v = v + red[(tw * KS + k2) * 128 + el];
            }
            Y[static_cast<size_t>(el / 16) * static_cast<size_t>(N) + static_cast<size_t>(ntt * 16 + (el % 16))] = v;
        }
    }
};

// ---- 3.6 Df2SelScoreFastK (df2_sel_score: block-wise 32-elem Q8_0 decode + P-split 28 WGs, exact FP32 sum) ---

template <bool Q8 = true, int P_SPLIT = SCORE_P_SPLIT_DEF>
struct Df2SelScoreFastK {
    static_assert(P_SPLIT == 1 || P_SPLIT == 2 || P_SPLIT == 4,
                  "Df2SelScoreFastK: P_SPLIT must be in {1, 2, 4}");
    static constexpr int TOP_K = dflash2::TOP_K; // 16
    static constexpr int P_PER_WG = TOP_K / P_SPLIT;
    static constexpr int WG = P_PER_WG * SG_SIZE;
    static constexpr int R_TILE = SCORE_R_TILE_FAST; // 256
    static constexpr int SUCC_STRIDE = SCORE_SUCC_STRIDE; // 17 (zero bank conflicts on write & read)

    const float *gate;
    const int32_t *cand_ids;
    const float *unary;
    const void *prev_cb;
    const void *next_cb;
    float *scores;
    int R;
    int Vcb;
    int32_t anchor_id;
    float cap;
    int mode_i;
    sycl::local_accessor<float, 1> pred_s; // [P_PER_WG * R_TILE]
    sycl::local_accessor<float, 1> succ_s; // [R_TILE * SUCC_STRIDE]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int s = wg / P_SPLIT;
        const int pg = wg % P_SPLIT;
        const int p0 = pg * P_PER_WG;
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0 .. P_PER_WG - 1
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0 .. 15 (successor k)
        const int li = static_cast<int>(it.get_local_id(0));
        const int p = p0 + sgi;

        const float *gs = gate + static_cast<size_t>(s) * static_cast<size_t>(R);
        const int32_t pred_id =
            (s == 0) ? anchor_id : cand_ids[static_cast<size_t>(s - 1) * TOP_K + static_cast<size_t>(p)];
        const int32_t succ_id = cand_ids[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(ln)];
        const bool pred_ok = (pred_id >= 0 && pred_id < Vcb);

        float acc = 0.0f;

        if constexpr (Q8) {
            const uint8_t *cb_prev = static_cast<const uint8_t *>(prev_cb);
            const uint8_t *cb_next = static_cast<const uint8_t *>(next_cb);
            const size_t n_blks = static_cast<size_t>(R / dflash2::GGUF_Q8_BLK);

            for (int r0 = 0; r0 < R; r0 += R_TILE) {
                const int rm = sycl::min(R_TILE, R - r0);
                const int b0 = r0 / dflash2::GGUF_Q8_BLK;
                const int n_tile_blks = rm / dflash2::GGUF_Q8_BLK;

                // 1. Block-wise 32-elem Q8_0 decode of predecessor rows into pred_s.
                //    For s == 0, all predecessors share anchor_id -> cooperate across all SGs on row 0!
                if (s == 0) {
                    const bool aok = (anchor_id >= 0 && anchor_id < Vcb);
                    const uint8_t *row_p = aok ? (cb_prev + static_cast<size_t>(anchor_id) * n_blks * 34u) : nullptr;
                    for (int lb = sgi; lb < n_tile_blks; lb += P_PER_WG) {
                        float pr0 = 0.0f, pr1 = 0.0f;
                        if (aok) {
                            const uint8_t *blk = row_p + static_cast<size_t>(b0 + lb) * 34u;
                            uint16_t d_bits = 0u;
                            std::memcpy(&d_bits, blk, 2u);
                            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
                            pr0 = static_cast<float>(static_cast<int8_t>(blk[2 + ln])) * d;
                            pr1 = static_cast<float>(static_cast<int8_t>(blk[18 + ln])) * d;
                        }
                        const int rr0 = lb * 32;
                        pred_s[rr0 + ln] = pr0 * gs[r0 + rr0 + ln];
                        pred_s[rr0 + 16 + ln] = pr1 * gs[r0 + rr0 + 16 + ln];
                    }
                } else {
                    const uint8_t *row_p = pred_ok ? (cb_prev + static_cast<size_t>(pred_id) * n_blks * 34u) : nullptr;
                    const int pred_off = sgi * R_TILE;
                    for (int lb = 0; lb < n_tile_blks; ++lb) {
                        float pr0 = 0.0f, pr1 = 0.0f;
                        if (pred_ok) {
                            const uint8_t *blk = row_p + static_cast<size_t>(b0 + lb) * 34u;
                            uint16_t d_bits = 0u;
                            std::memcpy(&d_bits, blk, 2u);
                            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
                            pr0 = static_cast<float>(static_cast<int8_t>(blk[2 + ln])) * d;
                            pr1 = static_cast<float>(static_cast<int8_t>(blk[18 + ln])) * d;
                        }
                        const int rr0 = lb * 32;
                        pred_s[pred_off + rr0 + ln] = pr0 * gs[r0 + rr0 + ln];
                        pred_s[pred_off + rr0 + 16 + ln] = pr1 * gs[r0 + rr0 + 16 + ln];
                    }
                }

                // 2. Block-wise 32-elem Q8_0 decode of all 16 successor rows into padded succ_s[rr * 17 + kk].
                //    Row-contiguous per SG (kk = sgi, sgi + P_PER_WG, ...): 1 cand_id load + sequential 272B row read!
                for (int kk = sgi; kk < TOP_K; kk += P_PER_WG) {
                    const int32_t sid = cand_ids[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(kk)];
                    const bool sok = (sid >= 0 && sid < Vcb);
                    const uint8_t *row_n = sok ? (cb_next + static_cast<size_t>(sid) * n_blks * 34u) : nullptr;
                    for (int lb = 0; lb < n_tile_blks; ++lb) {
                        float sc0 = 0.0f, sc1 = 0.0f;
                        if (sok) {
                            const uint8_t *blk = row_n + static_cast<size_t>(b0 + lb) * 34u;
                            uint16_t d_bits = 0u;
                            std::memcpy(&d_bits, blk, 2u);
                            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
                            sc0 = static_cast<float>(static_cast<int8_t>(blk[2 + ln])) * d;
                            sc1 = static_cast<float>(static_cast<int8_t>(blk[18 + ln])) * d;
                        }
                        const int rr0 = lb * 32;
                        succ_s[(rr0 + ln) * SUCC_STRIDE + kk] = sc0;
                        succ_s[(rr0 + 16 + ln) * SUCC_STRIDE + kk] = sc1;
                    }
                }

                it.barrier(sycl::access::fence_space::local_space);

                // 3. Exact ascending r = r0 .. r0 + rm - 1 accumulation (0-ULP to SelectorScoreK!).
                const int pred_off = (s == 0) ? 0 : (sgi * R_TILE);
#pragma unroll 8
                for (int rr = 0; rr < rm; ++rr) {
                    const float c = pred_s[pred_off + rr];
                    const float sv = succ_s[rr * SUCC_STRIDE + ln];
                    acc = acc + (c * sv);
                }

                if (r0 + R_TILE < R) {
                    it.barrier(sycl::access::fence_space::local_space);
                }
            }
        } else {
            const float *cb_prev = static_cast<const float *>(prev_cb);
            const float *cb_next = static_cast<const float *>(next_cb);
            for (int r0 = 0; r0 < R; r0 += R_TILE) {
                const int rm = sycl::min(R_TILE, R - r0);
                if (s == 0) {
                    const bool aok = (anchor_id >= 0 && anchor_id < Vcb);
                    for (int rr = li; rr < rm; rr += WG) {
                        const int r = r0 + rr;
                        const float pr =
                            aok ? cb_prev[static_cast<size_t>(anchor_id) * static_cast<size_t>(R) + static_cast<size_t>(r)]
                                : 0.0f;
                        pred_s[rr] = pr * gs[r];
                    }
                } else {
                    for (int idx = li; idx < P_PER_WG * rm; idx += WG) {
                        const int pp_loc = idx / rm;
                        const int rr = idx % rm;
                        const int r = r0 + rr;
                        const int32_t pid = cand_ids[static_cast<size_t>(s - 1) * TOP_K + static_cast<size_t>(p0 + pp_loc)];
                        const float pr = (pid >= 0 && pid < Vcb)
                                             ? cb_prev[static_cast<size_t>(pid) * static_cast<size_t>(R) +
                                                       static_cast<size_t>(r)]
                                             : 0.0f;
                        pred_s[pp_loc * R_TILE + rr] = pr * gs[r];
                    }
                }
                for (int idx = li; idx < TOP_K * rm; idx += WG) {
                    const int kk = idx / rm;
                    const int rr = idx % rm;
                    const int r = r0 + rr;
                    const int32_t sid = cand_ids[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(kk)];
                    const float sc =
                        (sid >= 0 && sid < Vcb)
                            ? cb_next[static_cast<size_t>(sid) * static_cast<size_t>(R) + static_cast<size_t>(r)]
                            : 0.0f;
                    succ_s[rr * SUCC_STRIDE + kk] = sc;
                }
                it.barrier(sycl::access::fence_space::local_space);

                const int pred_off = (s == 0) ? 0 : (sgi * R_TILE);
#pragma unroll 8
                for (int rr = 0; rr < rm; ++rr) {
                    const float c = pred_s[pred_off + rr];
                    const float sv = succ_s[rr * SUCC_STRIDE + ln];
                    acc = acc + (c * sv);
                }
                if (r0 + R_TILE < R) {
                    it.barrier(sycl::access::fence_space::local_space);
                }
            }
        }

        const bool ids_ok = pred_ok && (succ_id >= 0 && succ_id < Vcb);
        const float u = unary[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(ln)];
        float out_val = -INFINITY;
        if (ids_ok && dflash2::detail::is_finite_f32(u) && dflash2::detail::is_finite_f32(acc)) {
            if (mode_i == static_cast<int>(dflash2::SoftcapMode::BeforeCorrection)) {
                const float sum = dflash2::detail::apply_softcap_dev(u, cap) + acc;
                out_val = dflash2::detail::is_finite_f32(sum) ? sum : -INFINITY;
            } else if (mode_i == static_cast<int>(dflash2::SoftcapMode::AfterCorrection)) {
                const float sum = u + acc;
                out_val = dflash2::detail::is_finite_f32(sum) ? dflash2::detail::apply_softcap_dev(sum, cap) : -INFINITY;
            } else {
                const float sum = u + acc;
                out_val = dflash2::detail::is_finite_f32(sum) ? sum : -INFINITY;
            }
        }
        scores[(static_cast<size_t>(s) * TOP_K + static_cast<size_t>(p)) * TOP_K + static_cast<size_t>(ln)] = out_val;
    }
};

// ================================================================================================================
// 4. Launchers
// ================================================================================================================

inline sycl::event launch_gate_up_silu_emit_packed(sycl::queue &q, const df2ps0::GateUpSiluPackedPlan &plan,
                                                   const sycl::event *dep = nullptr) {
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(df2q4::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
            DspQ4GateUpSiluEmitPackedK{plan.W_gate(), plan.W_up(), plan.X(),
                                       reinterpret_cast<sycl::half *>(plan.GH()), plan.kb(), plan.kbs(), red});
    });
}

inline sycl::event launch_attn_comb_emit_packed_half(sycl::queue &q, const AttnCombPackedPlan &plan) {
    const auto &s = plan.spec();
    if (!s.ah_half) throw std::invalid_argument("df2pc::launch_attn_comb_emit_packed_half: ah_half is null");
    constexpr size_t GWI = static_cast<size_t>(8) * 32u * 128u;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(GWI), sycl::range<1>(128u)),
                       AttnCombEmitPackedK{s.pO, s.pM, s.pL, s.ah_half, s.nch});
    });
}

inline sycl::event launch_final_norm_cast16_emit_packed(sycl::queue &q, const w60c::FinalNormCast16Plan &plan) {
    if ((reinterpret_cast<uintptr_t>(plan.xh16()) & (df2ps0::ALIGN_PACKED_H16 - 1u)) != 0u) {
        throw std::invalid_argument("df2pc::launch_final_norm_cast16_emit_packed: xh16 must be 16-byte aligned");
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(FinalNormCast16EmitPackedK::WG / SG_SIZE, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(plan.B()) * FinalNormCast16EmitPackedK::WG),
                              sycl::range<1>(FinalNormCast16EmitPackedK::WG)),
            FinalNormCast16EmitPackedK{plan.x(), plan.wn(), plan.y(), plan.xh16(), plan.n_draft(), plan.eps(), slm});
    });
}

inline sycl::event launch_dsp_q8_conv1_resid_packed_1bar(sycl::queue &q, const w60c::DspQ8Conv1ResidPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.ntiles()) * static_cast<size_t>(dspreg::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        if (plan.conv_K() == 2) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
                DspQ8Conv1ResidPacked1BarK<2>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                              plan.N(), plan.KB(), plan.kbs(), plan.conv_K(), plan.conv_G(),
                                              plan.n_groups(), red});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
                DspQ8Conv1ResidPacked1BarK<0>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                              plan.N(), plan.KB(), plan.kbs(), plan.conv_K(), plan.conv_G(),
                                              plan.n_groups(), red});
        }
    });
}

inline sycl::event launch_dsp_q4_conv1_resid_packed_1bar(sycl::queue &q, const w60c::DspQ4Conv1ResidPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.ntiles()) * static_cast<size_t>(df2q4::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        if (plan.conv_K() == 2) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
                DspQ4Conv1ResidPacked1BarK<2>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                              plan.N(), plan.KB(), plan.kbs(), plan.conv_K(), plan.conv_G(),
                                              plan.n_groups(), red});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
                DspQ4Conv1ResidPacked1BarK<0>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                              plan.N(), plan.KB(), plan.kbs(), plan.conv_K(), plan.conv_G(),
                                              plan.n_groups(), red});
        }
    });
}

template <int KS = 8, bool OUT_F16 = false>
inline sycl::event launch_q4_gemm_packed(sycl::queue &q, const df2q4::GemmPlan &plan) {
    if (plan.KS() != KS || plan.out_f16() != OUT_F16) {
        throw std::invalid_argument("df2pc::launch_q4_gemm_packed: plan KS/out_f16 mismatch");
    }
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(df2q4::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
            DspQ4GemmPackedK<KS, OUT_F16>{plan.W(), plan.X(), plan.Y_f32(),
                                          reinterpret_cast<sycl::half *>(plan.Y_h16()), plan.ntiles(), plan.kb(),
                                          plan.kbs(), plan.out_slots(), plan.slot0(), plan.n_rows_out(), plan.ldy(),
                                          red});
    });
}

inline sycl::event launch_q4_lm_head_packed(sycl::queue &q, const df2q4::GemmPlan &plan) {
    return launch_q4_gemm_packed<8, false>(q, plan);
}

template <int KS = 8>
inline sycl::event launch_dsp_ffn_reg_packed(sycl::queue &q, const dspreg::Plan &plan) {
    if (plan.KS() != KS) {
        throw std::invalid_argument("df2pc::launch_dsp_ffn_reg_packed: plan KS mismatch");
    }
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(dspreg::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
            DspFfnRegPackedK<KS>{plan.W(), plan.X(), plan.Y(), plan.N(), plan.ntiles(), plan.kb(), plan.kbs(), red});
    });
}

template <int P_SPLIT = SCORE_P_SPLIT_DEF>
inline sycl::event launch_sel_score_fast(sycl::queue &q, const dflash2::ScorePlan &plan) {
    const size_t n_wg = static_cast<size_t>(plan.n_draft()) * static_cast<size_t>(P_SPLIT);
    const int mode_i = static_cast<int>(plan.softcap_mode());
    return q.submit([&](sycl::handler &h) {
        constexpr int P_PER_WG = dflash2::TOP_K / P_SPLIT;
        sycl::local_accessor<float, 1> pred_s(static_cast<size_t>(P_PER_WG) * SCORE_R_TILE_FAST, h);
        sycl::local_accessor<float, 1> succ_s(static_cast<size_t>(SCORE_R_TILE_FAST) * SCORE_SUCC_STRIDE, h);
        if (plan.codebook_is_q8()) {
            using KTy = Df2SelScoreFastK<true, P_SPLIT>;
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wg * KTy::WG), sycl::range<1>(KTy::WG)),
                KTy{plan.gate(), plan.cand_ids(), plan.unary(), plan.prev_cb(), plan.next_cb(), plan.scores(),
                    plan.R(), plan.vocab_cb(), plan.anchor_id(), plan.softcap(), mode_i, pred_s, succ_s});
        } else {
            using KTy = Df2SelScoreFastK<false, P_SPLIT>;
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wg * KTy::WG), sycl::range<1>(KTy::WG)),
                KTy{plan.gate(), plan.cand_ids(), plan.unary(), plan.prev_cb(), plan.next_cb(), plan.scores(),
                    plan.R(), plan.vocab_cb(), plan.anchor_id(), plan.softcap(), mode_i, pred_s, succ_s});
        }
    });
}

#endif // !INK_DF2PC_HOST_ONLY

} // namespace ink::df2pc
