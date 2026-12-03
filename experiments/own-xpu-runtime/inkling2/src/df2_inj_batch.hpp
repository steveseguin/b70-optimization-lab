#pragma once
// df2_inj_batch.hpp: Mega-Win #57C — Batched 5-Layer DFlash2 Context-Injection K/V GEMV + Batched CtxKvK.
// Namespace: ink::df2ib
//
// Targets Inkling-2-Mini-DFlash2's 5-layer context injection loop (src/dflash2.hpp:1760-1770):
//   - Incumbent submits 5 x (K GEMV + V GEMV + CtxKvK) = 15 sequential kernels reading the SAME normalized inp_g.
//   - Candidate #57C provides TWO zero-private-stack, zero-spill batched architectures for empirical Card-0 ABBA:
//       1. Full 5-Layer Batch (15 -> 2 launches, -13 launches/injection, +256 KiB extra device staging at M=8):
//            * Q8PR2Il4KvBatch5K<M> (M in 4..8): 1 launch computes ALL 5 layers' K & V into kc5/vc5[5][M][ldy],
//              using flat scalar pointers wk0..4 / wv0..4 + constant-index switch(lkv) (ZERO C-arrays -> 0 B priv!).
//            * CtxKvBatch5K<8, 128>: 1 launch applies per-head k_norm + NeoX RoPE + ring wraparound for ALL 5 layers,
//              using flat scalar pointers kn0..4 / kr0..4 / vr0..4 + constant-index switch(layer) (0 B priv!).
//       2. Paired-Per-Layer K+V (15 -> 10 launches, ZERO extra staging):
//            * Q8PR2Il4KvPairK<M> (M in 4..8): 1 launch per layer computes BOTH K & V for that layer into kc/vc.
//   - Strict 0-ULP bit-exact match vs incumbent 15-launch sequence (5 x (df2inj::Q8PR2Il4K K + V + CtxKvK)) in
//     BOTH FMA and -DINK_NO_FMA builds, 0 B private_mem_size, 0 B spill_memory_size, grf_size<128>, SG=16.
//
// Host-only mode: define INK_DF2IB_HOST_ONLY before including (and #undef after). Zero macros are left defined.

#if defined(INK_DF2IB_HOST_ONLY) && !defined(INK_DF2INJ_HOST_ONLY)
#define INK_DF2INJ_HOST_ONLY 1
#define INK_DF2IB_SET_INJ_HOST 1
#endif

#include "df2_inj_gemv.hpp"

#ifdef INK_DF2IB_SET_INJ_HOST
#undef INK_DF2INJ_HOST_ONLY
#undef INK_DF2IB_SET_INJ_HOST
#endif

#ifndef INK_DF2IB_HOST_ONLY
#include "ops.hpp"
#endif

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

namespace ink::df2ib {

inline constexpr int NL = 5;           // Inkling-2-Mini-DFlash2 layer count
inline constexpr int HKV_DEF = 8;      // KV heads
inline constexpr int HD_DEF = 128;     // Head dimension
inline constexpr int KD_DEF = 1024;    // HKV * HD
inline constexpr int SG_SIZE = 16;     // Xe2 sub-group width
inline constexpr int GRF_SIZE = 128;   // Explicit GRF budget (0 spills)
inline constexpr int M_BATCH_MIN = 4;  // Batched K/V GEMV token range [4, 8]
inline constexpr int M_BATCH_MAX = 8;

namespace detail {

using df2inj::detail::add_ok;
using df2inj::detail::aligned_ok;
using df2inj::detail::mul_ok;
using df2inj::detail::no_addr_wrap;
using df2inj::detail::require;
using df2inj::detail::sgw_valid;
using df2inj::detail::spans_overlap;

inline uint16_t host_f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    if (abs_u >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u >= 0x38800000u) {
        const uint32_t exp_m = abs_u - 0x38000000u;
        const uint32_t round_bias = 0x0FFFu + ((exp_m >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((exp_m + round_bias) >> 13));
    }
    if (abs_u <= 0x33000000u) return static_cast<uint16_t>(sign);
    const uint32_t e = abs_u >> 23;
    const uint32_t sh = 126u - e;
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    uint32_t q = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return static_cast<uint16_t>(sign | q);
}

} // namespace detail

// ---- 1. Immutable Fail-Closed Plan: Full 5-Layer K+V Q8_0P GEMV Batch (10 -> 1 launch) -----------------------

struct KvBatch5Spec {
    std::array<const uint8_t *, NL> wk{}; // 5 layers' Q8_0P K weight matrices [rows][rb], 16B aligned
    std::array<const uint8_t *, NL> wv{}; // 5 layers' Q8_0P V weight matrices [rows][rb], 16B aligned
    size_t rb = 0;                        // shared row stride in bytes (>= (cols/32)*34, 16B aligned)
    size_t w_bytes = 0;                   // verified byte capacity of EACH wk[l] and wv[l] (>= rows * rb)
    int rows = KD_DEF;                    // output rows (> 0, typically 1024)
    int cols = 2304;                      // input cols (> 0, multiple of 32)
    int M = 0;                            // token count in [4, 8]
    const float *x = nullptr;             // shared normalized inp_g: [M][ldx], 16B aligned
    int ldx = 0;                          // >= cols, multiple of 4
    size_t x_cap = 0;                     // >= (M-1)*ldx + cols
    float *kc5 = nullptr;                 // 5-layer K staging: [5][layer_stride_y], 4B aligned
    size_t kc5_cap = 0;                   // >= 4 * layer_stride_y + (M-1)*ldy + rows
    float *vc5 = nullptr;                 // 5-layer V staging: [5][layer_stride_y], 4B aligned
    size_t vc5_cap = 0;                   // >= 4 * layer_stride_y + (M-1)*ldy + rows
    int ldy = 0;                          // >= rows
    size_t layer_stride_y = 0;            // float stride between adjacent layers (>= (M-1)*ldy + rows)
    int sgw = 0;                          // 0 -> default 2 (R2_IL4_G128), else in {1, 2, 4, 8}
};

class KvBatch5Plan {
  public:
    KvBatch5Plan() = delete;
    KvBatch5Plan(const KvBatch5Plan &) = default;
    KvBatch5Plan(KvBatch5Plan &&) = default;
    KvBatch5Plan &operator=(const KvBatch5Plan &) = delete;
    KvBatch5Plan &operator=(KvBatch5Plan &&) = delete;

    static KvBatch5Plan make(const KvBatch5Spec &s) {
        detail::require(s.M >= M_BATCH_MIN && s.M <= M_BATCH_MAX, "df2ib::KvBatch5Plan: M must be in [4, 8]");
        return make_checked(s);
    }

    // Win #61C-1: accepts M in [1, 8] when original check width was in [4, 8] (exact R2Il4<M> arithmetic).
    static KvBatch5Plan make_m18(const KvBatch5Spec &s) {
        detail::require(s.M >= df2inj::M_MIN && s.M <= M_BATCH_MAX, "df2ib::KvBatch5Plan: M must be in [1, 8]");
        return make_checked(s);
    }

  private:
    static KvBatch5Plan make_checked(const KvBatch5Spec &s) {
        using namespace detail;
        require(s.rows > 0 && s.rows <= INT_MAX - 16, "df2ib::KvBatch5Plan: rows out of range");
        require(s.cols > 0 && (s.cols % df2inj::CHUNK_EL) == 0, "df2ib::KvBatch5Plan: cols must be multiple of 32");
        const int sgw = (s.sgw == 0) ? 2 : s.sgw;
        require(sgw_valid(sgw), "df2ib::KvBatch5Plan: sgw must be 0 or in {1, 2, 4, 8}");

        size_t min_rb = 0u;
        require(mul_ok(static_cast<size_t>(s.cols / df2inj::CHUNK_EL), df2inj::Q8P_BLK_BYTES, min_rb),
                "df2ib::KvBatch5Plan: min_rb overflow");
        require(s.rb >= min_rb && (s.rb % df2inj::W_ALIGN) == 0u, "df2ib::KvBatch5Plan: bad rb");
        require(s.ldx >= s.cols && (s.ldx % 4) == 0, "df2ib::KvBatch5Plan: bad ldx");
        require(s.ldy >= s.rows, "df2ib::KvBatch5Plan: ldy < rows");

        size_t w_need = 0u;
        require(mul_ok(static_cast<size_t>(s.rows), s.rb, w_need) && s.w_bytes >= w_need,
                "df2ib::KvBatch5Plan: w_bytes < rows * rb");
        for (int l = 0; l < NL; ++l) {
            require(s.wk[static_cast<size_t>(l)] != nullptr && aligned_ok(s.wk[static_cast<size_t>(l)], df2inj::W_ALIGN) &&
                        no_addr_wrap(s.wk[static_cast<size_t>(l)], s.w_bytes),
                    "df2ib::KvBatch5Plan: wk null/misaligned/wrap");
            require(s.wv[static_cast<size_t>(l)] != nullptr && aligned_ok(s.wv[static_cast<size_t>(l)], df2inj::W_ALIGN) &&
                        no_addr_wrap(s.wv[static_cast<size_t>(l)], s.w_bytes),
                    "df2ib::KvBatch5Plan: wv null/misaligned/wrap");
        }

        require(s.x != nullptr && aligned_ok(s.x, df2inj::X_ALIGN), "df2ib::KvBatch5Plan: x null/misaligned");
        size_t x_span = 0u, x_need = 0u, x_cap_b = 0u, x_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_span) &&
                    add_ok(x_span, static_cast<size_t>(s.cols), x_need) && s.x_cap >= x_need &&
                    mul_ok(s.x_cap, sizeof(float), x_cap_b) && mul_ok(x_need, sizeof(float), x_need_b) &&
                    no_addr_wrap(s.x, x_cap_b),
                "df2ib::KvBatch5Plan: x capacity/overflow/wrap");

        require(s.kc5 != nullptr && aligned_ok(s.kc5, alignof(float)) &&
                    s.vc5 != nullptr && aligned_ok(s.vc5, alignof(float)),
                "df2ib::KvBatch5Plan: kc5/vc5 null/misaligned");
        size_t y_span = 0u, y_one = 0u, y_l4 = 0u, y_tot = 0u, y_tot_b = 0u, kc_cap_b = 0u, vc_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span) &&
                    add_ok(y_span, static_cast<size_t>(s.rows), y_one) && s.layer_stride_y >= y_one &&
                    mul_ok(static_cast<size_t>(NL - 1), s.layer_stride_y, y_l4) &&
                    add_ok(y_l4, y_one, y_tot) && s.kc5_cap >= y_tot && s.vc5_cap >= y_tot &&
                    mul_ok(y_tot, sizeof(float), y_tot_b) &&
                    mul_ok(s.kc5_cap, sizeof(float), kc_cap_b) && mul_ok(s.vc5_cap, sizeof(float), vc_cap_b) &&
                    no_addr_wrap(s.kc5, kc_cap_b) && no_addr_wrap(s.vc5, vc_cap_b),
                "df2ib::KvBatch5Plan: kc5/vc5 capacity/overflow/wrap");

        require(!spans_overlap(s.kc5, y_tot_b, s.vc5, y_tot_b), "df2ib::KvBatch5Plan: kc5 overlaps vc5");
        require(!spans_overlap(s.kc5, y_tot_b, s.x, x_need_b) && !spans_overlap(s.vc5, y_tot_b, s.x, x_need_b),
                "df2ib::KvBatch5Plan: kc5/vc5 overlaps x");
        for (int l = 0; l < NL; ++l) {
            require(!spans_overlap(s.kc5, y_tot_b, s.wk[static_cast<size_t>(l)], w_need) &&
                        !spans_overlap(s.kc5, y_tot_b, s.wv[static_cast<size_t>(l)], w_need) &&
                        !spans_overlap(s.vc5, y_tot_b, s.wk[static_cast<size_t>(l)], w_need) &&
                        !spans_overlap(s.vc5, y_tot_b, s.wv[static_cast<size_t>(l)], w_need),
                    "df2ib::KvBatch5Plan: kc5/vc5 overlaps weights");
        }

        const size_t nsg = (static_cast<size_t>(s.rows) + 1u) / 2u;
        const size_t ngr = (nsg + static_cast<size_t>(sgw) - 1u) / static_cast<size_t>(sgw);
        size_t total_sg = 0u, wi_dim1 = 0u, max_r0 = 0u;
        require(mul_ok(ngr, static_cast<size_t>(sgw), total_sg) &&
                    mul_ok(total_sg, static_cast<size_t>(SG_SIZE), wi_dim1) &&
                    mul_ok(total_sg, 2u, max_r0) &&
                    wi_dim1 <= static_cast<size_t>(INT_MAX) && max_r0 <= static_cast<size_t>(INT_MAX),
                "df2ib::KvBatch5Plan: grid overflow");

        KvBatch5Spec norm = s;
        norm.sgw = sgw;
        return KvBatch5Plan(norm, ngr, wi_dim1);
    }

  public:
    const KvBatch5Spec &spec() const noexcept { return s_; }
    size_t ngr() const noexcept { return ngr_; }
    size_t global_dim1() const noexcept { return wi_dim1_; }
    size_t local_dim1() const noexcept { return static_cast<size_t>(s_.sgw) * static_cast<size_t>(SG_SIZE); }

  private:
    KvBatch5Plan(const KvBatch5Spec &s, size_t ngr, size_t wi1) noexcept : s_(s), ngr_(ngr), wi_dim1_(wi1) {}
    KvBatch5Spec s_;
    size_t ngr_;
    size_t wi_dim1_;
};

static_assert(!std::is_default_constructible_v<KvBatch5Plan> && !std::is_copy_assignable_v<KvBatch5Plan>,
              "KvBatch5Plan must be immutable");

// ---- 2. Immutable Fail-Closed Plan: Paired-Per-Layer K+V Q8_0P GEMV (2 -> 1 launch/layer, 0 extra staging) ---

struct KvPairSpec {
    const uint8_t *wk = nullptr;
    const uint8_t *wv = nullptr;
    size_t rb = 0;
    size_t w_bytes = 0;
    int rows = KD_DEF;
    int cols = 2304;
    int M = 0;
    const float *x = nullptr;
    int ldx = 0;
    size_t x_cap = 0;
    float *yk = nullptr;
    size_t yk_cap = 0;
    float *yv = nullptr;
    size_t yv_cap = 0;
    int ldy = 0;
    int sgw = 0;
};

class KvPairPlan {
  public:
    KvPairPlan() = delete;
    KvPairPlan(const KvPairPlan &) = default;
    KvPairPlan(KvPairPlan &&) = default;
    KvPairPlan &operator=(const KvPairPlan &) = delete;
    KvPairPlan &operator=(KvPairPlan &&) = delete;

    static KvPairPlan make(const KvPairSpec &s) {
        using namespace detail;
        require(s.M >= M_BATCH_MIN && s.M <= M_BATCH_MAX, "df2ib::KvPairPlan: M must be in [4, 8]");
        require(s.rows > 0 && s.rows <= INT_MAX - 16, "df2ib::KvPairPlan: rows out of range");
        require(s.cols > 0 && (s.cols % df2inj::CHUNK_EL) == 0, "df2ib::KvPairPlan: cols must be multiple of 32");
        const int sgw = (s.sgw == 0) ? 2 : s.sgw;
        require(sgw_valid(sgw), "df2ib::KvPairPlan: invalid sgw");

        size_t min_rb = 0u, w_need = 0u;
        require(mul_ok(static_cast<size_t>(s.cols / df2inj::CHUNK_EL), df2inj::Q8P_BLK_BYTES, min_rb) &&
                    s.rb >= min_rb && (s.rb % df2inj::W_ALIGN) == 0u &&
                    mul_ok(static_cast<size_t>(s.rows), s.rb, w_need) && s.w_bytes >= w_need,
                "df2ib::KvPairPlan: bad rb/w_bytes");
        require(s.wk != nullptr && aligned_ok(s.wk, df2inj::W_ALIGN) && no_addr_wrap(s.wk, s.w_bytes) &&
                    s.wv != nullptr && aligned_ok(s.wv, df2inj::W_ALIGN) && no_addr_wrap(s.wv, s.w_bytes),
                "df2ib::KvPairPlan: wk/wv null/misaligned/wrap");
        require(s.x != nullptr && aligned_ok(s.x, df2inj::X_ALIGN) && s.ldx >= s.cols && (s.ldx % 4) == 0,
                "df2ib::KvPairPlan: bad x/ldx");
        size_t x_span = 0u, x_need = 0u, x_cap_b = 0u, x_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_span) &&
                    add_ok(x_span, static_cast<size_t>(s.cols), x_need) && s.x_cap >= x_need &&
                    mul_ok(s.x_cap, sizeof(float), x_cap_b) && mul_ok(x_need, sizeof(float), x_need_b) &&
                    no_addr_wrap(s.x, x_cap_b),
                "df2ib::KvPairPlan: x capacity/overflow/wrap");
        require(s.yk != nullptr && aligned_ok(s.yk, alignof(float)) &&
                    s.yv != nullptr && aligned_ok(s.yv, alignof(float)) && s.ldy >= s.rows,
                "df2ib::KvPairPlan: bad yk/yv/ldy");
        size_t y_span = 0u, y_need = 0u, y_need_b = 0u, yk_cap_b = 0u, yv_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span) &&
                    add_ok(y_span, static_cast<size_t>(s.rows), y_need) &&
                    s.yk_cap >= y_need && s.yv_cap >= y_need &&
                    mul_ok(y_need, sizeof(float), y_need_b) &&
                    mul_ok(s.yk_cap, sizeof(float), yk_cap_b) && mul_ok(s.yv_cap, sizeof(float), yv_cap_b) &&
                    no_addr_wrap(s.yk, yk_cap_b) && no_addr_wrap(s.yv, yv_cap_b),
                "df2ib::KvPairPlan: yk/yv capacity/overflow/wrap");

        require(!spans_overlap(s.yk, y_need_b, s.yv, y_need_b) &&
                    !spans_overlap(s.yk, y_need_b, s.x, x_need_b) && !spans_overlap(s.yv, y_need_b, s.x, x_need_b) &&
                    !spans_overlap(s.yk, y_need_b, s.wk, w_need) && !spans_overlap(s.yk, y_need_b, s.wv, w_need) &&
                    !spans_overlap(s.yv, y_need_b, s.wk, w_need) && !spans_overlap(s.yv, y_need_b, s.wv, w_need),
                "df2ib::KvPairPlan: output overlaps another buffer");

        const size_t nsg = (static_cast<size_t>(s.rows) + 1u) / 2u;
        const size_t ngr = (nsg + static_cast<size_t>(sgw) - 1u) / static_cast<size_t>(sgw);
        size_t total_sg = 0u, wi_dim1 = 0u, max_r0 = 0u;
        require(mul_ok(ngr, static_cast<size_t>(sgw), total_sg) &&
                    mul_ok(total_sg, static_cast<size_t>(SG_SIZE), wi_dim1) &&
                    mul_ok(total_sg, 2u, max_r0) &&
                    wi_dim1 <= static_cast<size_t>(INT_MAX) && max_r0 <= static_cast<size_t>(INT_MAX),
                "df2ib::KvPairPlan: grid overflow");

        KvPairSpec norm = s;
        norm.sgw = sgw;
        return KvPairPlan(norm, ngr, wi_dim1);
    }

    const KvPairSpec &spec() const noexcept { return s_; }
    size_t ngr() const noexcept { return ngr_; }
    size_t global_dim1() const noexcept { return wi_dim1_; }
    size_t local_dim1() const noexcept { return static_cast<size_t>(s_.sgw) * static_cast<size_t>(SG_SIZE); }

  private:
    KvPairPlan(const KvPairSpec &s, size_t ngr, size_t wi1) noexcept : s_(s), ngr_(ngr), wi_dim1_(wi1) {}
    KvPairSpec s_;
    size_t ngr_;
    size_t wi_dim1_;
};

static_assert(!std::is_default_constructible_v<KvPairPlan> && !std::is_copy_assignable_v<KvPairPlan>,
              "KvPairPlan must be immutable");

// ---- 3. Immutable Fail-Closed Plan: Batched 5-Layer CtxKvK<8, 128> (5 -> 1 launch) ---------------------------

struct CtxKvBatch5Spec {
    const float *kc5 = nullptr;
    size_t kc5_cap = 0;
    const float *vc5 = nullptr;
    size_t vc5_cap = 0;
    int ldy = KD_DEF;
    size_t layer_stride_y = 0;

    std::array<const float *, NL> kn{}; // 5 layers' k_norm weights [HD]
    size_t kn_cap = HD_DEF;

    std::array<uint16_t *, NL> k_ring{}; // 5 layers' FP16 K ring buffers [ring_size][kd] (uint16_t storage)
    std::array<uint16_t *, NL> v_ring{}; // 5 layers' FP16 V ring buffers [ring_size][kd] (uint16_t storage)
#ifndef INK_DF2IB_HOST_ONLY
    std::array<sycl::half *, NL> k_ring_h{}; // 5 layers' live sycl::half K ring buffers [ring_size][kd]
    std::array<sycl::half *, NL> v_ring_h{}; // 5 layers' live sycl::half V ring buffers [ring_size][kd]
#endif
    size_t ring_elems = 0;               // >= ring_size * kd per ring buffer

    int M = 0;            // token count in [1, 8]
    int p0 = 0;           // starting logical position (>= 0, p0 + M fits in int)
    int ring_size = 4096; // power of 2 (> 0)
    int hkv = HKV_DEF;    // must be 8
    int hd = HD_DEF;      // must be 128
    float theta = 10000.0f;
    float eps = 1e-6f;
};

class CtxKvBatch5Plan {
  public:
    CtxKvBatch5Plan() = delete;
    CtxKvBatch5Plan(const CtxKvBatch5Plan &) = default;
    CtxKvBatch5Plan(CtxKvBatch5Plan &&) = default;
    CtxKvBatch5Plan &operator=(const CtxKvBatch5Plan &) = delete;
    CtxKvBatch5Plan &operator=(CtxKvBatch5Plan &&) = delete;

    static CtxKvBatch5Plan make(const CtxKvBatch5Spec &s) {
        using namespace detail;
        require(s.M >= 1 && s.M <= M_BATCH_MAX, "df2ib::CtxKvBatch5Plan: M must be in [1, 8]");
        require(s.hkv == HKV_DEF && s.hd == HD_DEF, "df2ib::CtxKvBatch5Plan: requires HKV=8, HD=128");
        const int kd = s.hkv * s.hd;
        require(s.ring_size > 0 && (s.ring_size & (s.ring_size - 1)) == 0,
                "df2ib::CtxKvBatch5Plan: ring_size must be power of 2");
        require(s.ring_size >= s.M,
                "df2ib::CtxKvBatch5Plan: ring_size must be >= M");
        require(s.p0 >= 0 && s.p0 <= INT_MAX - s.M, "df2ib::CtxKvBatch5Plan: p0 out of range");
        require(std::isfinite(s.theta) && s.theta > 0.0f && std::isfinite(s.eps) && s.eps >= 0.0f,
                "df2ib::CtxKvBatch5Plan: bad theta/eps");
        require(s.ldy >= kd, "df2ib::CtxKvBatch5Plan: ldy < kd");

        require(s.kc5 != nullptr && aligned_ok(s.kc5, alignof(float)) &&
                    s.vc5 != nullptr && aligned_ok(s.vc5, alignof(float)),
                "df2ib::CtxKvBatch5Plan: kc5/vc5 null/misaligned");
        size_t y_span = 0u, y_one = 0u, y_l4 = 0u, y_tot = 0u, y_tot_b = 0u, kc_b = 0u, vc_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span) &&
                    add_ok(y_span, static_cast<size_t>(kd), y_one) && s.layer_stride_y >= y_one &&
                    mul_ok(static_cast<size_t>(NL - 1), s.layer_stride_y, y_l4) &&
                    add_ok(y_l4, y_one, y_tot) && s.kc5_cap >= y_tot && s.vc5_cap >= y_tot &&
                    mul_ok(y_tot, sizeof(float), y_tot_b) &&
                    mul_ok(s.kc5_cap, sizeof(float), kc_b) && mul_ok(s.vc5_cap, sizeof(float), vc_b) &&
                    no_addr_wrap(s.kc5, kc_b) && no_addr_wrap(s.vc5, vc_b),
                "df2ib::CtxKvBatch5Plan: kc5/vc5 capacity/wrap");

        size_t kn_b = 0u;
        require(s.kn_cap >= static_cast<size_t>(s.hd) && mul_ok(s.kn_cap, sizeof(float), kn_b),
                "df2ib::CtxKvBatch5Plan: kn_cap invalid");
        size_t ring_need = 0u, ring_need_b = 0u, ring_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.ring_size), static_cast<size_t>(kd), ring_need) &&
                    s.ring_elems >= ring_need &&
                    mul_ok(ring_need, sizeof(uint16_t), ring_need_b) &&
                    mul_ok(s.ring_elems, sizeof(uint16_t), ring_cap_b),
                "df2ib::CtxKvBatch5Plan: ring_elems too small or overflow");

#ifndef INK_DF2IB_HOST_ONLY
        const bool uses_half = (s.k_ring_h[0] != nullptr || s.v_ring_h[0] != nullptr);
#else
        const bool uses_half = false;
#endif
        std::array<const void *, 2 * NL> outs{};
        for (int l = 0; l < NL; ++l) {
            const size_t lu = static_cast<size_t>(l);
            require(s.kn[lu] != nullptr && aligned_ok(s.kn[lu], alignof(float)) && no_addr_wrap(s.kn[lu], kn_b),
                    "df2ib::CtxKvBatch5Plan: kn null/misaligned/wrap");
#ifndef INK_DF2IB_HOST_ONLY
            if (uses_half) {
                require(s.k_ring[lu] == nullptr && s.v_ring[lu] == nullptr,
                        "df2ib::CtxKvBatch5Plan: cannot mix k_ring_h/v_ring_h with k_ring/v_ring");
                require(s.k_ring_h[lu] != nullptr && aligned_ok(s.k_ring_h[lu], alignof(sycl::half)) &&
                            no_addr_wrap(s.k_ring_h[lu], ring_cap_b),
                        "df2ib::CtxKvBatch5Plan: k_ring_h null/misaligned/wrap");
                require(s.v_ring_h[lu] != nullptr && aligned_ok(s.v_ring_h[lu], alignof(sycl::half)) &&
                            no_addr_wrap(s.v_ring_h[lu], ring_cap_b),
                        "df2ib::CtxKvBatch5Plan: v_ring_h null/misaligned/wrap");
                outs[2u * lu] = s.k_ring_h[lu];
                outs[2u * lu + 1u] = s.v_ring_h[lu];
                continue;
            }
            require(s.k_ring_h[lu] == nullptr && s.v_ring_h[lu] == nullptr,
                    "df2ib::CtxKvBatch5Plan: cannot mix k_ring/v_ring with k_ring_h/v_ring_h");
#endif
            require(s.k_ring[lu] != nullptr && aligned_ok(s.k_ring[lu], alignof(uint16_t)) &&
                        no_addr_wrap(s.k_ring[lu], ring_cap_b),
                    "df2ib::CtxKvBatch5Plan: k_ring null/misaligned/wrap");
            require(s.v_ring[lu] != nullptr && aligned_ok(s.v_ring[lu], alignof(uint16_t)) &&
                        no_addr_wrap(s.v_ring[lu], ring_cap_b),
                    "df2ib::CtxKvBatch5Plan: v_ring null/misaligned/wrap");
            outs[2u * lu] = s.k_ring[lu];
            outs[2u * lu + 1u] = s.v_ring[lu];
        }

        // Strict non-overlap: all 10 ring outputs disjoint from each other and from kc5, vc5, kn[0..4]
        for (size_t i = 0; i < outs.size(); ++i) {
            require(!spans_overlap(outs[i], ring_need_b, s.kc5, y_tot_b) &&
                        !spans_overlap(outs[i], ring_need_b, s.vc5, y_tot_b),
                    "df2ib::CtxKvBatch5Plan: ring overlaps kc5/vc5");
            for (int l = 0; l < NL; ++l) {
                require(!spans_overlap(outs[i], ring_need_b, s.kn[static_cast<size_t>(l)], static_cast<size_t>(s.hd) * sizeof(float)),
                        "df2ib::CtxKvBatch5Plan: ring overlaps kn");
            }
            for (size_t j = i + 1u; j < outs.size(); ++j) {
                require(!spans_overlap(outs[i], ring_need_b, outs[j], ring_need_b),
                        "df2ib::CtxKvBatch5Plan: two ring outputs overlap");
            }
        }

        const size_t total_wi = static_cast<size_t>(NL) * static_cast<size_t>(s.M) * static_cast<size_t>(s.hkv) *
                                static_cast<size_t>(s.hd);
        require(total_wi <= static_cast<size_t>(INT_MAX), "df2ib::CtxKvBatch5Plan: grid overflow");
        return CtxKvBatch5Plan(s, total_wi, uses_half);
    }

    const CtxKvBatch5Spec &spec() const noexcept { return s_; }
    bool uses_half() const noexcept { return uses_half_; }
    int km() const noexcept { return s_.ring_size - 1; }
    int kd() const noexcept { return s_.hkv * s_.hd; }
    size_t global_wi() const noexcept { return total_wi_; }
    size_t local_wi() const noexcept { return static_cast<size_t>(s_.hd); }

  private:
    CtxKvBatch5Plan(const CtxKvBatch5Spec &s, size_t total_wi, bool uses_half) noexcept
        : s_(s), total_wi_(total_wi), uses_half_(uses_half) {}
    CtxKvBatch5Spec s_;
    size_t total_wi_;
    bool uses_half_;
};

static_assert(!std::is_default_constructible_v<CtxKvBatch5Plan> && !std::is_copy_assignable_v<CtxKvBatch5Plan>,
              "CtxKvBatch5Plan must be immutable");

// ---- Pure-Host 0-ULP References (CPU verification) ------------------------------------------------------------

namespace host_ref {

inline void eval_q8p_matrix(const uint8_t *W, size_t rb, int rows, int cols, int M,
                            const float *x, int ldx, float *y, int ldy) {
    df2inj::Spec sp{};
    sp.W = W; sp.rb = rb; sp.w_bytes = static_cast<size_t>(rows) * rb;
    sp.rows = rows; sp.cols = cols; sp.M = M;
    sp.x = x; sp.ldx = ldx; sp.x_cap = static_cast<size_t>(M - 1) * static_cast<size_t>(ldx) + static_cast<size_t>(cols);
    sp.y = y; sp.ldy = ldy; sp.y_cap = static_cast<size_t>(M - 1) * static_cast<size_t>(ldy) + static_cast<size_t>(rows);
    sp.sgw = 2;
    df2inj::host_ref::eval_arm(df2inj::Plan::make(sp, df2inj::Arm::R2_IL4_G128));
}

inline void eval_kv_batch5(const KvBatch5Plan &p) {
    const auto &s = p.spec();
    for (int l = 0; l < NL; ++l) {
        const size_t lu = static_cast<size_t>(l);
        eval_q8p_matrix(s.wk[lu], s.rb, s.rows, s.cols, s.M, s.x, s.ldx, s.kc5 + lu * s.layer_stride_y, s.ldy);
        eval_q8p_matrix(s.wv[lu], s.rb, s.rows, s.cols, s.M, s.x, s.ldx, s.vc5 + lu * s.layer_stride_y, s.ldy);
    }
}

inline void eval_kv_pair(const KvPairPlan &p) {
    const auto &s = p.spec();
    eval_q8p_matrix(s.wk, s.rb, s.rows, s.cols, s.M, s.x, s.ldx, s.yk, s.ldy);
    eval_q8p_matrix(s.wv, s.rb, s.rows, s.cols, s.M, s.x, s.ldx, s.yv, s.ldy);
}

inline void eval_ctx_kv_batch5(const CtxKvBatch5Plan &p) {
    const auto &s = p.spec();
    const int km = p.km();
    const int kd = p.kd();
    constexpr int NSG = HD_DEF / SG_SIZE; // 8

    for (int l = 0; l < NL; ++l) {
        const size_t lu = static_cast<size_t>(l);
        const float *kc = s.kc5 + lu * s.layer_stride_y;
        const float *vc = s.vc5 + lu * s.layer_stride_y;
        const float *kn = s.kn[lu];
        uint16_t *kr = s.k_ring[lu];
        uint16_t *vr = s.v_ring[lu];

        for (int t = 0; t < s.M; ++t) {
            const int pos = s.p0 + t;
            const size_t ring_row = static_cast<size_t>(pos & km) * static_cast<size_t>(kd);
            for (int hh = 0; hh < HKV_DEF; ++hh) {
                const size_t h_off = static_cast<size_t>(t) * static_cast<size_t>(s.ldy) + static_cast<size_t>(hh * HD_DEF);
                // Exact mirror of ops::wg_sum<128>(it, xv * xv, slm)
                std::array<float, NSG> sg_sums{};
                for (int sid = 0; sid < NSG; ++sid) {
                    std::array<float, SG_SIZE> lanes{};
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const float xv = kc[h_off + static_cast<size_t>(sid * SG_SIZE + ln)];
                        lanes[static_cast<size_t>(ln)] = xv * xv;
                    }
                    sg_sums[static_cast<size_t>(sid)] = df2inj::detail::host_sg_sum(lanes);
                }
                float ss = 0.0f;
                for (int sid = 0; sid < NSG; ++sid) ss += sg_sums[static_cast<size_t>(sid)];
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD_DEF) + s.eps);

                std::array<float, HD_DEF> xn{};
                for (int dd = 0; dd < HD_DEF; ++dd) {
                    xn[static_cast<size_t>(dd)] = kc[h_off + static_cast<size_t>(dd)] * inv * kn[static_cast<size_t>(dd)];
                }
                for (int dd = 0; dd < HD_DEF; ++dd) {
                    const int j = dd & (HD_DEF / 2 - 1);
                    const float fr = std::pow(s.theta, -2.0f * static_cast<float>(j) / static_cast<float>(HD_DEF)) *
                                     static_cast<float>(pos);
                    const float c = std::cos(fr);
                    const float sn = std::sin(fr);
                    const float a = xn[static_cast<size_t>(j)];
                    const float b = xn[static_cast<size_t>(j + HD_DEF / 2)];
                    const float ko = (dd < HD_DEF / 2) ? (a * c - b * sn) : (a * sn + b * c);
                    const size_t o = ring_row + static_cast<size_t>(hh * HD_DEF + dd);
                    kr[o] = detail::host_f32_to_f16_bits(ko);
                    vr[o] = detail::host_f32_to_f16_bits(vc[h_off + static_cast<size_t>(dd)]);
                }
            }
        }
    }
}

} // namespace host_ref

// ---- SYCL Device Kernels (ZERO C-arrays, ZERO private stack, ZERO spill, grf_size<128>, SG=16) ---------------

#ifndef INK_DF2IB_HOST_ONLY

// Shared exact #56A Q8PR2Il4K<M> sub-group body (0-ULP identical to df2inj::Q8PR2Il4K<M>).
template <int M>
[[gnu::always_inline]] inline void run_q8p_r2_il4_sg(const sycl::sub_group &sg, int r0, int lane,
                                                     const uint8_t *Wg, size_t rb, int rows, int cols,
                                                     const float *xg, int ldx, float *yg, int ldy) {
    if (r0 >= rows) return;
    const bool has1 = (r0 + 1 < rows);
    const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
    const uint8_t *row1 = has1 ? (Wg + static_cast<size_t>(r0 + 1) * rb) : nullptr;
    const size_t cols_sz = static_cast<size_t>(cols);
    const size_t ldx_sz = static_cast<size_t>(ldx);
    const size_t ldy_sz = static_cast<size_t>(ldy);
    const int nc = cols / df2inj::CHUNK_EL;

    df2inj::detail::RegVec<M> acc0{}, acc1{};
    for (int c = lane; c < nc; c += SG_SIZE) {
        const size_t c_sz = static_cast<size_t>(c);
        const df2inj::detail::RawQ8P r0_raw = df2inj::detail::load_q8p_raw(row0, cols_sz, c_sz);
        const df2inj::detail::RawQ8P r1_raw = has1 ? df2inj::detail::load_q8p_raw(row1, cols_sz, c_sz) : df2inj::detail::RawQ8P{};
        df2inj::detail::RegVec<M> s0{}, s1{};
        df2inj::detail::unroll<8>([&]<int Q>() {
            const auto o0 = df2inj::detail::decode_word4(r0_raw.template word<Q>(), r0_raw.d);
            const auto o1 = has1 ? df2inj::detail::decode_word4(r1_raw.template word<Q>(), r1_raw.d)
                                 : sycl::vec<float, 4>{0.0f, 0.0f, 0.0f, 0.0f};
            const size_t x_off = c_sz * 32u + static_cast<size_t>(Q) * 4u;
            df2inj::detail::unroll<M>([&]<int Im>() {
                const auto xv = df2inj::detail::load_aligned<sycl::vec<float, 4>, df2inj::X_ALIGN>(
                    xg + static_cast<size_t>(Im) * ldx_sz + x_off);
                s0.template at<Im>() = df2inj::detail::mac4(s0.template get<Im>(), o0, xv);
                if (has1) s1.template at<Im>() = df2inj::detail::mac4(s1.template get<Im>(), o1, xv);
            });
        });
        df2inj::detail::unroll<M>([&]<int Im>() {
            acc0.template at<Im>() += s0.template get<Im>();
            if (has1) acc1.template at<Im>() += s1.template get<Im>();
        });
    }
    df2inj::detail::unroll<M>([&]<int Im>() {
        const float v0 = ink::sg_sum(sg, acc0.template get<Im>());
        if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v0;
    });
    if (has1) {
        df2inj::detail::unroll<M>([&]<int Im>() {
            const float v1 = ink::sg_sum(sg, acc1.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = v1;
        });
    }
}

// Kernel 1: Full 5-layer batched K+V Q8_0P GEMV (10 matrices in 1 launch, flat scalar pointers -> 0 B priv / 0 B spill).
template <int M>
struct Q8PR2Il4KvBatch5K {
    static_assert(M >= df2inj::M_MIN && M <= M_BATCH_MAX, "Q8PR2Il4KvBatch5K: M in [1, 8]");
    const uint8_t *wk0, *wk1, *wk2, *wk3, *wk4;
    const uint8_t *wv0, *wv1, *wv2, *wv3, *wv4;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *kc5;
    float *vc5;
    int ldy;
    size_t layer_stride_y;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const int lkv = static_cast<int>(it.get_group(0)); // 0..9 (2*layer + is_v)
        const auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(1)) * sgw + static_cast<int>(sg.get_group_linear_id())) * 2;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());

        // Constant-index scalar switch (ZERO C-array -> 0 B private stack!)
        const uint8_t *Wg = nullptr;
        switch (lkv) {
        case 0: Wg = ink::gptr(wk0); break;
        case 1: Wg = ink::gptr(wv0); break;
        case 2: Wg = ink::gptr(wk1); break;
        case 3: Wg = ink::gptr(wv1); break;
        case 4: Wg = ink::gptr(wk2); break;
        case 5: Wg = ink::gptr(wv2); break;
        case 6: Wg = ink::gptr(wk3); break;
        case 7: Wg = ink::gptr(wv3); break;
        case 8: Wg = ink::gptr(wk4); break;
        default: Wg = ink::gptr(wv4); break;
        }
        const int layer = lkv >> 1;
        const bool is_v = (lkv & 1) != 0;
        float *yg = ink::gptr(is_v ? vc5 : kc5) + static_cast<size_t>(layer) * layer_stride_y;

        run_q8p_r2_il4_sg<M>(sg, r0, lane, Wg, rb, rows, cols, ink::gptr(x), ldx, yg, ldy);
    }
};

// Kernel 2: Paired-per-layer K+V Q8_0P GEMV (2 matrices in 1 launch, ZERO extra staging, 0 B priv / 0 B spill).
template <int M>
struct Q8PR2Il4KvPairK {
    static_assert(M >= M_BATCH_MIN && M <= M_BATCH_MAX, "Q8PR2Il4KvPairK: M in [4, 8]");
    const uint8_t *wk;
    const uint8_t *wv;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *yk;
    float *yv;
    int ldy;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const bool is_v = (it.get_group(0) != 0);
        const auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(1)) * sgw + static_cast<int>(sg.get_group_linear_id())) * 2;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *Wg = ink::gptr(is_v ? wv : wk);
        float *yg = ink::gptr(is_v ? yv : yk);
        run_q8p_r2_il4_sg<M>(sg, r0, lane, Wg, rb, rows, cols, ink::gptr(x), ldx, yg, ldy);
    }
};

// Kernel 3: Batched 5-layer CtxKvK<HKV, HD> (5 launches -> 1 launch, flat scalar pointers -> 0 B priv / 0 B spill).
// Uses nd_range<1>(NL * M * HKV * HD, HD) so it calls the EXACT ops::wg_sum<HD> used by df2_detail::CtxKvK<8, 128>!
template <int HKV = HKV_DEF, int HD = HD_DEF, typename RingT = uint16_t>
struct CtxKvBatch5K {
    static_assert(HKV == HKV_DEF && HD == HD_DEF, "CtxKvBatch5K: HKV=8, HD=128");
    static_assert(std::is_same_v<RingT, uint16_t> || std::is_same_v<RingT, sycl::half>,
                  "CtxKvBatch5K: RingT must be uint16_t or sycl::half");
    const float *kc5;
    const float *vc5;
    int ldy;
    size_t layer_stride_y;
    const float *kn0, *kn1, *kn2, *kn3, *kn4;
    RingT *kr0, *kr1, *kr2, *kr3, *kr4;
    RingT *vr0, *vr1, *vr2, *vr3, *vr4;
    int M;
    int p0;
    int km;
    int kd;
    float theta;
    float eps;
    sycl::local_accessor<float, 1> slm; // HD / SG + HD = 136 floats = 544 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int groups_per_layer = M * HKV;
        const int layer = g / groups_per_layer;
        const int gi = g % groups_per_layer;
        const int t = gi / HKV;
        const int hh = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));

        // Constant-index scalar switch (ZERO C-array -> 0 B private stack!)
        const float *kn = nullptr;
        RingT *K = nullptr;
        RingT *V = nullptr;
        switch (layer) {
        case 0: kn = kn0; K = kr0; V = vr0; break;
        case 1: kn = kn1; K = kr1; V = vr1; break;
        case 2: kn = kn2; K = kr2; V = vr2; break;
        case 3: kn = kn3; K = kr3; V = vr3; break;
        default: kn = kn4; K = kr4; V = vr4; break;
        }

        const size_t l_off = static_cast<size_t>(layer) * layer_stride_y;
        const size_t i = l_off + static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(hh * HD + dd);

        // Exact line-for-line match to df2_detail::head_norm_rope_df2<HD> (src/dflash2.hpp:88-103)
        const float xv = kc5[i];
        const float ss = ops::wg_sum<HD>(it, xv * xv, &slm[0]);
        const float xn = xv * (1.0f / sycl::sqrt(ss / static_cast<float>(HD) + eps)) * kn[dd];
        slm[HD / SG_SIZE + dd] = xn;
        sycl::group_barrier(it.get_group());
        const int j = dd & (HD / 2 - 1);
        const float fr =
            sycl::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(HD)) * static_cast<float>(p0 + t);
        const float c = sycl::cos(fr);
        const float sn = sycl::sin(fr);
        const float a = slm[HD / SG_SIZE + j];
        const float b = slm[HD / SG_SIZE + j + HD / 2];
        const float ko = (dd < HD / 2) ? (a * c - b * sn) : (a * sn + b * c);

        const size_t o =
            static_cast<size_t>((p0 + t) & km) * static_cast<size_t>(kd) + static_cast<size_t>(hh * HD + dd);
        if constexpr (std::is_same_v<RingT, sycl::half>) {
            K[o] = static_cast<sycl::half>(ko);
            V[o] = static_cast<sycl::half>(vc5[i]);
        } else {
            K[o] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(ko));
            V[o] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(vc5[i]));
        }
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

template <int M>
inline sycl::event launch_kv_batch5_m(sycl::queue &q, const KvBatch5Plan &p) {
    const auto &s = p.spec();
    if (s.M != M) throw std::invalid_argument("df2ib::launch_kv_batch5_m: plan M mismatch");
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(2 * NL), p.global_dim1()),
                              sycl::range<2>(1u, p.local_dim1())),
            Q8PR2Il4KvBatch5K<M>{s.wk[0], s.wk[1], s.wk[2], s.wk[3], s.wk[4],
                                 s.wv[0], s.wv[1], s.wv[2], s.wv[3], s.wv[4],
                                 s.rb, s.rows, s.cols, s.x, s.ldx, s.kc5, s.vc5, s.ldy, s.layer_stride_y, s.sgw});
    });
}

inline sycl::event launch_kv_batch5(sycl::queue &q, const KvBatch5Plan &p) {
    switch (p.spec().M) {
    case 4: return launch_kv_batch5_m<4>(q, p);
    case 5: return launch_kv_batch5_m<5>(q, p);
    case 6: return launch_kv_batch5_m<6>(q, p);
    case 7: return launch_kv_batch5_m<7>(q, p);
    case 8: return launch_kv_batch5_m<8>(q, p);
    default: throw std::invalid_argument("df2ib::launch_kv_batch5: M must be in [4, 8]");
    }
}

// Win #61C-1: M in [1, 8] launcher for deferred accepted-prefix KV5 injection (0 B priv/spill).
inline sycl::event launch_kv_batch5_m18(sycl::queue &q, const KvBatch5Plan &p) {
    switch (p.spec().M) {
    case 1: return launch_kv_batch5_m<1>(q, p);
    case 2: return launch_kv_batch5_m<2>(q, p);
    case 3: return launch_kv_batch5_m<3>(q, p);
    case 4: return launch_kv_batch5_m<4>(q, p);
    case 5: return launch_kv_batch5_m<5>(q, p);
    case 6: return launch_kv_batch5_m<6>(q, p);
    case 7: return launch_kv_batch5_m<7>(q, p);
    case 8: return launch_kv_batch5_m<8>(q, p);
    default: throw std::invalid_argument("df2ib::launch_kv_batch5_m18: M must be in [1, 8]");
    }
}

template <int M>
inline sycl::event launch_kv_pair_m(sycl::queue &q, const KvPairPlan &p) {
    const auto &s = p.spec();
    if (s.M != M) throw std::invalid_argument("df2ib::launch_kv_pair_m: plan M mismatch");
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(2u, p.global_dim1()), sycl::range<2>(1u, p.local_dim1())),
            Q8PR2Il4KvPairK<M>{s.wk, s.wv, s.rb, s.rows, s.cols, s.x, s.ldx, s.yk, s.yv, s.ldy, s.sgw});
    });
}

template <class = void>
inline sycl::event launch_kv_pair(sycl::queue &q, const KvPairPlan &p) {
    switch (p.spec().M) {
    case 4: return launch_kv_pair_m<4>(q, p);
    case 5: return launch_kv_pair_m<5>(q, p);
    case 6: return launch_kv_pair_m<6>(q, p);
    case 7: return launch_kv_pair_m<7>(q, p);
    case 8: return launch_kv_pair_m<8>(q, p);
    default: throw std::invalid_argument("df2ib::launch_kv_pair: M must be in [4, 8]");
    }
}

inline sycl::event launch_ctx_kv_batch5(sycl::queue &q, const CtxKvBatch5Plan &p) {
    if (p.uses_half())
        throw std::invalid_argument("df2ib::launch_ctx_kv_batch5: use launch_ctx_kv_batch5_half for sycl::half rings");
    const auto &s = p.spec();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(HD_DEF / SG_SIZE + HD_DEF), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi())),
            CtxKvBatch5K<HKV_DEF, HD_DEF, uint16_t>{s.kc5, s.vc5, s.ldy, s.layer_stride_y,
                                                    s.kn[0], s.kn[1], s.kn[2], s.kn[3], s.kn[4],
                                                    s.k_ring[0], s.k_ring[1], s.k_ring[2], s.k_ring[3], s.k_ring[4],
                                                    s.v_ring[0], s.v_ring[1], s.v_ring[2], s.v_ring[3], s.v_ring[4],
                                                    s.M, s.p0, p.km(), p.kd(), s.theta, s.eps, slm});
    });
}

inline sycl::event launch_ctx_kv_batch5_half(sycl::queue &q, const CtxKvBatch5Plan &p) {
    if (!p.uses_half())
        throw std::invalid_argument("df2ib::launch_ctx_kv_batch5_half: plan must specify k_ring_h/v_ring_h");
    const auto &s = p.spec();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(HD_DEF / SG_SIZE + HD_DEF), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi())),
            CtxKvBatch5K<HKV_DEF, HD_DEF, sycl::half>{s.kc5, s.vc5, s.ldy, s.layer_stride_y,
                                                      s.kn[0], s.kn[1], s.kn[2], s.kn[3], s.kn[4],
                                                      s.k_ring_h[0], s.k_ring_h[1], s.k_ring_h[2], s.k_ring_h[3], s.k_ring_h[4],
                                                      s.v_ring_h[0], s.v_ring_h[1], s.v_ring_h[2], s.v_ring_h[3], s.v_ring_h[4],
                                                      s.M, s.p0, p.km(), p.kd(), s.theta, s.eps, slm});
    });
}

#endif // INK_DF2IB_HOST_ONLY

} // namespace ink::df2ib
