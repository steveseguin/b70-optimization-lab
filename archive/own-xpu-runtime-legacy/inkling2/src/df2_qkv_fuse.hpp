// df2_qkv_fuse.hpp: Mega-Win #58B — Fused DFlash2 Q+K+V Row-Dispatched FP16-DPAS Q8_0 Projection
// (DspFfnQkvRegK<8>, KS=8, 0 B private, 0 B spill, 128 GRFs, 4,096 B SLM, 1 local-space barrier).
//
// Problem solved:
//   In every DFlash2 draft layer (src/dflash2.hpp:2002-2004), df2_q (N=4096, 256 WGs), df2_k (N=1024, 64 WGs),
//   and df2_v (N=1024, 64 WGs) each launch dspreg::DspFfnRegK<8> over the exact same 36,864 B FP16 input `xh16`
//   (15 separate launches across 5 layers).
//
// Design:
//   - Single 384-WG ((Nq + Nk + Nv) / 16) launch per layer: each WG uniformly selects {W, Y, N, tile_idx}
//     via flat scalar/pointer kernel arguments (Wq, Wk, Wv, Yq, Yk, Yv — ZERO C-arrays, ZERO [&] lambdas).
//   - Reuses dspreg's exact 544 B/tile Q8_0 repacked format, overlapped subgroup block loads, two native Xe2
//     SG16 FP16 DPAS steps per tile, and exact ascending 8-part FP32 SLM reduction from +0.0f -> 100% 0-ULP
//     bit-exact to 3 separate dspreg::DspFfnRegK<8> launches in BOTH FMA and -DINK_NO_FMA.
//
// Define INK_DF2QKV_HOST_ONLY before including to use QkvPlan validation and host_ref::eval without SYCL.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(INK_DF2QKV_HOST_ONLY) && !defined(INK_DSPREG_HOST_ONLY)
#define INK_DSPREG_HOST_ONLY 1
#define INK_DF2QKV_SET_DSPREG_HOST_ONLY 1
#endif
#include "dspark_ffn_reg.hpp"
#ifdef INK_DF2QKV_SET_DSPREG_HOST_ONLY
#undef INK_DSPREG_HOST_ONLY
#undef INK_DF2QKV_SET_DSPREG_HOST_ONLY
#endif

namespace ink::df2qkv {

inline constexpr int KS_FIXED = 8;
inline constexpr int SLOTS = dspreg::SLOTS;                     // 8
inline constexpr int SG_SIZE = dspreg::SG_SIZE;                 // 16
inline constexpr int WG_SG = dspreg::WG_SG;                     // 8
inline constexpr int WG_ITEMS = dspreg::WG_ITEMS;               // 128
inline constexpr int TILE_ROWS = dspreg::TILE_ROWS;             // 16
inline constexpr int TILE_K = dspreg::TILE_K;                   // 32
inline constexpr int TILE_BYTES = dspreg::TILE_BYTES;           // 544
inline constexpr int SLM_RED_FLOATS = dspreg::SLM_RED_FLOATS;   // 1024 (4,096 B)
inline constexpr size_t SLM_RED_BYTES = dspreg::SLM_RED_BYTES;  // 4,096 B
inline constexpr int GRF_SIZE = dspreg::GRF_SIZE;               // 128
inline constexpr size_t ALIGN_W = dspreg::ALIGN_W;              // 32
inline constexpr size_t ALIGN_X = dspreg::ALIGN_X;              // 16
inline constexpr size_t ALIGN_Y = dspreg::ALIGN_Y;              // 4

// Default DFlash2 production Q/K/V dimensions
inline constexpr int DF2_NQ = 4096;
inline constexpr int DF2_NK = 1024;
inline constexpr int DF2_NV = 1024;
inline constexpr int DF2_K = 2304;

namespace detail {

inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

} // namespace detail

// ---- Immutable Fail-Closed QkvPlan::make -----------------------------------------------------------------------

struct QkvSpec {
    int Nq = 0;                     // Q output rows: > 0, multiple of 16
    int Nk = 0;                     // K output rows: > 0, multiple of 16
    int Nv = 0;                     // V output rows: > 0, multiple of 16
    int K = 0;                      // shared input cols: > 0, multiple of 32, (K / 32) divisible by 8

    const uint8_t *Wq = nullptr;    // repacked 544 B/tile Q8_0 weights (32 B aligned)
    size_t wq_bytes = 0;            // explicit capacity in bytes
    const uint8_t *Wk = nullptr;
    size_t wk_bytes = 0;
    const uint8_t *Wv = nullptr;
    size_t wv_bytes = 0;

    const uint16_t *X = nullptr;    // shared FP16 input [8][K] row-major (16 B aligned)
    size_t x_elems = 0;             // explicit capacity in uint16_t / sycl::half elements

    float *Yq = nullptr;            // FP32 output [8][Nq] row-major (4 B aligned)
    size_t yq_elems = 0;            // explicit capacity in float elements
    float *Yk = nullptr;            // FP32 output [8][Nk]
    size_t yk_elems = 0;
    float *Yv = nullptr;            // FP32 output [8][Nv]
    size_t yv_elems = 0;
};

class QkvPlan {
  public:
    QkvPlan() = delete;
    QkvPlan(const QkvPlan &) = default;
    QkvPlan(QkvPlan &&) = default;
    QkvPlan &operator=(const QkvPlan &) = delete;
    QkvPlan &operator=(QkvPlan &&) = delete;

    static bool validate(const QkvSpec &s, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (s.Nq <= 0 || (s.Nq % TILE_ROWS) != 0) return fail("Nq must be a positive multiple of 16");
        if (s.Nk <= 0 || (s.Nk % TILE_ROWS) != 0) return fail("Nk must be a positive multiple of 16");
        if (s.Nv <= 0 || (s.Nv % TILE_ROWS) != 0) return fail("Nv must be a positive multiple of 16");
        if (s.K <= 0 || (s.K % TILE_K) != 0) return fail("K must be a positive multiple of 32");
        const int KB = s.K / TILE_K;
        if ((KB % KS_FIXED) != 0) return fail("K / 32 must be divisible by KS=8");

        const size_t wgs_q = static_cast<size_t>(s.Nq / TILE_ROWS);
        const size_t wgs_k = static_cast<size_t>(s.Nk / TILE_ROWS);
        const size_t wgs_v = static_cast<size_t>(s.Nv / TILE_ROWS);
        size_t wgs_qk = 0u, nwg = 0u, total_wi = 0u;
        if (!detail::add_ok(wgs_q, wgs_k, wgs_qk) ||
            !detail::add_ok(wgs_qk, wgs_v, nwg) ||
            nwg > static_cast<size_t>(INT_MAX) ||
            !dspreg::detail::mul_ok(nwg, static_cast<size_t>(WG_ITEMS), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-groups / work-items overflow INT_MAX");
        }

        if (!s.Wq || !s.Wk || !s.Wv || !s.X || !s.Yq || !s.Yk || !s.Yv) return fail("required pointer is null");
        if (!dspreg::detail::aligned_ok(s.Wq, ALIGN_W) ||
            !dspreg::detail::aligned_ok(s.Wk, ALIGN_W) ||
            !dspreg::detail::aligned_ok(s.Wv, ALIGN_W)) {
            return fail("Wq/Wk/Wv must be 32-byte aligned");
        }
        if (!dspreg::detail::aligned_ok(s.X, ALIGN_X)) return fail("X must be 16-byte aligned");
        if (!dspreg::detail::aligned_ok(s.Yq, ALIGN_Y) ||
            !dspreg::detail::aligned_ok(s.Yk, ALIGN_Y) ||
            !dspreg::detail::aligned_ok(s.Yv, ALIGN_Y)) {
            return fail("Yq/Yk/Yv must be 4-byte aligned");
        }

        size_t wq_need = 0u, wk_need = 0u, wv_need = 0u;
        if (!dspreg::detail::tile_bytes_checked(s.Nq, s.K, wq_need) ||
            !dspreg::detail::tile_bytes_checked(s.Nk, s.K, wk_need) ||
            !dspreg::detail::tile_bytes_checked(s.Nv, s.K, wv_need)) {
            return fail("W byte size overflow");
        }
        if (s.wq_bytes < wq_need || s.wk_bytes < wk_need || s.wv_bytes < wv_need) {
            return fail("W capacity smaller than (N/16)*(K/32)*544");
        }

        size_t x_need_el = 0u, x_need_b = 0u, x_cap_b = 0u;
        if (!dspreg::detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(s.K), x_need_el) ||
            !dspreg::detail::mul_ok(x_need_el, sizeof(uint16_t), x_need_b) ||
            !dspreg::detail::mul_ok(s.x_elems, sizeof(uint16_t), x_cap_b)) {
            return fail("X byte size overflow");
        }
        if (s.x_elems < x_need_el) return fail("x_elems smaller than 8 * K");

        size_t yq_need_el = 0u, yk_need_el = 0u, yv_need_el = 0u;
        size_t yq_need_b = 0u, yk_need_b = 0u, yv_need_b = 0u;
        size_t yq_cap_b = 0u, yk_cap_b = 0u, yv_cap_b = 0u;
        if (!dspreg::detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(s.Nq), yq_need_el) ||
            !dspreg::detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(s.Nk), yk_need_el) ||
            !dspreg::detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(s.Nv), yv_need_el) ||
            !dspreg::detail::mul_ok(yq_need_el, sizeof(float), yq_need_b) ||
            !dspreg::detail::mul_ok(yk_need_el, sizeof(float), yk_need_b) ||
            !dspreg::detail::mul_ok(yv_need_el, sizeof(float), yv_need_b) ||
            !dspreg::detail::mul_ok(s.yq_elems, sizeof(float), yq_cap_b) ||
            !dspreg::detail::mul_ok(s.yk_elems, sizeof(float), yk_cap_b) ||
            !dspreg::detail::mul_ok(s.yv_elems, sizeof(float), yv_cap_b)) {
            return fail("Y byte size overflow");
        }
        if (s.yq_elems < yq_need_el || s.yk_elems < yk_need_el || s.yv_elems < yv_need_el) {
            return fail("Y capacity smaller than 8 * N");
        }

        if (!dspreg::detail::range_ok(s.Wq, s.wq_bytes) ||
            !dspreg::detail::range_ok(s.Wk, s.wk_bytes) ||
            !dspreg::detail::range_ok(s.Wv, s.wv_bytes) ||
            !dspreg::detail::range_ok(s.X, x_cap_b) ||
            !dspreg::detail::range_ok(s.Yq, yq_cap_b) ||
            !dspreg::detail::range_ok(s.Yk, yk_cap_b) ||
            !dspreg::detail::range_ok(s.Yv, yv_cap_b)) {
            return fail("buffer capacity span overflows address space");
        }

        // Strict pairwise non-overlap of outputs Yq/Yk/Yv against each other and against all inputs X/Wq/Wk/Wv.
        if (dspreg::detail::ranges_overlap(s.Yq, yq_need_b, s.Yk, yk_need_b) ||
            dspreg::detail::ranges_overlap(s.Yq, yq_need_b, s.Yv, yv_need_b) ||
            dspreg::detail::ranges_overlap(s.Yk, yk_need_b, s.Yv, yv_need_b)) {
            return fail("output buffers Yq/Yk/Yv overlap");
        }
        const void *outs[3] = {s.Yq, s.Yk, s.Yv};
        const size_t out_b[3] = {yq_need_b, yk_need_b, yv_need_b};
        const void *ins[4] = {s.X, s.Wq, s.Wk, s.Wv};
        const size_t in_b[4] = {x_need_b, wq_need, wk_need, wv_need};
        for (int o = 0; o < 3; ++o) {
            for (int i = 0; i < 4; ++i) {
                if (dspreg::detail::ranges_overlap(outs[o], out_b[o], ins[i], in_b[i])) {
                    return fail("output buffer overlaps input buffer");
                }
            }
        }
        return true;
    }

    static QkvPlan make(const QkvSpec &s) {
        const char *why = nullptr;
        if (!validate(s, &why)) {
            throw std::invalid_argument(std::string("ink::df2qkv::QkvPlan::make: ") + (why ? why : "invalid spec"));
        }
        return QkvPlan(s);
    }

    const QkvSpec &spec() const noexcept { return s_; }
    int Nq() const noexcept { return s_.Nq; }
    int Nk() const noexcept { return s_.Nk; }
    int Nv() const noexcept { return s_.Nv; }
    int K() const noexcept { return s_.K; }
    int kb() const noexcept { return s_.K / TILE_K; }
    int kbs() const noexcept { return (s_.K / TILE_K) / KS_FIXED; }
    int wgs_q() const noexcept { return s_.Nq / TILE_ROWS; }
    int wgs_k() const noexcept { return s_.Nk / TILE_ROWS; }
    int wgs_v() const noexcept { return s_.Nv / TILE_ROWS; }
    int nwg() const noexcept { return wgs_q() + wgs_k() + wgs_v(); }
    size_t global_wi() const noexcept { return static_cast<size_t>(nwg()) * static_cast<size_t>(WG_ITEMS); }

  private:
    explicit QkvPlan(const QkvSpec &s) noexcept : s_(s) {}
    QkvSpec s_;
};

static_assert(!std::is_default_constructible_v<QkvPlan>, "QkvPlan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<QkvPlan>, "QkvPlan must be immutable");
static_assert(!std::is_move_assignable_v<QkvPlan>, "QkvPlan must be immutable");

// ---- Pure-Host Reference (exact mirror of 3 x dspreg::DspFfnRegK<8>) -------------------------------------------

namespace host_ref {

inline void eval(const QkvPlan &p) {
    const QkvSpec &s = p.spec();
    const size_t x_need = static_cast<size_t>(SLOTS) * static_cast<size_t>(s.K);
    const dspreg::Plan pq = dspreg::Plan::make(dspreg::PlanInput{
        s.Nq, s.K, KS_FIXED, s.Wq, dspreg::repack_q8_bytes(s.Nq, s.K),
        s.X, x_need, s.Yq, static_cast<size_t>(SLOTS) * static_cast<size_t>(s.Nq)});
    const dspreg::Plan pk = dspreg::Plan::make(dspreg::PlanInput{
        s.Nk, s.K, KS_FIXED, s.Wk, dspreg::repack_q8_bytes(s.Nk, s.K),
        s.X, x_need, s.Yk, static_cast<size_t>(SLOTS) * static_cast<size_t>(s.Nk)});
    const dspreg::Plan pv = dspreg::Plan::make(dspreg::PlanInput{
        s.Nv, s.K, KS_FIXED, s.Wv, dspreg::repack_q8_bytes(s.Nv, s.K),
        s.X, x_need, s.Yv, static_cast<size_t>(SLOTS) * static_cast<size_t>(s.Nv)});
    dspreg::run_host(pq);
    dspreg::run_host(pk);
    dspreg::run_host(pv);
}

} // namespace host_ref

// ---- Device Kernel (0 B private, 0 B spill, 128 GRFs, 4,096 B SLM, 1 local-space barrier) ----------------------

#ifndef INK_DF2QKV_HOST_ONLY

template <int KS = KS_FIXED>
struct DspFfnQkvRegK {
    static_assert(KS == KS_FIXED, "ink::df2qkv::DspFfnQkvRegK: KS must be 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = WG_SG;
    static constexpr int NTW = NSG / KS; // 1 tile per WG
    static constexpr int GRF = GRF_SIZE;

    // Flat scalar/pointer fields (ZERO C-arrays, ZERO [&] lambdas)
    const uint8_t *Wq;
    const uint8_t *Wk;
    const uint8_t *Wv;
    const uint16_t *X;
    float *Yq;
    float *Yk;
    float *Yv;
    int Nq;
    int Nk;
    int Nv;
    int wgs_q;
    int wgs_k;
    int K;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int ks = sgi; // KS == 8 == NSG, NTW == 1

        // Work-group-uniform dispatch across Q, K, and V projections.
        const bool is_q = (wg < wgs_q);
        const bool is_k = (!is_q) && (wg < wgs_q + wgs_k);
        const uint8_t *W = is_q ? Wq : (is_k ? Wk : Wv);
        float *Y = is_q ? Yq : (is_k ? Yk : Yv);
        const int N = is_q ? Nq : (is_k ? Nk : Nv);
        const int nt = is_q ? wg : (is_k ? (wg - wgs_q) : (wg - wgs_q - wgs_k));

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        const int b0 = ks * kbs;
        const uint8_t *wt = W + dspreg::tile_byte_offset(nt, KB, b0);

        dspreg::detail::Uint8 cur_q = dspreg::detail::load_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(dspreg::detail::load_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(TILE_BYTES);

            const dspreg::detail::Uint8 nxt_q = dspreg::detail::load_tile_codes(nx);
            const uint16_t nxt_d_bits = dspreg::detail::load_tile_scale_bits(nx);

            const int kc = TILE_K * (b0 + b);
            dspreg::detail::Short8 a0, a1;
            dspreg::detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

            const dspreg::detail::Int8 b_step0 =
                dspreg::detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a0, b_step0, acc);

            const dspreg::detail::Int8 b_step1 =
                dspreg::detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a1, b_step1, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

        // Publish each sub-group's 8 x 16 FP32 partial into the 4,096-byte SLM reduction buffer.
#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        // Single converged work-group local-space barrier.
        it.barrier(sycl::access::fence_space::local_space);

        // Exact incumbent ascending 8-part fold from +0.0f and coalesced global store (NTW=1 => 1 element per WI).
        float v = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            v = v + red[k2 * 128 + li];
        }
        Y[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] = v;
    }
};

// Convenience builder for SYCL callers holding sycl::half* inputs.
inline QkvSpec make_qkv_spec(int Nq, int Nk, int Nv, int K,
                             const uint8_t *Wq, size_t wq_bytes,
                             const uint8_t *Wk, size_t wk_bytes,
                             const uint8_t *Wv, size_t wv_bytes,
                             const sycl::half *X, size_t x_elems,
                             float *Yq, size_t yq_elems,
                             float *Yk, size_t yk_elems,
                             float *Yv, size_t yv_elems) noexcept {
    return QkvSpec{Nq, Nk, Nv, K, Wq, wq_bytes, Wk, wk_bytes, Wv, wv_bytes,
                   reinterpret_cast<const uint16_t *>(X), x_elems, Yq, yq_elems, Yk, yk_elems, Yv, yv_elems};
}

inline sycl::event launch(sycl::queue &q, const QkvPlan &p, const sycl::event *dep = nullptr) {
    const QkvSpec &s = p.spec();
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> red(SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(WG_ITEMS)),
            DspFfnQkvRegK<KS_FIXED>{s.Wq, s.Wk, s.Wv, s.X, s.Yq, s.Yk, s.Yv,
                                    s.Nq, s.Nk, s.Nv, p.wgs_q(), p.wgs_k(), s.K, p.kb(), p.kbs(), red});
    });
}

#endif // INK_DF2QKV_HOST_ONLY

} // namespace ink::df2qkv
