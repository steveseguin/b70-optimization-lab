#pragma once
// router_m1_prob_fuse.hpp: Win 62C-4 M=1 Parallel Router Sigmoid+Bias Fusion (ink::rm1p).
//
// Splits M=1 Plain decode routing into two zero-atomic, 0-ULP bit-exact kernels using existing
// rprob/rscore scratch buffers (0 B extra VRAM, respecting DNR row 81 — NO atomic completion counter):
//
//   1. RouterM1ProbK<XL, WRITE_LOGITS>:
//      - 32 WGs x 4 SGs = 128 SGs (grf_size<128>, reqd_sub_group_size(16), 0 B priv, 0 B spill).
//      - Reproduces gemv1_rows<pl::F32H, 1, XL> bit-for-bit (c = lane; c += 16; 32-elem inner order;
//        same sg_sum XOR butterfly) using 16-byte aligned vector loads (__builtin_assume_aligned).
//      - Supports BOTH XL=true (lane-order fxl1, default Plain M=1 path) and XL=false (plain fx).
//      - Lane 0 of each of the 128 parallel SGs evaluates:
//            p = 1.0f / (1.0f + sycl::exp(-v))
//            score = bias ? (p + bias[r]) : p
//        and writes rprob[r] and rscore[r] (plus optional rlog[r] when WRITE_LOGITS=true).
//
//   2. RouteM1PreProbK:
//      - 1 WG x 1 SG16 (grf_size<128>, reqd_sub_group_size(16), 0 B priv, 0 B spill).
//      - Reads precomputed rprob[e] and rscore[e] (ZERO sycl::exp(), ZERO bias loads/adds) and feeds
//        them directly into ro::LaneQ build/sort8/pop/wsum/wnorm (exact bit-for-bit match to
//        ro::moe_route_opt and ops::moe_route_sg across ALL inputs including NaN/Inf/-0/subnormals/ties).
//
// Numerics: 0-ULP bit-identical to Gemv1R<pl::F32H, 1, XL> + ro::moe_route_opt in BOTH FMA and -DINK_NO_FMA.

#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cert_layout.hpp"
#include "xlane.hpp"

#ifdef INK_RM1P_HOST_ONLY
#ifndef INK_ROUTE_OPT_HOST_ONLY
#define INK_RM1P_OWNED_RO_HOST_ONLY
#define INK_ROUTE_OPT_HOST_ONLY
#endif
#include "moe_route_opt.hpp"
#ifdef INK_RM1P_OWNED_RO_HOST_ONLY
#undef INK_ROUTE_OPT_HOST_ONLY
#undef INK_RM1P_OWNED_RO_HOST_ONLY
#endif
#else
#include "ops.hpp"
#include "moe_route_opt.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::rm1p {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF_SIZE = 128;
inline constexpr int SGW = 4;            // 4 SGs/WG -> 32 WGs x 4 SGs = 128 SGs for rows=128
inline constexpr int NE = ro::NE;        // 128 experts
inline constexpr int NU = ro::NU;        // 8 picks
inline constexpr int MAX_ROWS = 512;
inline constexpr int MAX_COLS = 8192;
inline constexpr int COLS_ALIGN = 32;    // K_F32H chunk = 32 elements = 64 bytes (16B aligned)

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a == 0u); }

template <class T, size_t ALIGN = alignof(T)>
[[gnu::always_inline]] inline T load_aligned(const void *p) noexcept {
    T v{};
    std::memcpy(&v, __builtin_assume_aligned(p, ALIGN), sizeof(v));
    return v;
}

struct ByteRange {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
};

inline bool make_range(const void *p, size_t bytes, ByteRange &out) noexcept {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (bytes > UINTPTR_MAX - a) return false;
    out = ByteRange{a, a + bytes};
    return true;
}

inline bool ranges_overlap(const ByteRange &a, const ByteRange &b) noexcept {
    return a.lo < b.hi && b.lo < a.hi;
}

[[noreturn]] inline void refuse(const char *ctx, const char *what) {
    throw std::invalid_argument(std::string("ink::rm1p::") + ctx + ": " + what);
}

} // namespace detail

// ============================================================================================================
// Fail-Closed Immutable Plans
// ============================================================================================================

struct RouterM1ProbSpec {
    const uint8_t *w = nullptr;      // K_F32H packed weights [rows][cols]
    size_t w_bytes = 0;
    const float *x = nullptr;        // FP32 activations (lane-order fxl1 when xl=true, plain fx when xl=false)
    size_t x_floats = 0;
    const float *bias = nullptr;     // optional FP32 router bias [rows]
    size_t bias_floats = 0;
    float *rprob = nullptr;          // required FP32 sigmoid probabilities [rows]
    size_t rprob_floats = 0;
    float *rscore = nullptr;         // required FP32 selection scores [rows]
    size_t rscore_floats = 0;
    float *rlog = nullptr;           // optional FP32 raw logits [rows] (for debug/fallback)
    size_t rlog_floats = 0;
    int rows = NE;                   // canonical 128
    int cols = 0;                    // canonical 2304 (multiple of 32)
    bool xl = true;                  // true = lane-order x (fxl1), false = plain x (fx)
};

class RouterM1ProbPlan {
  public:
    RouterM1ProbPlan() = delete;
    RouterM1ProbPlan(const RouterM1ProbPlan &) = default;
    RouterM1ProbPlan(RouterM1ProbPlan &&) = default;
    RouterM1ProbPlan &operator=(const RouterM1ProbPlan &) = delete;
    RouterM1ProbPlan &operator=(RouterM1ProbPlan &&) = delete;

    static RouterM1ProbPlan make(const RouterM1ProbSpec &s) {
        using namespace detail;
        constexpr const char *CTX = "RouterM1ProbPlan";
        if (s.rows <= 0 || s.rows > MAX_ROWS) refuse(CTX, "rows out of [1, 512]");
        if (s.cols <= 0 || s.cols > MAX_COLS || (s.cols % COLS_ALIGN) != 0)
            refuse(CTX, "cols must be in 32..8192 and multiple of 32");

        if (!aligned(s.w, 16u)) refuse(CTX, "W must be 16-byte aligned");
        if (!aligned(s.x, 16u)) refuse(CTX, "x must be 16-byte aligned");
        if (s.bias && !aligned(s.bias, 4u)) refuse(CTX, "bias must be 4-byte aligned");
        if (!aligned(s.rprob, 4u)) refuse(CTX, "rprob must be 4-byte aligned");
        if (!aligned(s.rscore, 4u)) refuse(CTX, "rscore must be 4-byte aligned");
        if (s.rlog && !aligned(s.rlog, 4u)) refuse(CTX, "rlog must be 4-byte aligned");

        size_t w_elems = 0, w_need = 0;
        if (!mul_ok(static_cast<size_t>(s.rows), static_cast<size_t>(s.cols), w_elems) ||
            !mul_ok(w_elems, 2u, w_need))
            refuse(CTX, "W size overflow");
        if (s.w_bytes < w_need) refuse(CTX, "W capacity too small");

        const size_t x_need = s.xl ? xlane_floats(s.cols) : static_cast<size_t>(s.cols);
        size_t x_bytes = 0;
        if (!mul_ok(x_need, sizeof(float), x_bytes)) refuse(CTX, "x size overflow");
        if (s.x_floats < x_need) refuse(CTX, "x capacity too small");

        size_t b_bytes = 0;
        if (s.bias) {
            if (s.bias_floats < static_cast<size_t>(s.rows)) refuse(CTX, "bias capacity too small");
            if (!mul_ok(static_cast<size_t>(s.rows), sizeof(float), b_bytes)) refuse(CTX, "bias size overflow");
        }

        const size_t y_need = static_cast<size_t>(s.rows);
        size_t y_bytes = 0;
        if (!mul_ok(y_need, sizeof(float), y_bytes)) refuse(CTX, "output size overflow");
        if (s.rprob_floats < y_need) refuse(CTX, "rprob capacity too small");
        if (s.rscore_floats < y_need) refuse(CTX, "rscore capacity too small");
        if (s.rlog && s.rlog_floats < y_need) refuse(CTX, "rlog capacity too small");

        ByteRange rw{}, rx{}, rb{}, rp{}, rs{}, rl{};
        if (!make_range(s.w, w_need, rw) || !make_range(s.x, x_bytes, rx) ||
            !make_range(s.rprob, y_bytes, rp) || !make_range(s.rscore, y_bytes, rs))
            refuse(CTX, "pointer range overflow");
        if (s.bias && !make_range(s.bias, b_bytes, rb)) refuse(CTX, "bias range overflow");
        if (s.rlog && !make_range(s.rlog, y_bytes, rl)) refuse(CTX, "rlog range overflow");

        auto check_out = [&](const ByteRange &o) {
            if (ranges_overlap(o, rw) || ranges_overlap(o, rx) || (s.bias && ranges_overlap(o, rb)))
                refuse(CTX, "output overlaps input");
        };
        check_out(rp);
        check_out(rs);
        if (ranges_overlap(rp, rs)) refuse(CTX, "rprob overlaps rscore");
        if (s.rlog) {
            check_out(rl);
            if (ranges_overlap(rl, rp) || ranges_overlap(rl, rs)) refuse(CTX, "rlog overlaps rprob/rscore");
        }

        return RouterM1ProbPlan(s);
    }

    const uint8_t *w() const noexcept { return s_.w; }
    const float *x() const noexcept { return s_.x; }
    const float *bias() const noexcept { return s_.bias; }
    float *rprob() const noexcept { return s_.rprob; }
    float *rscore() const noexcept { return s_.rscore; }
    float *rlog() const noexcept { return s_.rlog; }
    int rows() const noexcept { return s_.rows; }
    int cols() const noexcept { return s_.cols; }
    bool xl() const noexcept { return s_.xl; }
    size_t row_bytes() const noexcept { return static_cast<size_t>(s_.cols) * 2u; }
    size_t nwg() const noexcept { return (static_cast<size_t>(s_.rows) + static_cast<size_t>(SGW) - 1u) / static_cast<size_t>(SGW); }
    size_t local_size() const noexcept { return static_cast<size_t>(SGW) * static_cast<size_t>(SG_SIZE); }
    size_t global_size() const noexcept { return nwg() * local_size(); }

  private:
    explicit RouterM1ProbPlan(const RouterM1ProbSpec &s) noexcept : s_(s) {}
    RouterM1ProbSpec s_;
};

static_assert(!std::is_default_constructible_v<RouterM1ProbPlan> &&
              !std::is_copy_assignable_v<RouterM1ProbPlan> &&
              !std::is_move_assignable_v<RouterM1ProbPlan>,
              "RouterM1ProbPlan must be immutable");

struct RouteM1PreProbSpec {
    const float *rprob = nullptr;    // FP32 sigmoid probabilities [128]
    size_t rprob_floats = 0;
    const float *rscore = nullptr;   // FP32 selection scores [128]
    size_t rscore_floats = 0;
    int ne = NE;                     // must be 128
    int nu = NU;                     // must be 8
    float wscale = 1.0f;
    int32_t *ids = nullptr;          // FP32 expert ids [8]
    size_t ids_words = 0;
    float *wts = nullptr;            // FP32 normalized weights [8]
    size_t wts_words = 0;
};

class RouteM1PreProbPlan {
  public:
    RouteM1PreProbPlan() = delete;
    RouteM1PreProbPlan(const RouteM1PreProbPlan &) = default;
    RouteM1PreProbPlan(RouteM1PreProbPlan &&) = default;
    RouteM1PreProbPlan &operator=(const RouteM1PreProbPlan &) = delete;
    RouteM1PreProbPlan &operator=(RouteM1PreProbPlan &&) = delete;

    static RouteM1PreProbPlan make(const RouteM1PreProbSpec &s) {
        using namespace detail;
        constexpr const char *CTX = "RouteM1PreProbPlan";
        if (s.ne != NE || s.nu != NU) refuse(CTX, "requires ne=128, nu=8");
        if (!aligned(s.rprob, 4u) || !aligned(s.rscore, 4u)) refuse(CTX, "rprob/rscore null or misaligned");
        if (!aligned(s.ids, 4u) || !aligned(s.wts, 4u)) refuse(CTX, "ids/wts null or misaligned");
        if (s.rprob_floats < static_cast<size_t>(NE) || s.rscore_floats < static_cast<size_t>(NE))
            refuse(CTX, "rprob/rscore capacity < 128");
        if (s.ids_words < static_cast<size_t>(NU) || s.wts_words < static_cast<size_t>(NU))
            refuse(CTX, "ids/wts capacity < 8");

        ByteRange rp{}, rs{}, ri{}, rw{};
        if (!make_range(s.rprob, static_cast<size_t>(NE) * sizeof(float), rp) ||
            !make_range(s.rscore, static_cast<size_t>(NE) * sizeof(float), rs) ||
            !make_range(s.ids, static_cast<size_t>(NU) * sizeof(int32_t), ri) ||
            !make_range(s.wts, static_cast<size_t>(NU) * sizeof(float), rw))
            refuse(CTX, "pointer range overflow");
        if (ranges_overlap(ri, rp) || ranges_overlap(ri, rs) ||
            ranges_overlap(rw, rp) || ranges_overlap(rw, rs) ||
            ranges_overlap(ri, rw))
            refuse(CTX, "output overlaps input or other output");

        return RouteM1PreProbPlan(s);
    }

    const float *rprob() const noexcept { return s_.rprob; }
    const float *rscore() const noexcept { return s_.rscore; }
    float wscale() const noexcept { return s_.wscale; }
    int32_t *ids() const noexcept { return s_.ids; }
    float *wts() const noexcept { return s_.wts; }

  private:
    explicit RouteM1PreProbPlan(const RouteM1PreProbSpec &s) noexcept : s_(s) {}
    RouteM1PreProbSpec s_;
};

static_assert(!std::is_default_constructible_v<RouteM1PreProbPlan> &&
              !std::is_copy_assignable_v<RouteM1PreProbPlan> &&
              !std::is_move_assignable_v<RouteM1PreProbPlan>,
              "RouteM1PreProbPlan must be immutable");

// ============================================================================================================
// Pure-Host Reference Emulator (exact mirror of device schedule for Tier-0 ASan/UBSan tests)
// ============================================================================================================

namespace host_ref {

inline float host_mac(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    return acc + a * b;
#else
    return std::fmaf(a, b, acc);
#endif
}

inline float host_sg_sum16(const float lane_v[SG_SIZE]) noexcept {
    float v[SG_SIZE];
    for (int l = 0; l < SG_SIZE; ++l) v[l] = lane_v[l];
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float next[SG_SIZE];
        for (int l = 0; l < SG_SIZE; ++l) next[l] = v[l] + v[l ^ o];
        for (int l = 0; l < SG_SIZE; ++l) v[l] = next[l];
    }
    return v[0];
}

template <bool WRITE_LOGITS = false>
inline void eval_router_m1_prob(const RouterM1ProbPlan &plan) noexcept {
    const int rows = plan.rows();
    const int cols = plan.cols();
    const int nc = cols >> 5;
    const size_t rb = plan.row_bytes();
    const uint8_t *W = plan.w();
    const float *x = plan.x();
    const float *bias = plan.bias();
    const bool xl = plan.xl();

    for (int r = 0; r < rows; ++r) {
        const uint8_t *w_row = W + static_cast<size_t>(r) * rb;
        float lane_acc[SG_SIZE]{};
        for (int lane = 0; lane < SG_SIZE; ++lane) {
            float acc = 0.0f;
            for (int c = lane; c < nc; c += SG_SIZE) {
                const uint8_t *wc = w_row + static_cast<size_t>(c) * 64u;
                float s = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    uint32_t vw[4];
                    std::memcpy(vw, wc + static_cast<size_t>(q) * 16u, 16u);
                    float xv[8];
                    if (xl) {
                        const float *xp = x + static_cast<size_t>(c >> 4) * 512u + static_cast<size_t>(c & 15) * 4u;
                        std::memcpy(xv, xp + static_cast<size_t>(2 * q) * 64u, 16u);
                        std::memcpy(xv + 4, xp + static_cast<size_t>(2 * q + 1) * 64u, 16u);
                    } else {
                        std::memcpy(xv, x + static_cast<size_t>(c) * 32u + static_cast<size_t>(q) * 8u, 32u);
                    }
                    s = host_mac(s, cert::f32_even_from_pair(vw[0]), xv[0]);
                    s = host_mac(s, cert::f32_odd_from_pair(vw[0]),  xv[1]);
                    s = host_mac(s, cert::f32_even_from_pair(vw[1]), xv[2]);
                    s = host_mac(s, cert::f32_odd_from_pair(vw[1]),  xv[3]);
                    s = host_mac(s, cert::f32_even_from_pair(vw[2]), xv[4]);
                    s = host_mac(s, cert::f32_odd_from_pair(vw[2]),  xv[5]);
                    s = host_mac(s, cert::f32_even_from_pair(vw[3]), xv[6]);
                    s = host_mac(s, cert::f32_odd_from_pair(vw[3]),  xv[7]);
                }
                acc += s;
            }
            lane_acc[lane] = acc;
        }
        const float v = host_sg_sum16(lane_acc);
        const float p = 1.0f / (1.0f + std::exp(-v));
        const float score = bias ? (p + bias[r]) : p;
        if constexpr (WRITE_LOGITS) {
            if (plan.rlog()) plan.rlog()[r] = v;
        }
        plan.rprob()[r] = p;
        plan.rscore()[r] = score;
    }
}

inline void eval_route_m1_preprob(const RouteM1PreProbPlan &plan) noexcept {
    ro::LaneQ qs[SG_SIZE]{};
    float p0[SG_SIZE]{};
    for (int lane = 0; lane < SG_SIZE; ++lane) {
        float p[ro::PER], sel[ro::PER];
        for (int u = 0; u < ro::PER; ++u) {
            const int e = lane + ro::RSG * u;
            p[u] = plan.rprob()[e];
            sel[u] = plan.rscore()[e];
        }
        ro::build(qs[lane], sel, p, lane);
        p0[lane] = p[0];
    }
    float w[NU]{};
    int ids[NU]{};
    for (int k = 0; k < NU; ++k) {
        float lm[SG_SIZE];
        int le[SG_SIZE];
        for (int l = 0; l < SG_SIZE; ++l) {
            lm[l] = ro::head_v(qs[l]);
            le[l] = ro::head_e(qs[l], l);
        }
        float m = lm[0];
        for (int l = 1; l < SG_SIZE; ++l) m = std::fmax(m, lm[l]);
        int b = ro::NONE;
        for (int l = 0; l < SG_SIZE; ++l) {
            if (lm[l] == m && le[l] < b) b = le[l];
        }
        const int src_lane = b % SG_SIZE;
        w[k] = ro::wsrc(qs[src_lane], b, p0[src_lane]);
        for (int l = 0; l < SG_SIZE; ++l) ro::pop(qs[l], le[l] == b);
        ids[k] = b;
    }
    const float s = ro::wsum(w);
    for (int k = 0; k < NU; ++k) {
        plan.ids()[k] = ids[k];
        plan.wts()[k] = ro::wnorm(w[k], s, plan.wscale());
    }
}

} // namespace host_ref

// ============================================================================================================
// SYCL Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B priv, 0 B spill)
// ============================================================================================================

#ifndef INK_RM1P_HOST_ONLY

static_assert(SG_SIZE == ink::SG && NE == ro::NE && NU == ro::NU, "ink::rm1p constant mismatch");

template <bool XL, bool WRITE_LOGITS = false>
struct RouterM1ProbK {
    const uint8_t *W;
    size_t rb;
    int rows;
    int cols;
    const float *x;
    const float *bias;
    float *rprob;
    float *rscore;
    float *rlog;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r = static_cast<int>(it.get_group(0)) * SGW + static_cast<int>(sg.get_group_linear_id());
        if (r >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int nc = cols >> 5;
        const uint32_t *w_row = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r) * rb);

        float acc = 0.0f;
        for (int c = lane; c < nc; c += SG_SIZE) {
            const uint32_t *wc = w_row + static_cast<size_t>(c) * 16u;
            float s = 0.0f;
            if constexpr (XL) {
                const float *xp = x + static_cast<size_t>(c >> 4) * 512u + static_cast<size_t>(c & 15) * 4u;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const auto vw = detail::load_aligned<sycl::vec<uint32_t, 4>, 16u>(wc + 4 * q);
                    const auto x0 = detail::load_aligned<sycl::vec<float, 4>, 16u>(xp + 64 * (2 * q));
                    const auto x1 = detail::load_aligned<sycl::vec<float, 4>, 16u>(xp + 64 * (2 * q + 1));
                    s = mac(s, cert::f32_even_from_pair(vw[0]), x0[0]);
                    s = mac(s, cert::f32_odd_from_pair(vw[0]),  x0[1]);
                    s = mac(s, cert::f32_even_from_pair(vw[1]), x0[2]);
                    s = mac(s, cert::f32_odd_from_pair(vw[1]),  x0[3]);
                    s = mac(s, cert::f32_even_from_pair(vw[2]), x1[0]);
                    s = mac(s, cert::f32_odd_from_pair(vw[2]),  x1[1]);
                    s = mac(s, cert::f32_even_from_pair(vw[3]), x1[2]);
                    s = mac(s, cert::f32_odd_from_pair(vw[3]),  x1[3]);
                }
            } else {
                const float *xp = x + static_cast<size_t>(c) * 32u;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const auto vw = detail::load_aligned<sycl::vec<uint32_t, 4>, 16u>(wc + 4 * q);
                    const auto x0 = detail::load_aligned<sycl::vec<float, 4>, 16u>(xp + 8 * q);
                    const auto x1 = detail::load_aligned<sycl::vec<float, 4>, 16u>(xp + 8 * q + 4);
                    s = mac(s, cert::f32_even_from_pair(vw[0]), x0[0]);
                    s = mac(s, cert::f32_odd_from_pair(vw[0]),  x0[1]);
                    s = mac(s, cert::f32_even_from_pair(vw[1]), x0[2]);
                    s = mac(s, cert::f32_odd_from_pair(vw[1]),  x0[3]);
                    s = mac(s, cert::f32_even_from_pair(vw[2]), x1[0]);
                    s = mac(s, cert::f32_odd_from_pair(vw[2]),  x1[1]);
                    s = mac(s, cert::f32_even_from_pair(vw[3]), x1[2]);
                    s = mac(s, cert::f32_odd_from_pair(vw[3]),  x1[3]);
                }
            }
            acc += s;
        }

        const float v = sg_sum(sg, acc);
        if (lane == 0) {
            const float p = 1.0f / (1.0f + sycl::exp(-v));
            const float score = bias ? (p + bias[r]) : p;
            if constexpr (WRITE_LOGITS) {
                if (rlog) rlog[r] = v;
            }
            rprob[r] = p;
            rscore[r] = score;
        }
    }
};

namespace detail {

[[gnu::always_inline]] inline void cx_ssa(float &vi, int &ei, float &pi,
                                          float &vj, int &ej, float &pj) noexcept {
    const bool sw = ro::before(vj, ej, vi, ei);
    const float tvi = vi, tvj = vj, tpi = pi, tpj = pj;
    const int tei = ei, tej = ej;
    vi = sw ? tvj : tvi;
    vj = sw ? tvi : tvj;
    ei = sw ? tej : tei;
    ej = sw ? tei : tej;
    pi = sw ? tpj : tpi;
    pj = sw ? tpi : tpj;
}

} // namespace detail

struct RouteM1PreProbK {
    const float *rprob;
    const float *rscore;
    float wscale;
    int32_t *ids;
    float *wts;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());

        // Named SSA scalars only (0 local arrays -> 0 B private memory, 0 B spill).
        float p0 = rprob[lane + 0 * ro::RSG], s0 = rscore[lane + 0 * ro::RSG];
        float p1 = rprob[lane + 1 * ro::RSG], s1 = rscore[lane + 1 * ro::RSG];
        float p2 = rprob[lane + 2 * ro::RSG], s2 = rscore[lane + 2 * ro::RSG];
        float p3 = rprob[lane + 3 * ro::RSG], s3 = rscore[lane + 3 * ro::RSG];
        float p4 = rprob[lane + 4 * ro::RSG], s4 = rscore[lane + 4 * ro::RSG];
        float p5 = rprob[lane + 5 * ro::RSG], s5 = rscore[lane + 5 * ro::RSG];
        float p6 = rprob[lane + 6 * ro::RSG], s6 = rscore[lane + 6 * ro::RSG];
        float p7 = rprob[lane + 7 * ro::RSG], s7 = rscore[lane + 7 * ro::RSG];

        const float orig_p0 = p0;
        const float orig_s0 = s0;
        float v0 = ro::is_nan(s0) ? -INFINITY : s0;
        float v1 = ro::is_nan(s1) ? -INFINITY : s1;
        float v2 = ro::is_nan(s2) ? -INFINITY : s2;
        float v3 = ro::is_nan(s3) ? -INFINITY : s3;
        float v4 = ro::is_nan(s4) ? -INFINITY : s4;
        float v5 = ro::is_nan(s5) ? -INFINITY : s5;
        float v6 = ro::is_nan(s6) ? -INFINITY : s6;
        float v7 = ro::is_nan(s7) ? -INFINITY : s7;
        int e0 = lane + 0 * ro::RSG;
        int e1 = lane + 1 * ro::RSG;
        int e2 = lane + 2 * ro::RSG;
        int e3 = lane + 3 * ro::RSG;
        int e4 = lane + 4 * ro::RSG;
        int e5 = lane + 5 * ro::RSG;
        int e6 = lane + 6 * ro::RSG;
        int e7 = lane + 7 * ro::RSG;

        // Exact Knuth 19-comparator depth-6 network (matches ro::sort8 bit-for-bit).
        using detail::cx_ssa;
        cx_ssa(v0, e0, p0, v2, e2, p2); cx_ssa(v1, e1, p1, v3, e3, p3);
        cx_ssa(v4, e4, p4, v6, e6, p6); cx_ssa(v5, e5, p5, v7, e7, p7);
        cx_ssa(v0, e0, p0, v4, e4, p4); cx_ssa(v1, e1, p1, v5, e5, p5);
        cx_ssa(v2, e2, p2, v6, e6, p6); cx_ssa(v3, e3, p3, v7, e7, p7);
        cx_ssa(v0, e0, p0, v1, e1, p1); cx_ssa(v2, e2, p2, v3, e3, p3);
        cx_ssa(v4, e4, p4, v5, e5, p5); cx_ssa(v6, e6, p6, v7, e7, p7);
        cx_ssa(v2, e2, p2, v4, e4, p4); cx_ssa(v3, e3, p3, v5, e5, p5);
        cx_ssa(v1, e1, p1, v4, e4, p4); cx_ssa(v3, e3, p3, v6, e6, p6);
        cx_ssa(v1, e1, p1, v2, e2, p2); cx_ssa(v3, e3, p3, v4, e4, p4);
        cx_ssa(v5, e5, p5, v6, e6, p6);
        if (ro::is_nan(orig_s0)) v0 = orig_s0;

        float s = 0.0f;
        float wm = 0.0f;
        int mine = 0;
#pragma unroll
        for (int k = 0; k < ro::NU; ++k) {
            const float lm = v0;
            const int le = (v0 == -INFINITY) ? lane : e0;
            const float hp = (v0 == -INFINITY) ? orig_p0 : p0;
            const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
            const int b = sycl::reduce_over_group(sg, lm == m ? le : ro::NONE, sycl::minimum<int>());
            const float wk = sycl::select_from_group(sg, (b == ro::NONE) ? orig_p0 : hp, b % ro::RSG);
            s += wk;
            mine = (lane == k) ? b : mine;
            wm = (lane == k) ? wk : wm;
            const bool win = (le == b);
            v0 = win ? v1 : v0; e0 = win ? e1 : e0; p0 = win ? p1 : p0;
            v1 = win ? v2 : v1; e1 = win ? e2 : e1; p1 = win ? p2 : p1;
            v2 = win ? v3 : v2; e2 = win ? e3 : e2; p2 = win ? p3 : p2;
            v3 = win ? v4 : v3; e3 = win ? e4 : e3; p3 = win ? p4 : p3;
            v4 = win ? v5 : v4; e4 = win ? e5 : e4; p4 = win ? p5 : p4;
            v5 = win ? v6 : v5; e5 = win ? e6 : e5; p5 = win ? p6 : p5;
            v6 = win ? v7 : v6; e6 = win ? e7 : e6; p6 = win ? p7 : p6;
            v7 = win ? -INFINITY : v7;
        }
        s = s * 1.0f + 1e-20f;
        if (lane < ro::NU) {
            ids[lane] = mine;
            wts[lane] = ro::wnorm(wm, s, wscale);
        }
    }
};

template <bool WRITE_LOGITS = false>
inline sycl::event launch_router_m1_prob(sycl::queue &q, const RouterM1ProbPlan &plan) {
    const sycl::nd_range<1> nr(sycl::range<1>(plan.global_size()), sycl::range<1>(plan.local_size()));
    if (plan.xl()) {
        return q.submit([&](sycl::handler &h) {
            h.parallel_for(nr, RouterM1ProbK<true, WRITE_LOGITS>{
                                   plan.w(), plan.row_bytes(), plan.rows(), plan.cols(),
                                   plan.x(), plan.bias(), plan.rprob(), plan.rscore(), plan.rlog()});
        });
    }
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(nr, RouterM1ProbK<false, WRITE_LOGITS>{
                               plan.w(), plan.row_bytes(), plan.rows(), plan.cols(),
                               plan.x(), plan.bias(), plan.rprob(), plan.rscore(), plan.rlog()});
    });
}

inline sycl::event launch_route_m1_preprob(sycl::queue &q, const RouteM1PreProbPlan &plan) {
    const sycl::nd_range<1> nr{sycl::range<1>(static_cast<size_t>(SG_SIZE)),
                               sycl::range<1>(static_cast<size_t>(SG_SIZE))};
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(nr, RouteM1PreProbK{
                               plan.rprob(), plan.rscore(), plan.wscale(), plan.ids(), plan.wts()});
    });
}

#endif // INK_RM1P_HOST_ONLY

} // namespace ink::rm1p
