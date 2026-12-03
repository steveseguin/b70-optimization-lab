#pragma once
// w60c_router_df2_fuse.hpp: Mega-Win #60 Track C (Kimi K3.1 Pro Levers #60C-1, #60C-2, #60C-3).
// Namespace: ink::w60c
//
// Standalone study header — existing engine.hpp / dflash2.hpp / other headers are untouched.
//
// Contains all 3 Track C levers with fail-closed immutable plans, strict 0-ULP bit-exactness in BOTH
// FMA and -DINK_NO_FMA (-ffp-contract=off), 0 B private memory, 0 B spill, and grf_size<128>:
//
//   #60C-1: Parallel Router Sigmoid/Bias Fusion + Precomputed-Input RouteGroup
//     - RouterKSplitProbK<M, WRITE_LOGITS>: extends rks::RouterKSplitKernel<M> so lane 0 of each SG
//       computes p = 1 / (1 + exp(-v)) and score = bias ? (p + bias[r]) : p across 128 parallel WGs
//       and stores rprob[m][r] and rscore[m][r] (plus optional rlog[m][r] when WRITE_LOGITS=true).
//     - RouteProbK<M>: standalone 64-WG (M*8 WGs x 16 lanes, 100% coalesced) sigmoid+bias pass for
//       M=8 after incumbent mm() without reopening KSPLIT5 at M=8 (DNR :27).
//     - RouteGroupPreProbK (SORT_PLUS_MASK_PREPROB): single-WG 128-lane moe_route_group reading
//       aligned rprob/rscore with ZERO sycl::exp() calls and ZERO bias loads/adds.
//
//   #60C-2: df2_o / df2_down Fused Side-1 Convolution + Residual Epilogue (CONV1_RESID)
//     - DspQ8Conv1ResidK<FIXED_CONV_K> (based on ink::dspreg::DspFfnRegK<8>)
//     - DspQ4Conv1ResidK<FIXED_CONV_K> (based on ink::df2q4::DspQ4GemmK<8, false>)
//     - For canonical B=8, N=E=2304, KS=8, NTW=1: after the exact ascending 8-part FP32 fold,
//       stores v into red[li] (reusing existing 4 KiB SLM, 0 extra SLM), executes 1 local barrier,
//       evaluates literal eval_conv_elem_dev (term = w * xv; acc = (tap==0) ? term : acc + term;
//       x_res[idx] = x_res[idx] + acc; — NO mac substitution!), and skips ao global store/read
//       plus the separate df2_attn_conv1 / df2_ffn_conv1 kernel launch!
//
//   #60C-3: Register-Resident Unrolled MV=9 NormBothRegK + Fused FinalNormCast16K
//     - NormBothRegK: canonical E=2304 (WG=256, MV=9) using named SSA scalars x0..x8, w0..w8
//       (0 B private memory, 1-barrier wg_sum_once, exact ss += x*x and (x*scale)*w).
//     - FinalNormCast16K: canonical E=2304, B=8, n_draft in [1..7] using named SSA scalars x0..x8,
//       w0..w8, exact ops::rms_norm mac(s, x, x) reduction, writing BOTH FP32 y[0..7] AND padded
//       FP16 xh16[0..7] (slots 0..n_draft-1 = half(y[1..n_draft]), slots n_draft..7 = half(0.0f)).

#include "router_m8_ksplit.hpp"
#include "moe_route_group_opt.hpp"
#include "dspark_ffn_reg.hpp"
#include "df2_q4_reg.hpp"
#include "df2_conv_fuse.hpp"
#include "ops.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::w60c {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF_SIZE = 128;

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a == 0); }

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
    throw std::invalid_argument(std::string("ink::w60c::") + ctx + ": " + what);
}

// Single-barrier work-group sum: 0-ULP identical to ink::ops::wg_sum<WG> (same sg_sum XOR butterfly +
// ascending i = 0..WG/16-1 FP32 addition from 0.0f), omitting the trailing barrier when SLM is not reused.
template <int WG>
inline float wg_sum_once(sycl::nd_item<1> it, float v, float *slm) {
    static_assert(WG % SG_SIZE == 0 && WG > 0, "wg_sum_once: WG must be positive multiple of 16");
    auto sg = it.get_sub_group();
    v = sg_sum(sg, v);
    constexpr int NSG = WG / SG_SIZE;
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0) slm[sid] = v;
    sycl::group_barrier(it.get_group());
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < NSG; ++i) t += slm[i];
    return t;
}

} // namespace detail

// ============================================================================================================
// #60C-1: Parallel Router Sigmoid+Bias Fusion (RouterKSplitProbK + RouteProbK + RouteGroupPreProbK)
// ============================================================================================================

struct RouterKSplitProbSpec {
    const uint8_t *w = nullptr;      // K_F32H packed weights [rows][cols]
    size_t w_bytes = 0;
    const float *x = nullptr;        // FP32 activations [M][ldx]
    size_t x_floats = 0;
    int ldx = 0;
    const float *bias = nullptr;     // optional FP32 router bias [rows]
    size_t bias_floats = 0;
    float *rprob = nullptr;          // required FP32 sigmoid probabilities [M][ldy]
    size_t rprob_floats = 0;
    float *rscore = nullptr;         // required FP32 selection scores [M][ldy]
    size_t rscore_floats = 0;
    float *rlog = nullptr;           // optional FP32 raw logits [M][ldy] (for debug/fallback)
    size_t rlog_floats = 0;
    int ldy = 0;
    int rows = 0;
    int cols = 0;
    int M = 0;
};

class RouterKSplitProbPlan {
  public:
    RouterKSplitProbPlan() = delete;
    RouterKSplitProbPlan(const RouterKSplitProbPlan &) = default;
    RouterKSplitProbPlan(RouterKSplitProbPlan &&) = default;
    RouterKSplitProbPlan &operator=(const RouterKSplitProbPlan &) = delete;
    RouterKSplitProbPlan &operator=(RouterKSplitProbPlan &&) = delete;

    static RouterKSplitProbPlan make(const RouterKSplitProbSpec &s, rks::Arm arm = rks::Arm::KSPLIT5) {
        using namespace detail;
        constexpr const char *CTX = "RouterKSplitProbPlan";
        if (arm != rks::Arm::KSPLIT4 && arm != rks::Arm::KSPLIT5) refuse(CTX, "invalid arm");
        if (s.M < 1 || s.M > rks::MAX_M) refuse(CTX, "M out of [1, 8]");
        if (s.rows <= 0 || s.rows > rks::MAX_ROWS) refuse(CTX, "rows out of range");
        if (s.cols <= 0 || s.cols > rks::MAX_COLS || (s.cols % rks::COLS_ALIGN) != 0)
            refuse(CTX, "cols must be in 64..8192 and multiple of 64");
        if (s.ldx < s.cols || (s.ldx % 4) != 0) refuse(CTX, "ldx must be >= cols and multiple of 4");
        if (s.ldy < s.rows) refuse(CTX, "ldy must be >= rows");

        if (!aligned(s.w, 16)) refuse(CTX, "W must be 16-byte aligned");
        if (!aligned(s.x, 16)) refuse(CTX, "x must be 16-byte aligned");
        if (s.bias && !aligned(s.bias, 4)) refuse(CTX, "bias must be 4-byte aligned");
        if (!aligned(s.rprob, 4)) refuse(CTX, "rprob must be 4-byte aligned");
        if (!aligned(s.rscore, 4)) refuse(CTX, "rscore must be 4-byte aligned");
        if (s.rlog && !aligned(s.rlog, 4)) refuse(CTX, "rlog must be 4-byte aligned");

        size_t w_elems = 0, w_need = 0;
        if (!mul_ok((size_t)s.rows, (size_t)s.cols, w_elems) || !mul_ok(w_elems, 2u, w_need))
            refuse(CTX, "W size overflow");
        if (s.w_bytes < w_need) refuse(CTX, "W capacity too small");

        size_t x_off = 0, x_need = 0, x_bytes = 0;
        if (!mul_ok((size_t)(s.M - 1), (size_t)s.ldx, x_off) || !add_ok(x_off, (size_t)s.cols, x_need) ||
            !mul_ok(x_need, sizeof(float), x_bytes))
            refuse(CTX, "x size overflow");
        if (s.x_floats < x_need) refuse(CTX, "x capacity too small");

        size_t b_bytes = 0;
        if (s.bias) {
            if (s.bias_floats < (size_t)s.rows) refuse(CTX, "bias capacity too small");
            if (!mul_ok((size_t)s.rows, sizeof(float), b_bytes)) refuse(CTX, "bias size overflow");
        }

        size_t y_off = 0, y_need = 0, y_bytes = 0;
        if (!mul_ok((size_t)(s.M - 1), (size_t)s.ldy, y_off) || !add_ok(y_off, (size_t)s.rows, y_need) ||
            !mul_ok(y_need, sizeof(float), y_bytes))
            refuse(CTX, "output size overflow");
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

        const int nc = s.cols / rks::CHUNK_COLS;
        const int J = (nc + SG_SIZE - 1) / SG_SIZE;
        if (J < 1 || J > rks::MAX_J) refuse(CTX, "chunk turn count J out of range");
        const int max_sgs = static_cast<int>(arm);
        const int nsg = (J < max_sgs) ? J : max_sgs;

        return RouterKSplitProbPlan(s, J, nsg, arm);
    }

    const uint8_t *w() const noexcept { return s_.w; }
    const float *x() const noexcept { return s_.x; }
    const float *bias() const noexcept { return s_.bias; }
    float *rprob() const noexcept { return s_.rprob; }
    float *rscore() const noexcept { return s_.rscore; }
    float *rlog() const noexcept { return s_.rlog; }
    int rows() const noexcept { return s_.rows; }
    int cols() const noexcept { return s_.cols; }
    int ldx() const noexcept { return s_.ldx; }
    int ldy() const noexcept { return s_.ldy; }
    int M() const noexcept { return s_.M; }
    int J() const noexcept { return J_; }
    int nsg() const noexcept { return nsg_; }
    rks::Arm arm() const noexcept { return arm_; }
    size_t local_size() const noexcept { return (size_t)nsg_ * (size_t)SG_SIZE; }
    size_t global_size() const noexcept { return (size_t)s_.rows * local_size(); }
    size_t slm_floats() const noexcept { return (size_t)J_ * (size_t)s_.M * (size_t)SG_SIZE; }

  private:
    RouterKSplitProbPlan(const RouterKSplitProbSpec &s, int J, int nsg, rks::Arm arm) noexcept
        : s_(s), J_(J), nsg_(nsg), arm_(arm) {}
    RouterKSplitProbSpec s_;
    int J_, nsg_;
    rks::Arm arm_;
};

static_assert(!std::is_default_constructible_v<RouterKSplitProbPlan> &&
              !std::is_copy_assignable_v<RouterKSplitProbPlan>,
              "RouterKSplitProbPlan must be immutable");

template <int M, bool WRITE_LOGITS = false>
struct RouterKSplitProbK {
    static_assert(M >= 1 && M <= rks::MAX_M, "RouterKSplitProbK: M must be in 1..8");

    const uint8_t *W;
    const float *x;
    const float *bias;
    float *rprob;
    float *rscore;
    float *rlog;
    int cols;
    int ldx;
    int ldy;
    int J;
    int nsg;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r = (int)it.get_group(0);
        const int j = (int)sg.get_group_linear_id();
        const int lane = (int)sg.get_local_linear_id();
        const int nc = cols >> 5;
        const uint32_t *w_row = reinterpret_cast<const uint32_t *>(W + (size_t)r * (size_t)cols * 2u);

        for (int jj = j; jj < J; jj += nsg) {
            const int c = lane + (jj << 4);
            if (c < nc) {
                float s[M];
#pragma unroll
                for (int m = 0; m < M; ++m) s[m] = 0.0f;

                const uint32_t *wc = w_row + (size_t)c * 16u;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sycl::vec<uint32_t, 4> vw;
                    std::memcpy(&vw, wc + 4 * q, sizeof(vw));
                    const float o0 = cert::f32_even_from_pair(vw[0]);
                    const float o1 = cert::f32_odd_from_pair(vw[0]);
                    const float o2 = cert::f32_even_from_pair(vw[1]);
                    const float o3 = cert::f32_odd_from_pair(vw[1]);
                    const float o4 = cert::f32_even_from_pair(vw[2]);
                    const float o5 = cert::f32_odd_from_pair(vw[2]);
                    const float o6 = cert::f32_even_from_pair(vw[3]);
                    const float o7 = cert::f32_odd_from_pair(vw[3]);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const float *xm = x + (size_t)m * (size_t)ldx + (size_t)c * 32u + (size_t)q * 8u;
                        sycl::vec<float, 4> x0, x1;
                        std::memcpy(&x0, xm, sizeof(x0));
                        std::memcpy(&x1, xm + 4, sizeof(x1));
                        s[m] = mac(s[m], o0, x0[0]);
                        s[m] = mac(s[m], o1, x0[1]);
                        s[m] = mac(s[m], o2, x0[2]);
                        s[m] = mac(s[m], o3, x0[3]);
                        s[m] = mac(s[m], o4, x1[0]);
                        s[m] = mac(s[m], o5, x1[1]);
                        s[m] = mac(s[m], o6, x1[2]);
                        s[m] = mac(s[m], o7, x1[3]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    slm[((size_t)jj * (size_t)M + (size_t)m) * (size_t)SG_SIZE + (size_t)lane] = s[m];
                }
            }
        }

        sycl::group_barrier(it.get_group());

        const float br = (bias && lane == 0) ? bias[r] : 0.0f;
        for (int m = j; m < M; m += nsg) {
            float acc = 0.0f;
            for (int jj = 0; jj < J; ++jj) {
                if (lane + (jj << 4) < nc) {
                    acc += slm[((size_t)jj * (size_t)M + (size_t)m) * (size_t)SG_SIZE + (size_t)lane];
                }
            }
            const float v = sg_sum(sg, acc);
            if (lane == 0) {
                const float p = 1.0f / (1.0f + sycl::exp(-v));
                const float score = bias ? (p + br) : p;
                const size_t idx = (size_t)m * (size_t)ldy + (size_t)r;
                if constexpr (WRITE_LOGITS) {
                    if (rlog) rlog[idx] = v;
                }
                rprob[idx] = p;
                rscore[idx] = score;
            }
        }
    }
};

template <int M, bool WRITE_LOGITS = false>
inline sycl::event launch_router_ksplit_prob_m(sycl::queue &q, const RouterKSplitProbPlan &plan) {
    if (plan.M() != M) detail::refuse("launch_router_ksplit_prob_m", "plan M mismatch");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(plan.slm_floats(), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(plan.global_size()), sycl::range<1>(plan.local_size())),
            RouterKSplitProbK<M, WRITE_LOGITS>{plan.w(), plan.x(), plan.bias(), plan.rprob(), plan.rscore(),
                                               plan.rlog(), plan.cols(), plan.ldx(), plan.ldy(),
                                               plan.J(), plan.nsg(), slm});
    });
}

template <int M_LO = 2, int M_HI = 7, bool WRITE_LOGITS = false>
inline sycl::event launch_router_ksplit_prob(sycl::queue &q, const RouterKSplitProbPlan &plan) {
    static_assert(M_LO >= 1 && M_HI <= rks::MAX_M && M_LO <= M_HI, "invalid [M_LO, M_HI]");
    auto go = [&]<int MM>() -> sycl::event {
        if constexpr (M_LO <= MM && MM <= M_HI) return launch_router_ksplit_prob_m<MM, WRITE_LOGITS>(q, plan);
        else detail::refuse("launch_router_ksplit_prob", "M outside [M_LO, M_HI]");
    };
    switch (plan.M()) {
    case 1: return go.template operator()<1>();
    case 2: return go.template operator()<2>();
    case 3: return go.template operator()<3>();
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: detail::refuse("launch_router_ksplit_prob", "M out of [1, 8]");
    }
}

// Standalone parallel sigmoid+bias pass for M=8 (or general M in 1..8) after incumbent mm():
// Launches M * 8 WGs of 16 lanes (64 WGs = 2 WGs/Xe2-core at M=8, 100% coalesced 64B reads/writes).
struct RouteProbSpec {
    const float *rlog = nullptr;     // FP32 logits [M][128]
    size_t rlog_floats = 0;
    const float *bias = nullptr;     // optional FP32 bias [128]
    size_t bias_floats = 0;
    float *rprob = nullptr;          // FP32 sigmoid probs [M][128]
    size_t rprob_floats = 0;
    float *rscore = nullptr;         // FP32 selection scores [M][128]
    size_t rscore_floats = 0;
    int M = 0;
    int ne = rgo::NE;                // must be 128
};

class RouteProbPlan {
  public:
    RouteProbPlan() = delete;
    RouteProbPlan(const RouteProbPlan &) = default;
    RouteProbPlan(RouteProbPlan &&) = default;
    RouteProbPlan &operator=(const RouteProbPlan &) = delete;
    RouteProbPlan &operator=(RouteProbPlan &&) = delete;

    static RouteProbPlan make(const RouteProbSpec &s) {
        using namespace detail;
        constexpr const char *CTX = "RouteProbPlan";
        if (s.M < 1 || s.M > rgo::MAXTOK) refuse(CTX, "M out of [1, 8]");
        if (s.ne != rgo::NE) refuse(CTX, "ne must be 128");
        if (!aligned(s.rlog, 4) || !aligned(s.rprob, 4) || !aligned(s.rscore, 4))
            refuse(CTX, "required buffer null or misaligned");
        if (s.bias && !aligned(s.bias, 4)) refuse(CTX, "bias misaligned");
        const size_t total = (size_t)s.M * (size_t)rgo::NE;
        if (s.rlog_floats < total || s.rprob_floats < total || s.rscore_floats < total)
            refuse(CTX, "buffer capacity too small");
        if (s.bias && s.bias_floats < (size_t)rgo::NE) refuse(CTX, "bias capacity too small");
        ByteRange rl{}, rb{}, rp{}, rs{};
        if (!make_range(s.rlog, total * sizeof(float), rl) ||
            !make_range(s.rprob, total * sizeof(float), rp) ||
            !make_range(s.rscore, total * sizeof(float), rs))
            refuse(CTX, "pointer range overflow");
        if (s.bias && !make_range(s.bias, (size_t)rgo::NE * sizeof(float), rb)) refuse(CTX, "bias range overflow");
        if (ranges_overlap(rp, rl) || ranges_overlap(rs, rl) || ranges_overlap(rp, rs) ||
            (s.bias && (ranges_overlap(rp, rb) || ranges_overlap(rs, rb))))
            refuse(CTX, "overlapping buffers");
        return RouteProbPlan(s);
    }

    const float *rlog() const noexcept { return s_.rlog; }
    const float *bias() const noexcept { return s_.bias; }
    float *rprob() const noexcept { return s_.rprob; }
    float *rscore() const noexcept { return s_.rscore; }
    int M() const noexcept { return s_.M; }

  private:
    explicit RouteProbPlan(const RouteProbSpec &s) noexcept : s_(s) {}
    RouteProbSpec s_;
};

template <int M>
struct RouteProbK {
    static_assert(M >= 1 && M <= rgo::MAXTOK, "RouteProbK: M must be in 1..8");
    static constexpr int WG = SG_SIZE; // 16 lanes/WG -> M*8 WGs (64 WGs = 2/Xe2-core at M=8)

    const float *rlog;
    const float *bias;
    float *rprob;
    float *rscore;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int e = static_cast<int>(idx & static_cast<size_t>(rgo::NE - 1));
        const float v = rlog[idx];
        const float p = 1.0f / (1.0f + sycl::exp(-v));
        const float score = bias ? (p + bias[e]) : p;
        rprob[idx] = p;
        rscore[idx] = score;
    }
};

template <int M>
inline sycl::event launch_route_prob_m(sycl::queue &q, const RouteProbPlan &plan) {
    if (plan.M() != M) detail::refuse("launch_route_prob_m", "plan M mismatch");
    const size_t global_wi = static_cast<size_t>(M) * static_cast<size_t>(rgo::NE);
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(RouteProbK<M>::WG)),
            RouteProbK<M>{plan.rlog(), plan.bias(), plan.rprob(), plan.rscore()});
    });
}

// Fused M=8 (or any multiple of 4 in {4, 8}) MR=4 router GEMV + sigmoid+bias epilogue:
// Exact compute schedule of incumbent GemvMR<pl::F32H, 1, 4, true, false> (Tune{1,4,false,4,true}, NO KSPLIT5!)
// with sigmoid+bias fused into the lane-0 store -> ZERO extra launch at M=8 and 256-SG parallel exp()!
template <bool WRITE_LOGITS = false>
struct RouterMR4ProbK {
    static constexpr int MR = 4;
    static constexpr int SGW = 4;

    const uint8_t *W;
    size_t rb;
    int rows;
    int cols;
    const float *x;
    int ldx;
    const float *bias;
    float *rprob;
    float *rscore;
    float *rlog;
    int ldy;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int r0 = static_cast<int>(it.get_group(1)) * SGW + static_cast<int>(sg.get_group_linear_id());
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t vb = static_cast<size_t>(it.get_group(0)) * MR;
        const float *xb = x + vb * static_cast<size_t>(ldx);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int nc = cols >> 5;
        const uint32_t *w_row = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r0) * rb);
        for (int c = lane; c < nc; c += SG_SIZE) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint32_t *wc = w_row + static_cast<size_t>(c) * 16u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                sycl::vec<uint32_t, 4> vw;
                std::memcpy(&vw, wc + 4 * q, sizeof(vw));
                const float o0 = cert::f32_even_from_pair(vw[0]);
                const float o1 = cert::f32_odd_from_pair(vw[0]);
                const float o2 = cert::f32_even_from_pair(vw[1]);
                const float o3 = cert::f32_odd_from_pair(vw[1]);
                const float o4 = cert::f32_even_from_pair(vw[2]);
                const float o5 = cert::f32_odd_from_pair(vw[2]);
                const float o6 = cert::f32_even_from_pair(vw[3]);
                const float o7 = cert::f32_odd_from_pair(vw[3]);
                auto step_m = [&](float &sm, int m) {
                    const float *xm = xb + static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                      static_cast<size_t>(c) * 32u + static_cast<size_t>(q) * 8u;
                    sycl::vec<float, 4> x0, x1;
                    std::memcpy(&x0, xm, sizeof(x0));
                    std::memcpy(&x1, xm + 4, sizeof(x1));
                    sm = mac(sm, o0, x0[0]);
                    sm = mac(sm, o1, x0[1]);
                    sm = mac(sm, o2, x0[2]);
                    sm = mac(sm, o3, x0[3]);
                    sm = mac(sm, o4, x1[0]);
                    sm = mac(sm, o5, x1[1]);
                    sm = mac(sm, o6, x1[2]);
                    sm = mac(sm, o7, x1[3]);
                };
                step_m(s0, 0);
                step_m(s1, 1);
                step_m(s2, 2);
                step_m(s3, 3);
            }
            acc0 += s0;
            acc1 += s1;
            acc2 += s2;
            acc3 += s3;
        }

        const float br = (bias && lane == 0) ? bias[r0] : 0.0f;
        auto store_m = [&](float a, int m) {
            const float v = sg_sum(sg, a);
            if (lane == 0) {
                const float p = 1.0f / (1.0f + sycl::exp(-v));
                const float score = bias ? (p + br) : p;
                const size_t idx = (vb + static_cast<size_t>(m)) * static_cast<size_t>(ldy) + static_cast<size_t>(r0);
                if constexpr (WRITE_LOGITS) {
                    if (rlog) rlog[idx] = v;
                }
                rprob[idx] = p;
                rscore[idx] = score;
            }
        };
        store_m(acc0, 0);
        store_m(acc1, 1);
        store_m(acc2, 2);
        store_m(acc3, 3);
    }
};

template <bool WRITE_LOGITS = false>
inline sycl::event launch_router_mr4_prob(sycl::queue &q, const RouterKSplitProbPlan &plan) {
    if ((plan.M() % 4) != 0) detail::refuse("launch_router_mr4_prob", "M must be a multiple of 4 (4 or 8)");
    const size_t nb = static_cast<size_t>(plan.M() / 4);
    const size_t nwg_r = (static_cast<size_t>(plan.rows()) + 3u) / 4u;
    const size_t rb = static_cast<size_t>(plan.cols()) * 2u;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(nb, nwg_r * 4u * SG_SIZE), sycl::range<2>(1u, 4u * SG_SIZE)),
            RouterMR4ProbK<WRITE_LOGITS>{plan.w(), rb, plan.rows(), plan.cols(), plan.x(), plan.ldx(),
                                         plan.bias(), plan.rprob(), plan.rscore(), plan.rlog(), plan.ldy()});
    });
}

// Precomputed-input SORT_PLUS_MASK_PREPROB: zero sycl::exp(), zero bias loads/adds, exact rgo outputs.
struct RouteGroupPreProbSpec {
    const float *rprob = nullptr;    // FP32 sigmoid probs [ntok][128]
    size_t rprob_floats = 0;
    const float *rscore = nullptr;   // FP32 selection scores [ntok][128]
    size_t rscore_floats = 0;
    int ne = rgo::NE;
    int nu = rgo::NU;
    float wscale = 1.0f;
    int32_t *ids = nullptr;
    size_t ids_words = 0;
    float *wts = nullptr;
    size_t wts_words = 0;
    int ntok = 0;
    MoeGroups g{};
    rgo::BufCaps g_caps{};           // capacities for ids/weights/count/exp/off/slots/ecount/ntiles/tile_*/sloc
};

class RouteGroupPreProbPlan {
  public:
    RouteGroupPreProbPlan() = delete;
    RouteGroupPreProbPlan(const RouteGroupPreProbPlan &) = default;
    RouteGroupPreProbPlan(RouteGroupPreProbPlan &&) = default;
    RouteGroupPreProbPlan &operator=(const RouteGroupPreProbPlan &) = delete;
    RouteGroupPreProbPlan &operator=(RouteGroupPreProbPlan &&) = delete;

    static RouteGroupPreProbPlan make(const RouteGroupPreProbSpec &s) {
        using namespace detail;
        constexpr const char *CTX = "RouteGroupPreProbPlan";
        if (!rgo::incumbent_domain(s.ne, s.nu, s.ntok)) refuse(CTX, rgo::DOMAIN_MSG);
        if (!rgo::arm_shape(s.ne, s.nu)) refuse(CTX, "requires ne=128, nu=8");
        const size_t in_need = (size_t)s.ntok * (size_t)rgo::NE;
        if (!aligned(s.rprob, 4) || !aligned(s.rscore, 4)) refuse(CTX, "rprob/rscore null or misaligned");
        if (s.rprob_floats < in_need || s.rscore_floats < in_need) refuse(CTX, "rprob/rscore too short");

        // Reuse rgo::launch_check against rprob (and separately validate rscore disjointness from outputs).
        rgo::BufCaps caps = s.g_caps;
        caps.logits = s.rprob_floats;
        caps.bias = 0;
        if (s.ids_words) caps.ids = s.ids_words;
        if (s.wts_words) caps.weights = s.wts_words;
        const rgo::Check chk = rgo::launch_check(s.rprob, nullptr, s.ne, s.nu, s.ntok, s.ids, s.wts,
                                                 rgo::group_ptrs(s.g), caps);
        if (chk.what) refuse(CTX, rgo::check_text(chk).c_str());
        rgo::BufCaps caps2 = caps;
        caps2.logits = s.rscore_floats;
        const rgo::Check chk2 = rgo::launch_check(s.rscore, nullptr, s.ne, s.nu, s.ntok, s.ids, s.wts,
                                                  rgo::group_ptrs(s.g), caps2);
        if (chk2.what) refuse(CTX, rgo::check_text(chk2).c_str());

        return RouteGroupPreProbPlan(s);
    }

    const float *rprob() const noexcept { return s_.rprob; }
    const float *rscore() const noexcept { return s_.rscore; }
    float wscale() const noexcept { return s_.wscale; }
    int32_t *ids() const noexcept { return s_.ids; }
    float *wts() const noexcept { return s_.wts; }
    int ntok() const noexcept { return s_.ntok; }
    MoeGroups g() const noexcept { return s_.g; }

  private:
    explicit RouteGroupPreProbPlan(const RouteGroupPreProbSpec &s) noexcept : s_(s) {}
    RouteGroupPreProbSpec s_;
};

struct RouteGroupPreProbK {
    const float *rprob;
    const float *rscore;
    float wscale;
    int32_t *ids;
    float *wts;
    int ntok;
    MoeGroups g;
    sycl::local_accessor<int, 1> sums;
    sycl::local_accessor<uint8_t, 1> bytes;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        auto grp = it.get_group();
        const int t = (int)sg.get_group_linear_id();
        const int lane = (int)sg.get_local_linear_id();
        const int K = ntok * rgo::NU;
        uint32_t mlo = 0, mhi = 0;

        if (t < ntok) {
            float p[rgo::PER], sel[rgo::PER];
#pragma unroll
            for (int u = 0; u < rgo::PER; ++u) {
                const int e = lane + rgo::SGL * u;
                p[u] = rprob[(size_t)t * rgo::NE + e];
                sel[u] = rscore[(size_t)t * rgo::NE + e];
            }
            ro::LaneQ qq;
            ro::build(qq, sel, p, lane);
            const float p0 = p[0];
            float w[rgo::NU];
            int mine = 0;
#pragma unroll
            for (int k = 0; k < rgo::NU; ++k) {
                const float lm = ro::head_v(qq);
                const int le = ro::head_e(qq, lane);
                const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
                const int b = sycl::reduce_over_group(sg, lm == m ? le : ro::NONE, sycl::minimum<int>());
                w[k] = sycl::select_from_group(sg, ro::wsrc(qq, b, p0), b % rgo::SGL);
                const bool win = le == b;
                ro::pop(qq, win);
                mine = lane == k ? b : mine;
                rgo::mask_add(mlo, mhi, win, b, k);
            }
            const float s = ro::wsum(w);
            float wm = 0.0f;
#pragma unroll
            for (int k = 0; k < rgo::NU; ++k) wm = lane == k ? w[k] : wm;
            if (lane < rgo::NU) {
                ids[(size_t)t * rgo::NU + lane] = mine;
                wts[(size_t)t * rgo::NU + lane] = ro::wnorm(wm, s, wscale);
            }
        }
#pragma unroll
        for (int u = 0; u < rgo::PER; ++u) {
            bytes[rgo::mask_at(lane + rgo::SGL * u, t)] = (uint8_t)rgo::mask_byte(mlo, mhi, u);
        }
        sycl::group_barrier(grp);

        const int e = t * rgo::SGL + lane;
        uint64_t mask = rgo::mask_word(bytes, e);
        const int cnt = sycl::popcount(mask);
        g.ecount[e] = cnt;
        const int active = cnt > 0 ? 1 : 0;
        const int nt = (cnt + MOE_TS - 1) / MOE_TS;
        const int mine_p = active | (cnt << 7) | (nt << 14);
        const int scan = sycl::inclusive_scan_over_group(sg, mine_p, sycl::plus<int>());
        int prefix = scan;
        if (lane == SG_SIZE - 1) sums[t] = scan;
        sycl::group_barrier(grp);
        for (int j = 0; j < t; ++j) prefix += sums[j];

        const int a = (prefix & 127) - active;
        const int start = ((prefix >> 7) & 127) - cnt;
        const int t0 = ((prefix >> 14) & 127) - nt;
        if (t == rgo::MAXTOK - 1 && lane == SG_SIZE - 1) {
            const int total_active = prefix & 127;
            g.count[0] = total_active;
            g.off[total_active] = K;
            g.ntiles[0] = (prefix >> 14) & 127;
        }
        if (!cnt) return;
        g.exp[a] = e;
        g.off[a] = start;
        for (int tile = 0; tile < nt; ++tile) {
            g.tile_exp[t0 + tile] = e;
            g.tile_s0[t0 + tile] = start + tile * MOE_TS;
            g.tile_n[t0 + tile] = sycl::min(MOE_TS, cnt - tile * MOE_TS);
        }
        int r_idx = 0;
        while (mask) {
            const int s_slot = sycl::ctz(mask);
            g.slots[start + r_idx] = s_slot;
            if (g.sloc) g.sloc[s_slot] = ((t0 + (r_idx >> 4)) << 4) | (r_idx & 15);
            ++r_idx;
            mask &= mask - 1;
        }
    }
};

inline sycl::event launch_route_group_preprob(sycl::queue &q, const RouteGroupPreProbPlan &plan) {
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<int, 1> sums(rgo::MAXTOK, h);
        sycl::local_accessor<uint8_t, 1> bytes(rgo::NE * rgo::MAXTOK, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(rgo::WG), sycl::range<1>(rgo::WG)),
            RouteGroupPreProbK{plan.rprob(), plan.rscore(), plan.wscale(), plan.ids(), plan.wts(),
                               plan.ntok(), plan.g(), sums, bytes});
    });
}

// ============================================================================================================
// #60C-2: df2_o / df2_down Fused CONV1_RESID Epilogue (Q8 dspreg & Q4 df2q4, B=8, KS=8, NTW=1)
// ============================================================================================================

struct Conv1ResidSpec {
    int N = 0;                       // E (multiple of 16; canonical 2304)
    int K = 0;                       // input K (multiple of 256 for KS=8; 4096 for df2_o, 6912 for df2_down)
    int conv_K = 2;                  // conv kernel size in [1, 8] (canonical 2)
    int conv_G = 16;                 // conv group size dividing N (canonical 16)
    int side = 1;                    // must be 1

    const uint8_t *W = nullptr;      // repacked Q8 (544 B/tile) or Q4 (288 B/tile) weights
    size_t w_bytes = 0;

    const uint16_t *X = nullptr;     // FP16 activations [8][K]
    size_t x_elems = 0;

    const float *conv_dyn = nullptr; // [8][2][conv_K][N/conv_G]
    size_t conv_dyn_elems = 0;

    const float *conv_base = nullptr;// [2][conv_K][N]
    size_t conv_base_elems = 0;

    float *x_res = nullptr;          // in/out FP32 residual [8][N]
    size_t x_res_elems = 0;
};

template <bool IS_Q4>
class DspConv1ResidPlan {
  public:
    static constexpr int SLOTS = 8;
    static constexpr int KS = 8;
    static constexpr int NTW = 1;
    static constexpr size_t TILE_BYTES = IS_Q4 ? df2q4::TILE_BYTES : dspreg::TILE_BYTES;
    static constexpr size_t ALIGN_W = IS_Q4 ? df2q4::ALIGN_W : dspreg::ALIGN_W;
    static constexpr size_t ALIGN_X = dspreg::ALIGN_X;

    DspConv1ResidPlan() = delete;
    DspConv1ResidPlan(const DspConv1ResidPlan &) = default;
    DspConv1ResidPlan(DspConv1ResidPlan &&) = default;
    DspConv1ResidPlan &operator=(const DspConv1ResidPlan &) = delete;
    DspConv1ResidPlan &operator=(DspConv1ResidPlan &&) = delete;

    static DspConv1ResidPlan make(const Conv1ResidSpec &s) {
        using namespace detail;
        constexpr const char *CTX = IS_Q4 ? "DspQ4Conv1ResidPlan" : "DspQ8Conv1ResidPlan";
        if (s.N <= 0 || (s.N % 16) != 0) refuse(CTX, "N must be positive multiple of 16");
        if (s.K <= 0 || (s.K % (32 * KS)) != 0) refuse(CTX, "K must be positive multiple of 256 (KS=8)");
        if (s.conv_K < 1 || s.conv_K > SLOTS) refuse(CTX, "conv_K out of [1, 8]");
        if (s.conv_G <= 0 || (s.N % s.conv_G) != 0) refuse(CTX, "conv_G must divide N");
        if (s.side != 1) refuse(CTX, "side must be 1");

        if (!aligned(s.W, ALIGN_W)) refuse(CTX, "W null or misaligned");
        if (!aligned(s.X, ALIGN_X)) refuse(CTX, "X null or misaligned");
        if (!aligned(s.conv_dyn, 4) || !aligned(s.conv_base, 4) || !aligned(s.x_res, 4))
            refuse(CTX, "conv_dyn/conv_base/x_res null or misaligned");

        const int ntiles = s.N / 16;
        const int KB = s.K / 32;
        const int kbs = KB / KS;
        const int n_groups = s.N / s.conv_G;

        size_t nt_kb = 0, w_need = 0;
        if (!mul_ok((size_t)ntiles, (size_t)KB, nt_kb) || !mul_ok(nt_kb, TILE_BYTES, w_need))
            refuse(CTX, "W byte size overflow");
        if (s.w_bytes < w_need) refuse(CTX, "W capacity too small");

        size_t x_need = 0, x_bytes = 0;
        if (!mul_ok((size_t)SLOTS, (size_t)s.K, x_need) || !mul_ok(x_need, sizeof(uint16_t), x_bytes))
            refuse(CTX, "X size overflow");
        if (s.x_elems < x_need) refuse(CTX, "X capacity too small");

        size_t dyn_row = 0, dyn_need = 0, dyn_bytes = 0;
        if (!mul_ok(2u * (size_t)s.conv_K, (size_t)n_groups, dyn_row) ||
            !mul_ok((size_t)SLOTS, dyn_row, dyn_need) || !mul_ok(dyn_need, sizeof(float), dyn_bytes))
            refuse(CTX, "conv_dyn size overflow");
        if (s.conv_dyn_elems < dyn_need) refuse(CTX, "conv_dyn capacity too small");

        size_t base_need = 0, base_bytes = 0;
        if (!mul_ok(2u * (size_t)s.conv_K, (size_t)s.N, base_need) ||
            !mul_ok(base_need, sizeof(float), base_bytes))
            refuse(CTX, "conv_base size overflow");
        if (s.conv_base_elems < base_need) refuse(CTX, "conv_base capacity too small");

        size_t res_need = 0, res_bytes = 0;
        if (!mul_ok((size_t)SLOTS, (size_t)s.N, res_need) || !mul_ok(res_need, sizeof(float), res_bytes))
            refuse(CTX, "x_res size overflow");
        if (s.x_res_elems < res_need) refuse(CTX, "x_res capacity too small");

        ByteRange rw{}, rx{}, rd{}, rb{}, rres{};
        if (!make_range(s.W, w_need, rw) || !make_range(s.X, x_bytes, rx) ||
            !make_range(s.conv_dyn, dyn_bytes, rd) || !make_range(s.conv_base, base_bytes, rb) ||
            !make_range(s.x_res, res_bytes, rres))
            refuse(CTX, "pointer range overflow");
        if (ranges_overlap(rres, rw) || ranges_overlap(rres, rx) ||
            ranges_overlap(rres, rd) || ranges_overlap(rres, rb))
            refuse(CTX, "x_res overlaps an input buffer");

        return DspConv1ResidPlan(s, ntiles, KB, kbs, n_groups);
    }

    int N() const noexcept { return s_.N; }
    int K() const noexcept { return s_.K; }
    int conv_K() const noexcept { return s_.conv_K; }
    int conv_G() const noexcept { return s_.conv_G; }
    int n_groups() const noexcept { return n_groups_; }
    int ntiles() const noexcept { return ntiles_; }
    int KB() const noexcept { return KB_; }
    int kbs() const noexcept { return kbs_; }
    const uint8_t *W() const noexcept { return s_.W; }
    const uint16_t *X() const noexcept { return s_.X; }
    const float *conv_dyn() const noexcept { return s_.conv_dyn; }
    const float *conv_base() const noexcept { return s_.conv_base; }
    float *x_res() const noexcept { return s_.x_res; }

  private:
    DspConv1ResidPlan(const Conv1ResidSpec &s, int ntiles, int KB, int kbs, int n_groups) noexcept
        : s_(s), ntiles_(ntiles), KB_(KB), kbs_(kbs), n_groups_(n_groups) {}
    Conv1ResidSpec s_;
    int ntiles_, KB_, kbs_, n_groups_;
};

using DspQ8Conv1ResidPlan = DspConv1ResidPlan<false>;
using DspQ4Conv1ResidPlan = DspConv1ResidPlan<true>;

// Exact shared side-1 conv + residual epilogue helper (literal eval_conv_elem_dev arithmetic, NO mac!).
template <int FIXED_CONV_K>
inline void eval_conv1_resid_epilogue(const sycl::local_accessor<float, 1> &red, float v_self,
                                      const float *conv_dyn, const float *conv_base, float *x_res,
                                      int wg, int li, int N, int conv_K, int conv_G, int n_groups) noexcept {
    const int t = li >> 4;          // 0..7
    const int c_off = li & 15;      // 0..15
    const int c = wg * 16 + c_off;  // 0..N-1
    const int g = (conv_G == 16) ? wg : (c / conv_G);

    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(c);
    const float xr_old = x_res[idx];

    const size_t base_side_off = static_cast<size_t>(conv_K) * static_cast<size_t>(N); // side == 1
    const size_t k_ng = static_cast<size_t>(conv_K) * static_cast<size_t>(n_groups);
    const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + k_ng;                // side == 1

    float conv_acc = 0.0f;
    if constexpr (FIXED_CONV_K > 0) {
        static_assert(FIXED_CONV_K <= 8, "FIXED_CONV_K must be <= 8");
#pragma unroll
        for (int tap = 0; tap < FIXED_CONV_K; ++tap) {
            const float wb = conv_base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(N) +
                                       static_cast<size_t>(c)];
            const float wd = conv_dyn[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                      static_cast<size_t>(g)];
            const float w = wb + wd;
            const float xv = (tap == 0) ? v_self : ((t >= tap) ? red[li - tap * 16] : 0.0f);
            const float term = w * xv;
            conv_acc = (tap == 0) ? term : (conv_acc + term);
        }
    } else {
        for (int tap = 0; tap < conv_K; ++tap) {
            const float wb = conv_base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(N) +
                                       static_cast<size_t>(c)];
            const float wd = conv_dyn[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                      static_cast<size_t>(g)];
            const float w = wb + wd;
            const float xv = (tap == 0) ? v_self : ((t >= tap) ? red[li - tap * 16] : 0.0f);
            const float term = w * xv;
            conv_acc = (tap == 0) ? term : (conv_acc + term);
        }
    }
    x_res[idx] = xr_old + conv_acc;
}

template <int FIXED_CONV_K = 2>
struct DspQ8Conv1ResidK {
    static constexpr int T = dspreg::SLOTS;      // 8
    static constexpr int KS = 8;
    static constexpr int WG_ITEMS = dspreg::WG_ITEMS; // 128

    const uint8_t *W;
    const uint16_t *X;
    const float *conv_dyn;
    const float *conv_base;
    float *x_res;
    int N;
    int K;
    int KB;
    int kbs;
    int conv_K;
    int conv_G;
    int n_groups;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg;   // KS=8, NTW=1 -> 1 N-tile per WG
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

                const int kc = dspreg::TILE_K * (b0 + b);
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
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        // Exact incumbent ascending 8-part FP32 fold from +0.0f.
        // Only work-item `li` reads red[0*128 + li], so writing red[li] = v is race-free before barrier #2!
        float v = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            v = v + red[k2 * 128 + li];
        }
        red[li] = v;

        it.barrier(sycl::access::fence_space::local_space);

        eval_conv1_resid_epilogue<FIXED_CONV_K>(red, v, conv_dyn, conv_base, x_res,
                                                wg, li, N, conv_K, conv_G, n_groups);
    }
};

template <int FIXED_CONV_K = 2>
struct DspQ4Conv1ResidK {
    static constexpr int T = df2q4::SLOTS;      // 8
    static constexpr int KS = 8;
    static constexpr int WG_ITEMS = df2q4::WG_ITEMS; // 128

    const uint8_t *W;
    const uint16_t *X;
    const float *conv_dyn;
    const float *conv_base;
    float *x_res;
    int N;
    int K;
    int KB;
    int kbs;
    int conv_K;
    int conv_G;
    int n_groups;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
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
            float cur_d =
                static_cast<float>(sycl::bit_cast<sycl::half>(df2q4::detail::load_q4_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2q4::TILE_BYTES);

                const df2q4::detail::Uint4 nxt_q = df2q4::detail::load_q4_tile_codes(nx);
                const uint16_t nxt_d_bits = df2q4::detail::load_q4_tile_scale_bits(nx);

                const int kc = df2q4::TILE_K * (b0 + b);
                dspreg::detail::Short8 a0, a1;
                dspreg::detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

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

        float v = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            v = v + red[k2 * 128 + li];
        }
        red[li] = v;

        it.barrier(sycl::access::fence_space::local_space);

        eval_conv1_resid_epilogue<FIXED_CONV_K>(red, v, conv_dyn, conv_base, x_res,
                                                wg, li, N, conv_K, conv_G, n_groups);
    }
};

inline sycl::event launch_dsp_q8_conv1_resid(sycl::queue &q, const DspQ8Conv1ResidPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.ntiles()) * static_cast<size_t>(dspreg::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        if (plan.conv_K() == 2) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
                DspQ8Conv1ResidK<2>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                    plan.N(), plan.K(), plan.KB(), plan.kbs(),
                                    plan.conv_K(), plan.conv_G(), plan.n_groups(), red});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
                DspQ8Conv1ResidK<0>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                    plan.N(), plan.K(), plan.KB(), plan.kbs(),
                                    plan.conv_K(), plan.conv_G(), plan.n_groups(), red});
        }
    });
}

inline sycl::event launch_dsp_q4_conv1_resid(sycl::queue &q, const DspQ4Conv1ResidPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.ntiles()) * static_cast<size_t>(df2q4::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        if (plan.conv_K() == 2) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
                DspQ4Conv1ResidK<2>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                    plan.N(), plan.K(), plan.KB(), plan.kbs(),
                                    plan.conv_K(), plan.conv_G(), plan.n_groups(), red});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
                DspQ4Conv1ResidK<0>{plan.W(), plan.X(), plan.conv_dyn(), plan.conv_base(), plan.x_res(),
                                    plan.N(), plan.K(), plan.KB(), plan.kbs(),
                                    plan.conv_K(), plan.conv_G(), plan.n_groups(), red});
        }
    });
}

// ============================================================================================================
// #60C-3: Register-Resident Unrolled MV=9 NormBothRegK + Fused FinalNormCast16K (E = 2304, WG = 256)
// ============================================================================================================

inline constexpr int NORM_WG = 256;
inline constexpr int NORM_MV = 9;
inline constexpr int NORM_E_CANON = NORM_WG * NORM_MV; // 2304

struct NormBothRegSpec {
    const float *x = nullptr;
    size_t x_elems = 0;
    const float *wn = nullptr;
    size_t wn_elems = 0;
    float *out_f32 = nullptr;
    size_t out_f32_elems = 0;
    sycl::half *out_h16 = nullptr;
    size_t out_h16_elems = 0;
    int B = 8;
    int E = NORM_E_CANON;
    float eps = 1e-6f;
};

class NormBothRegPlan {
  public:
    NormBothRegPlan() = delete;
    NormBothRegPlan(const NormBothRegPlan &) = default;
    NormBothRegPlan(NormBothRegPlan &&) = default;
    NormBothRegPlan &operator=(const NormBothRegPlan &) = delete;
    NormBothRegPlan &operator=(NormBothRegPlan &&) = delete;

    static NormBothRegPlan make(const NormBothRegSpec &s) {
        using namespace detail;
        constexpr const char *CTX = "NormBothRegPlan";
        if (s.B < 1 || s.B > 16) refuse(CTX, "B out of [1, 16]");
        if (s.E != NORM_E_CANON) refuse(CTX, "E must be canonical 2304");
        if (!aligned(s.x, 4) || !aligned(s.wn, 4) || !aligned(s.out_f32, 4) || !aligned(s.out_h16, 2))
            refuse(CTX, "null or misaligned pointer");
        const size_t be = (size_t)s.B * (size_t)NORM_E_CANON;
        if (s.x_elems < be || s.wn_elems < (size_t)NORM_E_CANON ||
            s.out_f32_elems < be || s.out_h16_elems < be)
            refuse(CTX, "buffer capacity too small");
        ByteRange rx{}, rw{}, rf{}, rh{};
        if (!make_range(s.x, be * sizeof(float), rx) ||
            !make_range(s.wn, (size_t)NORM_E_CANON * sizeof(float), rw) ||
            !make_range(s.out_f32, be * sizeof(float), rf) ||
            !make_range(s.out_h16, be * sizeof(sycl::half), rh))
            refuse(CTX, "pointer range overflow");
        if (ranges_overlap(rf, rh) || ranges_overlap(rf, rw) ||
            ranges_overlap(rh, rx) || ranges_overlap(rh, rw) ||
            (static_cast<const void *>(s.out_f32) != static_cast<const void *>(s.x) && ranges_overlap(rf, rx)))
            refuse(CTX, "overlapping buffers");
        return NormBothRegPlan(s);
    }

    const float *x() const noexcept { return s_.x; }
    const float *wn() const noexcept { return s_.wn; }
    float *out_f32() const noexcept { return s_.out_f32; }
    sycl::half *out_h16() const noexcept { return s_.out_h16; }
    int B() const noexcept { return s_.B; }
    float eps() const noexcept { return s_.eps; }

  private:
    explicit NormBothRegPlan(const NormBothRegSpec &s) noexcept : s_(s) {}
    NormBothRegSpec s_;
};

// Register-resident canonical E=2304 NormBothRegK: explicit named SSA scalars x0..x8 & w0..w8
// (guarantees 0 B private memory, 0 B spill, grf_size<128>, 1 local barrier, 0-ULP vs NormBothK).
struct NormBothRegK {
    static constexpr int WG = NORM_WG;
    static constexpr int E_FIXED = NORM_E_CANON;

    const float *x;
    const float *wn;
    float *out_f32;
    sycl::half *out_h16;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(t) * static_cast<size_t>(E_FIXED);
        float *of = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(E_FIXED);
        sycl::half *oh = out_h16 + static_cast<size_t>(t) * static_cast<size_t>(E_FIXED);

        // Preload all 9 x values and 9 norm weights into named SSA registers (no arrays -> 0 B priv).
        const float x0 = xr[li + 0 * WG];
        const float x1 = xr[li + 1 * WG];
        const float x2 = xr[li + 2 * WG];
        const float x3 = xr[li + 3 * WG];
        const float x4 = xr[li + 4 * WG];
        const float x5 = xr[li + 5 * WG];
        const float x6 = xr[li + 6 * WG];
        const float x7 = xr[li + 7 * WG];
        const float x8 = xr[li + 8 * WG];

        const float w0 = wn[li + 0 * WG];
        const float w1 = wn[li + 1 * WG];
        const float w2 = wn[li + 2 * WG];
        const float w3 = wn[li + 3 * WG];
        const float w4 = wn[li + 4 * WG];
        const float w5 = wn[li + 5 * WG];
        const float w6 = wn[li + 6 * WG];
        const float w7 = wn[li + 7 * WG];
        const float w8 = wn[li + 8 * WG];

        // Exact NormBothK arithmetic: ascending u=0..8, ss += xv * xv (NO mac/FMA substitution!).
        float ss = 0.0f;
        ss += x0 * x0;
        ss += x1 * x1;
        ss += x2 * x2;
        ss += x3 * x3;
        ss += x4 * x4;
        ss += x5 * x5;
        ss += x6 * x6;
        ss += x7 * x7;
        ss += x8 * x8;

        const float tot = detail::wg_sum_once<WG>(it, ss, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E_FIXED) + eps);

        auto emit = [&](int u, float xv, float wv) {
            const int i = li + u * WG;
            const float v = (xv * scale) * wv;
            of[i] = v;
            oh[i] = static_cast<sycl::half>(v);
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

inline sycl::event launch_norm_both_reg(sycl::queue &q, const NormBothRegPlan &plan) {
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NormBothRegK::WG / SG_SIZE, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(plan.B()) * NormBothRegK::WG),
                              sycl::range<1>(NormBothRegK::WG)),
            NormBothRegK{plan.x(), plan.wn(), plan.out_f32(), plan.out_h16(), plan.eps(), slm});
    });
}

// Fused Final RMSNorm + Padded FP16 Cast (replaces ops::rms_norm + df2fast::CastPadF32ToH16K):
//   - WG r=0..7 computes exact ops::rms_norm y[r][i] (using mac(s, x, x) to match ops::rms_norm!).
//   - Simultaneously writes padded xh16[0..7][i]:
//       * r in [1, n_draft]: xh16[r - 1][i] = half(v)
//       * r in [n_draft+1, 7]: xh16[r - 1][i] = half(0.0f)
//       * r == 0: xh16[7][i] = half(0.0f)
struct FinalNormCast16Spec {
    const float *x = nullptr;
    size_t x_elems = 0;
    const float *wn = nullptr;       // optional norm weight [2304] (matches ops::rms_norm)
    size_t wn_elems = 0;
    float *y = nullptr;              // FP32 output [8][2304]
    size_t y_elems = 0;
    sycl::half *xh16 = nullptr;      // padded FP16 output [8][2304]
    size_t xh16_elems = 0;
    int B = 8;
    int E = NORM_E_CANON;
    int n_draft = 7;                 // in [1, B - 1]
    float eps = 1e-6f;
};

class FinalNormCast16Plan {
  public:
    FinalNormCast16Plan() = delete;
    FinalNormCast16Plan(const FinalNormCast16Plan &) = default;
    FinalNormCast16Plan(FinalNormCast16Plan &&) = default;
    FinalNormCast16Plan &operator=(const FinalNormCast16Plan &) = delete;
    FinalNormCast16Plan &operator=(FinalNormCast16Plan &&) = delete;

    static FinalNormCast16Plan make(const FinalNormCast16Spec &s) {
        using namespace detail;
        constexpr const char *CTX = "FinalNormCast16Plan";
        if (s.B != 8) refuse(CTX, "B must be canonical 8");
        if (s.E != NORM_E_CANON) refuse(CTX, "E must be canonical 2304");
        if (s.n_draft < 1 || s.n_draft > s.B - 1) refuse(CTX, "n_draft out of [1, 7]");
        if (!aligned(s.x, 4) || !aligned(s.y, 4) || !aligned(s.xh16, 2))
            refuse(CTX, "null or misaligned pointer");
        if (s.wn && !aligned(s.wn, 4)) refuse(CTX, "wn misaligned");

        const size_t be = (size_t)s.B * (size_t)NORM_E_CANON;
        if (s.x_elems < be || s.y_elems < be || s.xh16_elems < be) refuse(CTX, "buffer capacity too small");
        if (s.wn && s.wn_elems < (size_t)NORM_E_CANON) refuse(CTX, "wn capacity too small");

        ByteRange rx{}, rw{}, ry{}, rh{};
        if (!make_range(s.x, be * sizeof(float), rx) ||
            !make_range(s.y, be * sizeof(float), ry) ||
            !make_range(s.xh16, be * sizeof(sycl::half), rh))
            refuse(CTX, "pointer range overflow");
        if (s.wn && !make_range(s.wn, (size_t)NORM_E_CANON * sizeof(float), rw))
            refuse(CTX, "wn range overflow");
        if (ranges_overlap(ry, rh) || ranges_overlap(rh, rx) ||
            (static_cast<const void *>(s.y) != static_cast<const void *>(s.x) && ranges_overlap(ry, rx)) ||
            (s.wn && (ranges_overlap(ry, rw) || ranges_overlap(rh, rw))))
            refuse(CTX, "overlapping buffers");
        return FinalNormCast16Plan(s);
    }

    const float *x() const noexcept { return s_.x; }
    const float *wn() const noexcept { return s_.wn; }
    float *y() const noexcept { return s_.y; }
    sycl::half *xh16() const noexcept { return s_.xh16; }
    int B() const noexcept { return s_.B; }
    int n_draft() const noexcept { return s_.n_draft; }
    float eps() const noexcept { return s_.eps; }

  private:
    explicit FinalNormCast16Plan(const FinalNormCast16Spec &s) noexcept : s_(s) {}
    FinalNormCast16Spec s_;
};

struct FinalNormCast16K {
    static constexpr int WG = NORM_WG;
    static constexpr int E_FIXED = NORM_E_CANON;
    static constexpr int B_FIXED = 8;

    const float *x;
    const float *wn;
    float *y;
    sycl::half *xh16;
    int n_draft;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_SIZE>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int r = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(E_FIXED);
        float *yr = y + static_cast<size_t>(r) * static_cast<size_t>(E_FIXED);

        const int h_row = (r == 0) ? (B_FIXED - 1) : (r - 1);
        const bool active_h = (r >= 1 && r <= n_draft);
        sycl::half *hr = xh16 + static_cast<size_t>(h_row) * static_cast<size_t>(E_FIXED);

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

        // Exact ops::rms_norm reduction (uses mac(s, x, x) in BOTH FMA and -DINK_NO_FMA!).
        float s = 0.0f;
        s = mac(s, x0, x0);
        s = mac(s, x1, x1);
        s = mac(s, x2, x2);
        s = mac(s, x3, x3);
        s = mac(s, x4, x4);
        s = mac(s, x5, x5);
        s = mac(s, x6, x6);
        s = mac(s, x7, x7);
        s = mac(s, x8, x8);

        const float tot = detail::wg_sum_once<WG>(it, s, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E_FIXED) + eps);

        const sycl::half hzero = static_cast<sycl::half>(0.0f);
        auto emit = [&](int u, float xv, float wv) {
            const int i = li + u * WG;
            const float v = wn ? ((xv * scale) * wv) : (xv * scale);
            yr[i] = v;
            hr[i] = active_h ? static_cast<sycl::half>(v) : hzero;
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

inline sycl::event launch_final_norm_cast16(sycl::queue &q, const FinalNormCast16Plan &plan) {
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(FinalNormCast16K::WG / SG_SIZE, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(plan.B()) * FinalNormCast16K::WG),
                              sycl::range<1>(FinalNormCast16K::WG)),
            FinalNormCast16K{plan.x(), plan.wn(), plan.y(), plan.xh16(), plan.n_draft(), plan.eps(), slm});
    });
}

} // namespace ink::w60c
