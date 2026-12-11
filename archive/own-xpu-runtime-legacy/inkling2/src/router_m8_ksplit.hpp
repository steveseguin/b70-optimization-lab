#pragma once
// router_m8_ksplit.hpp: Win #51D — Single-Pass Parallel K-Split Certified K_F32H Router GEMV (M = 1..8).
//
// Motivation:
//   In src/engine.hpp, router_wide_on caps at M <= 7, forcing M = 8 (DFlash2 k=7) to fall back to mm()'s
//   2-block mr = 4 pass (reading the 589,824 B K_F32H router matrix [128 x 2304] twice/layer -> ~88 GB/s).
//   Even at M = 2..7, single-SG-per-row GemvMR launches only 128 SGs across Arc Pro B70's 32 Xe2 cores
//   (4 SGs/core -> severe MLP under-utilization).
//
// Design (100% 0-ULP bit-exact with M=1 Gemv1R & M=2..8 GemvMR<pl::F32H> in both FMA and -DINK_NO_FMA):
//   - 1 work-group per output row (`rows` WGs = 128 WGs), `nsg` sub-groups of 16 lanes per WG:
//       * Arm::KSPLIT4: nsg = min(J, 4) -> 128 x 4 = 512 SGs (16 SGs/Xe2-core, 64 work-items/WG).
//       * Arm::KSPLIT5: nsg = min(J, 5) -> 128 x 5 = 640 SGs (20 SGs/Xe2-core, 1 chunk/SG exact balance at cols=2304).
//   - Each SG computes exact 32-element chunk sums c = lane + 16*jj for jj = j, j+nsg, ... < J (streaming
//     8 K_F32H weights at a time -> ~36 GRFs << 128, 0 B private, 0 B spill, grf_size<128>), reading W ONCE
//     across all M tokens and writing chunk sums to conflict-free SLM [J][M][16] (<= 2,560 B at 2304 x M=8).
//   - After group_barrier(), all `nsg` SGs reduce distinct tokens m = j, j+nsg, ... < M in parallel:
//     exact ascending jj = 0..J-1 per-lane sum from +0.0f -> fixed 16-lane XOR butterfly sg_sum -> y[m*ldy + r].
//
// Host-only verification: define INK_RKS_HOST_ONLY before including to compile Plan validation and host
// reference emulators under pure C++20 without SYCL. Zero macros are left defined by this header.

#ifndef INK_RKS_HOST_ONLY
#include "gemv2.hpp"
#else
#include "cert_layout.hpp"
#endif

#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::rks {

inline constexpr int SG_SIZE = 16;
inline constexpr int CHUNK_COLS = 32;
inline constexpr int COLS_ALIGN = 64;
inline constexpr int MAX_M = 8;
inline constexpr int MAX_J = 16;
inline constexpr int MAX_COLS = MAX_J * SG_SIZE * CHUNK_COLS; // 8192
inline constexpr int MAX_ROWS = 1 << 20;

enum class Arm : int { KSPLIT4 = 4, KSPLIT5 = 5 };

struct Spec {
    const uint8_t *w = nullptr; // K_F32H packed uint16_t weights [rows][cols]
    size_t w_bytes = 0;
    const float *x = nullptr;   // FP32 activations [M][ldx]
    size_t x_floats = 0;
    int ldx = 0;
    float *y = nullptr;         // FP32 output logits [M][ldy]
    size_t y_floats = 0;
    int ldy = 0;
    int rows = 0;
    int cols = 0;
    int M = 0;
};

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a == 0); }

struct Range {
    uintptr_t a = 0;
    uintptr_t b = 0;
};

inline bool overlap(const Range &x, const Range &y) noexcept { return x.a < y.b && y.a < x.b; }

inline bool make_range(const void *p, size_t n, Range &r) noexcept {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (n > UINTPTR_MAX - a) return false;
    r = Range{a, a + n};
    return true;
}

[[noreturn]] inline void refuse(const char *what) {
    throw std::invalid_argument(std::string("rks::RouterKSplitPlan: ") + what);
}

} // namespace detail

// Immutable, host-validated launch plan (fail-closed; default-init and assignment deleted).
class RouterKSplitPlan {
public:
    RouterKSplitPlan() = delete;
    RouterKSplitPlan(const RouterKSplitPlan &) = default;
    RouterKSplitPlan(RouterKSplitPlan &&) = default;
    RouterKSplitPlan &operator=(const RouterKSplitPlan &) = delete;
    RouterKSplitPlan &operator=(RouterKSplitPlan &&) = delete;

    static RouterKSplitPlan make(const Spec &s, Arm arm = Arm::KSPLIT4) {
        using namespace detail;
        if (arm != Arm::KSPLIT4 && arm != Arm::KSPLIT5) refuse("invalid arm (expected KSPLIT4 or KSPLIT5)");
        if (s.M < 1 || s.M > MAX_M) refuse("M must be in [1, 8]");
        if (s.rows <= 0 || s.rows > MAX_ROWS) refuse("rows out of [1, 1<<20]");
        if (s.cols <= 0 || s.cols > MAX_COLS || (s.cols % COLS_ALIGN) != 0)
            refuse("cols must be in 64..8192 and multiple of 64");
        if (s.ldx < s.cols || (s.ldx % 4) != 0) refuse("ldx must be >= cols and multiple of 4");
        if (s.ldy < s.rows) refuse("ldy must be >= rows");

        if (!aligned(s.w, 16)) refuse("W must be 16-byte aligned");
        if (!aligned(s.x, 16)) refuse("x must be 16-byte aligned");
        if (!aligned(s.y, 4)) refuse("y must be 4-byte aligned");

        size_t w_elems = 0, w_need = 0;
        if (!mul_ok((size_t)s.rows, (size_t)s.cols, w_elems) || !mul_ok(w_elems, 2u, w_need))
            refuse("W byte size overflow");
        if (s.w_bytes < w_need) refuse("W capacity too small");

        size_t x_off = 0, x_need = 0, x_bytes = 0;
        if (!mul_ok((size_t)(s.M - 1), (size_t)s.ldx, x_off) || !add_ok(x_off, (size_t)s.cols, x_need) ||
            !mul_ok(x_need, sizeof(float), x_bytes))
            refuse("x size overflow");
        if (s.x_floats < x_need) refuse("x capacity too small");

        size_t y_off = 0, y_need = 0, y_bytes = 0;
        if (!mul_ok((size_t)(s.M - 1), (size_t)s.ldy, y_off) || !add_ok(y_off, (size_t)s.rows, y_need) ||
            !mul_ok(y_need, sizeof(float), y_bytes))
            refuse("y size overflow");
        if (s.y_floats < y_need) refuse("y capacity too small");

        Range rw{}, rx{}, ry{};
        if (!make_range(s.w, w_need, rw) || !make_range(s.x, x_bytes, rx) || !make_range(s.y, y_bytes, ry))
            refuse("pointer range overflow");
        if (overlap(ry, rw) || overlap(ry, rx)) refuse("y overlaps W or x");

        const int nc = s.cols / CHUNK_COLS;
        const int J = (nc + SG_SIZE - 1) / SG_SIZE;
        if (J < 1 || J > MAX_J) refuse("chunk turn count J out of [1, 16]");
        const int max_sgs = static_cast<int>(arm);
        const int nsg = (J < max_sgs) ? J : max_sgs;

        return RouterKSplitPlan(s.w, s.x, s.y, s.rows, s.cols, s.ldx, s.ldy, s.M, J, nsg, arm);
    }

    const uint8_t *w() const noexcept { return w_; }
    const float *x() const noexcept { return x_; }
    float *y() const noexcept { return y_; }
    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    int ldx() const noexcept { return ldx_; }
    int ldy() const noexcept { return ldy_; }
    int M() const noexcept { return M_; }
    int J() const noexcept { return J_; }
    int nsg() const noexcept { return nsg_; }
    Arm arm() const noexcept { return arm_; }
    size_t local_size() const noexcept { return (size_t)nsg_ * (size_t)SG_SIZE; }
    size_t global_size() const noexcept { return (size_t)rows_ * local_size(); }
    size_t slm_floats() const noexcept { return (size_t)J_ * (size_t)M_ * (size_t)SG_SIZE; }
    size_t slm_bytes() const noexcept { return slm_floats() * sizeof(float); }

private:
    RouterKSplitPlan(const uint8_t *w, const float *x, float *y, int rows, int cols, int ldx, int ldy, int M,
                     int J, int nsg, Arm arm) noexcept
        : w_(w), x_(x), y_(y), rows_(rows), cols_(cols), ldx_(ldx), ldy_(ldy), M_(M), J_(J), nsg_(nsg), arm_(arm) {}

    const uint8_t *w_;
    const float *x_;
    float *y_;
    int rows_, cols_, ldx_, ldy_, M_, J_, nsg_;
    Arm arm_;
};

// ---- Pure-C++ Host Reference Emulation (0-ULP oracle for Tier-0 ASan+UBSan verification) -----------------------

namespace host_ref {

inline float host_mac(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}

// Exact 16-lane XOR butterfly reduction matching ink::sg_sum (gemv.hpp:20-23).
inline float sg_sum16(const float lane_v[SG_SIZE]) noexcept {
    float v[SG_SIZE];
    for (int l = 0; l < SG_SIZE; ++l) v[l] = lane_v[l];
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float next[SG_SIZE];
        for (int l = 0; l < SG_SIZE; ++l) next[l] = v[l] + v[l ^ o];
        for (int l = 0; l < SG_SIZE; ++l) v[l] = next[l];
    }
    return v[0];
}

// Emulates RouterKSplitPlan (parallel SG chunks -> SLM[J][M][16] -> ascending jj=0..J-1 -> XOR butterfly).
inline void eval_ksplit(const RouterKSplitPlan &p) noexcept {
    const int nc = p.cols() / CHUNK_COLS;
    const int J = p.J(), M = p.M(), nsg = p.nsg();
    for (int r = 0; r < p.rows(); ++r) {
        const uint8_t *w_row = p.w() + (size_t)r * (size_t)p.cols() * 2u;
        float slm[MAX_J][MAX_M][SG_SIZE]{};

        for (int j = 0; j < nsg; ++j) {
            for (int jj = j; jj < J; jj += nsg) {
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int c = lane + jj * SG_SIZE;
                    if (c >= nc) continue;
                    float s[MAX_M]{};
                    for (int q = 0; q < 4; ++q) {
                        uint32_t vw[4];
                        std::memcpy(vw, w_row + (size_t)c * 64u + (size_t)q * 16u, 16u);
                        float o[8];
                        for (int k = 0; k < 4; ++k) {
                            o[2 * k] = cert::f32_even_from_pair(vw[k]);
                            o[2 * k + 1] = cert::f32_odd_from_pair(vw[k]);
                        }
                        for (int m = 0; m < M; ++m) {
                            const float *xm = p.x() + (size_t)m * (size_t)p.ldx() + (size_t)c * 32u + (size_t)q * 8u;
                            for (int i = 0; i < 8; ++i) s[m] = host_mac(s[m], o[i], xm[i]);
                        }
                    }
                    for (int m = 0; m < M; ++m) slm[jj][m][lane] = s[m];
                }
            }
        }

        for (int m = 0; m < M; ++m) {
            float acc[SG_SIZE];
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                float a = 0.0f;
                for (int jj = 0; jj < J; ++jj) {
                    if (lane + jj * SG_SIZE < nc) a += slm[jj][m][lane];
                }
                acc[lane] = a;
            }
            p.y()[(size_t)m * (size_t)p.ldy() + (size_t)r] = sg_sum16(acc);
        }
    }
}

} // namespace host_ref

// ---- Device SYCL Kernel (grf_size<128>, 0 B private, 0 B spill, 0-ULP bit-exact) -------------------------------

#ifndef INK_RKS_HOST_ONLY

template <int M>
struct RouterKSplitKernel {
    static_assert(M >= 1 && M <= MAX_M, "RouterKSplitKernel: M must be in 1..8");

    const uint8_t *W;
    const float *x;
    float *y;
    int cols;
    int ldx;
    int ldy;
    int J;
    int nsg;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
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
                    const sycl::vec<uint32_t, 4> vw =
                        *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(wc + 4 * q);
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
                        const sycl::vec<float, 4> x0 = *reinterpret_cast<const sycl::vec<float, 4> *>(xm);
                        const sycl::vec<float, 4> x1 = *reinterpret_cast<const sycl::vec<float, 4> *>(xm + 4);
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

        for (int m = j; m < M; m += nsg) {
            float acc = 0.0f;
            for (int jj = 0; jj < J; ++jj) {
                if (lane + (jj << 4) < nc) {
                    acc += slm[((size_t)jj * (size_t)M + (size_t)m) * (size_t)SG_SIZE + (size_t)lane];
                }
            }
            const float v = sg_sum(sg, acc);
            if (lane == 0) y[(size_t)m * (size_t)ldy + (size_t)r] = v;
        }
    }
};

template <int M>
inline sycl::event launch_m(sycl::queue &q, const RouterKSplitPlan &plan) {
    if (plan.M() != M) throw std::invalid_argument("rks::launch_m: plan M mismatch");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(plan.slm_floats(), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.global_size()), sycl::range<1>(plan.local_size())),
                       RouterKSplitKernel<M>{plan.w(), plan.x(), plan.y(), plan.cols(), plan.ldx(), plan.ldy(),
                                             plan.J(), plan.nsg(), slm});
    });
}

template <int M_LO = 1, int M_HI = MAX_M>
inline sycl::event launch(sycl::queue &q, const RouterKSplitPlan &plan) {
    static_assert(M_LO >= 1 && M_HI <= MAX_M && M_LO <= M_HI, "rks::launch: invalid [M_LO, M_HI]");
    auto go = [&]<int MM>() -> sycl::event {
        if constexpr (M_LO <= MM && MM <= M_HI) return launch_m<MM>(q, plan);
        else throw std::invalid_argument("rks::launch: M outside [M_LO, M_HI]");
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
    default: throw std::invalid_argument("rks::launch: M must be in 1..8");
    }
}

#endif // INK_RKS_HOST_ONLY

} // namespace ink::rks
