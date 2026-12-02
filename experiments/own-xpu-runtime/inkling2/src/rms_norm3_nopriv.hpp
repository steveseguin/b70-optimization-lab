// rms_norm3_nopriv.hpp: Mega-Win #57D — Zero-Private-Stack 3-Job RMSNorm Kernel (RmsNorm3NoPrivK).
//
// Problem solved:
//   Incumbent fz::rms_norm_multi (src/fused.hpp:1965-2034) captures an 8-element NormJob array, a WarmSet, and
//   C-arrays `float xv[9], wv[9]`, causing IGC to allocate 8,960 B/SIMD16-thread of private stack even though
//   `rms_norm3` (src/engine.hpp:4992, 24 launches/step) runs exactly 3 jobs with zero warm work.
//
// Design (0 B private memory, 0 B spill, 128 GRFs, 64 B SLM, 1 barrier):
//   - Flat scalar/pointer fields for the 3 jobs (x0/x1/x2, y0/y1/y2, w0/w1/w2, yl0/yl1/yl2, ldx0/1/2, ldy0/1/2)
//     — ZERO C-arrays in the kernel functor, ZERO WarmSet, and ZERO [&] lambdas capturing `this`!
//   - Plain local scalar registers (xv0..xv8, wv0..wv8) on the hot n <= 9 * 256 (2304) path (RmsNorm3NoPrivK<true>),
//     and standalone `[[gnu::always_inline]]` free helpers (matching MixLiveNoPrivK's 0 B private pattern).
//   - General strided fallback (RmsNorm3NoPrivK<false>) for n > 2304, also 0 B private / 0 B spill.
//   - Single-barrier wg_sum_1bar (eliminates ops::wg_sum's redundant closing barrier since SLM is never reused).
//   - 100% 0-ULP bit-exact to fz::rms_norm_multi in BOTH FMA and -DINK_NO_FMA (when built with standard repo flags
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt): exact per-lane mac order, sg_sum xor butterfly (8,4,2,1),
//     ascending sub-group sum, 1.0f / sqrt(tot / n + eps), (x * scale) * w, and optional xlane output `yl`.
//
// Define INK_RMS3NP_HOST_ONLY before including to use Plan validation and the pure-host reference without SYCL.
#pragma once

#include "xlane.hpp"

#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifndef INK_RMS3NP_HOST_ONLY
#include "gemv.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace ink::rms3np {

inline constexpr int NJOBS = 3;
inline constexpr int OPS_WG = 256;
inline constexpr int SG_SIZE = 16;
inline constexpr int NSG = OPS_WG / SG_SIZE; // 16
inline constexpr int MV = 9;                 // 9 * 256 = 2304 (exact Inkling-2 E)
inline constexpr int UNROLL_MAX_N = MV * OPS_WG;
inline constexpr int MAX_N = 65536;
inline constexpr int MAX_NROWS = 65536;

namespace detail {

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(msg);
}

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool no_addr_wrap(const void *p, size_t bytes) noexcept {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return bytes <= std::numeric_limits<uintptr_t>::max() - lo;
}

inline bool spans_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

inline float host_mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}

inline float host_sg_sum(const std::array<float, SG_SIZE> &lane_acc) noexcept {
    std::array<float, SG_SIZE> cur = lane_acc;
    std::array<float, SG_SIZE> nxt{};
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        for (int l = 0; l < SG_SIZE; ++l) nxt[(size_t)l] = cur[(size_t)l] + cur[(size_t)(l ^ o)];
        cur = nxt;
    }
    return cur[0];
}

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

struct Job {
    const float *x = nullptr;
    size_t x_cap = 0;         // capacity in floats (>= (nrows - 1) * ldx + n)
    float *y = nullptr;       // optional if yl != nullptr; else required
    size_t y_cap = 0;         // capacity in floats (>= (nrows - 1) * ldy + n)
    const float *w = nullptr; // optional [n] RMSNorm weights
    size_t w_cap = 0;         // capacity in floats (>= n if w != nullptr)
    int ldx = 0;              // row stride of x in floats (>= n)
    int ldy = 0;              // row stride of y in floats (>= n if y != nullptr)
    float *yl = nullptr;      // optional [nrows * xlane_floats(n)] lane-order output
    size_t yl_cap = 0;        // capacity in floats (>= nrows * xlane_floats(n) if yl != nullptr)
};

struct Spec {
    Job j0{};
    Job j1{};
    Job j2{};
    int n = 0;        // row length in [1, 65536] (multiple of 32 if any yl != nullptr)
    int nrows = 0;    // rows per job in [1, 65536]
    float eps = 1e-6f;
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s) {
        using namespace detail;
        require(s.n >= 1 && s.n <= MAX_N, "rms3np::Plan: n out of range [1, 65536]");
        require(s.nrows >= 1 && s.nrows <= MAX_NROWS, "rms3np::Plan: nrows out of range [1, 65536]");
        require(std::isfinite(s.eps) && s.eps >= 0.0f, "rms3np::Plan: eps must be finite and >= 0");

        const size_t n_sz = static_cast<size_t>(s.n);
        const size_t nr_sz = static_cast<size_t>(s.nrows);
        const size_t lxl = ink::xlane_floats(s.n);

        const Job *jobs[NJOBS] = {&s.j0, &s.j1, &s.j2};
        size_t x_need_b[NJOBS]{}, y_need_b[NJOBS]{}, w_need_b[NJOBS]{}, yl_need_b[NJOBS]{};

        for (int k = 0; k < NJOBS; ++k) {
            const Job &jb = *jobs[k];
            require(jb.x != nullptr && aligned_ok(jb.x, alignof(float)), "rms3np::Plan: x null or misaligned");
            require(jb.y != nullptr || jb.yl != nullptr, "rms3np::Plan: at least one of y or yl must be non-null");
            require(jb.ldx >= s.n, "rms3np::Plan: ldx < n");

            size_t x_span = 0u, x_need = 0u, x_full = 0u, x_cap_b = 0u;
            require(mul_ok(nr_sz - 1u, static_cast<size_t>(jb.ldx), x_span) &&
                        add_ok(x_span, n_sz, x_need) &&
                        mul_ok(nr_sz, static_cast<size_t>(jb.ldx), x_full) &&
                        mul_ok(jb.x_cap, sizeof(float), x_cap_b) &&
                        mul_ok(x_need, sizeof(float), x_need_b[k]),
                    "rms3np::Plan: x size overflow");
            require(jb.x_cap >= x_need, "rms3np::Plan: x_cap too small");
            require(no_addr_wrap(jb.x, x_cap_b), "rms3np::Plan: x address wrap");

            if (jb.y != nullptr) {
                require(aligned_ok(jb.y, alignof(float)), "rms3np::Plan: y misaligned");
                require(jb.ldy >= s.n, "rms3np::Plan: ldy < n");
                size_t y_span = 0u, y_need = 0u, y_full = 0u, y_cap_b = 0u;
                require(mul_ok(nr_sz - 1u, static_cast<size_t>(jb.ldy), y_span) &&
                            add_ok(y_span, n_sz, y_need) &&
                            mul_ok(nr_sz, static_cast<size_t>(jb.ldy), y_full) &&
                            mul_ok(jb.y_cap, sizeof(float), y_cap_b) &&
                            mul_ok(y_need, sizeof(float), y_need_b[k]),
                        "rms3np::Plan: y size overflow");
                require(jb.y_cap >= y_need, "rms3np::Plan: y_cap too small");
                require(no_addr_wrap(jb.y, y_cap_b), "rms3np::Plan: y address wrap");
            }
            if (jb.w != nullptr) {
                require(aligned_ok(jb.w, alignof(float)), "rms3np::Plan: w misaligned");
                size_t w_cap_b = 0u;
                require(mul_ok(jb.w_cap, sizeof(float), w_cap_b) &&
                            mul_ok(n_sz, sizeof(float), w_need_b[k]),
                        "rms3np::Plan: w size overflow");
                require(jb.w_cap >= n_sz, "rms3np::Plan: w_cap < n");
                require(no_addr_wrap(jb.w, w_cap_b), "rms3np::Plan: w address wrap");
            }
            if (jb.yl != nullptr) {
                require((s.n % 32) == 0, "rms3np::Plan: yl requires n % 32 == 0");
                require(aligned_ok(jb.yl, alignof(float)), "rms3np::Plan: yl misaligned");
                size_t yl_need = 0u, yl_cap_b = 0u;
                require(mul_ok(nr_sz, lxl, yl_need) &&
                            mul_ok(jb.yl_cap, sizeof(float), yl_cap_b) &&
                            mul_ok(yl_need, sizeof(float), yl_need_b[k]),
                        "rms3np::Plan: yl size overflow");
                require(jb.yl_cap >= yl_need, "rms3np::Plan: yl_cap too small");
                require(no_addr_wrap(jb.yl, yl_cap_b), "rms3np::Plan: yl address wrap");
            }
        }

        // Strict non-overlap checks across all 3 jobs' outputs vs inputs and outputs vs outputs.
        // Exact same-job in-place (y_a == x_a && ldy_a == ldx_a) is allowed; all other overlaps are rejected.
        for (int a = 0; a < NJOBS; ++a) {
            const Job &ja = *jobs[a];
            for (int b = 0; b < NJOBS; ++b) {
                const Job &jb = *jobs[b];
                if (ja.y != nullptr) {
                    const bool exact_inplace = (a == b && ja.y == jb.x && ja.ldy == jb.ldx);
                    if (!exact_inplace) {
                        require(!spans_overlap(ja.y, y_need_b[a], jb.x, x_need_b[b]),
                                "rms3np::Plan: y overlaps x (partial or cross-job)");
                    }
                    if (jb.w != nullptr) {
                        require(!spans_overlap(ja.y, y_need_b[a], jb.w, w_need_b[b]), "rms3np::Plan: y overlaps w");
                    }
                    if (jb.yl != nullptr) {
                        require(!spans_overlap(ja.y, y_need_b[a], jb.yl, yl_need_b[b]), "rms3np::Plan: y overlaps yl");
                    }
                    if (a != b && jb.y != nullptr) {
                        require(!spans_overlap(ja.y, y_need_b[a], jb.y, y_need_b[b]), "rms3np::Plan: y overlaps y");
                    }
                }
                if (ja.yl != nullptr) {
                    require(!spans_overlap(ja.yl, yl_need_b[a], jb.x, x_need_b[b]), "rms3np::Plan: yl overlaps x");
                    if (jb.w != nullptr) {
                        require(!spans_overlap(ja.yl, yl_need_b[a], jb.w, w_need_b[b]), "rms3np::Plan: yl overlaps w");
                    }
                    if (a != b && jb.yl != nullptr) {
                        require(!spans_overlap(ja.yl, yl_need_b[a], jb.yl, yl_need_b[b]), "rms3np::Plan: yl overlaps yl");
                    }
                }
            }
        }

        size_t total_wg = 0u, total_wi = 0u;
        require(mul_ok(static_cast<size_t>(NJOBS), nr_sz, total_wg) &&
                    mul_ok(total_wg, static_cast<size_t>(OPS_WG), total_wi) &&
                    total_wi <= static_cast<size_t>(INT_MAX),
                "rms3np::Plan: launch grid overflow");

        return Plan(s, lxl, total_wi);
    }

    const Spec &spec() const noexcept { return s_; }
    size_t lxl() const noexcept { return lxl_; }
    size_t global_wi() const noexcept { return global_wi_; }
    bool unrolled() const noexcept { return s_.n <= UNROLL_MAX_N; }

  private:
    Plan(const Spec &s, size_t lxl, size_t global_wi) noexcept : s_(s), lxl_(lxl), global_wi_(global_wi) {}
    Spec s_;
    size_t lxl_;
    size_t global_wi_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host 0-ULP Reference (exact mirror of fz::rms_norm_multi & RmsNorm3NoPrivK) --------------------------

namespace host_ref {

inline void eval(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const Job *jobs[NJOBS] = {&s.j0, &s.j1, &s.j2};
    const size_t lxl = p.lxl();

    for (int jn = 0; jn < NJOBS; ++jn) {
        const Job &jb = *jobs[jn];
        for (int r = 0; r < s.nrows; ++r) {
            const float *xr = jb.x + static_cast<size_t>(r) * static_cast<size_t>(jb.ldx);
            float *yr = jb.y ? (jb.y + static_cast<size_t>(r) * static_cast<size_t>(jb.ldy)) : nullptr;
            float *ylr = jb.yl ? (jb.yl + static_cast<size_t>(r) * lxl) : nullptr;

            // Exact per-thread strided mac -> per-subgroup xor butterfly -> ascending sub-group sum
            std::array<float, NSG> sg_totals{};
            for (int sid = 0; sid < NSG; ++sid) {
                std::array<float, SG_SIZE> lane_s{};
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int l = sid * SG_SIZE + ln;
                    float acc = 0.0f;
                    for (int i = l; i < s.n; i += OPS_WG) {
                        acc = detail::host_mac_f32(acc, xr[i], xr[i]);
                    }
                    lane_s[(size_t)ln] = acc;
                }
                sg_totals[(size_t)sid] = detail::host_sg_sum(lane_s);
            }
            float tot = 0.0f;
            for (int sid = 0; sid < NSG; ++sid) tot += sg_totals[(size_t)sid];
            const float scale = 1.0f / std::sqrt(tot / static_cast<float>(s.n) + s.eps);

            // Read before write for exact in-place safety (identical to unrolled kernel)
            for (int i = 0; i < s.n; ++i) {
                const float v = jb.w ? (xr[i] * scale) * jb.w[i] : (xr[i] * scale);
                if (yr) yr[i] = v;
                if (ylr) ylr[ink::xlane_at(i)] = v;
            }
        }
    }
}

} // namespace host_ref

// ---- Device Kernel (0 B private, 0 B spill, 128 GRFs, 64 B SLM, 1 barrier) -------------------------------------

#ifndef INK_RMS3NP_HOST_ONLY

namespace detail {

[[gnu::always_inline]] inline float wg_sum_1bar(sycl::nd_item<1> it, float s, float *slm) {
    const auto sg = it.get_sub_group();
    const float sg_tot = ink::sg_sum(sg, s);
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0u) slm[sid] = sg_tot;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < NSG; ++i) tot += slm[i];
    return tot;
}

[[gnu::always_inline]] inline void store_norm_el(int i, int n, float xv, float wv, bool has_w,
                                                 float scale, float *yr, float *ylr) {
    if (i < n) {
        const float v = has_w ? (xv * scale) * wv : (xv * scale);
        if (yr) yr[i] = v;
        if (ylr) ylr[ink::xlane_at(i)] = v;
    }
}

} // namespace detail

template <bool UNROLLED>
struct RmsNorm3NoPrivK {
    // Flat scalar/pointer fields for the 3 jobs (ZERO C-arrays, ZERO WarmSet, ZERO [&] lambdas!)
    const float *x0, *x1, *x2;
    float *y0, *y1, *y2;
    const float *w0, *w1, *w2;
    float *yl0, *yl1, *yl2;
    int ldx0, ldx1, ldx2;
    int ldy0, ldy1, ldy2;
    int n;
    int nrows;
    size_t lxl;
    float eps;
    sycl::local_accessor<float, 1> slm; // [NSG = 16] floats = 64 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int jn = g / nrows;
        const int r = g % nrows;
        const int l = static_cast<int>(it.get_local_id(0));

        const float *jx = (jn == 0) ? x0 : ((jn == 1) ? x1 : x2);
        float *jy = (jn == 0) ? y0 : ((jn == 1) ? y1 : y2);
        const float *jw = (jn == 0) ? w0 : ((jn == 1) ? w1 : w2);
        float *jyl = (jn == 0) ? yl0 : ((jn == 1) ? yl1 : yl2);
        const int jldx = (jn == 0) ? ldx0 : ((jn == 1) ? ldx1 : ldx2);
        const int jldy = (jn == 0) ? ldy0 : ((jn == 1) ? ldy1 : ldy2);

        const float *xr = ink::gptr(jx) + static_cast<size_t>(r) * static_cast<size_t>(jldx);
        float *yr = jy ? (ink::gptr(jy) + static_cast<size_t>(r) * static_cast<size_t>(jldy)) : nullptr;
        float *ylr = jyl ? (ink::gptr(jyl) + static_cast<size_t>(r) * lxl) : nullptr;
        const float *w = jw ? ink::gptr(jw) : nullptr;

        if constexpr (UNROLLED) {
            const int i0 = l + OPS_WG * 0;
            const int i1 = l + OPS_WG * 1;
            const int i2 = l + OPS_WG * 2;
            const int i3 = l + OPS_WG * 3;
            const int i4 = l + OPS_WG * 4;
            const int i5 = l + OPS_WG * 5;
            const int i6 = l + OPS_WG * 6;
            const int i7 = l + OPS_WG * 7;
            const int i8 = l + OPS_WG * 8;

            const float xv0 = (i0 < n) ? xr[i0] : 0.0f;
            const float xv1 = (i1 < n) ? xr[i1] : 0.0f;
            const float xv2 = (i2 < n) ? xr[i2] : 0.0f;
            const float xv3 = (i3 < n) ? xr[i3] : 0.0f;
            const float xv4 = (i4 < n) ? xr[i4] : 0.0f;
            const float xv5 = (i5 < n) ? xr[i5] : 0.0f;
            const float xv6 = (i6 < n) ? xr[i6] : 0.0f;
            const float xv7 = (i7 < n) ? xr[i7] : 0.0f;
            const float xv8 = (i8 < n) ? xr[i8] : 0.0f;

            const float wv0 = (w && i0 < n) ? w[i0] : 0.0f;
            const float wv1 = (w && i1 < n) ? w[i1] : 0.0f;
            const float wv2 = (w && i2 < n) ? w[i2] : 0.0f;
            const float wv3 = (w && i3 < n) ? w[i3] : 0.0f;
            const float wv4 = (w && i4 < n) ? w[i4] : 0.0f;
            const float wv5 = (w && i5 < n) ? w[i5] : 0.0f;
            const float wv6 = (w && i6 < n) ? w[i6] : 0.0f;
            const float wv7 = (w && i7 < n) ? w[i7] : 0.0f;
            const float wv8 = (w && i8 < n) ? w[i8] : 0.0f;

            float s = 0.0f;
            if (i0 < n) s = ink::mac(s, xv0, xv0);
            if (i1 < n) s = ink::mac(s, xv1, xv1);
            if (i2 < n) s = ink::mac(s, xv2, xv2);
            if (i3 < n) s = ink::mac(s, xv3, xv3);
            if (i4 < n) s = ink::mac(s, xv4, xv4);
            if (i5 < n) s = ink::mac(s, xv5, xv5);
            if (i6 < n) s = ink::mac(s, xv6, xv6);
            if (i7 < n) s = ink::mac(s, xv7, xv7);
            if (i8 < n) s = ink::mac(s, xv8, xv8);

            const float tot = detail::wg_sum_1bar(it, s, &slm[0]);
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(n) + eps);
            const bool has_w = (w != nullptr);

            detail::store_norm_el(i0, n, xv0, wv0, has_w, scale, yr, ylr);
            detail::store_norm_el(i1, n, xv1, wv1, has_w, scale, yr, ylr);
            detail::store_norm_el(i2, n, xv2, wv2, has_w, scale, yr, ylr);
            detail::store_norm_el(i3, n, xv3, wv3, has_w, scale, yr, ylr);
            detail::store_norm_el(i4, n, xv4, wv4, has_w, scale, yr, ylr);
            detail::store_norm_el(i5, n, xv5, wv5, has_w, scale, yr, ylr);
            detail::store_norm_el(i6, n, xv6, wv6, has_w, scale, yr, ylr);
            detail::store_norm_el(i7, n, xv7, wv7, has_w, scale, yr, ylr);
            detail::store_norm_el(i8, n, xv8, wv8, has_w, scale, yr, ylr);
        } else {
            float s = 0.0f;
            for (int i = l; i < n; i += OPS_WG) {
                const float xval = xr[i];
                s = ink::mac(s, xval, xval);
            }
            const float tot = detail::wg_sum_1bar(it, s, &slm[0]);
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(n) + eps);
            for (int i = l; i < n; i += OPS_WG) {
                const float v = w ? (xr[i] * scale) * w[i] : (xr[i] * scale);
                if (yr) yr[i] = v;
                if (ylr) ylr[ink::xlane_at(i)] = v;
            }
        }
    }
};

inline sycl::event launch(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    const Spec &s = p.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(p.global_wi()), sycl::range<1>(static_cast<size_t>(OPS_WG)));
    auto go = [&]<bool UNR>() {
        return q.submit([&](sycl::handler &h) {
            if (dep) h.depends_on(*dep);
            sycl::local_accessor<float, 1> slm(NSG, h);
            h.parallel_for(nr, RmsNorm3NoPrivK<UNR>{
                                   s.j0.x, s.j1.x, s.j2.x,
                                   s.j0.y, s.j1.y, s.j2.y,
                                   s.j0.w, s.j1.w, s.j2.w,
                                   s.j0.yl, s.j1.yl, s.j2.yl,
                                   s.j0.ldx, s.j1.ldx, s.j2.ldx,
                                   s.j0.ldy, s.j1.ldy, s.j2.ldy,
                                   s.n, s.nrows, p.lxl(), s.eps, slm});
        });
    };
    if (p.unrolled()) return go.template operator()<true>();
    return go.template operator()<false>();
}

#endif // INK_RMS3NP_HOST_ONLY

} // namespace ink::rms3np
