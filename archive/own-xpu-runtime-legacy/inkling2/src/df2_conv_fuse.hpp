#pragma once
// df2_conv_fuse.hpp: Mega-Win #57B — DFlash2 Side-1 Conv+Residual Epilogue & Side-0 Dead FP32 Store Elimination.
// Namespace: ink::df2cf
//
// Targets Inkling-2-Mini-DFlash2's 5-layer draft pass (src/dflash2.hpp:1822-1891):
//   - Incumbent runs 30 kernels across 5 layers (B=8, E=2304 -> 73,728 B/FP32 tensor):
//       * 10x side-0 ConvK writing BOTH dead FP32 hh2 (10 x 73,728 B = 737,280 B wasted!) AND FP16 xh16.
//       * 10x side-1 ConvK writing FP32 hh2 + 10x AddInplaceK reading hh2 and adding into x_res
//         (10 x 2 x 73,728 B = 1,474,560 B of FP32 write+read roundtrips!).
//   - Candidate #57B collapses 30 -> 20 launches (-10 launches/draft) and eliminates 2,211,840 B/draft total
//     (737,280 B dead side-0 FP32 stores + 1,474,560 B side-1 FP32 write+read roundtrips):
//       * ConvFusedK<false, false> (ConvSide0H16K): side-0 conv writing ONLY uint16_t FP16 out_h16 (ZERO FP32 store!).
//       * ConvFusedK<true,  false> (ConvSide1AddK): side-1 conv fusing `x_res[idx] = x_res[idx] + acc` directly!
//   - Strict 0-ULP bit-exact match vs dflash2::ConvK + df2_detail::AddInplaceK in BOTH FMA and -DINK_NO_FMA
//     (-ffp-contract=off), 0 B private memory, 0 B spill, grf_size<128>, reqd_sub_group_size(16), 0 barriers.
//
// Host-only mode: define INK_DF2CF_HOST_ONLY before including (and #undef after). Zero macros are left defined.

#if defined(INK_DF2CF_HOST_ONLY) && !defined(INK_DFLASH2_HOST_ONLY)
#define INK_DFLASH2_HOST_ONLY 1
#define INK_DF2CF_SET_DF2_HOST 1
#endif

#include "dflash2_kernels.hpp"

#ifdef INK_DF2CF_SET_DF2_HOST
#undef INK_DFLASH2_HOST_ONLY
#undef INK_DF2CF_SET_DF2_HOST
#endif

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::df2cf {

inline constexpr int SG_SIZE = dflash2::SG_SIZE;       // 16
inline constexpr int GRF_SIZE = dflash2::GRF_SIZE;     // 128
inline constexpr int CONV_WG = 128;                    // matches dflash2::ConvK::WG
inline constexpr int MAX_B = dflash2::MAX_B;           // 16
inline constexpr int MAX_CONV_K = dflash2::MAX_CONV_K; // 8

// ---- 1. Immutable Fail-Closed Plan: Side-0 FP16-Only Conv (ZERO dead FP32 hh2 store) --------------------------

struct ConvSide0H16Input {
    int block_size = 0;          // B in [1, MAX_B]
    int hidden_size = 0;         // E > 0, multiple of group_size
    int kernel_size = 0;         // K in [1, MAX_CONV_K]
    int group_size = 0;          // G > 0, divides E
    int side = 0;                // must be 0 (pre-op)

    const float *hidden = nullptr;
    size_t hidden_elems = 0;     // >= B * E

    const float *dynamic = nullptr;
    size_t dynamic_elems = 0;    // >= B * 2 * K * (E / G)

    const float *base = nullptr;
    size_t base_elems = 0;       // >= 2 * K * E

    uint16_t *out_h16 = nullptr; // required FP16 output (uint16_t / sycl::half bits), disjoint from inputs
    size_t out_h16_elems = 0;    // >= B * E
};

class ConvSide0H16Plan {
  public:
    ConvSide0H16Plan() = delete;
    ConvSide0H16Plan(const ConvSide0H16Plan &) = default;
    ConvSide0H16Plan(ConvSide0H16Plan &&) = default;
    ConvSide0H16Plan &operator=(const ConvSide0H16Plan &) = delete;
    ConvSide0H16Plan &operator=(ConvSide0H16Plan &&) = delete;

    static bool validate(const ConvSide0H16Input &in, const char **why = nullptr) noexcept {
        using namespace dflash2::detail;
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.block_size < 1 || in.block_size > MAX_B) return fail("block_size out of [1, MAX_B]");
        if (in.hidden_size <= 0) return fail("hidden_size must be positive");
        if (in.kernel_size < 1 || in.kernel_size > MAX_CONV_K) return fail("kernel_size out of [1, MAX_CONV_K]");
        if (in.group_size <= 0 || (in.hidden_size % in.group_size) != 0)
            return fail("group_size must positively divide hidden_size");
        if (in.side != 0) return fail("ConvSide0H16 requires side == 0");

        const size_t B = static_cast<size_t>(in.block_size);
        const size_t E = static_cast<size_t>(in.hidden_size);
        const size_t K = static_cast<size_t>(in.kernel_size);
        const size_t n_groups = static_cast<size_t>(in.hidden_size / in.group_size);

        size_t be = 0, dyn_row = 0, dyn_need = 0, base_need = 0;
        if (!mul_ok(B, E, be) || be > static_cast<size_t>(INT_MAX)) return fail("B * E overflows INT_MAX");
        if (!mul3_ok(2u, K, n_groups, dyn_row) || !mul_ok(B, dyn_row, dyn_need)) return fail("dynamic size overflow");
        if (!mul3_ok(2u, K, E, base_need)) return fail("base size overflow");

        if (!in.hidden || !in.dynamic || !in.base || !in.out_h16) return fail("required pointer is null");
        if (!aligned_ok(in.hidden, alignof(float)) || !aligned_ok(in.dynamic, alignof(float)) ||
            !aligned_ok(in.base, alignof(float))) {
            return fail("float input pointer not 4-byte aligned");
        }
        if (!aligned_ok(in.out_h16, alignof(uint16_t))) return fail("out_h16 not 2-byte aligned");

        if (in.hidden_elems < be) return fail("hidden_elems smaller than B * E");
        if (in.dynamic_elems < dyn_need) return fail("dynamic_elems smaller than B * 2 * K * n_groups");
        if (in.base_elems < base_need) return fail("base_elems smaller than 2 * K * E");
        if (in.out_h16_elems < be) return fail("out_h16_elems smaller than B * E");

        size_t h_bytes = 0, d_bytes = 0, b_bytes = 0, oh_bytes = 0;
        if (!mul_ok(in.hidden_elems, sizeof(float), h_bytes) ||
            !mul_ok(in.dynamic_elems, sizeof(float), d_bytes) ||
            !mul_ok(in.base_elems, sizeof(float), b_bytes) ||
            !mul_ok(in.out_h16_elems, sizeof(uint16_t), oh_bytes)) {
            return fail("buffer byte size overflow");
        }
        if (!range_ok(in.hidden, h_bytes) || !range_ok(in.dynamic, d_bytes) || !range_ok(in.base, b_bytes) ||
            !range_ok(in.out_h16, oh_bytes)) {
            return fail("buffer extent overflows address space");
        }
        if (ranges_overlap(in.out_h16, oh_bytes, in.hidden, h_bytes) ||
            ranges_overlap(in.out_h16, oh_bytes, in.dynamic, d_bytes) ||
            ranges_overlap(in.out_h16, oh_bytes, in.base, b_bytes)) {
            return fail("out_h16 overlaps an input buffer");
        }
        return true;
    }

    static ConvSide0H16Plan make(const ConvSide0H16Input &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2cf::ConvSide0H16Plan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return ConvSide0H16Plan(in);
    }

    int B() const noexcept { return in_.block_size; }
    int E() const noexcept { return in_.hidden_size; }
    int K() const noexcept { return in_.kernel_size; }
    int G() const noexcept { return in_.group_size; }
    int n_groups() const noexcept { return in_.hidden_size / in_.group_size; }
    int n_taps() const noexcept { return std::min(in_.kernel_size, in_.block_size); }
    int side() const noexcept { return in_.side; }
    const float *hidden() const noexcept { return in_.hidden; }
    const float *dynamic() const noexcept { return in_.dynamic; }
    const float *base() const noexcept { return in_.base; }
    uint16_t *out_h16() const noexcept { return in_.out_h16; }

  private:
    explicit ConvSide0H16Plan(const ConvSide0H16Input &in) noexcept : in_(in) {}
    ConvSide0H16Input in_;
};

static_assert(!std::is_default_constructible_v<ConvSide0H16Plan> && !std::is_copy_assignable_v<ConvSide0H16Plan>,
              "ConvSide0H16Plan must be immutable");

// ---- 2. Immutable Fail-Closed Plan: Side-1 Conv + Residual AddInplace Epilogue (ZERO hh2 roundtrip) ----------

struct ConvSide1AddInput {
    int block_size = 0;         // B in [1, MAX_B]
    int hidden_size = 0;        // E > 0, multiple of group_size
    int kernel_size = 0;        // K in [1, MAX_CONV_K]
    int group_size = 0;         // G > 0, divides E
    int side = 1;               // must be 1 (post-op)

    const float *hidden = nullptr;
    size_t hidden_elems = 0;    // >= B * E

    const float *dynamic = nullptr;
    size_t dynamic_elems = 0;   // >= B * 2 * K * (E / G)

    const float *base = nullptr;
    size_t base_elems = 0;      // >= 2 * K * E

    float *x_res = nullptr;     // in/out FP32 residual tensor updated via x_res[idx] = x_res[idx] + acc
    size_t x_res_elems = 0;     // >= B * E (strictly disjoint from hidden, dynamic, base)
};

class ConvSide1AddPlan {
  public:
    ConvSide1AddPlan() = delete;
    ConvSide1AddPlan(const ConvSide1AddPlan &) = default;
    ConvSide1AddPlan(ConvSide1AddPlan &&) = default;
    ConvSide1AddPlan &operator=(const ConvSide1AddPlan &) = delete;
    ConvSide1AddPlan &operator=(ConvSide1AddPlan &&) = delete;

    static bool validate(const ConvSide1AddInput &in, const char **why = nullptr) noexcept {
        using namespace dflash2::detail;
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.block_size < 1 || in.block_size > MAX_B) return fail("block_size out of [1, MAX_B]");
        if (in.hidden_size <= 0) return fail("hidden_size must be positive");
        if (in.kernel_size < 1 || in.kernel_size > MAX_CONV_K) return fail("kernel_size out of [1, MAX_CONV_K]");
        if (in.group_size <= 0 || (in.hidden_size % in.group_size) != 0)
            return fail("group_size must positively divide hidden_size");
        if (in.side != 1) return fail("ConvSide1Add requires side == 1");

        const size_t B = static_cast<size_t>(in.block_size);
        const size_t E = static_cast<size_t>(in.hidden_size);
        const size_t K = static_cast<size_t>(in.kernel_size);
        const size_t n_groups = static_cast<size_t>(in.hidden_size / in.group_size);

        size_t be = 0, dyn_row = 0, dyn_need = 0, base_need = 0;
        if (!mul_ok(B, E, be) || be > static_cast<size_t>(INT_MAX)) return fail("B * E overflows INT_MAX");
        if (!mul3_ok(2u, K, n_groups, dyn_row) || !mul_ok(B, dyn_row, dyn_need)) return fail("dynamic size overflow");
        if (!mul3_ok(2u, K, E, base_need)) return fail("base size overflow");

        if (!in.hidden || !in.dynamic || !in.base || !in.x_res) return fail("required pointer is null");
        if (!aligned_ok(in.hidden, alignof(float)) || !aligned_ok(in.dynamic, alignof(float)) ||
            !aligned_ok(in.base, alignof(float)) || !aligned_ok(in.x_res, alignof(float))) {
            return fail("float pointer not 4-byte aligned");
        }

        if (in.hidden_elems < be) return fail("hidden_elems smaller than B * E");
        if (in.dynamic_elems < dyn_need) return fail("dynamic_elems smaller than B * 2 * K * n_groups");
        if (in.base_elems < base_need) return fail("base_elems smaller than 2 * K * E");
        if (in.x_res_elems < be) return fail("x_res_elems smaller than B * E");

        size_t h_bytes = 0, d_bytes = 0, b_bytes = 0, r_bytes = 0;
        if (!mul_ok(in.hidden_elems, sizeof(float), h_bytes) ||
            !mul_ok(in.dynamic_elems, sizeof(float), d_bytes) ||
            !mul_ok(in.base_elems, sizeof(float), b_bytes) ||
            !mul_ok(in.x_res_elems, sizeof(float), r_bytes)) {
            return fail("buffer byte size overflow");
        }
        if (!range_ok(in.hidden, h_bytes) || !range_ok(in.dynamic, d_bytes) || !range_ok(in.base, b_bytes) ||
            !range_ok(in.x_res, r_bytes)) {
            return fail("buffer extent overflows address space");
        }
        if (ranges_overlap(in.x_res, r_bytes, in.hidden, h_bytes) ||
            ranges_overlap(in.x_res, r_bytes, in.dynamic, d_bytes) ||
            ranges_overlap(in.x_res, r_bytes, in.base, b_bytes)) {
            return fail("x_res overlaps an input buffer");
        }
        return true;
    }

    static ConvSide1AddPlan make(const ConvSide1AddInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2cf::ConvSide1AddPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return ConvSide1AddPlan(in);
    }

    int B() const noexcept { return in_.block_size; }
    int E() const noexcept { return in_.hidden_size; }
    int K() const noexcept { return in_.kernel_size; }
    int G() const noexcept { return in_.group_size; }
    int n_groups() const noexcept { return in_.hidden_size / in_.group_size; }
    int n_taps() const noexcept { return std::min(in_.kernel_size, in_.block_size); }
    int side() const noexcept { return in_.side; }
    const float *hidden() const noexcept { return in_.hidden; }
    const float *dynamic() const noexcept { return in_.dynamic; }
    const float *base() const noexcept { return in_.base; }
    float *x_res() const noexcept { return in_.x_res; }

  private:
    explicit ConvSide1AddPlan(const ConvSide1AddInput &in) noexcept : in_(in) {}
    ConvSide1AddInput in_;
};

static_assert(!std::is_default_constructible_v<ConvSide1AddPlan> && !std::is_copy_assignable_v<ConvSide1AddPlan>,
              "ConvSide1AddPlan must be immutable");

// ---- Pure-Host 0-ULP Reference Implementations ----------------------------------------------------------------

inline void conv_side0_h16_host(const ConvSide0H16Plan &plan) noexcept {
    const int B = plan.B();
    const int E = plan.E();
    const int K = plan.K();
    const int G = plan.G();
    const int n_groups = plan.n_groups();
    const int n_taps = plan.n_taps();
    const int side = plan.side();
    const float *hidden = plan.hidden();
    const float *dynamic = plan.dynamic();
    const float *base = plan.base();
    uint16_t *out_h16 = plan.out_h16();

    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);

    for (int t = 0; t < B; ++t) {
        const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + static_cast<size_t>(side) * k_ng;
        for (int c = 0; c < E; ++c) {
            const int g = c / G;
            float acc = 0.0f;
            for (int tap = 0; tap < n_taps; ++tap) {
                const float wb = base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(E) +
                                      static_cast<size_t>(c)];
                const float wd = dynamic[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                         static_cast<size_t>(g)];
                const float w = wb + wd;
                const float xv = (t >= tap)
                                     ? hidden[static_cast<size_t>(t - tap) * static_cast<size_t>(E) +
                                              static_cast<size_t>(c)]
                                     : 0.0f;
                const float term = w * xv;
                acc = (tap == 0) ? term : (acc + term);
            }
            out_h16[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] =
                dflash2::detail::f32_to_f16_bits(acc);
        }
    }
}

inline void conv_side1_add_host(const ConvSide1AddPlan &plan) noexcept {
    const int B = plan.B();
    const int E = plan.E();
    const int K = plan.K();
    const int G = plan.G();
    const int n_groups = plan.n_groups();
    const int n_taps = plan.n_taps();
    const int side = plan.side();
    const float *hidden = plan.hidden();
    const float *dynamic = plan.dynamic();
    const float *base = plan.base();
    float *x_res = plan.x_res();

    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);

    for (int t = 0; t < B; ++t) {
        const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + static_cast<size_t>(side) * k_ng;
        for (int c = 0; c < E; ++c) {
            const int g = c / G;
            float acc = 0.0f;
            for (int tap = 0; tap < n_taps; ++tap) {
                const float wb = base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(E) +
                                      static_cast<size_t>(c)];
                const float wd = dynamic[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                         static_cast<size_t>(g)];
                const float w = wb + wd;
                const float xv = (t >= tap)
                                     ? hidden[static_cast<size_t>(t - tap) * static_cast<size_t>(E) +
                                              static_cast<size_t>(c)]
                                     : 0.0f;
                const float term = w * xv;
                acc = (tap == 0) ? term : (acc + term);
            }
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            x_res[idx] = x_res[idx] + acc;
        }
    }
}

// ---- SYCL Device Kernels (0 SLM, 0 barriers, grf_size<128>, reqd_sub_group_size(16), 0 B priv / 0 B spill) ----

#ifndef INK_DF2CF_HOST_ONLY

// Shared exact ConvK accumulation helper (0-ULP identical to dflash2::ConvK:1261-1284).
inline float eval_conv_elem_dev(const float *hidden, const float *dynamic, const float *base,
                                size_t idx, int E, int K, int G, int n_groups, int n_taps, int side) noexcept {
    const int t = static_cast<int>(idx / static_cast<size_t>(E));
    const int c = static_cast<int>(idx % static_cast<size_t>(E));
    const int g = c / G;

    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);
    const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + static_cast<size_t>(side) * k_ng;

    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        const float wb = base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(E) +
                              static_cast<size_t>(c)];
        const float wd = dynamic[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                 static_cast<size_t>(g)];
        const float w = wb + wd;
        const float xv = (t >= tap)
                             ? hidden[static_cast<size_t>(t - tap) * static_cast<size_t>(E) +
                                      static_cast<size_t>(c)]
                             : 0.0f;
        const float term = w * xv;
        acc = (tap == 0) ? term : (acc + term);
    }
    return acc;
}

// Parameterized zero-spill ConvFusedK<ADD_RES, WRITE_F32>:
//   - ConvFusedK<false, false> (ConvSide0H16K): writes ONLY out_h16 (no FP32 pointer arg, no dead hh2 store!)
//   - ConvFusedK<true,  false> (ConvSide1AddK): fuses x_res[idx] = x_res[idx] + acc (no hh2 roundtrip, no AddInplaceK!)
template <bool ADD_RES, bool WRITE_F32>
struct ConvFusedK;

template <>
struct ConvFusedK<false, false> {
    static constexpr int WG = CONV_WG;

    const float *hidden;
    const float *dynamic;
    const float *base;
    uint16_t *out_h16;
    int B;
    int E;
    int K;
    int G;
    int n_groups;
    int n_taps;
    int side;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(E);
        if (idx >= total) return;
        const float acc = eval_conv_elem_dev(hidden, dynamic, base, idx, E, K, G, n_groups, n_taps, side);
        out_h16[idx] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(acc));
    }
};

template <>
struct ConvFusedK<true, false> {
    static constexpr int WG = CONV_WG;

    const float *hidden;
    const float *dynamic;
    const float *base;
    float *x_res;
    int B;
    int E;
    int K;
    int G;
    int n_groups;
    int n_taps;
    int side;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(E);
        if (idx >= total) return;
        const float acc = eval_conv_elem_dev(hidden, dynamic, base, idx, E, K, G, n_groups, n_taps, side);
        x_res[idx] = x_res[idx] + acc;
    }
};

using ConvSide0H16K = ConvFusedK<false, false>;
using ConvSide1AddK = ConvFusedK<true, false>;

inline sycl::event launch_conv_side0_h16(sycl::queue &q, const ConvSide0H16Plan &plan) {
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvSide0H16K::WG - 1u) / ConvSide0H16K::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConvSide0H16K::WG), sycl::range<1>(ConvSide0H16K::WG)),
            ConvSide0H16K{plan.hidden(), plan.dynamic(), plan.base(), plan.out_h16(),
                          plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

inline sycl::event launch_conv_side1_add(sycl::queue &q, const ConvSide1AddPlan &plan) {
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvSide1AddK::WG - 1u) / ConvSide1AddK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConvSide1AddK::WG), sycl::range<1>(ConvSide1AddK::WG)),
            ConvSide1AddK{plan.hidden(), plan.dynamic(), plan.base(), plan.x_res(),
                          plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

#endif // INK_DF2CF_HOST_ONLY

} // namespace ink::df2cf
