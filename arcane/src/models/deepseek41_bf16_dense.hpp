#pragma once
// DeepSeek-V4.1 native GGML_BF16 dense projections.
// Lossless wo_a preserves GemvBf16EsimdKernel's paired FP32 arithmetic exactly.
// Balanced/Speed verification uses native BF16 weights and two BF16 activation
// planes; it is never selected by the Lossless graph.

#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "platform.hpp"
#include "gemv_plan_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace b70::dsv41_bf16_dense {
inline constexpr int groups = 8, group_n = 1024, group_k = 4096;
inline constexpr int x_pitch = 32768, y_pitch = 8192;
inline constexpr size_t weight_bytes = size_t(groups) * group_n * group_k * sizeof(uint16_t);

// Card-5 ABBA policy. Filled only by measured winning cells; direct test
// launchers remain available for every M so the crossover table is reproducible.
inline constexpr bool use_dual_qkv(int m, int nq, int nkv, int k) noexcept {
    (void)m; (void)nq; (void)nkv; (void)k;
    return false;  // Card 5: 0.3545x..0.6954x against separate BF16 GEMV.
}
inline constexpr bool use_gemm(int m, int n, int k) noexcept {
    return m >= 5 && m <= 8 && n == 5120 && k == 8192;  // 1.6110x..2.1406x.
    // wq_b stays on BF16 GEMV: Card 5 measured 0.9123x..1.0193x.
}
inline constexpr bool use_strided_woa(int m) noexcept {
    return m == 8;  // 1.2713x over exact one-launch; M=1..7 use exact.
}

namespace detail {
struct Span { uintptr_t p; size_t bytes; };
inline bool valid_span(Span s) noexcept {
    return s.p && !(s.p & 15u) && s.bytes <= UINTPTR_MAX - s.p;
}
inline bool disjoint(Span a, Span b) noexcept {
    return a.p + a.bytes <= b.p || b.p + b.bytes <= a.p;
}
inline bool valid_io(std::initializer_list<Span> spans) noexcept {
    for (const auto& s : spans) if (!valid_span(s)) return false;
    for (auto a = spans.begin(); a != spans.end(); ++a) {
        for (auto b = spans.begin(); b != a; ++b) {
            if (!disjoint(*a, *b)) return false;
        }
    }
    return true;
}
} // namespace detail
} // namespace b70::dsv41_bf16_dense

#if defined(B70_SHARED_HOST_ONLY)
namespace sycl { class queue; }
namespace b70 {
[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_bf16(
    sycl::queue&, const void*, const float*, float*, int) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_dual_qkv(
    sycl::queue&, const void*, const void*, const float*, void*, float*, float*, int,
    int = 1536, int = 512, int = 5120) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_gemm_m8(
    sycl::queue&, const void*, const float*, void*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_strided_wo_a(
    sycl::queue&, const void*, const float*, void*, float*, int) { return false; }
} // namespace b70
#elif defined(B70_XE_LPG)
#include <sycl/sycl.hpp>
namespace b70 {
[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_bf16(
    sycl::queue&, const void*, const float*, float*, int) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_dual_qkv(
    sycl::queue&, const void*, const void*, const float*, void*, float*, float*, int,
    int = 1536, int = 512, int = 5120) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_gemm_m8(
    sycl::queue&, const void*, const float*, void*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_launch_bf16_xmx_strided_wo_a(
    sycl::queue&, const void*, const float*, void*, float*, int) { return false; }
} // namespace b70
#else
#include "xe2_gemv.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::dsv41_bf16_dense::detail {
using bf16 = sycl::ext::oneapi::bfloat16;

inline bool valid_woa_io(const void* weights, const float* attn, float* cat, int m) noexcept {
    if (m < 1 || m > 8) return false;
    const Span w{uintptr_t(weights), weight_bytes};
    const Span x{uintptr_t(attn), size_t(m) * x_pitch * sizeof(float)};
    const Span y{uintptr_t(cat), size_t(m) * y_pitch * sizeof(float)};
    if (!valid_span(w) || !valid_span(x) || !valid_span(y)) return false;
    return disjoint(y, w) && disjoint(y, x);
}

template<int M>
struct LosslessWoaKernel {
    static_assert(M >= 1 && M <= 8);
    const uint16_t* W;
    const float* X;
    float* Y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row = int(it.get_global_id(0));
        if (row >= y_pitch) return;
        const int g = row / group_n;
        const int n = row - g * group_n;
        const uint16_t* wr = W + size_t(row) * group_k;
        es::simd<float, 64> acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        // GemvBf16EsimdKernel<M, true>: the N=1024/K=4096 reference uses
        // paired 128-K steps for every M under VerifyScope, including M=1.
        for (int k = 0; k < group_k; k += 128) {
            const es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
            const es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr + k + 64, al);
            es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
            es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
            const es::simd<float, 64> w0 = u0.bit_cast_view<float>();
            const es::simd<float, 64> w1 = u1.bit_cast_view<float>();
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xm = X + size_t(m) * x_pitch + g * group_k + k;
                const es::simd<float, 64> x0 = es::block_load<float, 64>(xm, al);
                const es::simd<float, 64> x1 = es::block_load<float, 64>(xm + 64, al);
                acc[m] += w0 * x0 + w1 * x1;
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float total = es::reduce<float>(acc[m], std::plus<>{}) + 0.0f;
            Y[size_t(m) * y_pitch + g * group_n + n] = total;
        }
    }
};

struct SplitActivationKernel {
    const float* X;
    bf16* P;
    int M, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tile = int(it.get_group(0));
        const int blocks = K / 256;
        const int m = tile / blocks;
        const int b = tile - m * blocks;
        const size_t plane = size_t(8) * K;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int k = b * 256 + e * 16 + lane;
            const size_t i = size_t(m) * K + k;
            float x = 0.0f;
            bf16 hi = sycl::bit_cast<bf16>(uint16_t(0));
            bf16 lo = hi;
            if (m < M) {
                x = X[i];
                hi = bf16(x);
                lo = bf16(x - float(hi));
            }
            P[i] = hi;
            P[plane + i] = lo;
        }
    }
};

inline void split_activation(sycl::queue& q, const float* x, bf16* p, int m, int k) {
    const int tiles = 8 * (k / 256);
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(tiles) * 16, 16),
                             SplitActivationKernel{x, p, m, k}));
}

namespace jm = sycl::ext::oneapi::experimental::matrix;
using MatA = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major>;
using MatB = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

inline auto global(const bf16* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(p);
}

// One subgroup computes 16 output columns for all eight activation rows.
// W is the native [N,K] BF16 tensor; P has compact [8,K] hi/lo planes.
inline void dpas_tile(const uint16_t* W, const bf16* P, float* Y, int N, int K, int M,
                      int n0, int x_stride, int y_stride, int lane, sycl::sub_group sg,
                      float* slm) {
    if (n0 >= N) return;
    const bool valid = n0 + lane < N;
    const int row = valid ? n0 + lane : N - 1;
    const uint16_t* wrow = W + size_t(row) * K;
    const size_t plane = size_t(8) * x_stride;
    MatC total;
    jm::joint_matrix_fill(sg, total, 0.0f);
    MatB mb;
    jm::joint_matrix_fill(sg, mb, sycl::bit_cast<bf16>(uint16_t(0)));
    const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
    for (int st = 0; st < K / 16; ++st) {
        const sycl::uint4 v0 = w4[st * 2];
        const sycl::uint4 v1 = w4[st * 2 + 1];
        const uint32_t raw[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
        uint16_t bits[16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            bits[2 * p] = uint16_t(raw[p] & 0xffffu);
            bits[2 * p + 1] = uint16_t(raw[p] >> 16);
        }
        int e = 0;
        jm::joint_matrix_apply(sg, mb, [&](bf16& v) { v = sycl::bit_cast<bf16>(bits[e++]); });
        const int k = st * 16;
        MatA hi, lo;
        jm::joint_matrix_load(sg, hi, global(P + k), x_stride);
        jm::joint_matrix_load(sg, lo, global(P + plane + k), x_stride);
        jm::joint_matrix_mad(sg, total, hi, mb, total);
        jm::joint_matrix_mad(sg, total, lo, mb, total);
    }
    jm::joint_matrix_store(sg, total,
        sycl::address_space_cast<sycl::access::address_space::local_space,
                                 sycl::access::decorated::no>(slm),
        16, jm::layout::row_major);
    sycl::group_barrier(sg);
    if (valid) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) Y[size_t(m) * y_stride + n0 + lane] = slm[m * 16 + lane];
        }
    }
}

inline constexpr int wg = 8;

template<int WG>
struct GemmKernel {
    const uint16_t* W;
    const bf16* P;
    float* Y;
    int N, K, M;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int id = int(sg.get_group_linear_id());
        const int n0 = (int(it.get_group(0)) * WG + id) * 16;
        dpas_tile(W, P, Y, N, K, M, n0, K, N, int(sg.get_local_linear_id()), sg,
                  &slm[0] + id * 128);
    }
};

template<int WG>
struct DualQkvKernel {
    const uint16_t *Wq, *Wkv;
    const bf16* P;
    float *Yq, *Ykv;
    int Nq, Nkv, K, M, q_groups;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        int g = int(it.get_group(0));
        const bool kv = g >= q_groups;
        if (kv) g -= q_groups;
        const auto sg = it.get_sub_group();
        const int id = int(sg.get_group_linear_id());
        const int n0 = (g * WG + id) * 16;
        dpas_tile(kv ? Wkv : Wq, P, kv ? Ykv : Yq, kv ? Nkv : Nq, K, M, n0,
                  K, kv ? Nkv : Nq, int(sg.get_local_linear_id()), sg, &slm[0] + id * 128);
    }
};

template<int WG>
struct StridedWoaKernel {
    const uint16_t* W;
    const bf16* P;
    float* Y;
    int M;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int id = int(sg.get_group_linear_id());
        const int global_n = (int(it.get_group(0)) * WG + id) * 16;
        const int g = global_n / group_n;
        const int n0 = global_n - g * group_n;
        dpas_tile(W + size_t(g) * group_n * group_k, P + g * group_k, Y + g * group_n,
                  group_n, group_k, M, n0, x_pitch, y_pitch,
                  int(sg.get_local_linear_id()), sg, &slm[0] + id * 128);
    }
};

inline bool valid_gemm_io(const void* w, const float* x, const void* scratch, float* y,
                          int m, int n, int k) noexcept {
    if (m < 2 || m > 8 || n < 1 || k < 256 || k % 256) return false;
    const Span ws{uintptr_t(w), size_t(n) * k * sizeof(uint16_t)};
    const Span xs{uintptr_t(x), size_t(m) * k * sizeof(float)};
    const Span ss{uintptr_t(scratch), size_t(2) * 8 * k * sizeof(bf16)};
    const Span ys{uintptr_t(y), size_t(m) * n * sizeof(float)};
    if (!valid_span(ws) || !valid_span(xs) || !valid_span(ss) || !valid_span(ys)) return false;
    return disjoint(ys, ws) && disjoint(ys, xs) && disjoint(ys, ss) &&
           disjoint(ss, ws) && disjoint(ss, xs);
}

inline bool valid_dual_io(const void* wq, const void* wkv, const float* x, const void* scratch,
                          float* qa, float* kv, int m, int nq, int nkv, int k) noexcept {
    if (m < 2 || m > 8 || nq < 1 || nkv < 1 || k < 256 || k % 256) return false;
    const Span wqs{uintptr_t(wq), size_t(nq) * k * sizeof(uint16_t)};
    const Span wks{uintptr_t(wkv), size_t(nkv) * k * sizeof(uint16_t)};
    const Span xs{uintptr_t(x), size_t(m) * k * sizeof(float)};
    const Span ss{uintptr_t(scratch), size_t(2) * 8 * k * sizeof(bf16)};
    const Span qs{uintptr_t(qa), size_t(m) * nq * sizeof(float)};
    const Span ks{uintptr_t(kv), size_t(m) * nkv * sizeof(float)};
    for (const auto* s : {&wqs, &wks, &xs, &ss, &qs, &ks}) if (!valid_span(*s)) return false;
    for (const auto* out : {&qs, &ks}) {
        for (const auto* in : {&wqs, &wks, &xs, &ss}) if (!disjoint(*out, *in)) return false;
    }
    return disjoint(qs, ks) && disjoint(ss, wqs) && disjoint(ss, wks) && disjoint(ss, xs);
}
} // namespace b70::dsv41_bf16_dense::detail

namespace b70 {
[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_bf16(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M) {
    namespace d = dsv41_bf16_dense::detail;
    static const bool esimd = env_flag("B70_ESIMD_DECODE", true);
    if (!q.is_in_order() || !esimd || !d::valid_woa_io(weights, attn, cat, M) ||
        (M > 1 && !verify_mode_on())) return false;
    if (dispatch_m(M) == 8 && env_flag("B70_XMX_PREFILL", true)) return false;
    with_rows_1to8(M, [&](auto rows) {
        using Kernel = d::LosslessWoaKernel<decltype(rows)::value>;
        const int local = bf16_decode_workgroup(16, kernel_plan::gemv_runtime_plan());
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(size_t(dsv41_bf16_dense::y_pitch), size_t(local)),
            Kernel{static_cast<const uint16_t*>(weights), attn, cat}));
    });
    return true;
}

[[nodiscard]] inline bool try_launch_bf16_xmx_gemm_m8(
    sycl::queue& q, const void* weights, const float* x, void* scratch, float* y, int M, int N, int K) {
    namespace d = dsv41_bf16_dense::detail;
    if (!q.is_in_order() || !d::valid_gemm_io(weights, x, scratch, y, M, N, K)) return false;
    auto* p = static_cast<d::bf16*>(scratch);
    d::split_activation(q, x, p, M, K);
    const size_t groups = 1 + (size_t(N) - 1) / (d::wg * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(d::wg * 128, h);
        h.parallel_for(sycl::nd_range<1>(groups * d::wg * 16, d::wg * 16),
            d::GemmKernel<d::wg>{static_cast<const uint16_t*>(weights), p, y, N, K, M, slm});
    }));
    return true;
}

[[nodiscard]] inline bool try_launch_bf16_xmx_dual_qkv(
    sycl::queue& q, const void* wq_a, const void* wkv, const float* x, void* scratch,
    float* qa, float* kv, int M, int Nq = 1536, int Nkv = 512, int K = 5120) {
    namespace d = dsv41_bf16_dense::detail;
    if (!q.is_in_order() || !d::valid_dual_io(wq_a, wkv, x, scratch, qa, kv, M, Nq, Nkv, K)) return false;
    auto* p = static_cast<d::bf16*>(scratch);
    d::split_activation(q, x, p, M, K);
    const int q_groups = 1 + (Nq - 1) / (d::wg * 16);
    const int kv_groups = 1 + (Nkv - 1) / (d::wg * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(d::wg * 128, h);
        h.parallel_for(sycl::nd_range<1>(size_t(q_groups + kv_groups) * d::wg * 16, d::wg * 16),
            d::DualQkvKernel<d::wg>{static_cast<const uint16_t*>(wq_a), static_cast<const uint16_t*>(wkv),
                                    p, qa, kv, Nq, Nkv, K, M, q_groups, slm});
    }));
    return true;
}

[[nodiscard]] inline bool try_launch_bf16_xmx_strided_wo_a(
    sycl::queue& q, const void* weights, const float* attn, void* scratch, float* cat, int M) {
    namespace d = dsv41_bf16_dense::detail;
    namespace c = dsv41_bf16_dense;
    if (!q.is_in_order() || M < 1 || M > 8 || !d::valid_woa_io(weights, attn, cat, M)) return false;
    const d::Span s{uintptr_t(scratch), size_t(2) * 8 * c::x_pitch * sizeof(d::bf16)};
    const d::Span w{uintptr_t(weights), c::weight_bytes};
    const d::Span x{uintptr_t(attn), size_t(M) * c::x_pitch * sizeof(float)};
    const d::Span y{uintptr_t(cat), size_t(M) * c::y_pitch * sizeof(float)};
    if (!d::valid_span(s) || !d::disjoint(s, w) || !d::disjoint(s, x) || !d::disjoint(s, y)) return false;
    auto* p = static_cast<d::bf16*>(scratch);
    d::split_activation(q, attn, p, M, c::x_pitch);
    constexpr size_t launch_groups = c::y_pitch / (d::wg * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(d::wg * 128, h);
        h.parallel_for(sycl::nd_range<1>(launch_groups * d::wg * 16, d::wg * 16),
            d::StridedWoaKernel<d::wg>{static_cast<const uint16_t*>(weights), p, cat, M, slm});
    }));
    return true;
}
} // namespace b70
#endif
