#pragma once
// DeepSeek-V4.1 routed experts. Keep the M=1 I-quant arithmetic independent
// for every hit, including duplicate experts and duplicate token indices.
#include "xe2_iquant_gguf.hpp"
#include "xe2_dsv41_moe.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b70 {

inline constexpr int kDsv41HitPackMax = 36;  // six verify rows x six routes

struct Dsv41HitPack36 {
    uint16_t token_idx[kDsv41HitPackMax];
    uint16_t local_expert[kDsv41HitPackMax];
    float weight[kDsv41HitPackMax];
};

// Each emission covers a contiguous slice of the original hit order.
// The caller validates the hits before submission.
template <class Hit, class Emit>
inline void visit_dsv41_hit_packs(const Hit* hits, int n_hits, Emit&& emit) {
    for (int first = 0; first < n_hits;) {
        const int left = n_hits - first;
        const int n = left < kDsv41HitPackMax ? left : kDsv41HitPackMax;
        Dsv41HitPack36 pack{};
        for (int j = 0; j < n; ++j) {
            const auto& hit = hits[first + j];
            pack.token_idx[j] = uint16_t(hit.token_idx);
            pack.local_expert[j] = uint16_t(hit.local_expert);
            pack.weight[j] = hit.weight;
        }
        emit(first, n, pack);
        first += n;
    }
}

inline constexpr bool dsv41_hits_iquant_supported(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ2_XXS || t == GGML_IQ2_XS ||
           t == GGML_IQ2_S || t == GGML_IQ3_XXS;
}

// The graph, DSpark and the standalone parity test share the serial scale kernel.
namespace dsv41_graph_detail {

inline constexpr int kEmbd = 5120;

// Use constant offsets into by-value kernel arguments so the compiler needn't
// materialize an indirectly indexed array in private memory.
template<class T, int N>
inline T select_hit(const T (&values)[N], int j) {
    T v = values[0];
    #pragma unroll
    for (int i = 1; i < N; ++i)
        if (j == i) v = values[i];
    return v;
}

struct ScaleWeights32 {
    float w[32];
    float operator[](int j) const { return select_hit(w, j); }
};

struct ConsecutiveRows {
    int operator[](int j) const { return j; }
};

struct HitKernelProperties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        // Express reqd_sub_group_size(16) alongside the GRF property.
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

// A null batch scales direct results in place. Otherwise scatter each grouped
// result back to its original hit before the owner folds slots 0 through 5.
template<int E, class Weights, class Rows>
struct Dsv41ScaleHitRowsKernel : HitKernelProperties {
    float* out;
    const float* batch;
    Weights weights;
    Rows rows;
    int count;

    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_linear_id());
        if constexpr (E % 256) {
            if (i >= count * E) return;
        }
        const int j = rows[i / E], dst = j * E + i % E;
        out[dst] = (batch ? batch[i] : out[dst]) * weights[j];
    }
};

template<int E = kEmbd, class Rows = ConsecutiveRows>
inline void launch_dsv41_scale_rows_f32(sycl::queue& q, float* out, int count, const ScaleWeights32& small,
                                       const float* weights_dev, Rows rows = {}, const float* batch = nullptr) {
    const auto grid = dsv41::moe_detail::padded(size_t(count) * E);
    if (weights_dev)
        q.parallel_for(grid, Dsv41ScaleHitRowsKernel<E, const float*, Rows>{{}, out, batch, weights_dev, rows, count});
    else
        q.parallel_for(grid, Dsv41ScaleHitRowsKernel<E, ScaleWeights32, Rows>{{}, out, batch, small, rows, count});
}

} // namespace dsv41_graph_detail

namespace dsv41_hits_detail {

static_assert(iquant_detail::WG_SG == 8 && iquant_detail::SG == 16);
inline constexpr int R = 2;

struct Layout {
    size_t rb, jobs_per_hit, jobs;
};

// X is indexed by token for gate/up and by hit for down.
inline Layout validate(sycl::queue& q, uint32_t type, const float* X, float* out,
                       const Dsv41HitPack36& pack, int n_hits, int n_local_experts,
                       int rows, int cols, int input_rows, bool by_token) {
    using namespace dsv41::moe_detail;
    if (!q.is_in_order() || !dsv41_hits_iquant_supported(type) ||
        n_hits < 1 || n_hits > kDsv41HitPackMax || n_local_experts <= 0 ||
        rows <= 0 || cols <= 0 || cols % 256 || input_rows <= 0 ||
        !X || !out || !iquant_detail::aligned4(X) || !iquant_detail::aligned4(out))
        throw std::invalid_argument("DSV41 invalid routed projection");
    for (int j = 0; j < n_hits; ++j) {
        if ((by_token && pack.token_idx[j] >= input_rows) ||
            pack.local_expert[j] >= n_local_experts || !std::isfinite(pack.weight[j]))
            throw std::invalid_argument("DSV41 invalid routed hit");
    }
    disjoint(out, product(n_hits, rows), X, product(input_rows, cols));
    const size_t per_hit = iquant_detail::ceil_div_sz(size_t(rows), R);
    return {iquant_detail::row_bytes(type, cols), per_hit, product(n_hits, per_hit)};
}

inline void check_bank(const uint8_t* W, size_t stride, int n_local_experts, size_t rb,
                       const float* out, int n_hits, int rows) {
    using namespace dsv41::moe_detail;
    if (!W || stride < product(rows, rb))
        throw std::invalid_argument("DSV41 invalid expert bank or stride");
    disjoint(out, product(n_hits, rows), W, product(n_local_experts, stride));
}

template<class Launch>
inline void dispatch(sycl::queue& q, uint32_t type, Launch launch) {
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("DSV41 I-quant LUT allocation failed");
    switch (type) {
        case GGML_IQ1_S:   return launch.template operator()<GGML_IQ1_S>(lut);
        case GGML_IQ2_XXS: return launch.template operator()<GGML_IQ2_XXS>(lut);
        case GGML_IQ2_XS:  return launch.template operator()<GGML_IQ2_XS>(lut);
        case GGML_IQ2_S:   return launch.template operator()<GGML_IQ2_S>(lut);
        case GGML_IQ3_XXS: return launch.template operator()<GGML_IQ3_XXS>(lut);
        default: throw std::invalid_argument("DSV41 unsupported routed I-quant type");
    }
}

} // namespace dsv41_hits_detail

// accumulate_moe_block_g uses GemmKernel's visit order and mac. Only the grid
// location and the equivalent parity sign lookup change (IQ1_S and IQ2_S
// don't use the sign table). launch_nd supplies all 8 x 16 SLM loaders.
template<uint32_t WType>
struct Dsv41GateUpClampHitsKernel : dsv41_graph_detail::HitKernelProperties {
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    Dsv41HitPack36 pack;
    int FF, K;
    float clamp_limit;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;

    void operator()(sycl::nd_item<1> it) const {
        const auto* gridt = iquant_detail::iq_grid_slm<WType>(it, lut);
        const auto sg = it.get_sub_group();
        const size_t job = size_t(it.get_group(0)) * iquant_detail::WG_SG + sg.get_group_linear_id();
        if (job >= layout.jobs) return;
        constexpr int R = dsv41_hits_detail::R;
        const int lane = int(sg.get_local_linear_id());
        const int ff0 = int(job % layout.jobs_per_hit) * R;
        const int h = int(job / layout.jobs_per_hit);
        const size_t le = size_t(pack.local_expert[h]);
        const float* x = X + size_t(pack.token_idx[h]) * size_t(K);
        const uint8_t *g[R], *u[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = size_t(sycl::min(ff0 + r, FF - 1));
            g[r] = W_gate + le * exp_bytes_gate + row * layout.rb;
            u[r] = W_up + le * exp_bytes_up + row * layout.rb;
        }
        float ag[R]{}, au[R]{};
        for (int b = 0; b < K / 256; ++b) {
            const size_t off = size_t(b) * iquant_detail::block_bytes(WType);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                iquant_detail::accumulate_moe_block_g<WType>(g[r] + off, lut, gridt, x, b * 256, lane, ag[r]);
                iquant_detail::accumulate_moe_block_g<WType>(u[r] + off, lut, gridt, x, b * 256, lane, au[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float gv = sycl::reduce_over_group(sg, ag[r], sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, au[r], sycl::plus<float>());
            if (lane == 0 && ff0 + r < FF) {
                const float gg = sycl::fmin(gv, clamp_limit);
                const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                act_out[size_t(h) * size_t(FF) + size_t(ff0 + r)] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        }
    }
};

template<uint32_t WType>
struct Dsv41DownScaleHitsKernel : dsv41_graph_detail::HitKernelProperties {
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    Dsv41HitPack36 pack;
    int E, FF;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;

    void operator()(sycl::nd_item<1> it) const {
        const auto* gridt = iquant_detail::iq_grid_slm<WType>(it, lut);
        const auto sg = it.get_sub_group();
        const size_t job = size_t(it.get_group(0)) * iquant_detail::WG_SG + sg.get_group_linear_id();
        if (job >= layout.jobs) return;
        constexpr int R = dsv41_hits_detail::R;
        const int lane = int(sg.get_local_linear_id());
        const int e0 = int(job % layout.jobs_per_hit) * R;
        const int h = int(job / layout.jobs_per_hit);
        const size_t le = size_t(pack.local_expert[h]);
        const float* x = act_in + size_t(h) * size_t(FF);
        const uint8_t* d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = size_t(sycl::min(e0 + r, E - 1));
            d[r] = W_down + le * exp_bytes_down + row * layout.rb;
        }
        float ad[R]{};
        for (int b = 0; b < FF / 256; ++b) {
            const size_t off = size_t(b) * iquant_detail::block_bytes(WType);
            #pragma unroll
            for (int r = 0; r < R; ++r)
                iquant_detail::accumulate_moe_block_g<WType>(d[r] + off, lut, gridt, x, b * 256, lane, ad[r]);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dv = sycl::reduce_over_group(sg, ad[r], sycl::plus<float>());
            if (lane == 0 && e0 + r < E)
                out[size_t(h) * size_t(E) + size_t(e0 + r)] = dv * pack.weight[h];
        }
    }
};

inline void launch_dsv41_routed_hits_gate_up_clamp(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const Dsv41HitPack36& pack, int n_hits, int M, int n_local_experts, int FF, int K, float clamp_limit) {
    using namespace dsv41_hits_detail;
    if (!dsv41::moe_detail::positive(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed SwiGLU clamp");
    const auto layout = validate(q, wtype, X, act_out, pack, n_hits, n_local_experts, FF, K, M, true);
    check_bank(W_gate, exp_bytes_gate, n_local_experts, layout.rb, act_out, n_hits, FF);
    check_bank(W_up, exp_bytes_up, n_local_experts, layout.rb, act_out, n_hits, FF);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        iquant_detail::launch_nd(q, layout.jobs, Dsv41GateUpClampHitsKernel<T>{
            {}, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X, act_out, pack, FF, K, clamp_limit, layout, lut});
    });
}

inline void launch_dsv41_routed_hits_down_scale(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const Dsv41HitPack36& pack, int n_hits, int n_local_experts, int E, int FF) {
    using namespace dsv41_hits_detail;
    const auto layout = validate(q, wtype, act_in, out, pack, n_hits, n_local_experts, E, FF, n_hits, false);
    check_bank(W_down, exp_bytes_down, n_local_experts, layout.rb, out, n_hits, E);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        iquant_detail::launch_nd(q, layout.jobs, Dsv41DownScaleHitsKernel<T>{
            {}, W_down, exp_bytes_down, act_in, out, pack, E, FF, layout, lut});
    });
}

} // namespace b70
