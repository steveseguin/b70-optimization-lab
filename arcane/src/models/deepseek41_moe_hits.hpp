#pragma once
// DeepSeek-V4.1 routed experts. Keep the M=1 I-quant arithmetic independent
// for every hit, including duplicate experts and duplicate token indices.
#include "device.hpp"
#include "gguf.hpp"
#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"
#include "xe2_dsv41_moe.hpp"
#include "dsv41_ep.hpp"

#include <bit>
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

inline bool dsv41_group_expert_hits_enabled() {
    static const bool enabled = env_flag("B70_DSV41_GROUP_EXPERT_HITS", true);
    return enabled;
}

inline bool dsv41_hits_uniform_cnt_enabled() {
    static const bool enabled = env_flag("B70_DSV41_HITS_UNIFORM_CNT", true);
    return enabled;
}

inline bool dsv41_hits_fuse_k23_enabled() {
    static const bool enabled = env_flag("B70_DSV41_HITS_FUSE_K23", true);
    return enabled;
}

inline constexpr bool dsv41_hits_k23_type(uint32_t t) {
    return t == GGML_Q2_K || t == GGML_Q3_K;
}

// Group metadata followed by contiguous hits. Only the metadata is reordered:
// activation and output buffers always use the original slice-relative slots.
struct Dsv41GroupedHitPack36 {
    uint16_t local_expert[kDsv41HitPackMax];
    uint8_t group_start[kDsv41HitPackMax];
    uint8_t group_len[kDsv41HitPackMax];
    uint16_t token_idx[kDsv41HitPackMax];
    uint16_t hit_slot[kDsv41HitPackMax];
    float weight[kDsv41HitPackMax];
    int n_groups;
    int max_group_len;
};

inline constexpr Dsv41GroupedHitPack36 make_grouped_hit_pack(const Dsv41HitPack36& pack, int n_hits, bool group) {
    if (n_hits < 1 || n_hits > kDsv41HitPackMax)
        throw std::invalid_argument("DSV41 invalid routed hit count");
    Dsv41GroupedHitPack36 result{};
    static_assert(kDsv41HitPackMax <= 64);
    uint64_t used = 0;
    int next = 0;
    int max_len = 0;
    // Start with the first unused hit and take up to three later matches.
    for (int i = 0; i < n_hits; ++i) {
        if (used & (uint64_t{1} << i)) continue;
        const int g = result.n_groups++;
        result.local_expert[g] = pack.local_expert[i];
        result.group_start[g] = uint8_t(next);
        for (int j = i; j < n_hits; ++j) {
            if (pack.local_expert[j] != pack.local_expert[i] || (used & (uint64_t{1} << j))) continue;
            used |= uint64_t{1} << j;
            result.token_idx[next] = pack.token_idx[j];
            result.hit_slot[next] = uint16_t(j);
            result.weight[next] = pack.weight[j];
            ++next;
            ++result.group_len[g];
            if (!group || result.group_len[g] == 4) break;
        }
        if (int(result.group_len[g]) > max_len) max_len = int(result.group_len[g]);
    }
    result.max_group_len = max_len;
    return result;
}

inline constexpr bool dsv41_hits_iquant_supported(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS ||
           t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_Q2_K || t == GGML_Q3_K;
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
    size_t rb, wgs_per_group, jobs_per_group, n_groups, jobs;

    Layout(size_t row_bytes, int rows, int groups_count)
        : rb(row_bytes),
          wgs_per_group(iquant_detail::ceil_div_sz(iquant_detail::ceil_div_sz(size_t(rows), R), iquant_detail::WG_SG)),
          jobs_per_group(dsv41::moe_detail::product(wgs_per_group, iquant_detail::WG_SG)),
          n_groups(size_t(groups_count)),
          jobs(dsv41::moe_detail::product(size_t(groups_count), jobs_per_group)) {}
};

template<uint32_t WType>
inline constexpr bool is_k23() {
    return WType == GGML_Q2_K || WType == GGML_Q3_K;
}

inline constexpr size_t hits_block_bytes(uint32_t t) {
    return t == GGML_Q2_K ? 84u : (t == GGML_Q3_K ? 110u : iquant_detail::block_bytes(t));
}

inline size_t hits_row_bytes(uint32_t t, int cols) {
    return dsv41_hits_k23_type(t) ? dsv41::moe_detail::product(size_t(cols) / 256u, hits_block_bytes(t))
                                  : iquant_detail::row_bytes(t, cols);
}

inline size_t validate_gpu_plan(sycl::queue& q, uint32_t type, const float* X, float* out,
                                const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan, int max_hits,
                                int n_local_experts, int rows, int cols, int input_rows) {
    using namespace dsv41::moe_detail;
    if (!q.is_in_order() || !dsv41_hits_iquant_supported(type) || !d_plan ||
        max_hits < 1 || max_hits > dsv41_ep::kGpuRouteMaxSlots || n_local_experts <= 0 ||
        rows <= 0 || cols <= 0 || cols % 256 || input_rows <= 0 ||
        !X || !out || !iquant_detail::aligned4(X) || !iquant_detail::aligned4(out))
        throw std::invalid_argument("DSV41 invalid GPU-plan routed projection");
    disjoint(out, product(max_hits, rows), X, product(input_rows, cols));
    return hits_row_bytes(type, cols);
}
// X is indexed by token for gate/up and by hit for down.
inline size_t validate(sycl::queue& q, uint32_t type, const float* X, float* out,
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
    return hits_row_bytes(type, cols);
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
    if (type == GGML_Q2_K) return launch.template operator()<GGML_Q2_K>(nullptr);
    if (type == GGML_Q3_K) return launch.template operator()<GGML_Q3_K>(nullptr);
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("DSV41 I-quant LUT allocation failed");
    switch (type) {
        case GGML_IQ1_S:   return launch.template operator()<GGML_IQ1_S>(lut);
        case GGML_IQ1_M:   return launch.template operator()<GGML_IQ1_M>(lut);
        case GGML_IQ2_XXS: return launch.template operator()<GGML_IQ2_XXS>(lut);
        case GGML_IQ2_XS:  return launch.template operator()<GGML_IQ2_XS>(lut);
        case GGML_IQ2_S:   return launch.template operator()<GGML_IQ2_S>(lut);
        case GGML_IQ3_XXS: return launch.template operator()<GGML_IQ3_XXS>(lut);
        default: throw std::invalid_argument("DSV41 unsupported routed I-quant type");
    }
}

// Pure scalar bit-packed structs (zero C arrays) so LLVM/IGC never spills
// indirectly indexed by-value kernel parameters to private_space.
struct PackedU16x36 {
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0, w8 = 0;

    constexpr void set(int idx, uint16_t v) {
        const uint64_t bits = uint64_t(v) << ((idx & 3) * 16);
        const uint64_t mask = uint64_t{0xFFFFu} << ((idx & 3) * 16);
        const int word = idx >> 2;
        if (word == 0) w0 = (w0 & ~mask) | bits;
        else if (word == 1) w1 = (w1 & ~mask) | bits;
        else if (word == 2) w2 = (w2 & ~mask) | bits;
        else if (word == 3) w3 = (w3 & ~mask) | bits;
        else if (word == 4) w4 = (w4 & ~mask) | bits;
        else if (word == 5) w5 = (w5 & ~mask) | bits;
        else if (word == 6) w6 = (w6 & ~mask) | bits;
        else if (word == 7) w7 = (w7 & ~mask) | bits;
        else if (word == 8) w8 = (w8 & ~mask) | bits;
    }

    [[gnu::always_inline]] inline uint16_t get(int idx) const {
        const int word = idx >> 2;
        uint64_t v = w0;
        if (word == 1) v = w1;
        else if (word == 2) v = w2;
        else if (word == 3) v = w3;
        else if (word == 4) v = w4;
        else if (word == 5) v = w5;
        else if (word == 6) v = w6;
        else if (word == 7) v = w7;
        else if (word == 8) v = w8;
        return uint16_t((v >> ((idx & 3) * 16)) & 0xFFFFu);
    }
};

struct PackedF32x36 {
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0, w8 = 0;
    uint64_t w9 = 0, w10 = 0, w11 = 0, w12 = 0, w13 = 0, w14 = 0, w15 = 0, w16 = 0, w17 = 0;

    constexpr void set(int idx, float f) {
        const uint32_t u = std::bit_cast<uint32_t>(f);
        const int shift = (idx & 1) * 32;
        const uint64_t bits = uint64_t(u) << shift;
        const uint64_t mask = uint64_t{0xFFFFFFFFu} << shift;
        const int word = idx >> 1;
        if (word == 0) w0 = (w0 & ~mask) | bits;
        else if (word == 1) w1 = (w1 & ~mask) | bits;
        else if (word == 2) w2 = (w2 & ~mask) | bits;
        else if (word == 3) w3 = (w3 & ~mask) | bits;
        else if (word == 4) w4 = (w4 & ~mask) | bits;
        else if (word == 5) w5 = (w5 & ~mask) | bits;
        else if (word == 6) w6 = (w6 & ~mask) | bits;
        else if (word == 7) w7 = (w7 & ~mask) | bits;
        else if (word == 8) w8 = (w8 & ~mask) | bits;
        else if (word == 9) w9 = (w9 & ~mask) | bits;
        else if (word == 10) w10 = (w10 & ~mask) | bits;
        else if (word == 11) w11 = (w11 & ~mask) | bits;
        else if (word == 12) w12 = (w12 & ~mask) | bits;
        else if (word == 13) w13 = (w13 & ~mask) | bits;
        else if (word == 14) w14 = (w14 & ~mask) | bits;
        else if (word == 15) w15 = (w15 & ~mask) | bits;
        else if (word == 16) w16 = (w16 & ~mask) | bits;
        else if (word == 17) w17 = (w17 & ~mask) | bits;
    }

    [[gnu::always_inline]] inline float get(int idx) const {
        const int word = idx >> 1;
        uint64_t v = w0;
        if (word == 1) v = w1;
        else if (word == 2) v = w2;
        else if (word == 3) v = w3;
        else if (word == 4) v = w4;
        else if (word == 5) v = w5;
        else if (word == 6) v = w6;
        else if (word == 7) v = w7;
        else if (word == 8) v = w8;
        else if (word == 9) v = w9;
        else if (word == 10) v = w10;
        else if (word == 11) v = w11;
        else if (word == 12) v = w12;
        else if (word == 13) v = w13;
        else if (word == 14) v = w14;
        else if (word == 15) v = w15;
        else if (word == 16) v = w16;
        else if (word == 17) v = w17;
        return std::bit_cast<float>(uint32_t((v >> ((idx & 1) * 32)) & 0xFFFFFFFFu));
    }
};

struct Dsv41GateUpScalarPack36 {
    PackedU16x36 local_expert;
    PackedU16x36 token_idx;
    PackedU16x36 meta_slot;
};

struct Dsv41DownScalarPack36 {
    PackedU16x36 local_expert;
    PackedU16x36 meta_slot;
    PackedU16x36 out_slot;
    PackedF32x36 weight;
};

inline constexpr PackedU16x36 pack_meta_slots(const Dsv41GroupedHitPack36& gpack, int n_hits) {
    PackedU16x36 m{};
    for (int k = 0; k < n_hits; ++k) {
        const uint16_t gs = (k < gpack.n_groups) ? uint16_t(gpack.group_start[k]) : 0u;
        const uint16_t gl = (k < gpack.n_groups) ? uint16_t(gpack.group_len[k]) : 0u;
        m.set(k, uint16_t((uint16_t(gpack.hit_slot[k]) & 0x3Fu) | ((gs & 0x3Fu) << 6) | ((gl & 0xFu) << 12)));
    }
    return m;
}

inline constexpr Dsv41GateUpScalarPack36 make_gate_up_scalar_pack(const Dsv41GroupedHitPack36& gpack, int n_hits) {
    Dsv41GateUpScalarPack36 s{};
    for (int g = 0; g < gpack.n_groups; ++g) s.local_expert.set(g, gpack.local_expert[g]);
    for (int i = 0; i < n_hits; ++i) s.token_idx.set(i, gpack.token_idx[i]);
    s.meta_slot = pack_meta_slots(gpack, n_hits);
    return s;
}

inline constexpr Dsv41DownScalarPack36 make_down_scalar_pack(const Dsv41GroupedHitPack36& gpack, int n_hits,
                                                             const uint16_t* out_slots = nullptr) {
    Dsv41DownScalarPack36 s{};
    for (int g = 0; g < gpack.n_groups; ++g) s.local_expert.set(g, gpack.local_expert[g]);
    s.meta_slot = pack_meta_slots(gpack, n_hits);
    for (int i = 0; i < n_hits; ++i) {
        s.out_slot.set(i, out_slots ? out_slots[gpack.hit_slot[i]] : uint16_t(gpack.hit_slot[i] & 0x3Fu));
        s.weight.set(i, gpack.weight[i]);
    }
    return s;
}

template<uint32_t WType>
struct HitsGridTraits {
    using T = typename iquant_detail::IqGrid<WType>::T;
    static constexpr int N = iquant_detail::IqGrid<WType>::N;
    static const T* global(const iquant_detail::DeviceLut* lut) {
        return iquant_detail::IqGrid<WType>::global(lut);
    }
    static const T* slm_for_max1(sycl::nd_item<1> it, const iquant_detail::DeviceLut* lut) {
        return iquant_detail::iq_grid_slm<WType>(it, lut);
    }
};

template<>
struct HitsGridTraits<GGML_Q2_K> {
    using T = uint8_t;
    static constexpr int N = 1;
    static const T* global(const iquant_detail::DeviceLut*) { return nullptr; }
    static const T* slm_for_max1(sycl::nd_item<1>, const iquant_detail::DeviceLut*) { return nullptr; }
};

template<>
struct HitsGridTraits<GGML_Q3_K> : HitsGridTraits<GGML_Q2_K> {};

template<uint32_t WType, int MaxCnt>
struct HitSlm {
    using GT = typename HitsGridTraits<WType>::T;
    alignas(16) float x[MaxCnt][16 * 17]; // 17-float stride avoids 32-bank SLM conflicts across 16 lanes
    GT grid[HitsGridTraits<WType>::N];
};

template<uint32_t WType>
struct SingleDot {
    const iquant_detail::DeviceLut* lut;
    const typename HitsGridTraits<WType>::T* gridt;
    int lane;
    const float* x0;

    [[gnu::always_inline]] void operator()(const uint8_t* blk, int k0, float& a0) const {
        if constexpr (is_k23<WType>()) {
            for (int i = lane; i < 256; i += 16)
                a0 = mac(a0, dequant_k23_value<WType>(blk, i), x0[k0 + i]);
        } else {
            auto visit = [&](int k, float w) { a0 = mac(a0, w, x0[k]); };
            iquant_detail::visit_block_g<WType, WType != GGML_IQ2_S>(blk, lut, gridt, k0, lane, visit);
        }
    }
};

// One weight row per call. The work-group stages up to MaxCnt activation blocks
// into conflict-free SLM so GroupDot stays branchless and free of LSC gathers.
// Limit K/Q sub-block unrolling so IGC does not hoist every hit's dequantization
// temporaries across the whole 16-step loop. The scalar-pack Q2_K four-hit gate
// keeps full unrolling: restricting it costs more than its standalone spill.
template<uint32_t WType, int MaxCnt, int Unroll = 12>
struct GroupDot {
    const iquant_detail::DeviceLut* lut;
    const typename HitsGridTraits<WType>::T* gridt;
    int lane;
    const float *sx0, *sx1, *sx2, *sx3;

    [[gnu::always_inline]] void operator()(const uint8_t* blk, int k0, float& a0, float& a1, float& a2, float& a3) const {
        if constexpr (is_k23<WType>()) {
            #pragma unroll(Unroll)
            for (int sub = 0; sub < 16; ++sub) {
                const float w = dequant_k23_value<WType>(blk, sub * 16 + lane);
                const int idx = sub * 17;
                a0 = mac(a0, w, sx0[idx]);
                if constexpr (MaxCnt >= 2) a1 = mac(a1, w, sx1[idx]);
                if constexpr (MaxCnt >= 3) a2 = mac(a2, w, sx2[idx]);
                if constexpr (MaxCnt >= 4) a3 = mac(a3, w, sx3[idx]);
            }
        } else {
            const int k_lane = k0 + lane * 16;
            auto visit = [&](int k, float w) {
                const int idx = k - k_lane;
                a0 = mac(a0, w, sx0[idx]);
                if constexpr (MaxCnt >= 2) a1 = mac(a1, w, sx1[idx]);
                if constexpr (MaxCnt >= 3) a2 = mac(a2, w, sx2[idx]);
                if constexpr (MaxCnt >= 4) a3 = mac(a3, w, sx3[idx]);
            };
            iquant_detail::visit_block_g<WType, WType != GGML_IQ2_S>(blk, lut, gridt, k0, lane, visit);
        }
    }
};

template<class Fn>
inline void dispatch_max_cnt(int max_group_len, Fn fn) {
    if (max_group_len <= 1) fn.template operator()<1>();
    else if (max_group_len == 2) fn.template operator()<2>();
    else if (max_group_len == 3) fn.template operator()<3>();
    else fn.template operator()<4>();
}

} // namespace dsv41_hits_detail

// launch_nd supplies all 8 x 16 SLM loaders, including padded subgroups.
// Every work-item in the group executes every barrier inside the block loop.
template<uint32_t WType, int MaxCnt = 4>
struct Dsv41GateUpClampHitsKernel : dsv41_graph_detail::HitKernelProperties {
    static constexpr bool kKeepQ2FourHitUnroll = true;
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    dsv41_hits_detail::Dsv41GateUpScalarPack36 spack;
    int FF, K;
    float clamp_limit;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        constexpr int R = dsv41_hits_detail::R;
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int ff0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = (ff0 < FF);
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto token = [&](int i) { return X + size_t(spack.token_idx.get(i)) * K; };
        const auto store1 = [&](int slot_idx, int r, float ag, float au) {
            const float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>());
            if (lane == 0 && ff0 + r < FF) {
                const int slot = int(spack.meta_slot.get(slot_idx) & 0x3Fu);
                const float gg = sycl::fmin(gv, clamp_limit);
                const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                act_out[size_t(slot) * FF + ff0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        };
        const float* x0 = token(gs);
        if constexpr (MaxCnt == 1) {
            const auto* gridt = dsv41_hits_detail::HitsGridTraits<WType>::slm_for_max1(it, lut);
            if (!active) return;
            const dsv41_hits_detail::SingleDot<WType> dot{lut, gridt, lane, x0};
            const uint8_t* g0 = W_gate + le * exp_bytes_gate + size_t(ff0) * layout.rb;
            const uint8_t* u0 = W_up + le * exp_bytes_up + size_t(ff0) * layout.rb;
            const uint8_t* g1 = ff0 + 1 < FF ? g0 + layout.rb : g0;
            const uint8_t* u1 = ff0 + 1 < FF ? u0 + layout.rb : u0;
            float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
            for (int b = 0; b < K / 256; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                const int k0 = b * 256;
                dot(g0 + off, k0, ag0);
                dot(u0 + off, k0, au0);
                dot(g1 + off, k0, ag1);
                dot(u1 + off, k0, au1);
            }
            store1(gs, 0, ag0, au0);
            store1(gs, 1, ag1, au1);
        } else {
            auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
                dsv41_hits_detail::HitSlm<WType, MaxCnt>>(it.get_group());
            const int tid = int(it.get_local_linear_id());
            if constexpr (!dsv41_hits_detail::is_k23<WType>()) {
                const auto* gsrc = dsv41_hits_detail::HitsGridTraits<WType>::global(lut);
                for (int i = tid; i < dsv41_hits_detail::HitsGridTraits<WType>::N;
                     i += int(iquant_detail::WG_SG * iquant_detail::SG))
                    slm.grid[i] = gsrc[i];
            }

            if (uniform_cnt && cnt == 1) {
                // Barrier publishes slm.grid before any subgroup-uniform early exit.
                if constexpr (!dsv41_hits_detail::is_k23<WType>()) sycl::group_barrier(it.get_group());
                if (!active) return;
                const dsv41_hits_detail::SingleDot<WType> dot{lut, slm.grid, lane, x0};
                const uint8_t* g0 = W_gate + le * exp_bytes_gate + size_t(ff0) * layout.rb;
                const uint8_t* u0 = W_up + le * exp_bytes_up + size_t(ff0) * layout.rb;
                const uint8_t* g1 = ff0 + 1 < FF ? g0 + layout.rb : g0;
                const uint8_t* u1 = ff0 + 1 < FF ? u0 + layout.rb : u0;
                float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
                for (int b = 0; b < K / 256; ++b) {
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                    const int k0 = b * 256;
                    dot(g0 + off, k0, ag0);
                    dot(u0 + off, k0, au0);
                    dot(g1 + off, k0, ag1);
                    dot(u1 + off, k0, au1);
                }
                store1(gs, 0, ag0, au0);
                store1(gs, 1, ag1, au1);
                return;
            }

            auto run_grouped = [&]<int CurCnt>() {
                const int ff_safe = active ? ff0 : 0;
                const float* x1 = (CurCnt >= 2 && cnt > 1) ? token(gs + 1) : x0;
                const float* x2 = (CurCnt >= 3 && cnt > 2) ? token(gs + 2) : x0;
                const float* x3 = (CurCnt >= 4 && cnt > 3) ? token(gs + 3) : x0;
                const int lane_slm = dsv41_hits_detail::is_k23<WType>() ? lane : (lane * 17);
                const float* sx0 = &slm.x[0][lane_slm];
                const float* sx1 = &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm];
                const float* sx2 = &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm];
                const float* sx3 = &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm];
                const dsv41_hits_detail::GroupDot<WType, CurCnt,
                    (kKeepQ2FourHitUnroll && WType == GGML_Q2_K && CurCnt == 4) ? 16 : 12> dot{lut, slm.grid, lane, sx0, sx1, sx2, sx3};

                const uint8_t* g0 = W_gate + le * exp_bytes_gate + size_t(ff_safe) * layout.rb;
                const uint8_t* u0 = W_up + le * exp_bytes_up + size_t(ff_safe) * layout.rb;
                const uint8_t* g1 = ff_safe + 1 < FF ? g0 + layout.rb : g0;
                const uint8_t* u1 = ff_safe + 1 < FF ? u0 + layout.rb : u0;
                float ag0_0 = 0, ag0_1 = 0, ag1_0 = 0, ag1_1 = 0, ag2_0 = 0, ag2_1 = 0, ag3_0 = 0, ag3_1 = 0;
                float au0_0 = 0, au0_1 = 0, au1_0 = 0, au1_1 = 0, au2_0 = 0, au2_1 = 0, au3_0 = 0, au3_1 = 0;
                const int i0 = tid, i1 = tid + 128;
                const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
                for (int b = 0; b < K / 256; ++b) {
                    if (b > 0) sycl::group_barrier(it.get_group());
                    const int k0 = b * 256;
                    slm.x[0][s0] = x0[k0 + i0];
                    slm.x[0][s1] = x0[k0 + i1];
                    if constexpr (CurCnt >= 2) {
                        slm.x[1][s0] = x1[k0 + i0];
                        slm.x[1][s1] = x1[k0 + i1];
                    }
                    if constexpr (CurCnt >= 3) {
                        slm.x[2][s0] = x2[k0 + i0];
                        slm.x[2][s1] = x2[k0 + i1];
                    }
                    if constexpr (CurCnt >= 4) {
                        slm.x[3][s0] = x3[k0 + i0];
                        slm.x[3][s1] = x3[k0 + i1];
                    }
                    sycl::group_barrier(it.get_group());
                    if (active) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        dot(g0 + off, k0, ag0_0, ag1_0, ag2_0, ag3_0);
                        dot(u0 + off, k0, au0_0, au1_0, au2_0, au3_0);
                        dot(g1 + off, k0, ag0_1, ag1_1, ag2_1, ag3_1);
                        dot(u1 + off, k0, au0_1, au1_1, au2_1, au3_1);
                    }
                }
                if (!active) return;
                store1(gs, 0, ag0_0, au0_0);
                store1(gs, 1, ag0_1, au0_1);
                if constexpr (CurCnt >= 2) if (cnt > 1) {
                    store1(gs + 1, 0, ag1_0, au1_0);
                    store1(gs + 1, 1, ag1_1, au1_1);
                }
                if constexpr (CurCnt >= 3) if (cnt > 2) {
                    store1(gs + 2, 0, ag2_0, au2_0);
                    store1(gs + 2, 1, ag2_1, au2_1);
                }
                if constexpr (CurCnt >= 4) if (cnt > 3) {
                    store1(gs + 3, 0, ag3_0, au3_0);
                    store1(gs + 3, 1, ag3_1, au3_1);
                }
            };
            if constexpr (MaxCnt >= 3) {
                if (uniform_cnt && cnt == 2) { run_grouped.template operator()<2>(); return; }
            }
            if constexpr (MaxCnt == 4) {
                if (uniform_cnt && cnt == 3) { run_grouped.template operator()<3>(); return; }
            }
            run_grouped.template operator()<MaxCnt>();
        }
    }
};

template<uint32_t WType, int MaxCnt = 4>
struct Dsv41DownScaleHitsKernel : dsv41_graph_detail::HitKernelProperties {
    static constexpr bool kKeepQ2FourHitUnroll = false;
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    dsv41_hits_detail::Dsv41DownScalarPack36 spack;
    int E, FF;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        constexpr int R = dsv41_hits_detail::R;
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int e0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = (e0 < E);
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto activation = [&](int i) { return act_in + size_t(spack.meta_slot.get(i) & 0x3Fu) * FF; };
        const auto store1 = [&](int slot_idx, float a0, float a1) {
            const float dv0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
            const float dv1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
            if (lane == 0) {
                const int oslot = int(spack.out_slot.get(slot_idx));
                const float wt = spack.weight.get(slot_idx);
                float* y = out + size_t(oslot) * E + e0;
                y[0] = dv0 * wt;
                if (e0 + 1 < E) y[1] = dv1 * wt;
            }
        };
        const float* x0 = activation(gs);
        if constexpr (MaxCnt == 1) {
            const auto* gridt = dsv41_hits_detail::HitsGridTraits<WType>::slm_for_max1(it, lut);
            if (!active) return;
            const dsv41_hits_detail::SingleDot<WType> dot{lut, gridt, lane, x0};
            const uint8_t* d0 = W_down + le * exp_bytes_down + size_t(e0) * layout.rb;
            const uint8_t* d1 = e0 + 1 < E ? d0 + layout.rb : d0;
            float ad0 = 0, ad1 = 0;
            for (int b = 0; b < FF / 256; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                const int k0 = b * 256;
                dot(d0 + off, k0, ad0);
                dot(d1 + off, k0, ad1);
            }
            store1(gs, ad0, ad1);
        } else {
            auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
                dsv41_hits_detail::HitSlm<WType, MaxCnt>>(it.get_group());
            const int tid = int(it.get_local_linear_id());
            if constexpr (!dsv41_hits_detail::is_k23<WType>()) {
                const auto* gsrc = dsv41_hits_detail::HitsGridTraits<WType>::global(lut);
                for (int i = tid; i < dsv41_hits_detail::HitsGridTraits<WType>::N;
                     i += int(iquant_detail::WG_SG * iquant_detail::SG))
                    slm.grid[i] = gsrc[i];
            }

            if (uniform_cnt && cnt == 1) {
                if constexpr (!dsv41_hits_detail::is_k23<WType>()) sycl::group_barrier(it.get_group());
                if (!active) return;
                const dsv41_hits_detail::SingleDot<WType> dot{lut, slm.grid, lane, x0};
                const uint8_t* d0 = W_down + le * exp_bytes_down + size_t(e0) * layout.rb;
                const uint8_t* d1 = e0 + 1 < E ? d0 + layout.rb : d0;
                float ad0 = 0, ad1 = 0;
                for (int b = 0; b < FF / 256; ++b) {
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                    const int k0 = b * 256;
                    dot(d0 + off, k0, ad0);
                    dot(d1 + off, k0, ad1);
                }
                store1(gs, ad0, ad1);
                return;
            }

            auto run_grouped = [&]<int CurCnt>() {
                const int e_safe = active ? e0 : 0;
                const float* x1 = (CurCnt >= 2 && cnt > 1) ? activation(gs + 1) : x0;
                const float* x2 = (CurCnt >= 3 && cnt > 2) ? activation(gs + 2) : x0;
                const float* x3 = (CurCnt >= 4 && cnt > 3) ? activation(gs + 3) : x0;
                const int lane_slm = dsv41_hits_detail::is_k23<WType>() ? lane : (lane * 17);
                const float* sx0 = &slm.x[0][lane_slm];
                const float* sx1 = &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm];
                const float* sx2 = &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm];
                const float* sx3 = &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm];
                const dsv41_hits_detail::GroupDot<WType, CurCnt,
                    (kKeepQ2FourHitUnroll && WType == GGML_Q2_K && CurCnt == 4) ? 16 : 12> dot{lut, slm.grid, lane, sx0, sx1, sx2, sx3};

                const uint8_t* d0 = W_down + le * exp_bytes_down + size_t(e_safe) * layout.rb;
                const uint8_t* d1 = e_safe + 1 < E ? d0 + layout.rb : d0;
                float ad0_0 = 0, ad0_1 = 0, ad1_0 = 0, ad1_1 = 0, ad2_0 = 0, ad2_1 = 0, ad3_0 = 0, ad3_1 = 0;
                const int i0 = tid, i1 = tid + 128;
                const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
                for (int b = 0; b < FF / 256; ++b) {
                    if (b > 0) sycl::group_barrier(it.get_group());
                    const int k0 = b * 256;
                    slm.x[0][s0] = x0[k0 + i0];
                    slm.x[0][s1] = x0[k0 + i1];
                    if constexpr (CurCnt >= 2) {
                        slm.x[1][s0] = x1[k0 + i0];
                        slm.x[1][s1] = x1[k0 + i1];
                    }
                    if constexpr (CurCnt >= 3) {
                        slm.x[2][s0] = x2[k0 + i0];
                        slm.x[2][s1] = x2[k0 + i1];
                    }
                    if constexpr (CurCnt >= 4) {
                        slm.x[3][s0] = x3[k0 + i0];
                        slm.x[3][s1] = x3[k0 + i1];
                    }
                    sycl::group_barrier(it.get_group());
                    if (active) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        dot(d0 + off, k0, ad0_0, ad1_0, ad2_0, ad3_0);
                        dot(d1 + off, k0, ad0_1, ad1_1, ad2_1, ad3_1);
                    }
                }
                if (!active) return;
                store1(gs, ad0_0, ad0_1);
                if constexpr (CurCnt >= 2) if (cnt > 1) store1(gs + 1, ad1_0, ad1_1);
                if constexpr (CurCnt >= 3) if (cnt > 2) store1(gs + 2, ad2_0, ad2_1);
                if constexpr (CurCnt >= 4) if (cnt > 3) store1(gs + 3, ad3_0, ad3_1);
            };
            if constexpr (MaxCnt >= 3) {
                if (uniform_cnt && cnt == 2) { run_grouped.template operator()<2>(); return; }
            }
            if constexpr (MaxCnt == 4) {
                if (uniform_cnt && cnt == 3) { run_grouped.template operator()<3>(); return; }
            }
            run_grouped.template operator()<MaxCnt>();
        }
    }
};

inline void launch_dsv41_routed_hits_gate_up_clamp(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const Dsv41HitPack36& pack, int n_hits, int M, int n_local_experts, int FF, int K, float clamp_limit,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled()) {
    using namespace dsv41_hits_detail;
    if (!dsv41::moe_detail::positive(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed SwiGLU clamp");
    const size_t rb = validate(q, wtype, X, act_out, pack, n_hits, n_local_experts, FF, K, M, true);
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    const auto spack = make_gate_up_scalar_pack(gpack, n_hits);
    const Layout layout(rb, FF, gpack.n_groups);
    check_bank(W_gate, exp_bytes_gate, n_local_experts, layout.rb, act_out, n_hits, FF);
    check_bank(W_up, exp_bytes_up, n_local_experts, layout.rb, act_out, n_hits, FF);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        dispatch_max_cnt(gpack.max_group_len, [&]<int MaxCnt>() {
            iquant_detail::launch_nd(q, layout.jobs, Dsv41GateUpClampHitsKernel<T, MaxCnt>{
                {}, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X, act_out, spack, FF, K, clamp_limit, layout, lut,
                uniform_cnt});
        });
    });
}

inline void launch_dsv41_routed_hits_down_scale(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const Dsv41HitPack36& pack, int n_hits, int n_local_experts, int E, int FF,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled(),
    const uint16_t* out_slots = nullptr, int out_rows = 0) {
    using namespace dsv41_hits_detail;
    const size_t rb = validate(q, wtype, act_in, out, pack, n_hits, n_local_experts, E, FF, n_hits, false);
    const int effective_out_rows = out_slots ? out_rows : n_hits;
    if (effective_out_rows < n_hits)
        throw std::invalid_argument("DSV41 invalid routed down output row extent");
    if (out_slots) {
        for (int j = 0; j < n_hits; ++j) {
            const uint16_t slot = out_slots[j];
            if (int(slot) >= effective_out_rows)
                throw std::invalid_argument("DSV41 routed down out_slot out of range");
            for (int k = 0; k < j; ++k) {
                if (out_slots[k] == slot)
                    throw std::invalid_argument("DSV41 routed down duplicate out_slot");
            }
        }
        if (effective_out_rows > n_hits) {
            dsv41::moe_detail::disjoint(out, dsv41::moe_detail::product(effective_out_rows, E),
                                        act_in, dsv41::moe_detail::product(n_hits, FF));
        }
    }
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    const auto spack = make_down_scalar_pack(gpack, n_hits, out_slots);
    const Layout layout(rb, E, gpack.n_groups);
    check_bank(W_down, exp_bytes_down, n_local_experts, layout.rb, out, effective_out_rows, E);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        dispatch_max_cnt(gpack.max_group_len, [&]<int MaxCnt>() {
            iquant_detail::launch_nd(q, layout.jobs, Dsv41DownScaleHitsKernel<T, MaxCnt>{
                {}, W_down, exp_bytes_down, act_in, out, spack, E, FF, layout, lut, uniform_cnt});
        });
    });
}

// Device-plan variants reading Dsv41Ep6GpuRankPlan36 directly from local GPU memory (zero host round-trip).
template<uint32_t WType>
struct Dsv41GateUpClampGpuPlanKernel : dsv41_graph_detail::HitKernelProperties {
    static constexpr bool kKeepQ2FourHitUnroll = false;
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan;
    int FF, K;
    float clamp_limit;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = it.get_group(0);
        const int group0 = int(wg / layout.wgs_per_group);
        const int ng = d_plan->n_groups;
        if (group0 < 0 || group0 >= ng) return;  // work-group-uniform early exit before SLM/barrier

        const auto sg = it.get_sub_group();
        constexpr int R = dsv41_hits_detail::R;
        const int lane = int(sg.get_local_linear_id());
        const int ff0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = (ff0 < FF);

        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
            dsv41_hits_detail::HitSlm<WType, 4>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        if constexpr (!dsv41_hits_detail::is_k23<WType>()) {
            const auto* gsrc = dsv41_hits_detail::HitsGridTraits<WType>::global(lut);
            for (int i = tid; i < dsv41_hits_detail::HitsGridTraits<WType>::N;
                 i += int(iquant_detail::WG_SG * iquant_detail::SG))
                slm.grid[i] = gsrc[i];
            sycl::group_barrier(it.get_group());
        }

        const int stride_g = int(layout.n_groups);
        for (int group = group0; group < ng; group += stride_g) {
            if (group > group0) sycl::group_barrier(it.get_group());
            const size_t le = size_t(d_plan->group_expert[group]);
            const int gs = int(d_plan->group_start[group]);
            const int cnt = int(d_plan->group_len[group]);
            const int eff_cnt = uniform_cnt ? cnt : d_plan->max_group_len;
            const auto token = [&](int i) { return X + size_t(d_plan->group_tok[i]) * K; };
            const auto store1 = [&](int slot_idx, int r, float ag, float au) {
                const float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>());
                if (lane == 0 && ff0 + r < FF) {
                    const int slot = int(d_plan->group_slot[slot_idx]);
                    const float gg = sycl::fmin(gv, clamp_limit);
                    const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                    act_out[size_t(slot) * FF + ff0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
            };

            const float* x0 = token(gs);
            if (eff_cnt <= 1) {
                if (active) {
                    const dsv41_hits_detail::SingleDot<WType> dot{lut, slm.grid, lane, x0};
                    const uint8_t* g0 = W_gate + le * exp_bytes_gate + size_t(ff0) * layout.rb;
                    const uint8_t* u0 = W_up + le * exp_bytes_up + size_t(ff0) * layout.rb;
                    const uint8_t* g1 = ff0 + 1 < FF ? g0 + layout.rb : g0;
                    const uint8_t* u1 = ff0 + 1 < FF ? u0 + layout.rb : u0;
                    float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
                    for (int b = 0; b < K / 256; ++b) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        const int k0 = b * 256;
                        dot(g0 + off, k0, ag0);
                        dot(u0 + off, k0, au0);
                        dot(g1 + off, k0, ag1);
                        dot(u1 + off, k0, au1);
                    }
                    store1(gs, 0, ag0, au0);
                    store1(gs, 1, ag1, au1);
                }
                continue;
            }

            auto run_grouped = [&]<int CurCnt>() {
                const int ff_safe = active ? ff0 : 0;
                const float* x1 = (CurCnt >= 2 && cnt > 1) ? token(gs + 1) : x0;
                const float* x2 = (CurCnt >= 3 && cnt > 2) ? token(gs + 2) : x0;
                const float* x3 = (CurCnt >= 4 && cnt > 3) ? token(gs + 3) : x0;
                const int lane_slm = dsv41_hits_detail::is_k23<WType>() ? lane : (lane * 17);
                const float* sx0 = &slm.x[0][lane_slm];
                const float* sx1 = &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm];
                const float* sx2 = &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm];
                const float* sx3 = &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm];
                const dsv41_hits_detail::GroupDot<WType, CurCnt,
                    (kKeepQ2FourHitUnroll && WType == GGML_Q2_K && CurCnt == 4) ? 16 : 12> dot{lut, slm.grid, lane, sx0, sx1, sx2, sx3};

                const uint8_t* g0 = W_gate + le * exp_bytes_gate + size_t(ff_safe) * layout.rb;
                const uint8_t* u0 = W_up + le * exp_bytes_up + size_t(ff_safe) * layout.rb;
                const uint8_t* g1 = ff_safe + 1 < FF ? g0 + layout.rb : g0;
                const uint8_t* u1 = ff_safe + 1 < FF ? u0 + layout.rb : u0;
                float ag0_0 = 0, ag0_1 = 0, ag1_0 = 0, ag1_1 = 0, ag2_0 = 0, ag2_1 = 0, ag3_0 = 0, ag3_1 = 0;
                float au0_0 = 0, au0_1 = 0, au1_0 = 0, au1_1 = 0, au2_0 = 0, au2_1 = 0, au3_0 = 0, au3_1 = 0;
                const int i0 = tid, i1 = tid + 128;
                const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
                for (int b = 0; b < K / 256; ++b) {
                    if (b > 0) sycl::group_barrier(it.get_group());
                    const int k0 = b * 256;
                    slm.x[0][s0] = x0[k0 + i0];
                    slm.x[0][s1] = x0[k0 + i1];
                    if constexpr (CurCnt >= 2) {
                        slm.x[1][s0] = x1[k0 + i0];
                        slm.x[1][s1] = x1[k0 + i1];
                    }
                    if constexpr (CurCnt >= 3) {
                        slm.x[2][s0] = x2[k0 + i0];
                        slm.x[2][s1] = x2[k0 + i1];
                    }
                    if constexpr (CurCnt >= 4) {
                        slm.x[3][s0] = x3[k0 + i0];
                        slm.x[3][s1] = x3[k0 + i1];
                    }
                    sycl::group_barrier(it.get_group());
                    if (active) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        dot(g0 + off, k0, ag0_0, ag1_0, ag2_0, ag3_0);
                        dot(u0 + off, k0, au0_0, au1_0, au2_0, au3_0);
                        dot(g1 + off, k0, ag0_1, ag1_1, ag2_1, ag3_1);
                        dot(u1 + off, k0, au0_1, au1_1, au2_1, au3_1);
                    }
                }
                if (active) {
                    store1(gs, 0, ag0_0, au0_0);
                    store1(gs, 1, ag0_1, au0_1);
                    if constexpr (CurCnt >= 2) if (cnt > 1) {
                        store1(gs + 1, 0, ag1_0, au1_0);
                        store1(gs + 1, 1, ag1_1, au1_1);
                    }
                    if constexpr (CurCnt >= 3) if (cnt > 2) {
                        store1(gs + 2, 0, ag2_0, au2_0);
                        store1(gs + 2, 1, ag2_1, au2_1);
                    }
                    if constexpr (CurCnt >= 4) if (cnt > 3) {
                        store1(gs + 3, 0, ag3_0, au3_0);
                        store1(gs + 3, 1, ag3_1, au3_1);
                    }
                }
            };
            if (eff_cnt == 2) run_grouped.template operator()<2>();
            else if (eff_cnt == 3) run_grouped.template operator()<3>();
            else run_grouped.template operator()<4>();
        }
    }
};

template<uint32_t WType>
struct Dsv41DownScaleGpuPlanKernel : dsv41_graph_detail::HitKernelProperties {
    static constexpr bool kKeepQ2FourHitUnroll = false;
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan;
    int E, FF;
    dsv41_hits_detail::Layout layout;
    const iquant_detail::DeviceLut* lut;
    bool uniform_cnt = true;

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = it.get_group(0);
        const int group0 = int(wg / layout.wgs_per_group);
        const int ng = d_plan->n_groups;
        if (group0 < 0 || group0 >= ng) return;  // work-group-uniform early exit before SLM/barrier

        const auto sg = it.get_sub_group();
        constexpr int R = dsv41_hits_detail::R;
        const int lane = int(sg.get_local_linear_id());
        const int e0 = int((wg % layout.wgs_per_group) * iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = (e0 < E);

        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
            dsv41_hits_detail::HitSlm<WType, 4>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        if constexpr (!dsv41_hits_detail::is_k23<WType>()) {
            const auto* gsrc = dsv41_hits_detail::HitsGridTraits<WType>::global(lut);
            for (int i = tid; i < dsv41_hits_detail::HitsGridTraits<WType>::N;
                 i += int(iquant_detail::WG_SG * iquant_detail::SG))
                slm.grid[i] = gsrc[i];
            sycl::group_barrier(it.get_group());
        }

        const int stride_g = int(layout.n_groups);
        for (int group = group0; group < ng; group += stride_g) {
            if (group > group0) sycl::group_barrier(it.get_group());
            const size_t le = size_t(d_plan->group_expert[group]);
            const int gs = int(d_plan->group_start[group]);
            const int cnt = int(d_plan->group_len[group]);
            const int eff_cnt = uniform_cnt ? cnt : d_plan->max_group_len;
            const auto activation = [&](int i) { return act_in + size_t(d_plan->group_slot[i]) * FF; };
            const auto store1 = [&](int slot_idx, float a0, float a1) {
                const float dv0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float dv1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lane == 0) {
                    const int slot = int(d_plan->group_slot[slot_idx]);
                    const float wt = d_plan->group_weight[slot_idx];
                    float* y = out + size_t(slot) * E + e0;
                    y[0] = dv0 * wt;
                    if (e0 + 1 < E) y[1] = dv1 * wt;
                }
            };

            const float* x0 = activation(gs);
            if (eff_cnt <= 1) {
                if (active) {
                    const dsv41_hits_detail::SingleDot<WType> dot{lut, slm.grid, lane, x0};
                    const uint8_t* d0 = W_down + le * exp_bytes_down + size_t(e0) * layout.rb;
                    const uint8_t* d1 = e0 + 1 < E ? d0 + layout.rb : d0;
                    float ad0 = 0, ad1 = 0;
                    for (int b = 0; b < FF / 256; ++b) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        const int k0 = b * 256;
                        dot(d0 + off, k0, ad0);
                        dot(d1 + off, k0, ad1);
                    }
                    store1(gs, ad0, ad1);
                }
                continue;
            }

            auto run_grouped = [&]<int CurCnt>() {
                const int e_safe = active ? e0 : 0;
                const float* x1 = (CurCnt >= 2 && cnt > 1) ? activation(gs + 1) : x0;
                const float* x2 = (CurCnt >= 3 && cnt > 2) ? activation(gs + 2) : x0;
                const float* x3 = (CurCnt >= 4 && cnt > 3) ? activation(gs + 3) : x0;
                const int lane_slm = dsv41_hits_detail::is_k23<WType>() ? lane : (lane * 17);
                const float* sx0 = &slm.x[0][lane_slm];
                const float* sx1 = &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm];
                const float* sx2 = &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm];
                const float* sx3 = &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm];
                const dsv41_hits_detail::GroupDot<WType, CurCnt,
                    (kKeepQ2FourHitUnroll && WType == GGML_Q2_K && CurCnt == 4) ? 16 : 12> dot{lut, slm.grid, lane, sx0, sx1, sx2, sx3};

                const uint8_t* d0 = W_down + le * exp_bytes_down + size_t(e_safe) * layout.rb;
                const uint8_t* d1 = e_safe + 1 < E ? d0 + layout.rb : d0;
                float ad0_0 = 0, ad0_1 = 0, ad1_0 = 0, ad1_1 = 0, ad2_0 = 0, ad2_1 = 0, ad3_0 = 0, ad3_1 = 0;
                const int i0 = tid, i1 = tid + 128;
                const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
                for (int b = 0; b < FF / 256; ++b) {
                    if (b > 0) sycl::group_barrier(it.get_group());
                    const int k0 = b * 256;
                    slm.x[0][s0] = x0[k0 + i0];
                    slm.x[0][s1] = x0[k0 + i1];
                    if constexpr (CurCnt >= 2) {
                        slm.x[1][s0] = x1[k0 + i0];
                        slm.x[1][s1] = x1[k0 + i1];
                    }
                    if constexpr (CurCnt >= 3) {
                        slm.x[2][s0] = x2[k0 + i0];
                        slm.x[2][s1] = x2[k0 + i1];
                    }
                    if constexpr (CurCnt >= 4) {
                        slm.x[3][s0] = x3[k0 + i0];
                        slm.x[3][s1] = x3[k0 + i1];
                    }
                    sycl::group_barrier(it.get_group());
                    if (active) {
                        const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
                        dot(d0 + off, k0, ad0_0, ad1_0, ad2_0, ad3_0);
                        dot(d1 + off, k0, ad0_1, ad1_1, ad2_1, ad3_1);
                    }
                }
                if (active) {
                    store1(gs, ad0_0, ad0_1);
                    if constexpr (CurCnt >= 2) if (cnt > 1) store1(gs + 1, ad1_0, ad1_1);
                    if constexpr (CurCnt >= 3) if (cnt > 2) store1(gs + 2, ad2_0, ad2_1);
                    if constexpr (CurCnt >= 4) if (cnt > 3) store1(gs + 3, ad3_0, ad3_1);
                }
            };
            if (eff_cnt == 2) run_grouped.template operator()<2>();
            else if (eff_cnt == 3) run_grouped.template operator()<3>();
            else run_grouped.template operator()<4>();
        }
    }
};

inline void launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan, int max_hits, int M, int n_local_experts, int FF, int K,
    float clamp_limit, bool uniform_cnt = dsv41_hits_uniform_cnt_enabled(), int launch_groups = 0) {
    using namespace dsv41_hits_detail;
    if (!dsv41::moe_detail::positive(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed SwiGLU clamp");
    if (launch_groups < 0 || launch_groups > dsv41_ep::kGpuRouteMaxSlots)
        throw std::invalid_argument("DSV41 invalid GPU-plan launch_groups");
    const size_t rb = validate_gpu_plan(q, wtype, X, act_out, d_plan, max_hits, n_local_experts, FF, K, M);
    const int grid_groups = (launch_groups > 0) ? launch_groups : std::clamp((max_hits + 5) / 6, 1, 6);
    const Layout layout(rb, FF, grid_groups);
    check_bank(W_gate, exp_bytes_gate, n_local_experts, layout.rb, act_out, max_hits, FF);
    check_bank(W_up, exp_bytes_up, n_local_experts, layout.rb, act_out, max_hits, FF);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        iquant_detail::launch_nd(q, layout.jobs, Dsv41GateUpClampGpuPlanKernel<T>{
            {}, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X, act_out, d_plan, FF, K, clamp_limit, layout, lut,
            uniform_cnt});
    });
}

inline void launch_dsv41_routed_hits_down_scale_gpu_plan(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan, int max_hits,
    int n_local_experts, int E, int FF, bool uniform_cnt = dsv41_hits_uniform_cnt_enabled(),
    int launch_groups = 0) {
    using namespace dsv41_hits_detail;
    if (launch_groups < 0 || launch_groups > dsv41_ep::kGpuRouteMaxSlots)
        throw std::invalid_argument("DSV41 invalid GPU-plan launch_groups");
    const size_t rb = validate_gpu_plan(q, wtype, act_in, out, d_plan, max_hits, n_local_experts, E, FF, max_hits);
    const int grid_groups = (launch_groups > 0) ? launch_groups : std::clamp((max_hits + 5) / 6, 1, 6);
    const Layout layout(rb, E, grid_groups);
    check_bank(W_down, exp_bytes_down, n_local_experts, layout.rb, out, max_hits, E);
    dispatch(q, wtype, [&]<uint32_t T>(const iquant_detail::DeviceLut* lut) {
        iquant_detail::launch_nd(q, layout.jobs, Dsv41DownScaleGpuPlanKernel<T>{
            {}, W_down, exp_bytes_down, act_in, out, d_plan, E, FF, layout, lut, uniform_cnt});
    });
}

} // namespace b70
