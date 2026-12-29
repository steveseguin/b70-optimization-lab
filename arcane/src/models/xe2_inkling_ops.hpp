#pragma once
// Inkling-2-Mini projections, biased top-8 routing, mixed-quant experts and greedy head.
// Weight packers consume GGUF rows on the host. Launchers take device pointers on one
// in-order queue. The 16-bit halves and integer codes in the packed layouts are lossless.

// Native Inkling dense arithmetic. Attention uses a single three-part DPAS chain per
// 32 inputs (16 for Q6_K), with the scale applied before the ascending 256-input fold.
// The router and vocabulary head use the independent 32-product scalar FMA contract.
// Host-safe subset under -DB70_SHARED_HOST_ONLY: the head scratch sizes (head_lanes_cells / head_lanes_capacity).
#include <algorithm>
#include <cstddef>

namespace b70::inkling_ops {
// Scratch floats output_q6 writes through its xlane argument at M head rows of cols inputs (the one source of truth
// for callers sizing the buffer and for the launcher):
//   M = 1:        none (the one-token head reads x directly);
//   M = 2..8:     HeadLanes: M tokens x ceil(cols / 512) passes x 512 (32 elements x 16 lanes);
//   M = 9..16:    HeadTiles16<false>: one 16-token tile, cols x 16 (rows past M zero);
//   M = 17..32:   HeadTiles16<true>: two 16-token tiles, 2 x cols x 16;
//   M > 32 (or <= 0): none (the scratch-free four-token head).
constexpr size_t head_lanes_cells(int M, int cols) {
    if (M < 2 || M > 32 || cols <= 0) return 0;
    if (M <= 8) return size_t(M) * ((size_t(cols) / 32 + 15) / 16) * 512;
    return size_t(M <= 16 ? 1 : 2) * size_t(cols) * 16;
}
// Floats a buffer needs so output_q6 may use it for every M in 1..max_m.
constexpr size_t head_lanes_capacity(int max_m, int cols) {
    size_t cells = 0;
    for (int m = 1; m <= std::min(max_m, 32); ++m) cells = std::max(cells, head_lanes_cells(m, cols));
    return cells;
}
// The xlane argument for an M-row head given a scratch buffer of `capacity` floats: nullptr (the scratch-free path,
// the same sums) whenever the buffer is too small for M rows.
template <class T> constexpr T* head_lanes_for(T* scratch, size_t capacity, int M, int cols) {
    return scratch && head_lanes_cells(M, cols) <= capacity ? scratch : nullptr;
}
} // namespace b70::inkling_ops

#ifndef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#include "device.hpp"
#include "xe2_nvfp4.hpp"
#include "xe2_depth_mix.hpp"
#include "xe2_swa_relpe.hpp"
#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"
#include <bit>

// The generator's subgroup BF16 operands map directly onto cooperative matrix
// work-item elements at SG16. Keep the 1/2/4/8-row fragment shape at compile
// time so each call lowers to a single native DPAS with the same inputs.
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#ifdef __SYCL_DEVICE_ONLY__
namespace b70::inkling_matrix_detail {
template<class A, class C, class Element = sycl::ext::oneapi::bfloat16>
__attribute__((always_inline)) inline C multiply(A a, b70nv_int8 b, C c) {
    namespace m = sycl::ext::oneapi::experimental::matrix;
    constexpr int rows = sizeof(C)/sizeof(float);
    const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    m::joint_matrix<sycl::sub_group,Element,m::use::a,rows,16,m::layout::row_major> ma;
    m::joint_matrix<sycl::sub_group,Element,m::use::b,16,16,m::layout::ext_intel_packed> mb;
    m::joint_matrix<sycl::sub_group,float,m::use::accumulator,rows,16> mc;
    m::joint_matrix_fill(sg,ma,Element(0.f));
    m::joint_matrix_fill(sg,mb,Element(0.f));
    m::joint_matrix_fill(sg,mc,0.f);
    auto av = sycl::ext::oneapi::detail::get_wi_data(sg,ma);
    auto bv = sycl::ext::oneapi::detail::get_wi_data(sg,mb);
    auto cv = sycl::ext::oneapi::detail::get_wi_data(sg,mc);
#pragma unroll
    for (int i=0; i<rows; ++i) {
        if constexpr (rows == 1) { av[i] = sycl::bit_cast<Element>(a); cv[i] = c; }
        else { av[i] = sycl::bit_cast<Element>(a[i]); cv[i] = c[i]; }
    }
#pragma unroll
    for (int i=0; i<16; ++i)
        bv[i] = sycl::bit_cast<Element>(uint16_t(uint32_t(b[i/2]) >> (16*(i%2))));
    m::joint_matrix_mad(sg,mc,ma,mb,mc);
#pragma unroll
    for (int i=0; i<rows; ++i) {
        if constexpr (rows == 1) c = float(cv[i]);
        else c[i] = float(cv[i]);
    }
    return c;
}
} // namespace b70::inkling_matrix_detail

#define B70_INKLING_MATRIX_OVERLOAD(A,C) \
    __attribute__((always_inline)) inline C intel_sub_group_bf16_bf16_matrix_mad_k16(A a,b70nv_int8 b,C c) { \
        return b70::inkling_matrix_detail::multiply(a,b,c); \
    }
B70_INKLING_MATRIX_OVERLOAD(short,float)
B70_INKLING_MATRIX_OVERLOAD(b70nv_short2,b70nv_float2)
B70_INKLING_MATRIX_OVERLOAD(b70nv_short4,b70nv_float4)
B70_INKLING_MATRIX_OVERLOAD(b70nv_short8,b70nv_float8)
#undef B70_INKLING_MATRIX_OVERLOAD
#endif


#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif

namespace b70::inkling_ops {
// Both graphs use the same query order and arithmetic for every row of a feedback pass.
struct FeedbackMessages {
    static constexpr int block_width = 2304, count = 12 * 4;
    static constexpr float norm_epsilon = 1.0e-6f;
    int max_rows;
    bool use_norms;

    explicit FeedbackMessages(bool wide) {
        const bool k18 = env_flag("B70_INK_K18", true);
        const bool extend = k18 && env_flag("B70_INK_K18_M32", true);
        // With the extension off, restore each graph's original <=8-row path.
        max_rows = extend ? 32 : 8;
        use_norms = wide ? extend : k18;
    }

    size_t cells(int batch) const { return size_t(count) * std::min(batch, max_rows) * block_width; }

    // The two previous-pass states are fixed through the next twelve visits.
    // A work-group computes one query on one token. Its sums are the 256-lane
    // depth-mix tree, and its two-state softmax and FMAs keep the bank order.
    // Reuses saved_boundaries' precomputed inverse RMS for `older` (bank[0]) when present.
    // K18 (B70_INK_K18, default 1): the 48 message groups of a token all rebuilt the same RMS of `last` (and of
    // `older` without a saved inverse). MessageNorms builds each once per token with the identical arithmetic: the
    // same 256-lane layout, per-lane dm::mac chain in k order, wg_sum_at tree (sg_sum, then the NSG partials in
    // order; the SLM base only moves the slot) and 1/sqrt(sum/block_width + eps). Same inputs, same ops, so every
    // group reads bit-identical inverses; the two reductions it drops per group are pure recomputation.
    template <bool NEED_A>
    struct MessageNorms {
        const float *older, *last;
        float *inv;   // [0, m): inverse RMS of `last`; [m, 2m): of `older` when NEED_A
        int m;
        sycl::local_accessor<float, 1> slm;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        static float inv_rms(sycl::nd_item<1> it, const sycl::sub_group &sg, const float *row,
                             const sycl::local_accessor<float, 1> &slm, int at) {
            namespace dm = depth_mix::detail;
            constexpr int turns = block_width / depth_mix::WG;
            const int lane = int(it.get_local_linear_id());
            float s = 0.0f;
#pragma unroll
            for (int k=0; k<turns; ++k) {
                const float v = row[lane + k * depth_mix::WG];
                s = dm::mac(s, v, v);
            }
            return 1.0f/sycl::sqrt(dm::wg_sum_at(it,sg,s,slm,at)/block_width + norm_epsilon);
        }
        void operator()(sycl::nd_item<1> it) const {
            const auto sg = it.get_sub_group();
            const int t = int(it.get_group_linear_id());
            const size_t row = size_t(t) * block_width;
            const float ib = inv_rms(it, sg, last + row, slm, 0);
            if (it.get_local_linear_id() == 0) inv[t] = ib;
            if constexpr (NEED_A) {
                const float ia = inv_rms(it, sg, older + row, slm, 48);
                if (it.get_local_linear_id() == 0) inv[m + t] = ia;
            }
        }
    };

    template <bool HAVE_INV_A, bool HAVE_INV_B = false>
    struct PassMessages {
        const float *older, *last, *res_queries, *kv_queries, *inv_older;
        float *out;
        int m;
        sycl::local_accessor<float, 1> slm;
        const float *inv_last = nullptr;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            namespace dm = depth_mix::detail;
            const auto sg = it.get_sub_group();
            const int group = int(it.get_group_linear_id());
            const int t = group % m, message = group / m;
            // Each layer consumes [res_attn,res_mlp,kv_k,kv_v].
            const int j = (message / 4) * 2 + message % 2;
            const float *query = (message % 4 < 2 ? res_queries : kv_queries) + size_t(j) * block_width;
            const int lane = int(it.get_local_linear_id());
            const size_t base = size_t(t) * block_width + lane;
            constexpr int turns = block_width / depth_mix::WG;
            float a[turns], b[turns];
            float ia;
            if constexpr (HAVE_INV_A) {
                ia = inv_older[t];
            } else {
                float na = 0.0f;
#pragma unroll
                for (int k=0; k<turns; ++k) {
                    a[k] = older[base + k * depth_mix::WG];
                    na = dm::mac(na, a[k], a[k]);
                }
                ia = 1.0f/sycl::sqrt(dm::wg_sum_at(it,sg,na,slm,48)/block_width + norm_epsilon);
            }
            float ib;
            if constexpr (HAVE_INV_B) {
                ib = inv_last[t];
#pragma unroll
                for (int k=0; k<turns; ++k) b[k] = last[base + k * depth_mix::WG];
            } else {
                float nb = 0.0f;
#pragma unroll
                for (int k=0; k<turns; ++k) {
                    b[k] = last[base + k * depth_mix::WG];
                    nb = dm::mac(nb, b[k], b[k]);
                }
                ib = 1.0f/sycl::sqrt(dm::wg_sum_at(it,sg,nb,slm,0)/block_width + norm_epsilon);
            }
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int k=0; k<turns; ++k) {
                if constexpr (HAVE_INV_A) a[k] = older[base + k * depth_mix::WG] * ia;
                else a[k] *= ia;
                b[k] *= ib;
                const float qv = query[lane + k * depth_mix::WG];
                sa = dm::mac(sa, a[k], qv);
                sb = dm::mac(sb, b[k], qv);
            }
            const float scale = 1.0f/sycl::sqrt(float(block_width));
            sa = dm::wg_sum_at(it,sg,sa,slm,16) * scale;
            sb = dm::wg_sum_at(it,sg,sb,slm,32) * scale;
            const float hi = sycl::fmax(sa,sb);
            const float ea = sycl::exp(sa-hi), eb = sycl::exp(sb-hi);
            const float inv = 1.0f/((0.0f+ea)+eb);
            const float pa = ea*inv, pb = eb*inv;
            float *dst = out + size_t(group)*block_width + lane;
#pragma unroll
            for (int k=0; k<turns; ++k)
                dst[k*depth_mix::WG] = dm::mac(dm::mac(0.0f,a[k],pa),b[k],pb);
        }
    };

    // The per-visit block_mix buffer is idle on this path. Its first 2*m floats hold the inverses.
    void launch(sycl::queue &q, const float *older, const float *last, const float *loop_query,
                const float *loop_kv_query, const float *inv_a, float *inv, float *out, int m) const {
        if (use_norms) {
            prof_emit(q.submit([&](sycl::handler &h) {
                sycl::local_accessor<float,1> slm(64,h);
                if (inv_a)
                    h.parallel_for(sycl::nd_range<1>(size_t(m)*depth_mix::WG,depth_mix::WG),
                                   MessageNorms<false>{older,last,inv,m,slm});
                else
                    h.parallel_for(sycl::nd_range<1>(size_t(m)*depth_mix::WG,depth_mix::WG),
                                   MessageNorms<true>{older,last,inv,m,slm});
            }));
            const float *ia = inv_a ? inv_a : inv + m;
            prof_emit(q.submit([&](sycl::handler &h) {
                sycl::local_accessor<float,1> slm(48,h);
                h.parallel_for(sycl::nd_range<1>(size_t(count*m)*depth_mix::WG,depth_mix::WG),
                               PassMessages<true,true>{older,last,loop_query,loop_kv_query,ia,out,m,slm,inv});
            }));
            return;
        }
        prof_emit(q.submit([&](sycl::handler &h) {
            if (inv_a) {
                sycl::local_accessor<float,1> slm(48,h);
                h.parallel_for(sycl::nd_range<1>(size_t(count*m)*depth_mix::WG,depth_mix::WG),
                               PassMessages<true>{older,last,loop_query,loop_kv_query,inv_a,out,m,slm});
            } else {
                sycl::local_accessor<float,1> slm(64,h);
                h.parallel_for(sycl::nd_range<1>(size_t(count*m)*depth_mix::WG,depth_mix::WG),
                               PassMessages<false>{older,last,loop_query,loop_kv_query,nullptr,out,m,slm});
            }
        }));
    }
};

// The IQ4_NL code book (gguf.hpp's iq4nl_val) from two packed constants: the same 16 values without a constant table
// in global memory, so the kernels carry no relocated data (and their modules no symbol-table program).
inline constexpr float iq4nl_code(int i) {
    constexpr uint64_t lo = 0xF6EADDCFBFAD9881ull, hi = 0x7159453526190D01ull;
    return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(((i & 8) ? hi : lo) >> (8 * (i & 7)))));
}
static_assert([] {
    constexpr int kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int i = 0; i < 16; ++i)
        if (iq4nl_code(i) != static_cast<float>(kvalues_iq4nl[i])) return false;
    return true;
}(), "iq4nl_code: kvalues_iq4nl");

namespace dense_detail {

inline float half_at(const uint8_t *p) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(p[0] | (p[1] << 8))));
}

inline int q6_code(const uint8_t *block, int k) {
    const int bank = k / 128, part = k / 32 % 4, lane = k % 32;
    const int lo = (block[64 * bank + 32 * (part & 1) + lane] >> (part / 2 * 4)) & 15;
    const int hi = (block[128 + 32 * bank + lane] >> (2 * part)) & 3;
    return (lo | (hi << 4)) - 32;
}

inline float q6_scale(const uint8_t *block, int k) {
    return half_at(block + 208) * static_cast<int8_t>(block[192 + k / 16]);
}

template <uint32_t Type> inline float value(const uint8_t *row, int k) {
    if constexpr (Type == GGML_F32) {
        return reinterpret_cast<const float *>(row)[k];
    } else if constexpr (Type == GGML_F16) {
        return half_at(row + 2 * k);
    } else if constexpr (Type == GGML_BF16) {
        return sycl::bit_cast<float>(static_cast<uint32_t>(rd_u16(row + 2 * k)) << 16);
    } else if constexpr (Type == GGML_Q8_0) {
        const uint8_t* block = row + size_t(k / 32) * 34;
        return half_at(block) * static_cast<int8_t>(block[2 + k % 32]);
    } else if constexpr (Type == GGML_IQ4_NL) {
        const uint8_t* block = row + size_t(k / 32) * 18;
        const int code = (block[2 + k % 16] >> (4 * (k / 16 % 2))) & 15;
        return half_at(block) * iq4nl_code(code);
    } else if constexpr (Type == GGML_Q6_K) {
        const uint8_t *b = row + 210 * (k / 256);
        return q6_scale(b, k % 256) * q6_code(b, k % 256);
    } else if constexpr (Type == GGML_IQ4_XS) {
        const uint8_t *b = row + 136 * (k / 256);
        const int chunk = k / 32 % 8;
        const int low = (b[4 + chunk / 2] >> (4 * (chunk % 2))) & 15;
        const int high = ((b[2 + chunk / 4] >> (2 * (chunk % 4))) & 3) << 4;
        const int code = (b[8 + chunk * 16 + k % 16] >> (4 * (k / 16 % 2))) & 15;
        return (half_at(b) * ((low | high) - 32)) * iq4nl_code(code);
    } else {
        static_assert(Type == GGML_Q4_K || Type == GGML_Q5_K);
        constexpr bool high_bits = Type == GGML_Q5_K;
        const uint8_t *b = row + (high_bits ? 176 : 144) * (k / 256);
        const uint8_t *s = b + 4;
        const int chunk = k / 32 % 8, lane = k % 32;
        const int scale = chunk < 4 ? s[chunk] & 63 : (s[chunk + 4] & 15) | ((s[chunk - 4] >> 6) << 4);
        const int min = chunk < 4 ? s[chunk + 4] & 63 : (s[chunk + 4] >> 4) | ((s[chunk] >> 6) << 4);
        int code = (b[(high_bits ? 48 : 16) + 32 * (chunk / 2) + lane] >> (4 * (chunk % 2))) & 15;
        if constexpr (high_bits) code |= ((b[16 + lane] >> chunk) & 1) << 4;
        return (half_at(b) * scale) * code - half_at(b + 2) * min;
    }
}

inline bool xmx_type(uint32_t type) {
    return type == GGML_Q8_0 || type == GGML_Q6_K || type == GGML_BF16;
}
inline size_t step_bytes(uint32_t type) { return type == GGML_BF16 ? 512u : 320u; }

struct KernelProperties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

template <uint32_t Type> struct ScalarProjection : KernelProperties {
    const uint8_t *weights;
    const float *x;
    float *y;
    size_t row_bytes;
    int rows, cols;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t index = it.get_global_linear_id() / 16;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *w = weights + (index % rows) * row_bytes;
        const float *in = x + (index / rows) * cols;
        float sum = 0;
        for (int base = lane * 32; base < cols; base += 512) {
            float part = 0;
            #pragma unroll 4
            for (int i = 0; i < 32; ++i) part = sycl::fma(value<Type>(w, base + i), in[base + i], part);
            sum += part;
        }
        for (int d = 8; d; d /= 2) sum += sycl::permute_group_by_xor(sg, sum, d);
        if (!lane) y[index] = sum;
    }
};

template<uint32_t Type> inline void scalar(sycl::queue &q, const uint8_t *w, int rows, int cols,
                                            const float *x, int M, float *y) {
    const size_t stride = size_t(cols) / ggml_block_elems(Type) * ggml_block_bytes(Type);
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * rows * 16, 16),
                   ScalarProjection<Type>{{}, w, x, y, stride, rows, cols}));
}

// In a 16x16 tile, lane n reads one output row. Each 32-bit word holds either
// four signed integer codes or two BF16 values in increasing K order.
template<uint32_t Type, int RC> struct AttentionProjection : KernelProperties {
    const uint32_t *weights;
    const float *x;
    float *y;
    int rows, cols, M;
    sycl::local_accessor<float, 1> partial;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv = b70::nvfp4::detail;
        constexpr int words = Type == GGML_BF16 ? 128 : 80;
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), seg = sg.get_group_linear_id();
        const int segments = cols / 256, tiles = (rows + 15) / 16;
        const int tile = it.get_group_linear_id() % tiles;
        const int token0 = it.get_group_linear_id() / tiles * RC;
        const uint32_t *w = weights + (size_t(tile) * cols / 16 + seg * 16) * words;
        using A = typename nv::DV<RC>::A;
        using C = typename nv::DV<RC>::C;
        C subtotal = nv::c_zero<RC>(), chain = nv::c_zero<RC>();
        for (int step = 0; step < 16; ++step) {
            b70nv_int8 b;
            if constexpr (Type == GGML_BF16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) b[j] = static_cast<int>(w[j * 16 + lane]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t v = w[j * 16 + lane];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float lo = static_cast<int8_t>(v >> (16 * p));
                        const float hi = static_cast<int8_t>(v >> (16 * p + 8));
                        b[2*j+p] = static_cast<int>((sycl::bit_cast<uint32_t>(lo) >> 16) | sycl::bit_cast<uint32_t>(hi));
                    }
                }
            }
            A a0{}, a1{}, a2{};
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                uint16_t a = 0, d = 0, e = 0;
                if (token0 + r < M)
                    nv::split3(x[size_t(token0 + r) * cols + seg * 256 + step * 16 + lane], a, d, e);
                nv::a_set<RC>(a0, r, static_cast<short>(a));
                nv::a_set<RC>(a1, r, static_cast<short>(d));
                nv::a_set<RC>(a2, r, static_cast<short>(e));
            }
            chain = nv::dpas<RC>(a0, b, chain);
            chain = nv::dpas<RC>(a1, b, chain);
            chain = nv::dpas<RC>(a2, b, chain);
            if (Type == GGML_Q6_K || (step & 1)) {
                const float scale = Type == GGML_BF16 ? 1.0f : sycl::bit_cast<float>(w[64 + lane]);
                if constexpr (RC == 1) subtotal = sycl::fma(scale, chain, subtotal);
                else {
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) subtotal[r] = sycl::fma(scale, chain[r], subtotal[r]);
                }
                chain = nv::c_zero<RC>();
            }
            w += words;
        }
        #pragma unroll
        for (int r = 0; r < RC; ++r) partial[(seg * RC + r) * 16 + lane] = nv::c_get<RC>(subtotal,r);
        it.barrier(sycl::access::fence_space::local_space);
        if (!seg && tile * 16 + lane < rows) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) if (token0 + r < M) {
                float total = 0;
                for (int g = 0; g < segments; ++g) total += partial[(g * RC + r) * 16 + lane];
                y[size_t(token0 + r) * rows + tile * 16 + lane] = total;
            }
        }
    }
};

template<uint32_t Type, int RC> inline void attention(sycl::queue &q, const uint8_t *p, int rows, int cols,
                                                       const float *x, int M, float *y) {
    const size_t wg = size_t(cols / 256) * 16;
    const size_t groups = size_t((rows+15)/16) * ((M+RC-1)/RC);
    prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float,1> partial(wg * RC,h);
        h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                       AttentionProjection<Type,RC>{{},reinterpret_cast<const uint32_t*>(p),x,y,rows,cols,M,partial});
    }));
}

struct Embed : KernelProperties {
    const uint8_t *table;
    const int32_t *ids;
    float *y;
    int cols;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const int k = i % cols;
        const uint8_t *b = table + (size_t(ids[i / cols]) * (cols/32) + k/32) * 34;
        y[i] = static_cast<int8_t>(b[2 + k % 32]) * half_at(b);
    }
};

} // namespace dense_detail

inline size_t dense_bytes(uint32_t type, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % ggml_block_elems(type))
        throw std::invalid_argument("Inkling dense matrix dimensions");
    if (dense_detail::xmx_type(type)) {
        if (cols % 256 || cols > 4096) throw std::invalid_argument("Inkling attention projection K");
        return ((size_t(rows)+15)/16) * (cols/16) * dense_detail::step_bytes(type);
    }
    return size_t(rows) * (cols/ggml_block_elems(type)) * ggml_block_bytes(type);
}

// Distinct src/dst, independently packable at 16-row boundaries. All padding is initialized.
inline void pack_dense(uint32_t type, int rows, int cols, const uint8_t *raw, uint8_t *dst) {
    const size_t bytes = dense_bytes(type,rows,cols);
    if (!raw || !dst) throw std::invalid_argument("Inkling dense matrix data");
    if (!dense_detail::xmx_type(type)) { std::memcpy(dst,raw,bytes); return; }
    std::memset(dst,0,bytes);
    const size_t stride = size_t(cols/ggml_block_elems(type)) * ggml_block_bytes(type);
    const size_t tile_bytes = dense_detail::step_bytes(type);
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = raw + size_t(r) * stride;
        uint8_t *tile = dst + size_t(r/16) * (cols/16) * tile_bytes;
        const int lane = r % 16;
        for (int k = 0; k < cols; k += 16, tile += tile_bytes) {
            if (type == GGML_BF16) {
                for (int p = 0; p < 8; ++p)
                    std::memcpy(tile + (p * 16 + lane) * 4, row + (k + p * 2) * 2, 4);
                continue;
            }
            float scale;
            if (type == GGML_Q8_0) {
                const uint8_t *b = row + 34 * (k/32);
                scale = dense_detail::half_at(b);
                for (int j = 0; j < 4; ++j)
                    std::memcpy(tile + (j * 16 + lane) * 4, b + 2 + k%32 + 4*j, 4);
            } else {
                const uint8_t *b = row + 210 * (k/256);
                scale = dense_detail::q6_scale(b,k%256);
                for (int j = 0; j < 16; ++j)
                    tile[(j/4*16 + lane)*4 + j%4] = static_cast<uint8_t>(dense_detail::q6_code(b,k%256+j));
            }
            std::memcpy(tile + 256 + lane * 4,&scale,4);
        }
    }
}

inline void dense(sycl::queue &q, uint32_t type, const uint8_t *packed, int rows, int cols,
                  const float *x, int M, float *y, const iquant_detail::DeviceLut* general_lut = nullptr) {
    if (!packed || !x || !y || rows <= 0 || M <= 0 || cols <= 0 || cols % 32)
        throw std::invalid_argument("Inkling dense projection");
    dense_bytes(type,rows,cols);
    auto run = [&]<uint32_t T>() {
        if (M == 1) dense_detail::attention<T,1>(q,packed,rows,cols,x,M,y);
        else dense_detail::attention<T,4>(q,packed,rows,cols,x,M,y);
    };
    switch(type) {
    case GGML_Q8_0: run.template operator()<GGML_Q8_0>(); break;
    case GGML_BF16: run.template operator()<GGML_BF16>(); break;
    case GGML_Q6_K: run.template operator()<GGML_Q6_K>(); break;
    case GGML_F32: dense_detail::scalar<GGML_F32>(q,packed,rows,cols,x,M,y); break;
    case GGML_F16: dense_detail::scalar<GGML_F16>(q,packed,rows,cols,x,M,y); break;
    case GGML_Q4_K: dense_detail::scalar<GGML_Q4_K>(q,packed,rows,cols,x,M,y); break;
    case GGML_Q5_K: dense_detail::scalar<GGML_Q5_K>(q,packed,rows,cols,x,M,y); break;
    case GGML_IQ4_XS: dense_detail::scalar<GGML_IQ4_XS>(q,packed,rows,cols,x,M,y); break;
    case GGML_IQ3_XXS:
    case GGML_IQ3_S:
    case GGML_IQ1_S:
    case GGML_IQ1_M:
    case GGML_IQ2_XXS:
    case GGML_IQ2_XS:
    case GGML_IQ2_S:
        if (!general_lut) general_lut = iquant_detail::device_lut(q);
        [[fallthrough]];
    case GGML_Q2_0:   // reads no table
        if (!try_launch_iquant_gemm(q,general_lut,type,packed,x,y,rows,cols,M))
            throw std::invalid_argument("Inkling dense I-quant launch");
        break;
    case GGML_IQ4_NL:
        dense_detail::scalar<GGML_IQ4_NL>(q,packed,rows,cols,x,M,y);
        break;
    default: throw std::invalid_argument("Inkling dense weight type");
    }
}

// The split planes generated
// by Mix/Norm at decode are [part][col]. At prefill collect eight rows into the
// contiguous Xe2 A operand layout, amortizing one split over all output tiles.
struct ProjectionJob {
    const uint8_t *weight = nullptr;
    const float *x = nullptr;
    const uint16_t *parts = nullptr;
    float *y = nullptr;
    uint32_t type = 0;
    int rows = 0;
    const uint32_t* expanded = nullptr;
    const uint32_t* compact = nullptr;
};
struct ProjectionList {
    ProjectionJob jobs[8]{};
    int n = 0;
};

namespace dense_detail {
using DenseWords4 = unsigned int __attribute__((ext_vector_type(4)));
template<class V>
inline V weight_block(const uint32_t *p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    const auto g = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<V>(g.get_decorated());
#else
    V v{};
    for (size_t i = 0; i < sizeof(V)/sizeof(uint32_t); ++i) v[i] = p[i*16+lane];
    return v;
#endif
}

template<uint32_t Type>
inline b70nv_int8 weight_operand(const uint32_t *w, int lane) {
    if constexpr (Type == GGML_BF16) {
        return sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(w,lane));
    } else {
        const DenseWords4 v = weight_block<DenseWords4>(w,lane);
        b70nv_int8 out;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const uint32_t pair = v[j] >> (16*h);
                const float lo = static_cast<int8_t>(pair), hi = static_cast<int8_t>(pair >> 8);
                out[2*j+h] = static_cast<int>((sycl::bit_cast<uint32_t>(lo)>>16) | sycl::bit_cast<uint32_t>(hi));
            }
        }
        return out;
    }
}

struct ProjectionSplit : KernelProperties {
    const float *x;
    uint16_t *p;
    int cols, m;
    void operator()(sycl::nd_item<1> it) const { at(it.get_global_linear_id()); }
    void at(size_t i) const {
        const int lane = i%16, token8 = i/16%8, step = i/128%(cols/16);
        const size_t tile = i/(8*cols);
        const size_t token = tile*8+token8;
        uint16_t a=0,b=0,c=0;
        if (token < size_t(m)) nvfp4::detail::split3(x[token*cols+step*16+lane],a,b,c);
        uint16_t *out = p + (i/128)*384 + token8*16 + lane;
        out[0]=a; out[128]=b; out[256]=c;
    }
};
// ProjectionSplit of up to three inputs in one launch: input j to p + j * stride.
struct ProjectionSplitInputs : KernelProperties {
    const float *x0, *x1, *x2;
    uint16_t *p;
    size_t stride, per;   // per: items of one input
    int cols, m;
    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_global_linear_id(), j = g/per;
        ProjectionSplit{{}, j == 0 ? x0 : j == 1 ? x1 : x2, p + j*stride, cols, m}.at(g%per);
    }
};

template<uint32_t Type, int NB> struct ProjectionPrefill : KernelProperties {
    const uint32_t *w;
    const uint16_t *p;
    float *y;
    int rows, cols, m;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv = nvfp4::detail;
        constexpr int words = Type == GGML_BF16 ? 128 : 80;
        const auto sg=it.get_sub_group();
        const int lane=sg.get_local_linear_id();
        const int tiles=(rows+NB*16-1)/(NB*16);
        const int index=it.get_global_linear_id()/16, tile=index%tiles, t=index/tiles*8;
        if (t>=m) return;
        const uint16_t *a=p+size_t(t)*cols*3;
        const uint32_t *base=w+size_t(tile*NB)*(cols/16)*words;
        b70nv_float8 total[NB]{};
        for (int segment=0; segment<cols/256; ++segment) {
            b70nv_float8 sum[NB]{}, chain[NB]{};
            #pragma unroll 2
            for (int k=0; k<16; ++k) {
                const auto a0=sycl::bit_cast<b70nv_short8>(nv::block_read8(a,lane));
                const auto a1=sycl::bit_cast<b70nv_short8>(nv::block_read8(a+128,lane));
                const auto a2=sycl::bit_cast<b70nv_short8>(nv::block_read8(a+256,lane));
                #pragma unroll
                for (int j=0; j<NB; ++j) {
                    const uint32_t *wp=base+size_t(j)*(cols/16)*words;
                    const auto b=weight_operand<Type>(wp,lane);
                    auto v=nv::dpas<8>(a0,b,chain[j]);
                    v=nv::dpas<8>(a1,b,v);
                    v=nv::dpas<8>(a2,b,v);
                    if (Type == GGML_Q6_K || (k&1)) {
                        const float scale=Type==GGML_BF16 ? 1.0f : sycl::bit_cast<float>(wp[64+lane]);
                        #pragma unroll
                        for (int r=0; r<8; ++r) sum[j][r]=sycl::fma(scale,v[r],sum[j][r]);
                        chain[j]=nv::c_zero<8>();
                    } else chain[j]=v;
                }
                a+=384; base+=words;
            }
            #pragma unroll
            for (int j=0; j<NB; ++j) total[j]+=sum[j];
        }
        #pragma unroll
        for (int j=0; j<NB; ++j) {
            const int row=(tile*NB+j)*16+lane;
            if (row<rows) {
                #pragma unroll
                for (int r=0; r<8; ++r) if (t+r<m) y[size_t(t+r)*rows+row]=total[j][r];
            }
        }
    }
};

template<uint32_t Type, int NB>
inline void prefill_projection(sycl::queue &q, const ProjectionJob &j, int m, int cols) {
    const size_t nsg=size_t((m+7)/8)*((j.rows+16*NB-1)/(16*NB));
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>((nsg+7)/8*128,128),
        ProjectionPrefill<Type,NB>{{},reinterpret_cast<const uint32_t*>(j.weight),j.parts,j.y,j.rows,cols,m}));
}

template<int Segs, bool List> struct ProjectionDecode : KernelProperties {
    ProjectionList list;
    sycl::local_accessor<float,1> partial;
    template<uint32_t Type>
    float segment(const ProjectionJob &job, int tile, int seg, int lane) const {
        constexpr int words=Type==GGML_BF16 ? 128 : 80;
        const auto *wp=reinterpret_cast<const uint32_t*>(job.weight) + size_t(tile*Segs+seg)*16*words;
        float sum=0.0f, chain=0.0f;
        #pragma unroll 2
        for (int k=0; k<16; ++k) {
            const int ix=seg*256+k*16+lane;
            const auto b=weight_operand<Type>(wp,lane);
            uint16_t a0,a1,a2;
            if constexpr (List) {
                a0=job.parts[ix]; a1=job.parts[Segs*256+ix]; a2=job.parts[2*Segs*256+ix];
            } else nvfp4::detail::split3(job.x[ix],a0,a1,a2);
            chain=nvfp4::detail::dpas<1>(static_cast<short>(a0),b,chain);
            chain=nvfp4::detail::dpas<1>(static_cast<short>(a1),b,chain);
            chain=nvfp4::detail::dpas<1>(static_cast<short>(a2),b,chain);
            if (Type==GGML_Q6_K || (k&1)) {
                const float scale=Type==GGML_BF16 ? 1.0f : sycl::bit_cast<float>(wp[64+lane]);
                sum=sycl::fma(scale,chain,sum);
                chain=0.0f;
            }
            wp+=words;
        }
        return sum;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();
        const int lane=sg.get_local_linear_id(), worker=sg.get_group_linear_id();
        int tile=it.get_group_linear_id();
        ProjectionJob j=list.jobs[0];
        if constexpr (List) {
            #pragma unroll
            for (int i=0; i<7; ++i) {
                const int tiles=(j.rows+15)/16;
                if (tile>=tiles) { tile-=tiles; j=list.jobs[i+1]; }
                else break;
            }
        }
        // One subgroup folds two adjacent K-segments. All segment sums are
        // still added individually in ascending order by subgroup zero.
        #pragma unroll
        for (int h=0; h<2; ++h) {
            const int seg=2*worker+h;
            if (seg<Segs) {
                float s;
                if constexpr (!List) s=segment<GGML_Q8_0>(j,tile,seg,lane);
                else if (j.type==GGML_BF16) s=segment<GGML_BF16>(j,tile,seg,lane);
                else if (j.type==GGML_Q6_K) s=segment<GGML_Q6_K>(j,tile,seg,lane);
                else s=segment<GGML_Q8_0>(j,tile,seg,lane);
                partial[seg*16+lane]=s;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (!worker && tile*16+lane<j.rows) {
            float total=0;
            #pragma unroll
            for (int s=0; s<Segs; ++s) total+=partial[s*16+lane];
            j.y[tile*16+lane]=total;
        }
    }
};

template<int Segs, bool List>
inline void decode_projections(sycl::queue &q, const ProjectionList &l, int tiles) {
    constexpr int wg=((Segs+1)/2)*16;
    ::b70::prof_emit(q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> p(Segs*16,h);
        h.parallel_for(sycl::nd_range<1>(size_t(tiles)*wg,wg),ProjectionDecode<Segs,List>{{},l,p});
    }));
}
} // namespace dense_detail

// The sidecar consists of the unscaled integer
// codes converted exactly to BF16, retaining a separate FP32 scale per step.
inline size_t projection_xmx_bytes(int rows,int cols) {
    return size_t((rows+31)/32)*(cols/16)*288*sizeof(uint32_t);
}
inline void expand_projection_xmx(uint32_t type,int rows,int cols,const uint8_t *packed,uint32_t *dest) {
    if (!packed || !dest || (type!=GGML_Q8_0 && type!=GGML_Q6_K) || !rows || cols%256)
        throw std::invalid_argument("expanded Inkling projection");
    const int steps=cols/16, tiles=(rows+15)/16;
    std::fill_n(dest,projection_xmx_bytes(rows,cols)/4,0u);
    for (int tile=0;tile<tiles;++tile) {
        for (int k=0;k<steps;++k) {
            const uint8_t *p=packed+(size_t(tile)*steps+k)*320;
            uint32_t *d=dest+((size_t(tile/2)*steps+k)*2+tile%2)*144;
            for (int j=0;j<8;++j) {
                for (int lane=0;lane<16;++lane) {
                    const uint8_t *pair=p+(j/2*16+lane)*4+(j%2)*2;
                    const uint32_t lo=std::bit_cast<uint32_t>(float(static_cast<int8_t>(pair[0])));
                    const uint32_t hi=std::bit_cast<uint32_t>(float(static_cast<int8_t>(pair[1])));
                    d[j*16+lane]=(lo>>16)|hi;
                }
            }
            std::memcpy(d+128,p+256,64);
        }
    }
}

// Word w of expand_projection_xmx's output, from the dense operand read as little-endian words (both the host and
// the B70 are little-endian). Same layout: (tile pair, step, half) blocks of 144 words, 128 BF16 code pairs then the
// 16 FP32 step scales; the pad half of an odd last pair is zero. An int8 code is exact in FP32 and its low 16 bits
// are zero, so the BF16 is the high half on both paths (no rounding step exists to differ).
inline uint32_t projection_xmx_word(int rows,int cols,const uint32_t *packed,size_t w) {
    const int steps=cols/16, tiles=(rows+15)/16;
    const size_t per_pair=size_t(steps)*288, pair=w/per_pair;
    const int rem=int(w-pair*per_pair), k=rem/288, slot=rem%288, i=slot%144;
    const size_t tile=pair*2+size_t(slot/144);
    if (tile>=size_t(tiles)) return 0u;
    const uint32_t *p=packed+(tile*size_t(steps)+size_t(k))*80;
    if (i>=128) return p[64+(i-128)];
    const int j=i/16, lane=i%16;
    const uint32_t v=p[j/2*16+lane]>>((j%2)*16);
    const uint32_t lo=sycl::bit_cast<uint32_t>(float(static_cast<int8_t>(uint8_t(v))));
    const uint32_t hi=sycl::bit_cast<uint32_t>(float(static_cast<int8_t>(uint8_t(v>>8))));
    return (lo>>16)|hi;
}

namespace dense_detail {
struct ExpandProjectionXmx : KernelProperties {
    const uint32_t *packed; uint32_t *dest; size_t words; int rows, cols;
    void operator()(sycl::nd_item<1> it) const {
        const size_t w=it.get_global_linear_id();
        if (w<words) dest[w]=projection_xmx_word(rows,cols,packed,w);
    }
};
} // namespace dense_detail

// expand_projection_xmx on the card: reads the already-uploaded dense operand (Q8_0 / Q6_K, 4-byte aligned device
// allocation) and writes the BF16 sidecar in place. No host staging, no D2H/H2D; enqueued only (in-order queue).
inline void expand_projection_xmx_device(sycl::queue &q,uint32_t type,int rows,int cols,const uint8_t *packed,uint32_t *dest) {
    if (!packed || !dest || (type!=GGML_Q8_0 && type!=GGML_Q6_K) || rows<=0 || cols<=0 || cols%256 ||
        reinterpret_cast<uintptr_t>(packed)%4)
        throw std::invalid_argument("expanded Inkling projection");
    const size_t words=projection_xmx_bytes(rows,cols)/4;
    constexpr size_t wg=256;
    const dense_detail::ExpandProjectionXmx k{{},reinterpret_cast<const uint32_t*>(packed),dest,words,rows,cols};
    ::b70::prof_emit(q.submit([&](sycl::handler &h){
        h.parallel_for(sycl::nd_range<1>((words+wg-1)/wg*wg,wg),k);
    }));
}

namespace dense_detail {
// Up to four expanded jobs of one type reading the same input parts, as one launch: the 64-row blocks of job 0,
// then job 1, ... A workgroup's block selects its job's weights, output and rows; every output element runs the
// unchanged single-job arithmetic (bit-identical), only the launch count changes.
struct ProjectionGroup {
    static constexpr int max_jobs = 4;
    const uint32_t *w[max_jobs]{};
    float *y[max_jobs]{};
    int rows[max_jobs]{}, blocks[max_jobs]{};
    int n = 0, total = 0;
    void select(int &block, const uint32_t *&wj, float *&yj, int &rowsj) const {
        wj = w[0]; yj = y[0]; rowsj = rows[0];
        #pragma unroll
        for (int i = 0; i + 1 < max_jobs; ++i) {
            if (i + 1 >= n || block < blocks[i]) break;
            block -= blocks[i];
            wj = w[i + 1]; yj = y[i + 1]; rowsj = rows[i + 1];
        }
    }
};
// Neighboring subgroups reuse one pair of BF16 weight tiles across 32 tokens.
// Each subgroup maintains two independent 8x16 DPAS chains. Fold each 256-K
// group before starting the next, with no private arrays indexed at runtime.
template<bool Q6, bool Grouped=false> struct ProjectionWide : KernelProperties {
    const uint32_t *w;
    const uint16_t *p;
    float *y;
    int rows, cols, m;
    ProjectionGroup grp;   // Grouped: the jobs (w, y, rows unused)
    void operator()(sycl::nd_item<1> it) const {
        namespace nv=nvfp4::detail;
        const auto sg=it.get_sub_group();
        const int lane=sg.get_local_linear_id(), s=sg.get_group_linear_id();
        const int gm=(m+31)/32, group=it.get_group_linear_id();
        const uint32_t *wj=w; float *y=this->y; int rows=this->rows, block=group/gm;
        if constexpr (Grouped) grp.select(block,wj,y,rows);
        const int t=(group%gm*4+s%4)*8, n=(block*2+s/4)*32;
        if (t>=m || n>=rows) return;
        const uint16_t *pa=p+size_t(t)*3*cols;
        const uint32_t *wp=wj+size_t(n/32)*(cols/16)*288;
        b70nv_float8 total0{},total1{};
        for (int g=0;g<cols/256;++g) {
            b70nv_float8 sum0{},sum1{},c0{},c1{};
            #pragma unroll 1
            for (int pair=0;pair<8;++pair) {
                #pragma unroll
                for (int half=0;half<2;++half) {
                    const auto b0=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp,lane));
                    const auto b1=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp+144,lane));
                    #pragma unroll
                    for(int part=0;part<3;++part) {
                        const auto a=sycl::bit_cast<b70nv_short8>(nv::block_read8(pa+part*128,lane));
                        c0=nv::dpas<8>(a,b0,c0);
                        c1=nv::dpas<8>(a,b1,c1);
                    }
                    if (Q6 || half==1) {
                        const float sc0=sycl::bit_cast<float>(wp[128+lane]);
                        const float sc1=sycl::bit_cast<float>(wp[272+lane]);
                        #pragma unroll
                        for(int r=0;r<8;++r) {
                            sum0[r]=sycl::fma(sc0,c0[r],sum0[r]);
                            sum1[r]=sycl::fma(sc1,c1[r],sum1[r]);
                        }
                        c0=nv::c_zero<8>(); c1=nv::c_zero<8>();
                    }
                    pa+=384; wp+=288;
                }
            }
            total0+=sum0; total1+=sum1;
        }
        #pragma unroll
        for(int r=0;r<8;++r) if(t+r<m) {
            if(n+lane<rows) y[size_t(t+r)*rows+n+lane]=total0[r];
            if(n+16+lane<rows) y[size_t(t+r)*rows+n+16+lane]=total1[r];
        }
    }
};
template<bool Q6>
inline void expanded_prefill(sycl::queue &q,const uint32_t *expanded,const ProjectionJob &j,int m,int cols) {
    const size_t groups=size_t((m+31)/32)*((j.rows+63)/64);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups*128,128),
        ProjectionWide<Q6>{{},expanded,j.parts,j.y,j.rows,cols,m,{}}));
}
template<bool Q6>
inline void expanded_prefill_group(sycl::queue &q,const ProjectionGroup &g,const uint16_t *parts,int m,int cols) {
    const size_t groups=size_t((m+31)/32)*size_t(g.total);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups*128,128),
        ProjectionWide<Q6,true>{{},g.w[0],parts,g.y[0],g.rows[0],cols,m,g}));
}
// A 64-token by 64-feature workgroup shares four consecutive K steps of
// unscaled BF16 weights across eight DPAS token tiles. Alternate SLM buffers
// let the group stage the next weights while consuming the current group.
template<bool Q6, bool Grouped=false> struct ProjectionTile : KernelProperties {
    const uint32_t *weights;
    const uint16_t *parts;
    float *y;
    int rows,cols,m;
    ProjectionGroup grp;   // Grouped: the jobs (weights, y, rows unused)
    sycl::local_accessor<uint32_t,1> local;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv=nvfp4::detail;
        constexpr int SM=8, SR=2, KC=4, pitch=128+16;
        constexpr int bufsize=SR*2*KC*pitch;
        const auto sg=it.get_sub_group();
        const int lane=sg.get_local_linear_id(), sub=sg.get_group_linear_id();
        const int mt=sub%SM, nt=sub/SM;
        const uint32_t *weights=this->weights; float *y=this->y; int rows=this->rows;
        const int ng=Grouped ? grp.total : (rows+SR*32-1)/(SR*32),gid=it.get_group_linear_id();
        int block=gid%ng;
        if constexpr (Grouped) grp.select(block,weights,y,rows);   // one job per workgroup: barriers stay uniform
        const int t=(gid/ng*SM+mt)*8,n=(block*SR+nt)*32;
        const int wb=mt/KC, kk=mt%KC, steps=cols/16;
        const int safe_n=sycl::min(n,(rows-1)/32*32), safe_t=sycl::min(t,(m-1)/8*8);
        const uint16_t *pa=parts+size_t(safe_t)*cols*3;
        const uint32_t *wp=weights+size_t(safe_n/32)*steps*288+(kk*2+wb)*144;
        uint32_t *sl=&local[0];
        auto produce=[&](int chunk) {
            const uint32_t *wg=wp+size_t(chunk)*KC*288;
            const auto vals=weight_block<b70nv_uint8>(wg,lane);
            uint32_t *dst=sl+(chunk%2)*bufsize+((nt*2+wb)*KC+kk)*pitch+lane;
            #pragma unroll
            for(int i=0;i<8;++i) dst[i*16]=vals[i];
            dst[128]=wg[128+lane];
        };
        auto take=[&](const uint32_t *p) {
#ifdef __SYCL_DEVICE_ONLY__
            auto addr=sycl::address_space_cast<sycl::access::address_space::local_space,sycl::access::decorated::yes>(p);
            return sycl::bit_cast<b70nv_int8>(__spirv_SubgroupBlockReadINTEL<b70nv_uint8>(addr.get_decorated()));
#else
            b70nv_int8 v;
            for(int i=0;i<8;++i) v[i]=int(p[i*16+lane]);
            return v;
#endif
        };
        b70nv_float8 tot0{},tot1{};
        produce(0);
        it.barrier(sycl::access::fence_space::local_space);
        for(int seg=0;seg<steps/16;++seg) {
            b70nv_float8 s0{},s1{};
            for(int chunk=seg*(16/KC);chunk<(seg+1)*(16/KC);++chunk) {
                if(chunk+1<steps/KC) produce(chunk+1);
                b70nv_float8 c0{},c1{};
                #pragma unroll
                for(int k=0;k<KC;++k) {
                    const uint32_t *p=sl+(chunk%2)*bufsize+(nt*2*KC+k)*pitch;
                    const auto b0=take(p), b1=take(p+KC*pitch);
                    #pragma unroll
                    for(int part=0;part<3;++part) {
                        const auto a=sycl::bit_cast<b70nv_short8>(nv::block_read8(pa+part*128,lane));
                        c0=nv::dpas<8>(a,b0,c0); c1=nv::dpas<8>(a,b1,c1);
                    }
                    if(Q6 || k%2) {
                        float d0=sycl::bit_cast<float>(p[128+lane]),d1=sycl::bit_cast<float>(p[KC*pitch+128+lane]);
                        #pragma unroll
                        for(int r=0;r<8;++r) {
                            s0[r]=sycl::fma(d0,c0[r],s0[r]); s1[r]=sycl::fma(d1,c1[r],s1[r]);
                        }
                        c0=nv::c_zero<8>(); c1=nv::c_zero<8>();
                    }
                    pa+=384;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            tot0+=s0; tot1+=s1;
        }
        #pragma unroll
        for(int r=0;r<8;++r) if(t+r<m) {
            if(n+lane<rows) y[size_t(t+r)*rows+n+lane]=tot0[r];
            if(n+16+lane<rows) y[size_t(t+r)*rows+n+16+lane]=tot1[r];
        }
    }
};
template<bool Q6>
inline void tiled_prefill(sycl::queue &q,const uint32_t *w,const ProjectionJob &j,int m,int cols) {
    constexpr int SM=8, SR=2;
    const size_t groups=size_t((m+SM*8-1)/(SM*8))*((j.rows+SR*32-1)/(SR*32));
    ::b70::prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t,1> slm(2*SR*SM*144,h);
        h.parallel_for(sycl::nd_range<1>(groups*SM*SR*16,SM*SR*16),
            ProjectionTile<Q6>{{},w,j.parts,j.y,j.rows,cols,m,{},slm});
    }));
}
template<bool Q6>
inline void tiled_prefill_group(sycl::queue &q,const ProjectionGroup &g,const uint16_t *parts,int m,int cols) {
    constexpr int SM=8, SR=2;
    const size_t groups=size_t((m+SM*8-1)/(SM*8))*size_t(g.total);
    ::b70::prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t,1> slm(2*SR*SM*144,h);
        h.parallel_for(sycl::nd_range<1>(groups*SM*SR*16,SM*SR*16),
            ProjectionTile<Q6,true>{{},g.w[0],parts,g.y[0],g.rows[0],cols,m,g,slm});
    }));
}
// B70_INK_PAIR_PROJ=0: one launch per expanded prompt projection (the grouped launch is the default).
inline bool group_projections_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("B70_INK_PAIR_PROJ");
        return !v || std::string_view(v) != "0";
    }();
    return on;
}
} // namespace dense_detail

// Packed M=1 Q8/Q6 weights. Each 256-column group contains precisely the GGUF
// codes and scales belonging to sixteen output rows (no lossy conversion).
inline size_t projection_decode_bytes(uint32_t type,int rows,int cols) {
    if ((type!=GGML_Q6_K && type!=GGML_Q8_0) || rows<=0 || cols<=0 || cols%256)
        throw std::invalid_argument("compact Inkling projection shape");
    return size_t((rows+15)/16)*(cols/256)*(type==GGML_Q6_K ? 3360 : 4352);
}

inline void pack_projection_decode(uint32_t type,int rows,int cols,const uint8_t *raw,uint32_t *dst) {
    const size_t bytes=projection_decode_bytes(type,rows,cols);
    std::fill_n(dst,bytes/4,0u);
    const bool q6=type==GGML_Q6_K;
    const size_t stride=ggml_row_bytes(type,cols);
    for(int r=0;r<rows;++r) for(int g=0;g<cols/256;++g) {
        const uint8_t *src=raw+size_t(r)*stride+size_t(g)*(q6?210:272);
        uint32_t *wp=dst+(size_t(r/16)*(cols/256)+g)*(q6?840:1088);
        const int l=r%16;
        if (q6) {
            std::memcpy(reinterpret_cast<uint8_t*>(wp+832)+2*l,src+208,2);
            for(int step=0;step<16;++step) {
                wp[768+step/4*16+l]|=uint32_t(src[192+step])<<(8*(step%4));
                for(int k=0;k<16;++k) {
                    const auto c=uint32_t(dense_detail::q6_code(src,step*16+k)+32);
                    wp[step*48+(k/8)*16+l]|=(c&15)<<(4*(k%8));
                    wp[step*48+32+l]|=(c>>4)<<(2*k);
                }
            }
        } else {
            for(int block=0;block<8;++block) {
                const uint8_t *v=src+block*34;
                uint16_t sc;
                std::memcpy(&sc,v,2);
                wp[1024+block/2*16+l]|=uint32_t(sc)<<(16*(block%2));
                for(int i=0;i<8;++i)
                    std::memcpy(wp+(block*8+i)*16+l,v+2+i*4,4);
            }
        }
    }
}

// One work-item owns a channel (or four adjacent channels) for the entire
// check. Stream the producer's values through three register lags. This uses
// ConvResK's mac directly, including its separate multiply/add in INK_NO_FMA.
struct VerifyConvTail {
    const float *w = nullptr, *st_in = nullptr, *res = nullptr;
    float *st_out = nullptr, *st_tok = nullptr, *y = nullptr, *out = nullptr;
    size_t sst = 0;
    int st_off = 0, stride = 2304;
    float scale = 0.0f;

    void check(const sycl::queue &q, int m) const {
        using swa_relpe::detail::need;
        const char *who = "Inkling verify convolution";
        need(q.is_in_order(), who, "in-order queue");
        need(m >= 2 && m <= 8 && stride == 2304 && w, who, "shape");
        need(st_off >= 0 && st_off <= std::numeric_limits<int>::max() - stride, who, "st_off");
        need(st_in && st_out && st_in != st_out, who, "states (double buffer)");
        need(!st_tok || sst >= size_t(st_off + stride) * 3, who, "st_tok stride");
        need((res == nullptr) == (out == nullptr), who, "res and out go together");
        need(y || out, who, "no output");
    }

    // The producer can issue independent loads for all live rows before
    // the causal part. Keep the bounds static so xv stays in registers.
    template<class Produce>
    void run(int c, int m, Produce produce) const {
        float xv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < m) xv[t] = produce(t);
        store(c, m, xv);
    }

    void store(int c, int m, const float (&xv)[8]) const {
        using swa_relpe::detail::mac;
        const size_t off = size_t(st_off + c) * 3;
        float w0 = st_in[off], w1 = st_in[off + 1], w2 = st_in[off + 2];
        const float *coef = w + size_t(c) * 4;
        const float c0 = coef[0], c1 = coef[1], c2 = coef[2], c3 = coef[3];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= m) break;
            const float x = xv[t];
            float s = mac(0.0f, w0, c0);
            s = mac(s, w1, c1);
            s = mac(s, w2, c2);
            s = mac(s, x, c3);
            const float o = (x + s) * scale;
            const size_t i = size_t(t) * stride + c;
            const float r = res ? res[i] : 0.0f;
            if (y) y[i] = o;
            if (res) out[i] = r + o;
            float *so = t == m - 1 ? st_out : (st_tok ? st_tok + size_t(t) * sst : nullptr);
            if (so) {
                so[off] = w1;
                so[off + 1] = w2;
                so[off + 2] = x;
            }
            w0 = w1; w1 = w2; w2 = x;
        }
    }
};

// Both NVFP4 and packed tail experts leave unweighted slot products in ws.y.
struct CombineConvK : dense_detail::KernelProperties {
    nvfp4::detail::CombineK combine;
    VerifyConvTail tail;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id());
        tail.run(c, combine.M, [&](int t) { return combine.sum8(t, c); });
    }
};

inline void combine_conv(sycl::queue &q, const float *rows, const int32_t *ids, const float *wt,
                         const float *ds, int experts, int m, const VerifyConvTail &tail) {
    tail.check(q, m);
    if (!rows || !ids || !wt || experts < 1 || tail.y == rows || tail.out == rows)
        throw std::invalid_argument("Inkling verify combine inputs");
    nvfp4::detail::CombineK combine;
    combine.Y = rows; combine.ids = ids; combine.wts = wt; combine.escale = ds;
    combine.M = m; combine.top_k = 8; combine.E = tail.stride; combine.exp_hi = experts; combine.full = true;
    prof_emit(q.parallel_for(sycl::nd_range<1>(2304, 64), CombineConvK{{}, combine, tail}));
}

struct ProjectionTail {
    const float *w = nullptr, *in = nullptr, *residual = nullptr;
    float *state = nullptr, *y = nullptr, *out = nullptr;
    float scale = 0;
    const uint8_t* wide_rows = nullptr;   // four int32 fields per row; only slot (0) and parity (8) are read
    float* wide_states = nullptr;
    size_t wide_st_slot = 0, wide_st_app = 0;
    int wide_slots = 0, wide_st_off = 0;

    void store(int row,float value) const {
        const float *v=in+3*row, *coef=w+4*row;
        float sum=0;
        #pragma unroll
        for (int k=0;k<4;++k) {
            const float x=k<3 ? v[k] : value;
#ifdef INK_NO_FMA
            sum=sum+x*coef[k];
#else
            sum=sycl::fma(x,coef[k],sum);
#endif
        }
        const float conv=(value+sum)*scale;
        if (y) y[row]=conv;
        if (out) out[row]=residual[row]+conv;
        float *s=state+3*row;
        s[0]=v[1]; s[1]=v[2]; s[2]=value;
    }
    void store_wide(int token,int row,int ld,float value) const {
        auto row_int = [&](int field) {
            const uint8_t* p = wide_rows + static_cast<size_t>(token) * 16 + field;
            return static_cast<int>(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
                                    (uint32_t(p[3]) << 24));
        };
        const int slot = row_int(0), par = row_int(8);
        const float* si = wide_states + (static_cast<size_t>(par) * wide_slots + slot) * wide_st_slot + wide_st_app;
        float* so = wide_states + (static_cast<size_t>(par ^ 1) * wide_slots + slot) * wide_st_slot + wide_st_app;
        const size_t state = static_cast<size_t>(wide_st_off + row) * 3, i = static_cast<size_t>(token) * ld + row;
        float win[4];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = si[state + k];
        win[3] = value;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#ifdef INK_NO_FMA
            sum = sum + win[k] * w[4 * row + k];
#else
            sum = sycl::fma(win[k], w[4 * row + k], sum);
#endif
        }
        const float conv = (value + sum) * scale;
        if (y) y[i] = conv;
        if (out) out[i] = residual[i] + conv;
#pragma unroll
        for (int k = 0; k < 3; ++k) so[state + k] = win[k + 1];
    }
};

namespace dense_detail {
inline uint32_t bf_pair(int a,int b) {
    return (sycl::bit_cast<uint32_t>(float(a))>>16)|sycl::bit_cast<uint32_t>(float(b));
}
template<bool Q6, int H>
inline b70nv_int8 decode_b(const b70nv_uint8 &codes,const DenseWords4 &hi) {
    b70nv_int8 b;
    #pragma unroll
    for(int p=0;p<8;++p) {
        if constexpr (Q6) {
            const uint32_t lo=codes[H*2+p/4]>>(8*(p%4)), high=hi[H]>>(4*p);
            const int v0=static_cast<int>((lo&15)|((high&3)<<4))-32;
            const int v1=static_cast<int>(((lo>>4)&15)|(((high>>2)&3)<<4))-32;
            b[p]=bf_pair(v0,v1);
        } else {
            const uint32_t pair=codes[H*4+p/2]>>(16*(p%2));
            b[p]=bf_pair(static_cast<int8_t>(pair),static_cast<int8_t>(pair>>8));
        }
    }
    return b;
}

template<int Segs, bool List, int SGPerRow>
struct CompactProjectionDecode : KernelProperties {
    ProjectionList jobs;
    ProjectionTail tail;
    sycl::local_accessor<float,1> slm;
    template<uint32_t Type>
    float group(const ProjectionJob &j,int tile,int g,int lane) const {
        constexpr bool q6=Type==GGML_Q6_K, bf=Type==GGML_BF16;
        constexpr int GW=bf ? 2048 : q6 ? 840 : 1088;
        const auto *wp=reinterpret_cast<const uint32_t*>(j.weight)+(size_t(tile)*Segs+g)*GW;
        DenseWords4 scales{};
        float ds=1;
        if constexpr (!bf) scales=weight_block<DenseWords4>(wp+(q6?768:1024),lane);
        if constexpr (q6)
            ds=static_cast<float>(sycl::bit_cast<sycl::half>(reinterpret_cast<const uint16_t*>(wp+832)[lane]));
        float sum=0;
        #pragma unroll 1
        for(int block=0;block<8;++block) {
            b70nv_uint8 codes{};
            DenseWords4 hi{};
            if constexpr (q6) {
                // Two consecutive 16-column steps, four low-nibble and two
                // high-bit words per lane. Each step is 48 words.
                #pragma unroll
                for (int h=0;h<2;++h) {
                    const uint32_t *w=wp+block*96+h*48;
                    codes[h*2]=w[lane]; codes[h*2+1]=w[16+lane]; hi[h]=w[32+lane];
                }
            } else if constexpr (!bf) codes=weight_block<b70nv_uint8>(wp+block*128,lane);
            float chain=0;
            auto step=[&]<int H>() {
                b70nv_int8 b;
                if constexpr (bf) b=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp+(block*2+H)*128,lane));
                else b=decode_b<q6,H>(codes,hi);
                const int k=g*256+block*32+H*16+lane;
                uint16_t a0,a1,a2;
                if constexpr (List) {
                    a0=j.parts[k]; a1=j.parts[Segs*256+k]; a2=j.parts[2*Segs*256+k];
                } else nvfp4::detail::split3(j.x[k],a0,a1,a2);
                chain=nvfp4::detail::dpas<1>(static_cast<short>(a0),b,chain);
                chain=nvfp4::detail::dpas<1>(static_cast<short>(a1),b,chain);
                chain=nvfp4::detail::dpas<1>(static_cast<short>(a2),b,chain);
                if constexpr (q6) {
                    const int step=block*2+H;
                    const float scale=ds*static_cast<int8_t>(scales[step/4]>>(8*(step%4)));
                    sum=sycl::fma(scale,chain,sum);
                    chain=0;
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            if constexpr (!q6) {
                const auto bits=static_cast<uint16_t>(scales[block/2]>>(16*(block%2)));
                const float scale=bf ? 1.0f : static_cast<float>(sycl::bit_cast<sycl::half>(bits));
                sum=sycl::fma(scale,chain,sum);
            }
        }
        return sum;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();
        const int worker=sg.get_group_linear_id(), lane=sg.get_local_linear_id();
        int tile=it.get_group_linear_id();
        ProjectionJob j=jobs.jobs[0];
        if constexpr (List) {
            #pragma unroll
            for(int i=0;i<7;++i) {
                const int tiles=(j.rows+15)/16;
                if(tile<tiles) break;
                tile-=tiles;
                j=jobs.jobs[i+1];
            }
        }
        constexpr int per=(Segs+SGPerRow-1)/SGPerRow;
        #pragma unroll 1
        for(int g=worker*per;g<sycl::min((worker+1)*per,Segs);++g) {
            float val;
            if constexpr (!List) val=group<GGML_Q8_0>(j,tile,g,lane);
            else if(j.type==GGML_Q8_0) val=group<GGML_Q8_0>(j,tile,g,lane);
            else if(j.type==GGML_Q6_K) val=group<GGML_Q6_K>(j,tile,g,lane);
            else val=group<GGML_BF16>(j,tile,g,lane);
            slm[g*16+lane]=val;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if(!worker && tile*16+lane<j.rows) {
            float v=0;
            #pragma unroll
            for(int g=0;g<Segs;++g) v+=slm[g*16+lane];
            const int row=tile*16+lane;
            if constexpr (!List) {
                if(tail.w) { tail.store(row,v); return; }
            }
            j.y[row]=v;
        }
    }
};
template<int Segs,bool List,int SGPerRow>
inline void compact_decode(sycl::queue &q,const ProjectionList &jobs,int tiles,ProjectionTail tail={}) {
    constexpr int wg=SGPerRow*16;
    ::b70::prof_emit(q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> partial(Segs*16,h);
        h.parallel_for(sycl::nd_range<1>(size_t(tiles)*wg,wg),
                       CompactProjectionDecode<Segs,List,SGPerRow>{{},jobs,tail,partial});
    }));
}
// Each subgroup reads all three BF16 planes for eight K steps up front.
// Nine subgroups own the nine 256-column segments; only the final, ordered
// reduction crosses subgroup boundaries. The eight inline job descriptors
// keep the packed rows, projected output and exclusive row-tile limit together.
struct CompactJob {
    const uint32_t *w;
    const uint16_t *x;
    float *out;
    int end, rows;
    uint32_t type;
};
struct CompactJobs { CompactJob j[8]{}; };
struct GroupedInputDecode : KernelProperties {
    CompactJobs jobs;
    sycl::local_accessor<float,1> partial;
    template<uint32_t Type>
    float segment(const CompactJob &j,int tile,int g,int lane) const {
        constexpr bool q6=Type==GGML_Q6_K,bf=Type==GGML_BF16;
        constexpr int GW=bf?2048:q6?840:1088;
        const uint32_t *wp=j.w+(tile*9+g)*GW;
        DenseWords4 sc{};float ds=1;
        if constexpr(!bf) sc=weight_block<DenseWords4>(wp+(q6?768:1024),lane);
        if constexpr(q6) {
            const uint32_t word = wp[832 + (lane >> 1)];
            const uint16_t bits = static_cast<uint16_t>((word >> (16 * (lane & 1))) & 0xffffu);
            ds = float(sycl::bit_cast<sycl::half>(bits));
        }
        float sum=0;
        #pragma unroll 1
        for(int q=0;q<2;++q) {
            b70nv_ushort8 a0{},a1{},a2{};
            {
                const uint16_t *p=j.x+g*256+q*128;
                a0=nvfp4::detail::block_read8(p,lane);a1=nvfp4::detail::block_read8(p+2304,lane);a2=nvfp4::detail::block_read8(p+4608,lane);
            }
            auto run=[&]<int I>() {
                const int blk=q*4+I;
                b70nv_uint8 codes{}; DenseWords4 hi{};
                if constexpr(q6){
                    #pragma unroll
                    for(int h=0;h<2;++h){const uint32_t *v=wp+blk*96+h*48;codes[h*2]=v[lane];codes[h*2+1]=v[16+lane];hi[h]=v[32+lane];}
                }else if constexpr(!bf) codes=weight_block<b70nv_uint8>(wp+blk*128,lane);
                float c=0;
                auto step=[&]<int H>(){
                    b70nv_int8 b;
                    if constexpr(bf) b=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp+(blk*2+H)*128,lane));
                    else b=decode_b<q6,H>(codes,hi);
                    const short x0=short(a0[2*I+H]), x1=short(a1[2*I+H]), x2=short(a2[2*I+H]);
                    c=nvfp4::detail::dpas<1>(x0,b,c);
                    c=nvfp4::detail::dpas<1>(x1,b,c);
                    c=nvfp4::detail::dpas<1>(x2,b,c);
                    if constexpr(q6){const float d=ds*static_cast<int8_t>(sc[q*2+I/2]>>(8*((I%2)*2+H)));sum=sycl::fma(d,c,sum);c=0;}
                };
                step.template operator()<0>();step.template operator()<1>();
                if constexpr(!q6) {
                    const uint16_t bits=uint16_t(sc[q*2+I/2]>>(16*(I%2)));
                    sum=sycl::fma(bf?1.0f:float(sycl::bit_cast<sycl::half>(bits)),c,sum);
                }
            };
            run.template operator()<0>();run.template operator()<1>();run.template operator()<2>();run.template operator()<3>();
        }
        return sum;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();const int l=sg.get_local_linear_id(),sgid=sg.get_group_linear_id();
        const int group=it.get_group_linear_id();
        CompactJob j=jobs.j[0];int begin=0;
        #pragma unroll
        for(int i=1;i<8;++i) if(group>=jobs.j[i-1].end) {begin=jobs.j[i-1].end;j=jobs.j[i];}
        const int tile=group-begin,rows=j.rows;
        const uint32_t type=j.type;
        float sum;
        if(type==GGML_Q8_0) sum=segment<GGML_Q8_0>(j,tile,sgid,l);
        else if(type==GGML_Q6_K) sum=segment<GGML_Q6_K>(j,tile,sgid,l);
        else sum=segment<GGML_BF16>(j,tile,sgid,l);
        partial[sgid*16+l]=sum;
        it.barrier(sycl::access::fence_space::local_space);
        if(!sgid && tile*16+l<rows) {
            float sum=0;
            #pragma unroll
            for(int g=0;g<9;++g) sum+=partial[g*16+l];
            j.out[tile*16+l]=sum;
        }
    }
};
inline void grouped_input_decode(sycl::queue &q,const ProjectionList &jobs,int tiles){
    constexpr int SGW=9;
    CompactJobs js{};int end=0;
    for(int i=0;i<8;++i){
        if(i>=jobs.n) { js.j[i].end=end;continue; }
        const auto &j=jobs.jobs[i];
        if(j.rows<1 || (j.type!=GGML_Q8_0 && j.type!=GGML_Q6_K && j.type!=GGML_BF16))
            throw std::invalid_argument("Inkling grouped decode job");
        end+=(j.rows+15)/16;
        js.j[i]={reinterpret_cast<const uint32_t*>(j.weight),j.parts,j.y,end,j.rows,j.type};
    }
    ::b70::prof_emit(q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> p(144,h);
        h.parallel_for(sycl::nd_range<1>(tiles*SGW*16,SGW*16),GroupedInputDecode{{},js,p});
    }));
}

// Speculative checks of 2..8 rows through the one-row compact operands (Q8_0 / Q6_K compact, BF16 packed): one read of
// each weight for all rows. Per row the arithmetic is GroupedInputDecode's / CompactProjectionDecode's: per 32 columns a
// chain of three DPAS per 16 (the split3 BF16 parts of x, split here as the one-row norm kernels split them), a scale
// FMA per block (per 16 columns for Q6_K), and the Segs segment sums added in order from 0. So every row is bit-identical
// to the same row alone in a one-row step.
struct RowsJob {
    const uint32_t *w;
    const float *x;
    float *out;
    int end, rows;
    uint32_t type;
    const uint16_t *parts;
};
struct RowsJobs { RowsJob j[8]{}; };
// PARTS: x is given pre-split by split_projection_input (ProjectionSplit layout: per 16 columns 384 halves,
// [plane][row][lane], rows past m zero), so each A operand is one block read instead of RC loads and splits. Same
// values, same arithmetic.
template<int Segs, int RC, bool PARTS = false>
struct CompactProjectionRows : KernelProperties {
    RowsJobs jobs;
    int M;
    sycl::local_accessor<float,1> partial;   // [Segs][RC][16]
    using A = typename nvfp4::detail::DV<RC>::A;
    using C = typename nvfp4::detail::DV<RC>::C;
    template<uint32_t Type>
    C segment(const RowsJob &j,int tile,int g,int lane) const {
        namespace nv = nvfp4::detail;
        constexpr bool q6=Type==GGML_Q6_K,bf=Type==GGML_BF16;
        constexpr int GW=bf?2048:q6?840:1088;
        constexpr int cols=Segs*256;
        const uint32_t *wp=j.w+(size_t(tile)*Segs+g)*GW;
        DenseWords4 sc{};float ds=1;
        if constexpr(!bf) sc=weight_block<DenseWords4>(wp+(q6?768:1024),lane);
        if constexpr(q6) {
            const uint32_t word = wp[832 + (lane >> 1)];
            const uint16_t bits = static_cast<uint16_t>((word >> (16 * (lane & 1))) & 0xffffu);
            ds = float(sycl::bit_cast<sycl::half>(bits));
        }
        C sum=nv::c_zero<RC>();
        #pragma unroll 1
        for(int blk=0;blk<8;++blk) {
            b70nv_uint8 codes{}; DenseWords4 hi{};
            if constexpr(q6){
                #pragma unroll
                for(int h=0;h<2;++h){const uint32_t *v=wp+blk*96+h*48;codes[h*2]=v[lane];codes[h*2+1]=v[16+lane];hi[h]=v[32+lane];}
            }else if constexpr(!bf) codes=weight_block<b70nv_uint8>(wp+blk*128,lane);
            C c=nv::c_zero<RC>();
            auto step=[&]<int H>(){
                b70nv_int8 b;
                if constexpr(bf) b=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp+(blk*2+H)*128,lane));
                else b=decode_b<q6,H>(codes,hi);
                A a0{},a1{},a2{};
                const int k=g*256+blk*32+H*16+lane;
                if constexpr(PARTS) {
                    const uint16_t *pp=j.parts+size_t(g*16+blk*2+H)*384;
                    auto rd=[&](const uint16_t *p){
                        const auto v=nv::block_read8(p,lane);
                        if constexpr(RC==8) return sycl::bit_cast<A>(v);
                        else {
                            A a{};
                            #pragma unroll
                            for(int r=0;r<RC;++r) nv::a_set<RC>(a,r,short(v[r]));
                            return a;
                        }
                    };
                    a0=rd(pp); a1=rd(pp+128); a2=rd(pp+256);
                } else {
                    #pragma unroll
                    for(int r=0;r<RC;++r) {
                        uint16_t x0=0,x1=0,x2=0;
                        if(r<M) nv::split3(j.x[size_t(r)*cols+k],x0,x1,x2);
                        nv::a_set<RC>(a0,r,short(x0)); nv::a_set<RC>(a1,r,short(x1)); nv::a_set<RC>(a2,r,short(x2));
                    }
                }
                c=nv::dpas<RC>(a0,b,c);
                c=nv::dpas<RC>(a1,b,c);
                c=nv::dpas<RC>(a2,b,c);
                if constexpr(q6){
                    const float d=ds*static_cast<int8_t>(sc[blk/2]>>(8*((blk%2)*2+H)));
                    #pragma unroll
                    for(int r=0;r<RC;++r) sum[r]=sycl::fma(d,c[r],sum[r]);
                    c=nv::c_zero<RC>();
                }
            };
            step.template operator()<0>();step.template operator()<1>();
            if constexpr(!q6) {
                const uint16_t bits=uint16_t(sc[blk/2]>>(16*(blk%2)));
                const float d=bf?1.0f:float(sycl::bit_cast<sycl::half>(bits));
                #pragma unroll
                for(int r=0;r<RC;++r) sum[r]=sycl::fma(d,c[r],sum[r]);
            }
        }
        return sum;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();const int l=sg.get_local_linear_id(),sgid=sg.get_group_linear_id();
        const int group=it.get_group_linear_id();
        RowsJob j=jobs.j[0];int begin=0;
        #pragma unroll
        for(int i=1;i<8;++i) if(group>=jobs.j[i-1].end) {begin=jobs.j[i-1].end;j=jobs.j[i];}
        const int tile=group-begin,rows=j.rows;
        const uint32_t type=j.type;
        C sum;
        if(type==GGML_Q8_0) sum=segment<GGML_Q8_0>(j,tile,sgid,l);
        else if(type==GGML_Q6_K) sum=segment<GGML_Q6_K>(j,tile,sgid,l);
        else sum=segment<GGML_BF16>(j,tile,sgid,l);
        #pragma unroll
        for(int r=0;r<RC;++r) partial[(sgid*RC+r)*16+l]=sum[r];
        it.barrier(sycl::access::fence_space::local_space);
        if(tile*16+l<rows) {
            #pragma unroll
            for(int r=sgid;r<RC;r+=Segs) if(r<M) {
                float v=0;
                #pragma unroll
                for(int g=0;g<Segs;++g) v+=partial[(g*RC+r)*16+l];
                j.out[size_t(r)*rows+tile*16+l]=v;
            }
        }
    }
};
// Wide checks of 9..32 rows. One subgroup owns one (weight tile, K segment) and reuses every decoded B operand
// across up to four independent DPAS-8 token tiles. ProjectionSplit stores those tiles consecutively, so the A reads
// remain block reads. Per real row the DPAS chains, scale FMAs, and ascending segment fold are CompactProjectionRows's.
template<int Segs, int NG, int TS = 1>
struct CompactProjectionWide : KernelProperties {
    static_assert((TS == 1 || TS == 2) && NG * TS <= 4, "compact wide token schedule");
    static constexpr int NR = 8 * NG * TS;
    RowsJobs jobs;
    int M;
    sycl::local_accessor<float,1> partial;   // [Segs][NR][16], NR = live 8-row token tiles
    ProjectionTail tail;
    template<uint32_t Type>
    void segment(const RowsJob &j,int tile,int seg,int lane,int tb) const {
        namespace nv = nvfp4::detail;
        constexpr bool q6=Type==GGML_Q6_K,bf=Type==GGML_BF16;
        constexpr int GW=bf?2048:q6?840:1088;
        constexpr int cols=Segs*256;
        const uint32_t *wp=j.w+(size_t(tile)*Segs+seg)*GW;
        DenseWords4 sc{};float ds=1;
        if constexpr(!bf) sc=weight_block<DenseWords4>(wp+(q6?768:1024),lane);
        if constexpr(q6) {
            const uint32_t word = wp[832 + (lane >> 1)];
            const uint16_t bits = static_cast<uint16_t>((word >> (16 * (lane & 1))) & 0xffffu);
            ds = float(sycl::bit_cast<sycl::half>(bits));
        }
        b70nv_float8 sum[NG];
        #pragma unroll
        for(int t=0;t<NG;++t) sum[t]=nv::c_zero<8>();
        #pragma unroll 1
        for(int blk=0;blk<8;++blk) {
            b70nv_uint8 codes{}; DenseWords4 hi{};
            if constexpr(q6){
                #pragma unroll
                for(int h=0;h<2;++h){const uint32_t *v=wp+blk*96+h*48;codes[h*2]=v[lane];codes[h*2+1]=v[16+lane];hi[h]=v[32+lane];}
            }else if constexpr(!bf) codes=weight_block<b70nv_uint8>(wp+blk*128,lane);
            b70nv_float8 chain[NG];
            #pragma unroll
            for(int t=0;t<NG;++t) chain[t]=nv::c_zero<8>();
            auto step=[&]<int H>(){
                b70nv_int8 b;
                if constexpr(bf) b=sycl::bit_cast<b70nv_int8>(weight_block<b70nv_uint8>(wp+(blk*2+H)*128,lane));
                else b=decode_b<q6,H>(codes,hi);
                const uint16_t *pp=j.parts+size_t(seg*16+blk*2+H)*384;
                #pragma unroll
                for(int t=0;t<NG;++t) if((tb+t)*8<M) {
                    const uint16_t *pt=pp+size_t(tb+t)*cols*24;
                    const auto a0=sycl::bit_cast<b70nv_short8>(nv::block_read8(pt,lane));
                    const auto a1=sycl::bit_cast<b70nv_short8>(nv::block_read8(pt+128,lane));
                    const auto a2=sycl::bit_cast<b70nv_short8>(nv::block_read8(pt+256,lane));
                    chain[t]=nv::dpas<8>(a0,b,chain[t]);
                    chain[t]=nv::dpas<8>(a1,b,chain[t]);
                    chain[t]=nv::dpas<8>(a2,b,chain[t]);
                }
                if constexpr(q6){
                    const float d=ds*static_cast<int8_t>(sc[blk/2]>>(8*((blk%2)*2+H)));
                    #pragma unroll
                    for(int t=0;t<NG;++t) if((tb+t)*8<M) {
                        #pragma unroll
                        for(int r=0;r<8;++r) sum[t][r]=sycl::fma(d,chain[t][r],sum[t][r]);
                        chain[t]=nv::c_zero<8>();
                    }
                }
            };
            step.template operator()<0>();step.template operator()<1>();
            if constexpr(!q6) {
                const uint16_t bits=uint16_t(sc[blk/2]>>(16*(blk%2)));
                const float d=bf?1.0f:float(sycl::bit_cast<sycl::half>(bits));
                #pragma unroll
                for(int t=0;t<NG;++t) if((tb+t)*8<M) {
                    #pragma unroll
                    for(int r=0;r<8;++r) sum[t][r]=sycl::fma(d,chain[t][r],sum[t][r]);
                }
            }
        }
        #pragma unroll
        for(int t=0;t<NG;++t) if((tb+t)*8<M) {
            #pragma unroll
            for(int r=0;r<8;++r) partial[(seg*NR+(tb+t)*8+r)*16+lane]=sum[t][r];
        }
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();
        const int l=sg.get_local_linear_id(),sgi=sg.get_group_linear_id(),seg=sgi%Segs,ts=sgi/Segs,tb=ts*NG;
        const int group=it.get_group_linear_id();
        RowsJob j=jobs.j[0];int begin=0;
        #pragma unroll
        for(int i=1;i<8;++i) if(group>=jobs.j[i-1].end) {begin=jobs.j[i-1].end;j=jobs.j[i];}
        const int tile=group-begin,rows=j.rows;
        if(j.type==GGML_Q8_0) segment<GGML_Q8_0>(j,tile,seg,l,tb);
        else if(j.type==GGML_Q6_K) segment<GGML_Q6_K>(j,tile,seg,l,tb);
        else segment<GGML_BF16>(j,tile,seg,l,tb);
        it.barrier(sycl::access::fence_space::local_space);
        if(tile*16+l<rows) {
            #pragma unroll 4
            for(int r=sgi;r<8*NG*TS;r+=Segs*TS) if(r<M) {
                float v=0;
                #pragma unroll
                for(int s=0;s<Segs;++s) v+=partial[(s*NR+r)*16+l];
                if(tail.wide_rows) tail.store_wide(r,tile*16+l,rows,v);
                else j.out[size_t(r)*rows+tile*16+l]=v;
            }
        }
    }
};

// Dedicated wide Q8_0 attention-output projection. ESIMD reports simd_size=1 in .ze_info by design; the kernel still
// requests 128 GRF and uses the same six-DPAS chain, scale FMA and ascending 12-group fold as CompactProjectionWide.
// Its PE input is [part][step][token][lane], unlike ProjectionSplit's token-tile-major layout.
struct ProjectionPE : KernelProperties {
    const float* x;
    uint16_t* p;
    int cols, m, mp;
    void at(size_t i) const {
        const size_t plane = size_t(cols) * mp;
        const int part = int(i / plane), rem = int(i % plane);
        const int step = rem / (16 * mp), token = (rem / 16) % mp, lane = rem % 16;
        uint16_t a = 0, b = 0, c = 0;
        if (token < m) nvfp4::detail::split3(x[size_t(token) * cols + step * 16 + lane], a, b, c);
        p[i] = part == 0 ? a : part == 1 ? b : c;
    }
    void operator()(sycl::nd_item<1> it) const { at(it.get_global_linear_id()); }
};
struct ProjectionPEInputs : KernelProperties {
    const float *x0, *x1, *x2;
    uint16_t* p;
    size_t stride, per;
    int cols, m, mp;
    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_global_linear_id(), j = g / per;
        ProjectionPE{{}, j == 0 ? x0 : j == 1 ? x1 : x2, p + j * stride, cols, m, mp}.at(g % per);
    }
};
// Both the splitter and the ESIMD block reads use this padded token pitch.
constexpr int pe_token_pitch(int m) { return m <= 8 ? 8 : m <= 16 ? 16 : 32; }
constexpr size_t pe_part_cells(int m, int cols) { return 3 * size_t(cols) * pe_token_pitch(m); }
inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
// capacity: uint16_t elements available at p (proj_parts_elems for the wide engine's scratch).
inline void split_projection_pe(sycl::queue& q, const float* x, uint16_t* p, size_t capacity, int m, int cols) {
    if (m < 2 || m > 32 || (cols != 2304 && cols != 3072) || !x || !p || !aligned16(p) ||
        pe_part_cells(m, cols) > capacity)
        throw std::invalid_argument("Inkling PE projection split");
    const int mp = pe_token_pitch(m);
    const size_t cells = pe_part_cells(m, cols);
    prof_emit(q.parallel_for(sycl::nd_range<1>((cells + 127) / 128 * 128, 128), ProjectionPE{{}, x, p, cols, m, mp}));
}
// Planes j = 0..2 at p + j * stride: stride must not overlap a plane, must keep 16-byte alignment, and the third
// plane must end inside capacity.
inline void split_projection_pe_inputs(sycl::queue& q, const float* const (&x)[3], uint16_t* p, size_t stride,
                                       size_t capacity, int m, int cols) {
    if (m < 2 || m > 32 || (cols != 2304 && cols != 3072) || !p || !x[0] || !x[1] || !x[2] || !aligned16(p))
        throw std::invalid_argument("Inkling PE multi-input projection split");
    const int mp = pe_token_pitch(m);
    const size_t per = pe_part_cells(m, cols);
    if (stride < per || stride % 8 || per > capacity || stride > (capacity - per) / 2)
        throw std::invalid_argument("Inkling PE multi-input projection stride");
    prof_emit(q.parallel_for(sycl::nd_range<1>(3 * per, 128), ProjectionPEInputs{{}, x[0], x[1], x[2], p, stride, per, cols, m, mp}));
}

namespace wo_esimd_detail {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;
constexpr int NG = 12, ROWS = 2304, COLS = 3072, NRB = ROWS / 16;
constexpr size_t UNIT = 4352, PART = size_t(COLS) * 16;
constexpr size_t pe_tile(int mp, int j, int s, int tile) {
    return (size_t(j) * 2 + s) * size_t(mp) * 16 + size_t(tile) * 128;
}
inline int row_int(const uint8_t* row, int field) {
    const uint8_t* p = row + field;
    return int(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
}
template<int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256> q8_pairs(es::simd<uint32_t, 128>& cw) {
    using bf = sycl::ext::oneapi::bfloat16;
    auto cb = cw.template bit_cast_view<int8_t>();
    es::simd<uint32_t, 128> bq;
    auto out = bq.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int off = 64 * (4 * S + kk / 2) + 2 * (kk % 2);
        es::simd<float, 16> f1 = cb.template select<16, 4>(off + 1);
        es::simd<float, 16> f0 = cb.template select<16, 4>(off);
        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
        auto f0w = f0.template bit_cast_view<uint16_t>();
        out.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
    }
    return es::simd<bf, 256>(bq.template bit_cast_view<bf>());
}
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> mac16(const es::simd<float, 16>& acc,
                                                       const es::simd<float, 16>& a,
                                                       const es::simd<float, 16>& b) {
#ifdef INK_NO_FMA
    es::simd<float, 16> p = a * b;
    return es::simd<float, 16>(acc + p);
#else
    return es::simd<float, 16>(esx::fma(a, b, acc));
#endif
}
} // namespace wo_esimd_detail

template<int NT>
struct WideWOESIMDK {
    static_assert(NT == 1 || NT == 2 || NT == 4, "WO token tile count");
    static constexpr int MP = 8 * NT;
    const uint32_t* W;
    const uint16_t* P;
    ProjectionTail tail;
    int M, r0;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        // ESIMD is simd_size=1; requiring SG16 would be invalid for the 12-thread work-group.
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace wo_esimd_detail;
        using bf = sycl::ext::oneapi::bfloat16;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<NG * NT * 128 * sizeof(float)>();
        const int lid = int(it.get_local_id(0)), r16 = r0 + int(it.get_group(0)), gi = lid % NG;
        const int ntl = (M + 7) / 8;
        if (gi < NG) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(W) + size_t(r16 * NG + gi) * UNIT;
            const uint16_t* pg = P + size_t(gi) * 8 * 2 * MP * 16;
            constexpr size_t ps = size_t(COLS) * MP;
            es::simd<float, NT * 128> g = 0.0f;
            es::simd<float, 128> zero = 0.0f;
            // Native compact Q8 stores two block scales per (row, dword): [(block/2), row, block%2].
            es::simd<uint32_t, 64> scale_words = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(wp + 4096), al);
            auto scale_halves = scale_words.template bit_cast_view<uint16_t>();
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                es::simd<uint32_t, 128> wc = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(wp + 512 * j), al);
                es::simd<bf, 256> b0 = q8_pairs<0>(wc), b1 = q8_pairs<1>(wc);
                es::simd<uint16_t, 16> s16 = scale_halves.template select<16, 2>(32 * (j / 2) + (j & 1));
                es::simd<float, 16> d = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
                for (int m = 0; m < NT; ++m) if (m < ntl) {
                    const uint16_t* pa = pg + pe_tile(MP, j, 0, m);
                    const uint16_t* pb = pg + pe_tile(MP, j, 1, m);
                    es::simd<uint16_t, 128> x0 = es::block_load<uint16_t, 128>(pa, al);
                    es::simd<uint16_t, 128> x1 = es::block_load<uint16_t, 128>(pa + ps, al);
                    es::simd<uint16_t, 128> x2 = es::block_load<uint16_t, 128>(pa + 2 * ps, al);
                    es::simd<float, 128> c = ex::dpas<8, 8, float, float>(zero, b0, es::simd<bf, 128>(x0.template bit_cast_view<bf>()));
                    c = ex::dpas<8, 8, float, float>(c, b0, es::simd<bf, 128>(x1.template bit_cast_view<bf>()));
                    c = ex::dpas<8, 8, float, float>(c, b0, es::simd<bf, 128>(x2.template bit_cast_view<bf>()));
                    es::simd<uint16_t, 128> y0 = es::block_load<uint16_t, 128>(pb, al);
                    es::simd<uint16_t, 128> y1 = es::block_load<uint16_t, 128>(pb + ps, al);
                    es::simd<uint16_t, 128> y2 = es::block_load<uint16_t, 128>(pb + 2 * ps, al);
                    c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y0.template bit_cast_view<bf>()));
                    c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y1.template bit_cast_view<bf>()));
                    c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y2.template bit_cast_view<bf>()));
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        g.template select<16, 1>(128 * m + 16 * t) =
                            esx::fma(d, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                     es::simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                }
            }
#pragma unroll
            for (int m = 0; m < NT; ++m) if (m < ntl)
                es::slm_block_store<float, 128>((gi * NT + m) * 128 * sizeof(float), g.template select<128, 1>(128 * m));
        }
        es::barrier();
        auto fold = [](int tk) SYCL_ESIMD_FUNCTION {
            const int tt = tk >> 3, t = tk & 7;
            es::simd<float, 16> value = 0.0f;
#pragma unroll
            for (int q = 0; q < NG; ++q)
                value = value + es::slm_block_load<float, 16>((q * NT + tt) * 128 * sizeof(float) + t * 64);
            return value;
        };
        if constexpr (NT == 1) {
            // Verify rows belong to one sequence. Its causal convolution consumes the projected rows in order.
            if (lid < M) es::block_store<float, 16>(tail.y + size_t(lid) * ROWS + r16 * 16, fold(lid), al);
            return;
        }
        es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
        const float* wp = tail.w + size_t(r16) * 64;
        es::simd<float, 16> w0 = es::gather<float, 16>(wp, o4);
        es::simd<float, 16> w1 = es::gather<float, 16>(wp, o4 + 4u);
        es::simd<float, 16> w2 = es::gather<float, 16>(wp, o4 + 8u);
        es::simd<float, 16> w3 = es::gather<float, 16>(wp, o4 + 12u);
        // Opaque rounding barrier between the scaled conv and the residual add. The launcher only accepts a finite
        // positive scale, so zmask is always 0 and the XOR is the identity.
        const uint32_t zmask = static_cast<uint32_t>(tail.scale < -1e30f);
        for (int tk = lid; tk < M; tk += NG) {
            es::simd<float, 16> value = fold(tk);
            const uint8_t* row = tail.wide_rows + size_t(tk) * 16;
            const int slot = row_int(row, 0), par = row_int(row, 8);
            const size_t base = (size_t(par) * tail.wide_slots + slot) * tail.wide_st_slot + tail.wide_st_app;
            const float* si = tail.wide_states + base + (tail.wide_st_off + r16 * 16) * 3;
            const int out_par = 1 - par;
            const size_t out_base = (size_t(out_par) * tail.wide_slots + slot) * tail.wide_st_slot + tail.wide_st_app;
            float* so = tail.wide_states + out_base + (tail.wide_st_off + r16 * 16) * 3;
            es::simd<float, 16> a0 = es::gather<float, 16>(si, o3);
            es::simd<float, 16> a1 = es::gather<float, 16>(si, o3 + 4u);
            es::simd<float, 16> a2 = es::gather<float, 16>(si, o3 + 8u);
            es::simd<float, 16> sum = mac16(es::simd<float, 16>(0.0f), a0, w0);
            sum = mac16(sum, a1, w1);
            sum = mac16(sum, a2, w2);
            sum = mac16(sum, value, w3);
            es::simd<float, 16> conv = (value + sum) * tail.scale;
            const size_t off = size_t(tk) * ROWS + r16 * 16;
            if (tail.y) es::block_store<float, 16>(tail.y + off, conv);
            if (tail.out) {
                es::simd<uint32_t, 16> bits = es::simd<uint32_t, 16>(conv.template bit_cast_view<uint32_t>()) ^ zmask;
                es::simd<float, 16> rounded = bits.template bit_cast_view<float>();
                es::simd<float, 16> residual = es::block_load<float, 16>(tail.residual + off, al);
                es::block_store<float, 16>(tail.out + off, residual + rounded);
            }
            es::scatter<float, 16>(so, o3, a1);
            es::scatter<float, 16>(so, o3 + 4u, a2);
            es::scatter<float, 16>(so, o3 + 8u, value);
        }
    }
};

// The single-tile verify kernel only writes the projection. Wider launches fuse the independent slots' state MACs.
inline bool wo_esimd_supported(const ProjectionList& jobs, int m, const ProjectionTail& tail) {
    if (jobs.n != 1 || m < 2 || m > 32) return false;
    const auto& j = jobs.jobs[0];
    if (j.type != GGML_Q8_0 || j.rows != wo_esimd_detail::ROWS || !j.compact || !j.parts ||
        !aligned16(j.compact) || !aligned16(j.parts)) return false;
    if (m <= 8) return !tail.wide_rows && !tail.w && j.y && aligned16(j.y);
#ifdef INK_NO_FMA
    return false;
#else
    return tail.wide_rows && tail.w && tail.wide_states && (tail.y || tail.out) &&
           (!tail.out || tail.residual) && aligned16(tail.y) && aligned16(tail.out) && aligned16(tail.residual) &&
           std::isfinite(tail.scale) && tail.scale > 0.0f;
#endif
}

inline void compact_wide_wo_esimd(sycl::queue& q, const ProjectionList& jobs, int m, ProjectionTail tail,
                                  int first_row_block = 0, int row_blocks = wo_esimd_detail::NRB) {
    using namespace wo_esimd_detail;
    if (!wo_esimd_supported(jobs, m, tail)) throw std::invalid_argument("Inkling WO ESIMD job");
    if (first_row_block < 0 || first_row_block >= NRB || row_blocks < 1 || row_blocks > NRB - first_row_block)
        throw std::invalid_argument("Inkling WO ESIMD row blocks");
    const auto& j = jobs.jobs[0];
    if (m <= 8) tail.y = j.y;
    auto run = [&]<int NT>() {
        // first_row_block/row_blocks exist for the bounded one-work-group canary. Production uses all 144 blocks.
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(row_blocks) * NG, NG),
                                 WideWOESIMDK<NT>{j.compact, j.parts, tail, m, first_row_block}));
    };
    if (m <= 8) run.template operator()<1>();
    else if (m <= 16) run.template operator()<2>();
    else run.template operator()<4>();
}

template<int NG, int NT, int TS>
struct WideDenseESIMDK {
    static_assert((NG == 9 || NG == 12) && ((NT == 1 && TS == 1) || (NT == 2 && (TS == 1 || TS == 2))),
                  "wide dense schedule");
    static constexpr int NTT = NT * TS, MP = 8 * NTT;
    RowsJobs jobs;
    int M, r0;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    template<uint32_t Type>
    void segment(const RowsJob& j, int r16, int gi, int tb, int ntl) const {
        using namespace wo_esimd_detail;
        using bf = sycl::ext::oneapi::bfloat16;
        constexpr auto al = es::properties{es::alignment<16>};
        constexpr size_t UNIT = Type == GGML_Q8_0 ? 4352u : 8192u;
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(j.w) + size_t(r16 * NG + gi) * UNIT;
        const uint16_t* pg = j.parts + size_t(gi) * 8 * 2 * MP * 16;
        constexpr size_t ps = size_t(NG * 256) * MP;
        es::simd<float, NT * 128> g = 0.0f;
        es::simd<float, 128> zero = 0.0f;
        es::simd<uint32_t, 64> scale_words = 0u;
        if constexpr (Type == GGML_Q8_0)
            scale_words = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(wp + 4096), al);
        auto scale_halves = scale_words.template bit_cast_view<uint16_t>();
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<bf, 256> b0, b1;
            if constexpr (Type == GGML_Q8_0) {
                es::simd<uint32_t, 128> wc = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(wp + 512 * j), al);
                b0 = q8_pairs<0>(wc); b1 = q8_pairs<1>(wc);
            } else {
                es::simd<uint32_t, 128> w0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(wp + 1024 * j), al);
                es::simd<uint32_t, 128> w1 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(wp + 1024 * j + 512), al);
                b0 = w0.template bit_cast_view<bf>(); b1 = w1.template bit_cast_view<bf>();
            }
            es::simd<float, 16> d = 1.0f;
            if constexpr (Type == GGML_Q8_0) {
                es::simd<uint16_t, 16> s16 = scale_halves.template select<16, 2>(32 * (j / 2) + (j & 1));
                d = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
            }
#pragma unroll
            for (int m = 0; m < NT; ++m) if (tb + m < ntl) {
                const uint16_t* pa = pg + pe_tile(MP, j, 0, tb + m);
                const uint16_t* pb = pg + pe_tile(MP, j, 1, tb + m);
                es::simd<uint16_t, 128> x0 = es::block_load<uint16_t, 128>(pa, al);
                es::simd<uint16_t, 128> x1 = es::block_load<uint16_t, 128>(pa + ps, al);
                es::simd<uint16_t, 128> x2 = es::block_load<uint16_t, 128>(pa + 2 * ps, al);
                es::simd<uint16_t, 128> y0 = es::block_load<uint16_t, 128>(pb, al);
                es::simd<uint16_t, 128> y1 = es::block_load<uint16_t, 128>(pb + ps, al);
                es::simd<uint16_t, 128> y2 = es::block_load<uint16_t, 128>(pb + 2 * ps, al);
                es::simd<float, 128> c = ex::dpas<8, 8, float, float>(zero, b0, es::simd<bf, 128>(x0.template bit_cast_view<bf>()));
                c = ex::dpas<8, 8, float, float>(c, b0, es::simd<bf, 128>(x1.template bit_cast_view<bf>()));
                c = ex::dpas<8, 8, float, float>(c, b0, es::simd<bf, 128>(x2.template bit_cast_view<bf>()));
                c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y0.template bit_cast_view<bf>()));
                c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y1.template bit_cast_view<bf>()));
                c = ex::dpas<8, 8, float, float>(c, b1, es::simd<bf, 128>(y2.template bit_cast_view<bf>()));
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    g.template select<16, 1>(128 * m + 16 * t) =
                        esx::fma(d, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                 es::simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
            }
        }
#pragma unroll
        for (int m = 0; m < NT; ++m) if (tb + m < ntl)
            es::slm_block_store<float, 128>((gi * NTT + tb + m) * 128 * sizeof(float), g.template select<128, 1>(128 * m));
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace wo_esimd_detail;
        es::slm_init<NG * NTT * 128 * sizeof(float)>();
        const int lid = int(it.get_local_id(0)), group = r0 + int(it.get_group(0));
        const int gi = lid % NG, ts = lid / NG, tb = ts * NT, ntl = (M + 7) / 8;
        RowsJob j = jobs.j[0];
        int begin = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (group >= jobs.j[i - 1].end) { begin = jobs.j[i - 1].end; j = jobs.j[i]; }
        const int r16 = group - begin;
        if (tb < ntl) {
            if (j.type == GGML_Q8_0) segment<GGML_Q8_0>(j, r16, gi, tb, ntl);
            else segment<GGML_BF16>(j, r16, gi, tb, ntl);
        }
        es::barrier();
        for (int tt = lid; tt < ntl; tt += TS * NG) {
            es::simd<float, 128> total = 0.0f;
            for (int q = 0; q < NG; ++q)
                total = total + es::slm_block_load<float, 128>((q * NTT + tt) * 128 * sizeof(float));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int token = 8 * tt + t;
                if (token < M) {
                    float* y = j.out + size_t(token) * j.rows + r16 * 16;
                    const int rem = j.rows - r16 * 16;
                    const es::simd<float, 16> v = total.template select<16, 1>(16 * t);
                    // Full 16-lane block only when the row stays 16-byte aligned; otherwise store exactly rem lanes.
                    if (rem >= 16 && (j.rows & 3) == 0)
                        es::block_store<float, 16>(y, v);
                    else
                        es::scatter<float, 16>(y, es::simd<uint32_t, 16>(0u, uint32_t(sizeof(float))), v,
                                               es::simd<int, 16>(0, 1) < rem);
                }
            }
        }
    }
};

inline bool compact_dense_esimd_supported(const ProjectionList& jobs) {
    if (jobs.n < 1 || jobs.n > 8) return false;
    for (int i = 0; i < jobs.n; ++i) {
        const auto& j = jobs.jobs[i];
        if (j.rows <= 0 || !j.parts || !j.y || (j.type != GGML_Q8_0 && j.type != GGML_BF16) ||
            (j.type == GGML_Q8_0 && !j.compact) || (j.type == GGML_BF16 && !j.weight)) return false;
        if (!aligned16(j.parts) || !aligned16(j.y) || !aligned16(j.type == GGML_Q8_0 ? static_cast<const void*>(j.compact)
                                                                                     : static_cast<const void*>(j.weight)))
            return false;
    }
    return true;
}

inline void compact_wide_dense_esimd(sycl::queue& q, const ProjectionList& jobs, int m, int cols,
                                     int first_row_block = 0, int row_blocks = 0) {
    if (m < 2 || m > 32 || (cols != 2304 && cols != 3072) || !compact_dense_esimd_supported(jobs))
        throw std::invalid_argument("Inkling dense ESIMD job");
    int end = 0;
    for (int i = 0; i < jobs.n; ++i) {
        const size_t ntiles = size_t(1) + size_t(jobs.jobs[i].rows - 1) / 16u;
        if (ntiles > size_t(std::numeric_limits<int>::max() - end))
            throw std::invalid_argument("Inkling dense ESIMD tile overflow");
        end += int(ntiles);
    }
    if (row_blocks == 0) row_blocks = end;
    if (first_row_block < 0 || first_row_block >= end || row_blocks < 1 || row_blocks > end - first_row_block)
        throw std::invalid_argument("Inkling dense ESIMD row blocks");
    auto run = [&]<int NG, int NT, int TS>() {
        const size_t wg = size_t(NG) * TS;
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(row_blocks) * wg, wg),
                                 WideDenseESIMDK<NG, NT, TS>{ [&] {
                                     RowsJobs js{}; int e = 0;
                                     for (int i = 0; i < 8; ++i) {
                                         if (i >= jobs.n) { js.j[i].end = e; continue; }
                                         const auto& j = jobs.jobs[i];
                                         e += (j.rows + 15) / 16;
                                         js.j[i] = {j.type == GGML_Q8_0 ? j.compact : reinterpret_cast<const uint32_t*>(j.weight),
                                                    j.x, j.y, e, j.rows, j.type, j.parts};
                                     }
                                     return js;
                                 }(), m, first_row_block}));
    };
    if (cols == 2304) {
        if (m <= 8) run.template operator()<9, 1, 1>();
        else if (m <= 16) run.template operator()<9, 2, 1>();
        else run.template operator()<9, 2, 2>();
    } else {
        if (m <= 8) run.template operator()<12, 1, 1>();
        else if (m <= 16) run.template operator()<12, 2, 1>();
        else run.template operator()<12, 2, 2>();
    }
}

// Jobs share the input width cols (2304: 9 segments, 3072: 12; also 4096, 6912, 9216 for the DFlash-2 drafter). x of
// each job is [m][cols] (1 <= m <= 8); y is [m][rows].
inline bool compact_rows_width(int cols) {
    return cols==2304 || cols==3072 || cols==4096 || cols==6912 || cols==9216;
}
// parts: every job's input is pre-split (see CompactProjectionRows PARTS) in its ProjectionJob::parts.
inline void compact_rows(sycl::queue &q,const ProjectionList &jobs,int m,int cols,bool parts=false){
    if(m<1||m>8||!compact_rows_width(cols)||jobs.n<1||jobs.n>8) throw std::invalid_argument("Inkling compact check rows");
    RowsJobs js{};int end=0;
    for(int i=0;i<8;++i){
        if(i>=jobs.n) { js.j[i].end=end;continue; }
        const auto &j=jobs.jobs[i];
        if(j.rows<1 || (j.type!=GGML_Q8_0 && j.type!=GGML_Q6_K && j.type!=GGML_BF16))
            throw std::invalid_argument("Inkling compact check job");
        end+=(j.rows+15)/16;
        const uint32_t *w=j.compact?j.compact:reinterpret_cast<const uint32_t*>(j.weight);
        if(!j.compact&&j.type!=GGML_BF16) throw std::invalid_argument("Inkling compact check operand");
        if(parts&&!j.parts) throw std::invalid_argument("Inkling compact check parts");
        js.j[i]={w,j.x,j.y,end,j.rows,j.type,parts?j.parts:nullptr};
    }
    auto run=[&]<int Segs,int RC,bool P=false>(){
        ::b70::prof_emit(q.submit([&](sycl::handler &h){
            sycl::local_accessor<float,1> p(Segs*RC*16,h);
            h.parallel_for(sycl::nd_range<1>(size_t(end)*Segs*16,Segs*16),CompactProjectionRows<Segs,RC,P>{{},js,m,p});
        }));
    };
    auto rc=[&]<int Segs>(){
        if(parts) {
            if(m<=2) run.template operator()<Segs,2,true>();
            else if(m<=4) run.template operator()<Segs,4,true>();
            else run.template operator()<Segs,8,true>();
        }
        else if(m<=2) run.template operator()<Segs,2>();
        else if(m<=4) run.template operator()<Segs,4>();
        else run.template operator()<Segs,8>();
    };
    switch(cols/256) {
    case 9: rc.template operator()<9>(); break;
    case 12: rc.template operator()<12>(); break;
    case 16: rc.template operator()<16>(); break;
    case 27: rc.template operator()<27>(); break;
    default: rc.template operator()<36>(); break;
    }
}
inline void compact_wide(sycl::queue &q,const ProjectionList &jobs,int m,int cols,const ProjectionTail& tail={}){
    if(m<=8||m>32||(cols!=2304&&cols!=3072)||jobs.n<1||jobs.n>8)
        throw std::invalid_argument("Inkling compact wide rows");
    RowsJobs js{};int end=0;
    for(int i=0;i<8;++i){
        if(i>=jobs.n) { js.j[i].end=end;continue; }
        const auto &j=jobs.jobs[i];
        const uint32_t *wptr = j.compact ? j.compact : reinterpret_cast<const uint32_t*>(j.weight);
        if(j.rows<1||!j.parts||!j.y||!wptr||(j.type!=GGML_Q8_0&&j.type!=GGML_Q6_K&&j.type!=GGML_BF16)||
           (!j.compact&&j.type!=GGML_BF16)) throw std::invalid_argument("Inkling compact wide job");
        const size_t ntiles = size_t(1) + size_t(j.rows - 1) / 16u;
        if(ntiles > size_t(std::numeric_limits<int>::max() - end))
            throw std::invalid_argument("Inkling compact wide tile overflow");
        end += int(ntiles);
        js.j[i]={wptr,j.x,j.y,end,j.rows,j.type,j.parts};
    }
    auto run=[&]<int Segs,int NG,int TS>(){
        constexpr size_t wg=size_t(Segs)*TS*16;
        ::b70::prof_emit(q.submit([&](sycl::handler &h){
            sycl::local_accessor<float,1> p(Segs*8*NG*TS*16,h);
            h.parallel_for(sycl::nd_range<1>(size_t(end)*wg,wg),CompactProjectionWide<Segs,NG,TS>{{},js,m,p,tail});
        }));
    };
    auto width=[&]<int Segs>(){
        if(m<=16) run.template operator()<Segs,2,1>();
        else if(cols==3072) run.template operator()<Segs,4,1>();
        else run.template operator()<Segs,2,2>();
    };
    if(cols==2304) width.template operator()<9>(); else width.template operator()<12>();
}
} // namespace dense_detail

inline size_t projection_part_cells(int m, int cols) {
    return size_t((m+7)/8)*8*cols*3;
}
// One size for the wide engine's proj_parts scratch, covering every live width 1..max_batch: the incumbent
// token-tile-major layout (three dense input planes; one attention-output plane), the three-input PE dense split and
// the one-input PE WO split. Allocation and the PE split bounds checks both use it.
inline size_t proj_parts_elems(int max_batch, int dense_cols, int wo_cols) {
    if (max_batch < 1 || dense_cols < 1 || wo_cols < 1) throw std::invalid_argument("Inkling projection parts size");
    size_t n = std::max(3 * projection_part_cells(max_batch, dense_cols), projection_part_cells(max_batch, wo_cols));
    if (max_batch > 8) {
        const int m = std::min(max_batch, 32);
        n = std::max(n, std::max(3 * dense_detail::pe_part_cells(m, dense_cols), dense_detail::pe_part_cells(m, wo_cols)));
    }
    return n;
}
// Check the whole request before splitting: only the ESIMD kernels consume the PE layout.
inline bool pe_projection_supported(const ProjectionList& list, int m, int cols, const ProjectionTail& tail = {}) {
    if (m < 2 || m > 32 || (cols != 2304 && cols != 3072) || list.n < 1 || list.n > 8) return false;
    if (tail.wide_rows) return cols == 3072 && dense_detail::wo_esimd_supported(list, m, tail);
    return dense_detail::compact_dense_esimd_supported(list);
}

inline void split_projection_input(sycl::queue &q, const float *x, uint16_t *parts, int m, int cols) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(projection_part_cells(m,cols)/3,128),
                                       dense_detail::ProjectionSplit{{},x,parts,cols,m}));
}
// The three inputs x[0..2] to parts + j * stride in one launch.
inline void split_projection_inputs(sycl::queue &q, const float *const (&x)[3], uint16_t *parts, size_t stride, int m,
                                    int cols) {
    const size_t per = projection_part_cells(m,cols)/3;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(3*per,128),
                                       dense_detail::ProjectionSplitInputs{{},x[0],x[1],x[2],parts,stride,per,cols,m}));
}

// For M>=8 call split_projection_input once per distinct x before launch.
// For M=1 the input projections use the fused normalization's split planes.
// split_checks: checks of 2..8 rows read every job's parts (split_projection_input done) instead of splitting x inside.
inline void project_attention_impl(sycl::queue &q, const ProjectionList &list, int m, int cols,
                                   ProjectionTail tail, bool split_checks, bool pe_layout) {
    if (list.n < 0 || list.n > 8) throw std::invalid_argument("Inkling projection list");
    // PE parts are part-major; no other kernel reads them. Reject the request before any submission.
    if (pe_layout) {
        if (!pe_projection_supported(list, m, cols, tail)) throw std::invalid_argument("Inkling PE projection request");
        if (cols == 3072 && dense_detail::wo_esimd_supported(list, m, tail))
            dense_detail::compact_wide_wo_esimd(q, list, m, tail);
        else
            dense_detail::compact_wide_dense_esimd(q, list, m, cols);
        return;
    }
    ProjectionList decode{}, compact{}, checks{}, wide{}, xmx{};
    int tiles=0, compact_tiles=0;
    for (int i=0; i<list.n; ++i) {
        const auto &job=list.jobs[i];
        if (m>8 && m<=32 && (cols==2304 || cols==3072) && (job.compact || job.type==GGML_BF16)) {
            wide.jobs[wide.n++]=job;
        } else if (m>1 && m<=8 && (cols==2304 || cols==3072) && (job.compact || job.type==GGML_BF16)) {
            checks.jobs[checks.n++]=job;
        } else if (m==1 && cols==3072 && job.type==GGML_Q8_0) {
            ProjectionList o{}; o.jobs[0]=job; o.n=1;
            if (job.compact) {
                o.jobs[0].weight=reinterpret_cast<const uint8_t*>(job.compact);
                dense_detail::compact_decode<12,false,6>(q,o,(job.rows+15)/16,tail);
            } else dense_detail::decode_projections<12,false>(q,o,(job.rows+15)/16);
        } else if (!dense_detail::xmx_type(job.type) || (m>1 && m<8)) {
            dense(q,job.type,job.weight,job.rows,cols,job.x,m,job.y);
        } else if (m>=8 && job.expanded && dense_detail::group_projections_enabled() &&
                   (job.type==GGML_Q8_0 || job.type==GGML_Q6_K) && job.rows<=1536) {
            xmx.jobs[xmx.n++]=job;   // launched below, grouped by (input parts, type) for TP/smaller projections (rows<=1536)
        } else if (m>=8 && job.expanded) {
            auto run=[&]<bool Q6>() {
                if (m>=512) dense_detail::tiled_prefill<Q6>(q,job.expanded,job,m,cols);
                else dense_detail::expanded_prefill<Q6>(q,job.expanded,job,m,cols);
            };
            if (job.type==GGML_Q8_0) run.template operator()<false>();
            else run.template operator()<true>();
        } else if (m==1 && cols != 2304) {
            dense(q,job.type,job.weight,job.rows,cols,job.x,m,job.y);
        } else if (m==1) {
            if (job.compact || job.type==GGML_BF16) {
                auto &j=compact.jobs[compact.n++];
                j=job;
                if (job.compact) j.weight=reinterpret_cast<const uint8_t*>(job.compact);
                compact_tiles+=(job.rows+15)/16;
            } else {
                decode.jobs[decode.n++]=job;
                tiles+=(job.rows+15)/16;
            }
        } else {
            auto run=[&]<uint32_t T>() {
                if (job.rows%32==0) dense_detail::prefill_projection<T,2>(q,job,m,cols);
                else dense_detail::prefill_projection<T,1>(q,job,m,cols);
            };
            if (job.type==GGML_Q8_0) run.template operator()<GGML_Q8_0>();
            else if (job.type==GGML_Q6_K) run.template operator()<GGML_Q6_K>();
            else run.template operator()<GGML_BF16>();
        }
    }
    // Expanded prompt projections sharing input parts and type: one launch per group of up to four (attn_q,
    // attn_gate, ... on plane 0). A lone job keeps its single-job launch.
    bool done[8]{};
    for (int i=0; i<xmx.n; ++i) {
        if (done[i]) continue;
        const auto &a=xmx.jobs[i];
        dense_detail::ProjectionGroup g{};
        for (int k=i; k<xmx.n && g.n<dense_detail::ProjectionGroup::max_jobs; ++k) {
            const auto &b=xmx.jobs[k];
            if (done[k] || b.parts!=a.parts || b.type!=a.type) continue;
            done[k]=true;
            g.w[g.n]=b.expanded; g.y[g.n]=b.y; g.rows[g.n]=b.rows; g.blocks[g.n]=(b.rows+63)/64;
            g.total+=g.blocks[g.n++];
        }
        auto run=[&]<bool Q6>() {
            if (g.n==1) {
                if (m>=512) dense_detail::tiled_prefill<Q6>(q,a.expanded,a,m,cols);
                else dense_detail::expanded_prefill<Q6>(q,a.expanded,a,m,cols);
            } else if (m>=512) dense_detail::tiled_prefill_group<Q6>(q,g,a.parts,m,cols);
            else dense_detail::expanded_prefill_group<Q6>(q,g,a.parts,m,cols);
        };
        if (a.type==GGML_Q8_0) run.template operator()<false>();
        else run.template operator()<true>();
    }
    if (wide.n) dense_detail::compact_wide(q, wide, m, cols, tail);
    if (checks.n) dense_detail::compact_rows(q,checks,m,cols,split_checks);
    if (compact.n) dense_detail::grouped_input_decode(q,compact,compact_tiles);
    if (decode.n) {
        if (cols!=2304) throw std::invalid_argument("Inkling grouped decode projection width");
        dense_detail::decode_projections<9,true>(q,decode,tiles);
    }
}

inline void project_attention(sycl::queue &q, const ProjectionList &list, int m, int cols,
                              ProjectionTail tail = {}, bool split_checks = false) {
    project_attention_impl(q, list, m, cols, tail, split_checks, false);
}
// Entry for callers that produced PE parts with dense_detail::split_projection_pe. Existing callers keep their
// token-tile-major ProjectionSplit layout and the original dispatch above.
inline void project_attention_pe(sycl::queue &q, const ProjectionList &list, int m, int cols,
                                 ProjectionTail tail = {}, bool split_checks = false) {
    project_attention_impl(q, list, m, cols, tail, split_checks, true);
}

// Look up token embeddings directly in the original Q8_0 rows.
inline void embedding_q8(sycl::queue &q, const uint8_t *raw, const int32_t *ids, int M, int cols, float *y) {
    if (!raw || !ids || !y || M <= 0 || cols <= 0 || cols % 32) throw std::invalid_argument("Inkling embedding");
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M)*cols,16),dense_detail::Embed{{},raw,ids,y,cols}));
}
} // namespace b70::inkling_ops
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
// A vocabulary row is a sequence of 256-weight tiles. Store each tile in seven
// planes of eight words: four low-nibble planes, two high-bit planes, and the
// original half d / signed scale pair. Lane c reads chunk c mod 8. There is no
// intermediate quantization and the Win #62 sequence of rounded operations
// is the same as the raw Q6 head.
namespace b70::inkling_ops {
inline size_t head_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % 256) throw std::invalid_argument("Q6 vocabulary shape");
    return size_t(rows) * (cols/32) * 7 * sizeof(uint32_t);
}
inline void pack_head(int rows, int cols, const uint8_t *src, uint32_t *dst) {
    (void)head_bytes(rows,cols);
    if (!src || !dst) throw std::invalid_argument("Q6 vocabulary data");
    const size_t blocks = size_t(rows) * (cols/256);
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *w = src + b*210;
        uint32_t *tile = dst + b*56;
        for (int c = 0; c < 8; ++c) {
            uint32_t lo[4]{}, hi[2]{};
            for (int i = 0; i < 32; ++i) {
                const uint32_t bits = static_cast<uint32_t>(dense_detail::q6_code(w,c*32+i) + 32);
                lo[i/8] |= (bits & 15) << (4*(i%8));
                hi[i/16] |= (bits >> 4) << (2*(i%16));
            }
            for (int p = 0; p < 4; ++p) tile[p*8+c] = lo[p];
            for (int p = 0; p < 2; ++p) tile[(p+4)*8+c] = hi[p];
            tile[48+c] = uint32_t(w[208]) | (uint32_t(w[209]) << 8) |
                         (uint32_t(w[192+2*c]) << 16) | (uint32_t(w[193+2*c]) << 24);
        }
    }
}

namespace dense_detail {
template <int MT> struct PackedHead : KernelProperties {
    const uint32_t *weights;
    const float *x;
    float *out;
    int cols, rows, M;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row_groups = (rows + 7)/8;
        const int row = (it.get_group_linear_id() % row_groups) * 8 + sg.get_group_linear_id();
        if (row >= rows) return;
        const int token0 = it.get_group_linear_id()/row_groups * MT;
        const uint32_t *base = weights + size_t(row) * (cols/32) * 7;
        float sum[MT]{};
        for (int c = lane; c < cols/32; c += 16) {
            const uint32_t *tile = base + (c/8)*56 + c%8;
            const uint32_t hdr = tile[48];
            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr)));
            float part[MT]{};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float ds = d * static_cast<int8_t>(hdr >> (16+8*half));
                const uint32_t hi = tile[(4+half)*8];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = tile[(2*half+j)*8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int code = ((lo >> (k*4)) & 15) | (((hi >> (j*16+k*2)) & 3) << 4);
                        const float w = ds * (code-32);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const int token = sycl::min(token0+m,M-1);
                            part[m] = sycl::fma(w,x[size_t(token)*cols+c*32+half*16+j*8+k],part[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) sum[m] += part[m];
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            for (int delta = 8; delta; delta /= 2) sum[m] += sycl::permute_group_by_xor(sg,sum[m],delta);
            if (!lane && token0+m<M) out[size_t(token0+m)*rows+row] = sum[m];
        }
    }
};

// 2..8 tokens (MT exactly, no padded tokens) through R consecutive vocabulary rows per sub-group: each x element is
// loaded once for the R rows (the input reads, not the weights, bound the multi-token head). Per (row, token) the
// arithmetic is PackedHead<1>'s: the 32-element FMA chain of each column block in (half, j, k) order, the block sums
// added in the lane's column order, then the 8 / 4 / 2 / 1 butterfly. So each row is bit-identical to a one-token head.
// XL: x in the lane layout of HeadLanes (element e of the lane's column block in pass i of token m at
// ((m * passes + i) * 32 + e) * 16 + lane), so each load of the sub-group is one 64-byte line. The same values.
template <int MT, int R, bool XL = false> struct PackedHeadRows : KernelProperties {
    const uint32_t *weights;
    const float *x;
    float *out;
    int cols, rows;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        // Row indices in size_t through the clamp and the store guard (no signed overflow at rows near INT_MAX).
        const size_t row0 = (size_t(it.get_group_linear_id()) * 8 + size_t(sg.get_group_linear_id())) * size_t(R);
        const size_t nrows = size_t(rows);
        if (row0 >= nrows) return;
        const size_t row_words = size_t(cols/32) * 7;
        const int passes = (cols/32 + 15) / 16;
        float sum[R][MT]{};
        for (int c = lane, pass = 0; c < cols/32; c += 16, ++pass) {
            float part[R][MT]{};
            uint32_t hdr[R], lo[R][4], hi[R][2];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t row = sycl::min(row0 + size_t(r), nrows - 1);
                const uint32_t *tile = weights + row * row_words + (c/8)*56 + c%8;
                hdr[r] = tile[48];
                #pragma unroll
                for (int i = 0; i < 4; ++i) lo[r][i] = tile[i*8];
                hi[r][0] = tile[4*8]; hi[r][1] = tile[5*8];
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float ds[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr[r])));
                    ds[r] = d * static_cast<int8_t>(hdr[r] >> (16+8*half));
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int k4 = 0; k4 < 8; k4 += 4) {
                        // Each lane's 4 consecutive x of a row in one 16-byte load (the scalar loads hit 16 lines each).
                        sycl::vec<float,4> xq[MT];
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if constexpr (XL) {
                                const float *xl = x + (size_t(m*passes + pass)*32 + half*16 + j*8 + k4)*16 + lane;
                                #pragma unroll
                                for (int kk = 0; kk < 4; ++kk) xq[m][kk] = xl[kk*16];
                            } else {
                                const float *xp = x + size_t(m)*cols + c*32 + half*16 + j*8 + k4;
                                #pragma unroll
                                for (int kk = 0; kk < 4; ++kk) xq[m][kk] = xp[kk];
                            }
                        }
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const int k = k4 + kk;
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const int code = ((lo[r][2*half+j] >> (k*4)) & 15) | (((hi[r][half] >> (j*16+k*2)) & 3) << 4);
                                const float w = ds[r] * (code-32);
                                #pragma unroll
                                for (int m = 0; m < MT; ++m) part[r][m] = sycl::fma(w,xq[m][kk],part[r][m]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int m = 0; m < MT; ++m) sum[r][m] += part[r][m];
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                float s = sum[r][m];
                for (int delta = 8; delta; delta /= 2) s += sycl::permute_group_by_xor(sg,s,delta);
                if (!lane && row0 + size_t(r) < nrows) out[size_t(m)*nrows+row0+size_t(r)] = s;
            }
    }
};

// x [M][cols] -> the PackedHeadRows<.., XL> lane layout (column blocks past cols / 32 zero).
struct HeadLanes : KernelProperties {
    const float *x;
    float *xl;
    int cols, M;
    void operator()(sycl::nd_item<1> it) const {
        const int passes = (cols/32 + 15) / 16;
        const size_t o = it.get_global_linear_id();
        if (o >= size_t(M) * passes * 512) return;
        const int lane = int(o % 16), e = int(o / 16 % 32), pass = int(o / 512 % passes), m = int(o / (size_t(passes) * 512));
        const int c = pass * 16 + lane;
        xl[o] = c < cols/32 ? x[size_t(m)*cols + c*32 + e] : 0.0f;
    }
};

// Sixteen tokens per lane tile, two rows per sub-group. The bit-reversed chunk order and explicit carry tree replay
// PackedHead's XOR reduction without a final cross-lane reduction; two tiles share each decoded weight in one launch.
constexpr int head_br4(int x) { return ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3); }
template <bool TWO> struct HeadTiles16 : KernelProperties {
    const float* x;
    float* tiles;
    int cols, M;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const int lane = int(i & 15), col = int((i >> 4) % static_cast<size_t>(cols));
        const int tile = int(i >> 4) / cols, token = tile * 16 + lane;
        if constexpr (TWO) {
            tiles[i] = token < M ? x[static_cast<size_t>(token) * cols + col] : 0.0f;
        } else if (tile == 0) {
            tiles[i] = token < M ? x[static_cast<size_t>(token) * cols + col] : 0.0f;
        }
    }
};
template <bool TWO> struct PackedHeadWide : KernelProperties {
    static constexpr int R = 2;
    const uint32_t* weights;
    const float* x;
    float* out;
    int cols, rows, M;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row0 = (static_cast<int>(it.get_group_linear_id()) * 8 + static_cast<int>(sg.get_group_linear_id())) * R;
        if (row0 >= rows) return;
        const size_t row_words = static_cast<size_t>(cols / 32) * 7;
        const uint32_t* rp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) rp[r] = weights + static_cast<size_t>(sycl::min(row0 + r, rows - 1)) * row_words;
        float st[TWO ? 2 : 1][R][4]{}, res[TWO ? 2 : 1][R]{};
        const int nc = cols / 32;
#pragma unroll 1
        for (int vi = 0; vi < 16; ++vi) {
            const int v = head_br4(vi);
            float acc[TWO ? 2 : 1][R]{};
            for (int c = v; c < nc; c += 16) {
                float lo[R], hi[R], part[TWO ? 2 : 1][R]{};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t* tile = rp[r] + (c / 8) * 56 + c % 8;
                    const uint32_t hdr = tile[48];
                    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr)));
                    const float ds0 = d * static_cast<int8_t>(hdr >> 16), ds1 = d * static_cast<int8_t>(hdr >> 24);
                    uint32_t lw[4], hw[2];
#pragma unroll
                    for (int j = 0; j < 4; ++j) lw[j] = tile[j * 8];
                    hw[0] = tile[32]; hw[1] = tile[40];
                    const int q0 = int(((lw[lane / 8] >> (4 * (lane & 7))) & 15u) |
                                       (((hw[0] >> (2 * lane)) & 3u) << 4));
                    const int q1 = int(((lw[2 + lane / 8] >> (4 * (lane & 7))) & 15u) |
                                       (((hw[1] >> (2 * lane)) & 3u) << 4));
                    lo[r] = ds0 * (q0 - 32);
                    hi[r] = ds1 * (q1 - 32);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float* base = x + static_cast<size_t>(32 * c + 8 * q) * 16;
                    auto read8 = [&](const float* p) -> sycl::vec<float, 8> {
#ifdef __SYCL_DEVICE_ONLY__
                        const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::yes>(
                            reinterpret_cast<const uint32_t*>(p));
                        return sycl::bit_cast<sycl::vec<float, 8>>(__spirv_SubgroupBlockReadINTEL<b70nv_uint8>(mp.get_decorated()));
#else
                        sycl::vec<float, 8> v;
#pragma unroll
                        for (int k = 0; k < 8; ++k) v[k] = p[k * 16 + lane];
                        return v;
#endif
                    };
                    const sycl::vec<float, 8> a0 = read8(base);
                    sycl::vec<float, 8> a1;
                    if constexpr (TWO) a1 = read8(base + static_cast<size_t>(cols) * 16);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int i = 8 * q + k, src = i & 15;
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float w = sycl::select_from_group(sg, i >= 16 ? hi[r] : lo[r], src);
                            part[0][r] = sycl::fma(w, a0[k], part[0][r]);
                            if constexpr (TWO) part[1][r] = sycl::fma(w, a1[k], part[1][r]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < (TWO ? 2 : 1); ++t)
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[t][r] = acc[t][r] + part[t][r];
            }
#pragma unroll
            for (int t = 0; t < (TWO ? 2 : 1); ++t)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float value = acc[t][r];
                    int lev = 0;
                    for (int tt = vi; tt & 1; tt >>= 1) { value = st[t][r][lev] + value; ++lev; }
                    if (lev < 4) st[t][r][lev] = value;
                    else res[t][r] = value;
                }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) continue;
            if (lane < M) out[static_cast<size_t>(lane) * rows + row0 + r] = res[0][r];
            if constexpr (TWO) if (16 + lane < M) out[static_cast<size_t>(16 + lane) * rows + row0 + r] = res[1][r];
        }
    }
};

struct CapPart : KernelProperties {
    float *logits;
    int32_t *parts;
    int stride, vocab;
    float cap, inv;
    void operator()(sycl::nd_item<1> it) const {
        const size_t group = it.get_group_linear_id(), row = group/64;
        const int local = it.get_local_linear_id(), block = group%64;
        float best = -std::numeric_limits<float>::infinity();
        int index = vocab;
        for (int k = block*128+local; k < stride; k += 64*128) {
            const float v = cap>0 ? sycl::tanh(logits[row*stride+k]*inv)*cap : logits[row*stride+k];
            logits[row*stride+k] = v;
            if (k < vocab && !sycl::isnan(v) && (index == vocab || v > best)) { best = v; index = k; }
        }
        const float max = sycl::reduce_over_group(it.get_group(),best,sycl::maximum<float>());
        const int first = sycl::reduce_over_group(it.get_group(),(index < vocab && best == max) ? index : vocab,sycl::minimum<int>());
        if (!local) parts[group] = first;
    }
};
struct FoldIds : KernelProperties {
    const float *logits;
    const int32_t *parts;
    int32_t *ids;
    int stride, vocab;
    void operator()(sycl::nd_item<1> it) const {
        const int k = parts[it.get_global_linear_id()];
        const size_t row = it.get_group_linear_id();
        const float raw = (k >= 0 && k < vocab) ? logits[row * stride + k] : -std::numeric_limits<float>::infinity();
        const bool valid = (k >= 0 && k < vocab) && !sycl::isnan(raw);
        const float v = valid ? raw : -std::numeric_limits<float>::infinity();
        const float max = sycl::reduce_over_group(it.get_group(),v,sycl::maximum<float>());
        const int first = sycl::reduce_over_group(it.get_group(),(valid && v == max) ? k : vocab,sycl::minimum<int>());
        if (!it.get_local_linear_id()) ids[row] = first;
    }
};
} // namespace dense_detail

// xlane: head_lanes_cells(M, cols) floats of scratch (top of this header), or nullptr for the scratch-free path.
inline void output_q6(sycl::queue &q, const uint32_t *w, int rows, int cols, const float *x, int M, float *logits,
                      float *xlane = nullptr) {
    (void)head_bytes(rows,cols);
    if (!w || !x || !logits || M <= 0) throw std::invalid_argument("Q6 vocabulary projection");
    auto run = [&]<int MT>() {
        const size_t groups = (size_t(rows)+7)/8 * ((size_t(M)+MT-1)/MT);
        prof_emit(q.parallel_for(sycl::nd_range<1>(groups*128,128),dense_detail::PackedHead<MT>{{},w,x,logits,cols,rows,M}));
    };
    // Checks of 2..8 tokens: one pass over the weights, two vocabulary rows per sub-group; with xlane scratch
    // (head_lanes_cells(M, cols) floats) x is first laid out for line-sized sub-group loads.
    auto rows2 = [&]<int MT, int R = 2>() {
        const size_t groups = (size_t(rows)+8*R-1)/(8*R);
        if (xlane) {
            const size_t cells = head_lanes_cells(M, cols);
            prof_emit(q.parallel_for(sycl::nd_range<1>((cells+127)/128*128,128),dense_detail::HeadLanes{{},x,xlane,cols,M}));
            prof_emit(q.parallel_for(sycl::nd_range<1>(groups*128,128),
                                     dense_detail::PackedHeadRows<MT,R,true>{{},w,xlane,logits,cols,rows}));
        } else prof_emit(q.parallel_for(sycl::nd_range<1>(groups*128,128),
                                        dense_detail::PackedHeadRows<MT,R>{{},w,x,logits,cols,rows}));
    };
    switch (M) {
    case 1: run.template operator()<1>(); break;
    case 2: rows2.template operator()<2>(); break;
    case 3: rows2.template operator()<3>(); break;
    case 4: rows2.template operator()<4>(); break;
    case 5: rows2.template operator()<5>(); break;
    case 6: rows2.template operator()<6,3>(); break;
    case 7: rows2.template operator()<7,3>(); break;
    case 8: rows2.template operator()<8>(); break;
    default:
        if (M > 8 && M <= 32 && xlane) {
            const size_t groups = static_cast<size_t>(1 + (rows - 1) / 16);
            const size_t cells = head_lanes_cells(M, cols);   // 16-token tiles: cols x 16 per tile
            if (M > 16) {
                prof_emit(q.parallel_for(sycl::nd_range<1>((cells + 127) / 128 * 128, 128),
                                         dense_detail::HeadTiles16<true>{{}, x, xlane, cols, M}));
                prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 128, 128),
                                         dense_detail::PackedHeadWide<true>{{}, w, xlane, logits, cols, rows, M}));
            } else {
                prof_emit(q.parallel_for(sycl::nd_range<1>((cells + 127) / 128 * 128, 128),
                                         dense_detail::HeadTiles16<false>{{}, x, xlane, cols, M}));
                prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 128, 128),
                                         dense_detail::PackedHeadWide<false>{{}, w, xlane, logits, cols, rows, M}));
            }
        } else run.template operator()<4>();
        break;
    }
}
inline void softcap_argmax(sycl::queue &q, float *logits, int M, int stride, int vocab, float cap,
                                int32_t *ids, int32_t *parts) {
    if (!logits || !ids || !parts || M <= 0 || stride < vocab || vocab <= 0 || !std::isfinite(cap))
        throw std::invalid_argument("Inkling parallel softcap and argmax");
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M)*64*128,128),
                   dense_detail::CapPart{{},logits,parts,stride,vocab,cap,cap>0 ? 1.0f/cap : 0.0f}));
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M)*64,64),dense_detail::FoldIds{{},logits,parts,ids,stride,vocab}));
}
} // namespace b70::inkling_ops

namespace b70::inkling_ops {

// A subgroup owns one token. The probabilities used as mixture weights exclude the
// ranking bias. Both the per-lane comparison order and the lower-id tiebreak are
// significant (including when the first score in a lane is a NaN).
struct ExpertRoute {
    const float *logits, *bias;
    float scale;
    int32_t *ids;
    float *weights;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t t = it.get_group(0);
        float scores[8], probs[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = lane + u * 16;
            probs[u] = 1.f / (1.f + sycl::exp(-logits[t * 128 + e]));
            scores[u] = bias ? probs[u] + bias[e] : probs[u];
        }
        float sum = 0.f, my_weight = 0.f;
        int my_id = 0;
        uint8_t picked = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best = -std::numeric_limits<float>::infinity();
            int id = 128;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if ((picked >> u) & 1u) continue;
                const float s = sycl::isnan(scores[u]) ? -std::numeric_limits<float>::infinity() : scores[u];
                const bool take = (id == 128) || (s > best);
                id = take ? lane + 16 * u : id;
                best = take ? s : best;
            }
            const float max_score = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            const int winner = sycl::reduce_over_group(sg, (id < 128 && best == max_score) ? id : 128, sycl::minimum<int>());
            const int safe_winner = (winner >= 0 && winner < 128) ? winner : k;
            float p = probs[0];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if ((safe_winner >> 4) == u) p = probs[u];
                if (lane + u * 16 == safe_winner) picked |= uint8_t(1u << u);
            }
            const float weight = sycl::select_from_group(sg, p, safe_winner & 15);
            sum += weight;
            if (lane == k) { my_weight = weight; my_id = safe_winner; }
        }
        if (lane < 8) {
            ids[t * 8 + lane] = my_id;
            weights[t * 8 + lane] = (my_weight / (sum + 1e-20f)) * scale;
        }
    }
};
inline void route(sycl::queue &q, const float *logits, const float *bias, float scale,
                  int32_t *ids, float *weights, int M) {
    if (M < 1 || !logits || !ids || !weights) throw std::invalid_argument("Inkling router inputs");
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * 16, 16), ExpertRoute{logits, bias, scale, ids, weights}));
}

namespace expert_detail {
template <int T>
constexpr bool affine = T == GGML_Q4_K || T == GGML_Q5_K;
template <int T>
constexpr int block_bytes = T == GGML_Q4_K ? 144 : T == GGML_Q5_K ? 176 :
                            T == GGML_IQ4_XS ? 136 : T == GGML_Q5_0 ? 22 : 18;
template <int T>
constexpr int block_cols = affine<T> || T == GGML_IQ4_XS ? 256 : 32;

template <int T>
inline void block_params(const uint8_t *block, int sub, float &scale, float &offset) {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(rd_u16(block)));
    if constexpr (affine<T>) {
        uint8_t sc, mn;
        get_scale_min_k4(sub, block + 4, sc, mn);
        scale = d * float(sc);
        const float m = static_cast<float>(sycl::bit_cast<sycl::half>(rd_u16(block + 2))) * float(mn);
        offset = sycl::fma(scale, T == GGML_Q5_K ? 16.f : 8.f, -m);
    } else if constexpr (T == GGML_IQ4_XS) {
        const int ls = ((block[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15) |
                       (((rd_u16(block + 2) >> (2 * sub)) & 3) << 4);
        scale = d * float(ls - 32);
    } else {
        scale = d;
    }
}

template <int T>
inline float signed_code(const uint8_t *block, int sub, int k) {
    if constexpr (affine<T>) {
        constexpr int start = T == GGML_Q5_K ? 48 : 16;
        const uint8_t q = block[start + 32 * (sub >> 1) + k];
        const int lo = (q >> (4 * (sub & 1))) & 15;
        if constexpr (T == GGML_Q5_K) return float((lo | (((block[16 + k] >> sub) & 1) << 4)) - 16);
        else return float(lo - 8);
    } else if constexpr (T == GGML_Q5_0) {
        const int lo = (block[6 + (k & 15)] >> ((k >> 4) * 4)) & 15;
        const int hi = (block[2 + (k >> 3)] >> (k & 7)) & 1;
        return float((lo | (hi << 4)) - 16);
    } else {
        const uint8_t q = T == GGML_IQ4_XS ? block[8 + 16 * sub + (k & 15)] : block[2 + (k & 15)];
        return iq4nl_code((q >> ((k >> 4) * 4)) & 15);
    }
}

struct CompensatedSum {
    const float *X;
    float *sums;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t b = it.get_global_linear_id();
        if (b >= count) return;
        float s = 0.f, c = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float v = X[32 * b + i], t = s + v;
            c += sycl::fabs(s) >= sycl::fabs(v) ? (s - t) + v : (v - t) + s;
            s = t;
        }
        sums[b] = s + c;
    }
};

} // namespace expert_detail
} // namespace b70::inkling_ops

namespace b70::inkling_ops {
namespace expert_fast_detail {
inline bool supported(int type) {
    return type == GGML_Q4_K || type == GGML_Q5_K || type == GGML_IQ4_XS ||
           type == GGML_Q5_0 || type == GGML_IQ4_NL;
}
template <int F>
constexpr bool fifth_bit = F == GGML_Q5_K || F == GGML_Q5_0;

inline size_t unit_words(int type) {
    const bool high = type == GGML_Q5_K || type == GGML_Q5_0;
    const bool affine = type == GGML_Q5_K || type == GGML_Q4_K;
    return 16 * (5 + high + affine);
}

// Four interleaved nibble planes, optional fifth-bit plane, and the original FP32
// scale and affine correction. Each plane covers the same sixteen output rows.
template<int T>
inline void pack(const uint8_t *raw, int rows, int cols, uint32_t *dst) {
    using namespace expert_detail;
    const int nb = cols / 32;
    const size_t row_bytes = size_t(cols / block_cols<T>) * block_bytes<T>;
    constexpr int meta = 4 + fifth_bit<T>;
    for (int row = 0; row < rows; ++row) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t *src = raw + row * row_bytes + (b / (block_cols<T> / 32)) * block_bytes<T>;
            const int sub = b % (block_cols<T> / 32);
            uint32_t *p = dst + (size_t(row / 16) * nb + b) * unit_words(T) + row % 16;
            uint32_t high = 0;
            for (int plane = 0; plane < 4; ++plane) {
                uint32_t low = 0;
                for (int j = 0; j < 8; ++j) {
                    const int k = 8 * plane + j;
                    int nib;
                    if constexpr (affine<T>) {
                        const int start = fifth_bit<T> ? 48 : 16;
                        nib = src[start + 32 * (sub / 2) + k] >> (4 * (sub % 2));
                        if constexpr (fifth_bit<T>) high |= ((uint32_t(src[16 + k]) >> sub) & 1u) << k;
                    } else {
                        constexpr int start = T == GGML_Q5_0 ? 6 : T == GGML_IQ4_XS ? 8 : 2;
                        nib = src[start + sub * 16 + k % 16] >> (4 * (k / 16));
                    }
                    low |= uint32_t(nib & 15) << (4 * j);
                }
                p[plane * 16] = low;
            }
            if constexpr (T == GGML_Q5_0)
                high = uint32_t(rd_u16(src + 2)) | (uint32_t(rd_u16(src + 4)) << 16);
            if constexpr (fifth_bit<T>) p[4 * 16] = high;
            float scale, offset = 0.f;
            block_params<T>(src, sub, scale, offset);
            p[meta * 16] = std::bit_cast<uint32_t>(scale);
            if constexpr (affine<T>) p[(meta + 1) * 16] = std::bit_cast<uint32_t>(offset);
        }
    }
}

template<int T>
inline uint32_t bf16_pair(unsigned i) {
    auto bits = [](unsigned nib, unsigned high) {
        float v;
        if constexpr (T == GGML_IQ4_XS || T == GGML_IQ4_NL) v = iq4nl_code(int(nib));
        else if constexpr (T == GGML_Q4_K) v = float(int(nib) - 8);
        else v = float(int(nib | (high << 4)) - 16);
        return sycl::bit_cast<uint32_t>(v) >> 16;
    };
    return bits(i & 15, (i >> 8) & 1) | (bits((i >> 4) & 15, (i >> 9) & 1) << 16);
}

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
template <int R, bool Gate, int T>
struct TailProduct {
    const uint32_t *W;
    const float *input, *sums, *scales;
    const int32_t *ids, *ntiles, *tile_n, *tile_slot, *tile_exp;
    const uint16_t *parts;
    float *output;
    int rows, cols, segments;
    float beta, linear_beta;
    sycl::local_accessor<float, 1> partial;
    sycl::local_accessor<uint32_t, 1> lut;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int w = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int seg = w % segments, side = w / segments;
        const int task = it.get_group(0), row_tile = it.get_group(1);
        const int first = R == 1 ? 0 : (task & 1) * R;
        const int tile = R == 1 ? task : task / 2;
        int slots[R], expert;
        if constexpr (R == 1) {
            expert = ids[task]; slots[0] = task;
            if (expert < 0 || expert >= 128) return;
        } else {
            if (tile >= *ntiles || first >= tile_n[tile]) return;
            expert = tile_exp[tile];
#pragma unroll
            for (int r = 0; r < R; ++r) slots[r] = first + r < tile_n[tile] ? tile_slot[tile * 16 + first + r] : -1;
        }
        constexpr bool Affine = expert_detail::affine<T>;
        constexpr int meta = 4 + fifth_bit<T>;
        constexpr int words = (meta + 1 + Affine) * 16;
        constexpr unsigned entries = fifth_bit<T> ? 1024 : 256;
        for (unsigned i = it.get_local_linear_id(); i < entries; i += it.get_local_range(1))
            lut[i] = bf16_pair<T>(i);
        sycl::group_barrier(it.get_group());
        const int nb = cols / 32;
        const size_t wt_tile = (size_t(expert) * (Gate ? 2 : 1) + side) * (rows / 16) + row_tile;
        const uint32_t *weights = W + wt_tile * nb * words;
        using namespace nvfp4::detail;
        auto group = c_zero<R>();
        for (int b = seg * 8; b < sycl::min(seg * 8 + 8, nb); ++b) {
            const uint32_t *p = weights + size_t(b) * words + lane;
            auto acc = c_zero<R>();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                typename DV<R>::A a0{}, a1{}, a2{};
                if constexpr (R == 1) {
                    uint16_t v0, v1, v2;
                    split3(input[size_t(Gate ? task / 8 : task) * cols + b * 32 + h * 16 + lane], v0, v1, v2);
                    a0 = sycl::bit_cast<short>(v0); a1 = sycl::bit_cast<short>(v1); a2 = sycl::bit_cast<short>(v2);
                } else {
                    const uint16_t *pa = parts + ((size_t(tile) * (cols / 16) + 2 * b + h) * 3 * 16 + first) * 16;
                    a0 = sycl::bit_cast<b70nv_short8>(block_read8(pa, lane));
                    a1 = sycl::bit_cast<b70nv_short8>(block_read8(pa + 256, lane));
                    a2 = sycl::bit_cast<b70nv_short8>(block_read8(pa + 512, lane));
                }
#ifdef __SYCL_DEVICE_ONLY__
                b70nv_int8 B;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t pair = (p[(2 * h + j / 4) * 16] >> (8 * (j % 4))) & 255u;
                    const uint32_t high = fifth_bit<T> ? (p[4 * 16] >> (16 * h + 2 * j)) & 3u : 0u;
                    B[j] = sycl::bit_cast<int>(lut[pair | (high << 8)]);
                }
                acc = dpas<R>(a0, B, acc); acc = dpas<R>(a1, B, acc); acc = dpas<R>(a2, B, acc);
#else
                (void)a0; (void)a1; (void)a2;
#endif
            }
            const float scale = sycl::bit_cast<float>(p[meta * 16]);
            const float offset = Affine ? sycl::bit_cast<float>(p[(meta + 1) * 16]) : 0.f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = sycl::fma(scale, c_get<R>(acc, r), c_get<R>(group, r));
                if constexpr (Affine) g = sycl::fma(offset, slots[r] < 0 ? 0.f : sums[size_t(slots[r] / 8) * nb + b], g);
                if constexpr (R == 1) group = g;
                else group[r] = g;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) partial[(w * R + r) * 16 + lane] = c_get<R>(group, r);
        sycl::group_barrier(it.get_group());
        for (int r = w; r < R; r += segments * (Gate ? 2 : 1)) {
            if (slots[r] < 0) continue;
            float g = 0.f, u = 0.f;
            for (int s = 0; s < segments; ++s) {
                g += partial[(s * R + r) * 16 + lane];
                if constexpr (Gate) u += partial[((s + segments) * R + r) * 16 + lane];
            }
            const float value = Gate ? act_eval(int(nvfp4::Act::SITU), g, u, scales ? scales[expert] : 1.f,
                                                 scales != nullptr, beta, linear_beta) : g;
            output[size_t(slots[r]) * rows + row_tile * 16 + lane] = value;
        }
    }
};

// Checks of 2..8 tokens: one work-group per (distinct-expert tile of at most 8 slots, 16 output rows), the DPAS row
// count picked from the tile's slot count (1, 2, 4 or 8; uniform in the work-group). Per slot the arithmetic is
// TailProduct's (a DPAS row does not depend on the other rows), so each slot is bit-identical to a one-token step.
template <bool Gate, int T>
struct TailCheck {
    const uint32_t *W;
    const float *sums, *scales;
    const int32_t *ntiles, *tile_n, *tile_slot, *tile_exp;
    const uint16_t *parts;
    float *output;
    int rows, cols, segments;
    float beta, linear_beta;
    sycl::local_accessor<float, 1> partial;
    sycl::local_accessor<uint32_t, 1> lut;
    bool paired = false;             // wide: task = (16-row tile, 8-row half); narrow checks: one task per expert
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    template <int R>
    void run(sycl::nd_item<2> it, int tile, int n, int first) const {
        using namespace nvfp4::detail;
        const auto sg = it.get_sub_group();
        const int w = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int seg = w % segments, side = w / segments, row_tile = it.get_group(1);
        const int expert = tile_exp[tile];
        int slots[R];
#pragma unroll
        for (int r = 0; r < R; ++r) slots[r] = r < n ? tile_slot[tile * 16 + first + r] : -1;
        constexpr bool Affine = expert_detail::affine<T>;
        constexpr int meta = 4 + fifth_bit<T>;
        constexpr int words = (meta + 1 + Affine) * 16;
        constexpr unsigned entries = fifth_bit<T> ? 1024 : 256;
        for (unsigned i = it.get_local_linear_id(); i < entries; i += it.get_local_range(1))
            lut[i] = bf16_pair<T>(i);
        sycl::group_barrier(it.get_group());
        const int nb = cols / 32;
        const size_t wt_tile = (size_t(expert) * (Gate ? 2 : 1) + side) * (rows / 16) + row_tile;
        const uint32_t *weights = W + wt_tile * nb * words;
        auto group = c_zero<R>();
        for (int b = seg * 8; b < sycl::min(seg * 8 + 8, nb); ++b) {
            const uint32_t *p = weights + size_t(b) * words + lane;
            auto acc = c_zero<R>();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint16_t *pa = parts + (size_t(tile) * (cols / 16) + 2 * b + h) * 3 * 16 * 16 + first * 16;
                typename DV<R>::A a[3];
#pragma unroll
                for (int plane = 0; plane < 3; ++plane) {
                    const auto v = block_read8(pa + plane * 256, lane);
                    if constexpr (R == 8) a[plane] = sycl::bit_cast<b70nv_short8>(v);
                    else if constexpr (R == 1) a[plane] = static_cast<short>(v[0]);
                    else {
                        a[plane] = {};
#pragma unroll
                        for (int r = 0; r < R; ++r) a_set<R>(a[plane], r, static_cast<short>(v[r]));
                    }
                }
#ifdef __SYCL_DEVICE_ONLY__
                b70nv_int8 B;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t pair = (p[(2 * h + j / 4) * 16] >> (8 * (j % 4))) & 255u;
                    const uint32_t high = fifth_bit<T> ? (p[4 * 16] >> (16 * h + 2 * j)) & 3u : 0u;
                    B[j] = sycl::bit_cast<int>(lut[pair | (high << 8)]);
                }
                acc = dpas<R>(a[0], B, acc); acc = dpas<R>(a[1], B, acc); acc = dpas<R>(a[2], B, acc);
#else
                (void)a;
#endif
            }
            const float scale = sycl::bit_cast<float>(p[meta * 16]);
            const float offset = Affine ? sycl::bit_cast<float>(p[(meta + 1) * 16]) : 0.f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = sycl::fma(scale, c_get<R>(acc, r), c_get<R>(group, r));
                if constexpr (Affine) g = sycl::fma(offset, slots[r] < 0 ? 0.f : sums[size_t(slots[r] / 8) * nb + b], g);
                if constexpr (R == 1) group = g;
                else group[r] = g;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) partial[(w * R + r) * 16 + lane] = c_get<R>(group, r);
        sycl::group_barrier(it.get_group());
        for (int r = w; r < R; r += segments * (Gate ? 2 : 1)) {
            if (slots[r] < 0) continue;
            float g = 0.f, u = 0.f;
            for (int s = 0; s < segments; ++s) {
                g += partial[(s * R + r) * 16 + lane];
                if constexpr (Gate) u += partial[((s + segments) * R + r) * 16 + lane];
            }
            const float value = Gate ? act_eval(int(nvfp4::Act::SITU), g, u, scales ? scales[expert] : 1.f,
                                                 scales != nullptr, beta, linear_beta) : g;
            output[size_t(slots[r]) * rows + row_tile * 16 + lane] = value;
        }
    }
    void operator()(sycl::nd_item<2> it) const {
        const int task = it.get_group(0);
        const int tile = paired ? task / 2 : task;
        if (tile >= *ntiles) return;
        const int first = paired ? (task & 1) * 8 : 0;
        const int n = sycl::min(8, tile_n[tile] - first);
        if (n <= 0) return;
        if (n <= 1) run<1>(it, tile, n, first);
        else if (n <= 2) run<2>(it, tile, n, first);
        else if (n <= 4) run<4>(it, tile, n, first);
        else run<8>(it, tile, n, first);
    }
};
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif

// Frozen-schedule direct wide/check tail: two subgroups per gate|up row block with a 512 B exchange, and four
// independent down subgroups with no segment fold or epilogue barrier. Weight codes, scales, compensated sums,
// split3 parts, DPAS order, eight-block folds, activation and output addresses are exactly TailCheck's.
template <bool Gate, int T>
struct TailDirectK {
    const uint32_t *W;
    const float *sums, *scales;
    const int32_t *ntiles, *tile_n, *tile_slot, *tile_exp;
    const uint16_t *parts;
    float *output;
    int rows, cols;
    float beta, linear_beta;
    sycl::local_accessor<float, 1> partial;
    sycl::local_accessor<uint32_t, 1> lut;
    bool paired = false;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    template <int R>
    void run(sycl::nd_item<2> it, int tile, int n, int first) const {
        using namespace nvfp4::detail;
        const auto sg = it.get_sub_group();
        const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const int side = Gate ? sgi : 0;
        const int group = int(it.get_group(1));
        const int rowtile = Gate ? group : group * 4 + sgi;
        const int expert = tile_exp[tile];
        int slots[R];
#pragma unroll
        for (int r = 0; r < R; ++r) slots[r] = r < n ? tile_slot[tile * 16 + first + r] : -1;
        constexpr bool Affine = expert_detail::affine<T>;
        constexpr int meta = 4 + fifth_bit<T>;
        constexpr int words = (meta + 1 + Affine) * 16;
        constexpr unsigned entries = fifth_bit<T> ? 1024 : 256;
        for (unsigned i = it.get_local_linear_id(); i < entries; i += it.get_local_range(1)) lut[i] = bf16_pair<T>(i);
        sycl::group_barrier(it.get_group());
        const int nb = cols / 32;
        const uint32_t *weights = W + (size_t(expert) * (Gate ? 2 : 1) + side) * (rows / 16) * nb * words +
                                  size_t(rowtile) * nb * words;
        struct Raw {
            uint32_t code[4] = {}, high = 0, scale = 0, offset = 0;
        };
        auto fetch = [&](int b) {
            const uint32_t *p = weights + size_t(b) * words + lane;
            Raw r;
#pragma unroll
            for (int j = 0; j < 4; ++j) r.code[j] = p[j * 16];
            if constexpr (fifth_bit<T>) r.high = p[4 * 16];
            r.scale = p[meta * 16];
            if constexpr (Affine) r.offset = p[(meta + 1) * 16];
            return r;
        };
        auto total = c_zero<R>(), group_sum = c_zero<R>();
        Raw current[2] = {fetch(0), fetch(nb > 1 ? 1 : 0)};
        for (int b0 = 0; b0 < nb; b0 += 2) {
            Raw next[2] = {fetch(sycl::min(b0 + 2, nb - 1)), fetch(sycl::min(b0 + 3, nb - 1))};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b = b0 + i;
                const Raw &raw = current[i];
                auto acc = c_zero<R>();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint16_t *pa = parts + (size_t(tile) * (cols / 16) + 2 * b + h) * 3 * 16 * 16 + first * 16;
                    typename DV<R>::A a[3];
#pragma unroll
                    for (int plane = 0; plane < 3; ++plane) {
                        const auto v = block_read8(pa + plane * 256, lane);
                        if constexpr (R == 8) a[plane] = sycl::bit_cast<b70nv_short8>(v);
                        else if constexpr (R == 1) a[plane] = static_cast<short>(v[0]);
                        else {
                            a[plane] = {};
#pragma unroll
                            for (int r = 0; r < R; ++r) a_set<R>(a[plane], r, static_cast<short>(v[r]));
                        }
                    }
#ifdef __SYCL_DEVICE_ONLY__
                    b70nv_int8 B;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t pair = (raw.code[2 * h + j / 4] >> (8 * (j % 4))) & 255u;
                        const uint32_t high = fifth_bit<T> ? (raw.high >> (16 * h + 2 * j)) & 3u : 0u;
                        B[j] = sycl::bit_cast<int>(lut[pair | (high << 8)]);
                    }
                    acc = dpas<R>(a[0], B, acc); acc = dpas<R>(a[1], B, acc); acc = dpas<R>(a[2], B, acc);
#else
                    (void)a;
#endif
                }
                const float scale = sycl::bit_cast<float>(raw.scale);
                const float offset = Affine ? sycl::bit_cast<float>(raw.offset) : 0.f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float g = sycl::fma(scale, c_get<R>(acc, r), c_get<R>(group_sum, r));
                    if constexpr (Affine) g = sycl::fma(offset, slots[r] < 0 ? 0.f : sums[size_t(slots[r] / 8) * nb + b], g);
                    if constexpr (R == 1) group_sum = g;
                    else group_sum[r] = g;
                }
                if ((b & 7) == 7 || b == nb - 1) {
                    total = total + group_sum;
                    group_sum = c_zero<R>();
                }
                current[i] = next[i];
            }
        }
        if constexpr (Gate) {
            if (!side) {
#pragma unroll
                for (int r = 0; r < R; ++r) partial[r * 16 + lane] = c_get<R>(total, r);
            }
            sycl::group_barrier(it.get_group());
            if (!side) return;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (slots[r] < 0) continue;
                const float v = act_eval(int(nvfp4::Act::SITU), partial[r * 16 + lane], c_get<R>(total, r),
                                         scales ? scales[expert] : 1.f, scales != nullptr, beta, linear_beta);
                output[size_t(slots[r]) * rows + rowtile * 16 + lane] = v;
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (slots[r] >= 0) output[size_t(slots[r]) * rows + rowtile * 16 + lane] = c_get<R>(total, r);
        }
    }
    void operator()(sycl::nd_item<2> it) const {
        const int task = int(it.get_group(0));
        const int tile = paired ? task / 2 : task;
        if (tile >= *ntiles) return;
        const int first = paired ? (task & 1) * 8 : 0;
        const int n = sycl::min(8, tile_n[tile] - first);
        if (n <= 0) return;
        if (n <= 1) run<1>(it, tile, n, first);
        else if (n <= 2) run<2>(it, tile, n, first);
        else if (n <= 4) run<4>(it, tile, n, first);
        else run<8>(it, tile, n, first);
    }
};

template <bool Gate, int T>
inline void direct_project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *W, const float *in,
                           const float *sums, const float *esc, float *out, int M, int rows, int cols,
                           float beta, float lb, int task_limit = 0, int row_group_limit = 0) {
    if (M < 1 || M > 32 || !W || !in || !out) throw std::invalid_argument("Inkling direct tail rows");
    const int tiles = M <= 8 ? M * 8 : nvfp4::max_tiles_for(M, 8, 128);
    nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q, ws, in, size_t(cols), Gate ? 8 : 1, M, cols, tiles, ::b70::prof_emit);
    const int tasks = (M > 8 ? 2 : 1) * tiles;
    const int groups = rows / 16 / (Gate ? 1 : 4);
    const int task_n = task_limit > 0 ? sycl::min(tasks, task_limit) : tasks;
    const int group_n = row_group_limit > 0 ? sycl::min(groups, row_group_limit) : groups;
    const size_t wg = Gate ? 32 : 64;
    prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> partial(Gate ? 8 * 16 : 1, h);
        sycl::local_accessor<uint32_t, 1> lut(fifth_bit<T> ? 1024 : 256, h);
        h.parallel_for(sycl::nd_range<2>({size_t(task_n), size_t(group_n) * wg}, {1, wg}),
            TailDirectK<Gate, T>{reinterpret_cast<const uint32_t*>(W), sums, esc, ws.ntiles, ws.tile_n,
                                 ws.tile_slot, ws.tile_exp, ws.parts, out, rows, cols, beta, lb, partial, lut, M > 8});
    }));
}

// Prompt tiles retain each 256-input subtotal in its owning subgroup. Four
// gate/up pairs (or eight down blocks) share a workgroup and its code-pair LUT.

template<bool Gate, int T>
struct PromptTail : dense_detail::KernelProperties {
    const uint32_t *weights;
    const float *sums, *scales;
    const int32_t *ntiles, *tile_n, *tile_slot, *tile_exp;
    const uint16_t *parts;
    float *out;
    int rows, cols;
    float beta, lb;
    sycl::local_accessor<float,1> gates;
    sycl::local_accessor<uint32_t,1> lut;
    void operator()(sycl::nd_item<2> it) const {
#ifndef __SYCL_DEVICE_ONLY__
        (void)it;
#else
        using namespace nvfp4::detail;
        const auto sg = it.get_sub_group();
        const int w = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int first = (it.get_group(0) % 2) * 8, tile = it.get_group(0) / 2;
        if (tile >= *ntiles || first >= tile_n[tile]) return;
        const int count = sycl::min(8, tile_n[tile] - first);
        const int expert = tile_exp[tile];
        const int rowtile = Gate ? int(it.get_group(1))*4 + w/2 : int(it.get_group(1))*8 + w;
        const int side = Gate ? w%2 : 0;
        constexpr int meta = 4 + fifth_bit<T>;
        constexpr bool affine = expert_detail::affine<T>;
        constexpr int words = (meta + 1 + affine) * 16;
        const int nb = cols / 32;
        const size_t wt_tile = (size_t(expert) * (Gate ? 2 : 1) + side) * (rows/16) + rowtile;
        const uint32_t *wp = weights + wt_tile * nb * words;
        constexpr int entries = fifth_bit<T> ? 1024 : 256;
        for (unsigned i = it.get_local_linear_id(); i < entries; i += 128) lut[i] = bf16_pair<T>(i);
        sycl::group_barrier(it.get_group());
        int slot = -1;
        if constexpr (affine) {
            if (lane < count) slot = tile_slot[tile*16 + first + lane];
        }
        auto total = c_zero<8>();
        for (int b0 = 0; b0 < nb; b0 += 8) {
            auto group = c_zero<8>();
            for (int b = b0; b < sycl::min(nb,b0+8); ++b) {
                const uint32_t *p = wp + size_t(b)*words + lane;
                auto acc = c_zero<8>();
#pragma unroll
                for (int h=0; h<2; ++h) {
#ifdef __SYCL_DEVICE_ONLY__
                    b70nv_int8 B;
                    const uint32_t lo = p[(2*h)*16], hi = p[(2*h+1)*16];
                    const uint32_t high = fifth_bit<T> ? p[4*16] >> (16*h) : 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned pair = ((j<4 ? lo : hi) >> (8*(j%4))) & 255;
                        B[j] = sycl::bit_cast<int>(lut[pair | (((high>>(2*j)) & 3)<<8)]);
                    }
                    const uint16_t *pa = parts + ((size_t(tile)*(cols/16)+2*b+h)*3*16+first)*16;
                    acc = dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(pa,lane)), B, acc);
                    acc = dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(pa+256,lane)), B, acc);
                    acc = dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(pa+512,lane)), B, acc);
#endif
                }
                const float scale = sycl::bit_cast<float>(p[meta*16]);
                const float offset = affine ? sycl::bit_cast<float>(p[(meta+1)*16]) : 0.f;
                const float xsum = affine && slot >= 0 ? sums[size_t(slot/8)*nb+b] : 0.f;
#pragma unroll
                for (int r=0; r<8; ++r) {
                    group[r] = sycl::fma(scale,acc[r],group[r]);
                    if constexpr (affine) group[r] = sycl::fma(offset,sycl::select_from_group(sg,xsum,r),group[r]);
                }
            }
            total += group;
        }
        if constexpr (Gate) {
            if (!side) {
#pragma unroll
                for (int r=0;r<8;++r) gates[((w/2)*8+r)*16+lane] = total[r];
            }
            sycl::group_barrier(it.get_group());
            if (!side) return;
        }
#pragma unroll
        for (int r=0; r<8; ++r) {
            if (r >= count) break;
            const int s = tile_slot[tile*16+first+r];
            float v = total[r];
            if constexpr (Gate)
                v = act_eval(int(nvfp4::Act::SITU),gates[((w/2)*8+r)*16+lane],v,
                             scales ? scales[expert] : 1.f,scales!=nullptr,beta,lb);
            out[size_t(s)*rows+rowtile*16+lane] = v;
        }
#endif
    }
};

template<bool Gate,int T>
inline void prompt_project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *w, const float *in,
                           const float *sums, const float *esc, float *out, int m,
                           int rows, int cols, float beta, float lb) {
    const int mt = nvfp4::max_tiles_for(m,8,128);
    nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q,ws,in,cols,Gate ? 8 : 1,m,cols,mt, ::b70::prof_emit);
    const size_t blocks = rows/(Gate ? 64 : 128);
    prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float,1> gates(Gate ? 4*8*16 : 1,h);
        sycl::local_accessor<uint32_t,1> lut(fifth_bit<T> ? 1024 : 256,h);
        h.parallel_for(sycl::nd_range<2>({size_t(2*mt),blocks*128},{1,128}),
            PromptTail<Gate,T>{{},reinterpret_cast<const uint32_t*>(w),sums,esc,ws.ntiles,ws.tile_n,
                ws.tile_slot,ws.tile_exp,ws.parts,out,rows,cols,beta,lb,gates,lut});
    }));
}


// Fold two RC8 DPAS tiles together so each BF16 matrix fragment is decoded once.
template<bool Gate,int T>
struct PairedPromptTail :dense_detail::KernelProperties {
    const uint32_t *weights;
    const float *sums,*scales;
    const int32_t *ntiles,*tile_n,*tile_slot,*tile_exp;
    const uint16_t*parts;
    float*out;
    float beta, linear_beta;
    sycl::local_accessor<float,1> gates;
    sycl::local_accessor<uint32_t,1> lut;
    void operator()(sycl::nd_item<2> it)const{
#ifdef __SYCL_DEVICE_ONLY__
        using namespace nvfp4::detail;
        constexpr int cols=Gate?2304:1152,rows=Gate?1152:2304,nb=cols/32;
        constexpr bool affine=expert_detail::affine<T>;
        constexpr int meta=4+fifth_bit<T>,words=(meta+1+affine)*16;
        int tile0=it.get_group(0),nt=*ntiles;
        if(tile0>=nt)return;
        const int e=tile_exp[tile0];
        if((tile0&1)&&tile_exp[tile0-1]==e)return;
        auto sg=it.get_sub_group();
        const int w=sg.get_group_linear_id(),lane=sg.get_local_linear_id(),tile_index=w%2;
        const int tile=tile0+tile_index,which=w/2;
        const bool live=tile<nt && (tile==tile0 || (!(tile0&1)&&tile_exp[tile]==e));
        const int count=live?tile_n[tile]:0;
        const int rowtile=Gate?int(it.get_group(1))*4+which/2:int(it.get_group(1))*8+which;
        const int side=Gate?which%2:0;
        const uint32_t*wp=weights+((size_t(e)*(Gate?2:1)+side)*(rows/16)+rowtile)*nb*words;
        constexpr unsigned entries=fifth_bit<T>?1024:256;
        for(unsigned i=it.get_local_linear_id();i<entries;i+=256)lut[i]=bf16_pair<T>(i);
        sycl::group_barrier(it.get_group());
        // Multitile workers can be idle at expert boundaries. They must still
        // participate in the gate exchange below.
        const uint16_t*pt=parts+size_t(live?tile:tile0)*nb*2*3*16*16;
        int slot=-1;
        if constexpr(affine)if(lane<count)slot=tile_slot[tile*16+lane];
        b70nv_float8 total[2]{};
        if(live)for(int b0=0;b0<nb;b0+=8){
            b70nv_float8 group[2]{};
            for(int b=b0;b<sycl::min(b0+8,nb);++b){
                auto*p=wp+size_t(b)*words+lane;
                b70nv_float8 acc[2]{};
#pragma unroll
                for(int h=0;h<2;++h){
                    uint32_t lo=p[2*h*16],hi=p[(2*h+1)*16],bits=fifth_bit<T>?p[4*16]>>(16*h):0;
                    b70nv_int8 op;
#pragma unroll
                    for(int j=0;j<8;++j){
                        unsigned pair=((j<4?lo:hi)>>(8*(j%4)))&255;
                        op[j]=sycl::bit_cast<int>(lut[pair|(((bits>>(2*j))&3)<<8)]);
                    }
                    const uint16_t *ap=pt+(2*b+h)*3*256;
#pragma unroll
                    for(int k=0;k<2;++k){
                        auto*v=ap+k*128;
                        acc[k]=dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(v,lane)),op,acc[k]);
                        acc[k]=dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(v+256,lane)),op,acc[k]);
                        acc[k]=dpas<8>(sycl::bit_cast<b70nv_short8>(block_read8(v+512,lane)),op,acc[k]);
                    }
                }
                float scale=sycl::bit_cast<float>(p[meta*16]);
                float offset=affine?sycl::bit_cast<float>(p[(meta+1)*16]):0.f;
                float xsum=affine&&slot>=0?sums[size_t(slot/8)*nb+b]:0.f;
#pragma unroll
                for(int k=0;k<2;++k){
#pragma unroll
                    for(int i=0;i<8;++i){
                        group[k][i]=sycl::fma(scale,acc[k][i],group[k][i]);
                        if constexpr(affine)group[k][i]=sycl::fma(offset,sycl::select_from_group(sg,xsum,k*8+i),group[k][i]);
                    }
                }
            }
#pragma unroll
            for(int k=0;k<2;++k)total[k]+=group[k];
        }
        const int base=(tile_index*4+which/2)*16*16;
        if constexpr(Gate){
            if(!side){
#pragma unroll
                for(int k=0;k<2;++k)
#pragma unroll
                    for(int i=0;i<8;++i)gates[base+(k*8+i)*16+lane]=total[k][i];
            }
            sycl::group_barrier(it.get_group());if(!side)return;
        }
        if(!live)return;
#pragma unroll
        for(int k=0;k<2;++k)
#pragma unroll
            for(int i=0;i<8;++i){
                int r=k*8+i;if(r>=count)continue;
                float v=total[k][i];
                if constexpr(Gate)v=act_eval(int(nvfp4::Act::SITU),gates[base+r*16+lane],v,scales?scales[e]:1.f,scales!=nullptr,beta,linear_beta);
                out[size_t(tile_slot[tile*16+r])*rows+rowtile*16+lane]=v;
            }
#else
        (void)it;
#endif
    }
};
template<bool Gate,int T>
inline void pair_project(sycl::queue&q,nvfp4::Workspace&ws,const uint8_t*w,const float*in,const float*sums,const float*esc,float*out,int m,float beta,float lb){
    int mt=nvfp4::max_tiles_for(m,8,128);constexpr int cols=Gate?2304:1152,rows=Gate?1152:2304;
    nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q,ws,in,cols,Gate?8:1,m,cols,mt, ::b70::prof_emit);
    constexpr size_t groups=rows/(Gate?64:128),wg=256;
    prof_emit(q.submit([&](sycl::handler&h){
        sycl::local_accessor<float,1> gates(Gate?8*16*16:1,h);
        sycl::local_accessor<uint32_t,1> lut(fifth_bit<T>?1024:256,h);
        h.parallel_for(sycl::nd_range<2>({size_t(mt),groups*wg},{1,wg}),PairedPromptTail<Gate,T>{
            {},reinterpret_cast<const uint32_t*>(w),sums,esc,ws.ntiles,ws.tile_n,ws.tile_slot,ws.tile_exp,ws.parts,out,beta,lb,gates,lut});
    }));
}

template<int R, bool Gate, int T>
inline void project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *W, const float *in, const float *sums,
                    const float *esc, const int32_t *ids, float *out, int M, int rows, int cols, float beta, float lb) {
    if constexpr (R == 8) {
        if constexpr (!Gate || T != GGML_IQ4_XS) {
            // With at least 64 routed slots per expert on average, reuse B across
            // both halves of each 16-slot tile. Small prompts retain the RC8 path.
            if (M >= 1024) {
                pair_project<Gate,T>(q,ws,W,in,sums,esc,out,M,beta,lb);
                return;
            }
        }
        prompt_project<Gate,T>(q,ws,W,in,sums,esc,out,M,rows,cols,beta,lb);
    } else {
        const int segments = (cols + 255) / 256;
        const size_t wg = 16u * segments * (Gate ? 2 : 1);
        const int tasks = M*8;
        prof_emit(q.submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float,1> partial(wg * R, cgh);
            sycl::local_accessor<uint32_t,1> lut(fifth_bit<T> ? 1024 : 256, cgh);
            cgh.parallel_for(sycl::nd_range<2>({size_t(tasks), size_t(rows / 16) * wg}, {1, wg}),
                TailProduct<R,Gate,T>{reinterpret_cast<const uint32_t*>(W), in, sums, esc, ids, ws.ntiles,
                    ws.tile_n, ws.tile_slot, ws.tile_exp, ws.parts, out, rows, cols, segments, beta, lb, partial, lut});
        }));
    }
}

// Checks of 2..8 tokens: each distinct expert once (grouped tiles of up to 8 slots), TailCheck on the gathered split
// rows. Per slot the arithmetic is TailProduct<1>'s (the same split3 parts and code LUT, one DPAS chain per 16 inputs,
// scale / offset FMAs per block, segment sums from 0), so each slot is bit-identical to a one-token step.
// Call after nvfp4::detail::launch_group over the M * 8 slots.
template<bool Gate, int T>
inline void check_project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *W, const float *in, const float *sums,
                          const float *esc, float *out, int M, int rows, int cols, float beta, float lb) {
    const int tiles = M * 8;   // a token routes to an expert at most once: one tile per distinct expert
    nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q, ws, in, size_t(cols), Gate ? 8 : 1, M, cols, tiles, ::b70::prof_emit);
    const int segments = (cols + 255) / 256;
    const size_t wg = 16u * segments * (Gate ? 2 : 1);
    prof_emit(q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float,1> partial(wg * 8, cgh);
        sycl::local_accessor<uint32_t,1> lut(fifth_bit<T> ? 1024 : 256, cgh);
        cgh.parallel_for(sycl::nd_range<2>({size_t(tiles), size_t(rows / 16) * wg}, {1, wg}),
            TailCheck<Gate,T>{reinterpret_cast<const uint32_t*>(W), sums, esc, ws.ntiles, ws.tile_n, ws.tile_slot,
                ws.tile_exp, ws.parts, out, rows, cols, segments, beta, lb, partial, lut});
    }));
}
template<bool Gate, int T>
inline void wide_project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *W, const float *in,
                         const float *sums, const float *esc, float *out, int M, int rows, int cols,
                         float beta, float lb) {
    if (M <= 8 || M > 32) throw std::invalid_argument("Inkling wide tail rows");
    const int tiles = nvfp4::max_tiles_for(M, 8, 128);
    nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q, ws, in, size_t(cols), Gate ? 8 : 1, M, cols, tiles, ::b70::prof_emit);
    const int segments = (cols + 255) / 256;
    const size_t wg = 16u * segments * (Gate ? 2 : 1);
    prof_emit(q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float,1> partial(wg * 8, cgh);
        sycl::local_accessor<uint32_t,1> lut(fifth_bit<T> ? 1024 : 256, cgh);
        cgh.parallel_for(sycl::nd_range<2>({size_t(2 * tiles), size_t(rows / 16) * wg}, {1, wg}),
            TailCheck<Gate,T>{reinterpret_cast<const uint32_t*>(W), sums, esc, ws.ntiles, ws.tile_n, ws.tile_slot,
                ws.tile_exp, ws.parts, out, rows, cols, segments, beta, lb, partial, lut, true});
    }));
}
} // namespace expert_fast_detail

inline size_t packed_tail_bytes(int type, int rows, int cols) {
    const bool down = type == GGML_Q5_0 || type == GGML_IQ4_NL;
    if (!expert_fast_detail::supported(type) || rows != 2304 || cols != (down ? 1152 : 2304))
        throw std::invalid_argument("Inkling packed tail shape or type");
    return size_t(rows / 16) * (cols / 32) * expert_fast_detail::unit_words(type) * 4;
}
inline void pack_tail_host(int type, const uint8_t *raw, int rows, int cols, uint32_t *dst) {
    (void)packed_tail_bytes(type, rows, cols);
    if (!raw || !dst) throw std::invalid_argument("Inkling packed tail pointer");
    using namespace expert_fast_detail;
    switch (type) {
        case GGML_Q4_K:  pack<GGML_Q4_K>(raw,rows,cols,dst); break;
        case GGML_Q5_K:  pack<GGML_Q5_K>(raw,rows,cols,dst); break;
        case GGML_IQ4_XS: pack<GGML_IQ4_XS>(raw,rows,cols,dst); break;
        case GGML_Q5_0:  pack<GGML_Q5_0>(raw,rows,cols,dst); break;
        case GGML_IQ4_NL: pack<GGML_IQ4_NL>(raw,rows,cols,dst); break;
    }
}
// Incoming X is grouped once. Gate/up consumes the compact expert directly and
// writes three exact BF16 components at the down product's tile pitch. The two
// products share a tile plan, including the final partially populated tile.
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
namespace compact_prefill_detail {
using namespace nvfp4::detail;

struct GateTile : ProdK<8,2,KIND_GATEUP,ROWS_TILES,1,1,0,true> {
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int tile = int(it.get_group(0)), feature = int(it.get_group(1));
        if (tile >= ntiles[0]) return;
        const int expert = tile_exp[tile];
        const int lid = int(sg.get_local_linear_id()), sgi = int(sg.get_group_linear_id());
        const int branch = sgi / nw, row_block = feature + branch * (nout / 16);
        const uint32_t *expert_w = W + size_t(expert) * estride;
        const int blocks[1] = {row_block}, offsets[8]{};
        const uint32_t *weights[1] = {expert_w + size_t(row_block) * steps * 32};
        const auto *x = P + size_t(tile) * steps * 3 * R * 16;
        for (int segment = sgi % nw; segment < nseg; segment += nw) {
            b70nv_float8 pair[1][2];
            seg<8,1>(expert_w, blocks, lid, weights, segment, x, offsets, pair);
            float *out = &part[(size_t(segment) * 2 + branch) * R * 16 + lid];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int r = 0; r < 8; ++r) out[(j * 8 + r) * 16] = pair[0][j][r];
        }
        sycl::group_barrier(it.get_group());
        for (int r = sgi; r < R; r += 2 * nw) {
            float actval = 0.0f;
            if (r < tile_n[tile]) {
                float gate = 0.0f, up = 0.0f;
                for (int s = 0; s < nseg; ++s) {
                    gate += part[((size_t(s) * 2) * R + r) * 16 + lid];
                    up += part[((size_t(s) * 2 + 1) * R + r) * 16 + lid];
                }
                actval = act_eval(int(nvfp4::Act::SITU), gate, up, escale[expert], true, beta, lb);
            }
            auto *o = Hp + ((size_t(tile) * (nout / 16) + feature) * 3 * R + r) * 16 + lid;
            split3(actval, o[0], o[R * 16], o[2 * R * 16]);
        }
    }
};
} // namespace compact_prefill_detail
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif

// The router returns eight distinct experts. For a single token, one work-group
// reads one selected expert and folds its nine K segments in model order.
// The normalization already produced the three planes of the input.
namespace compact_decode {
struct Convolution {
    const float *weight, *previous, *residual;
    float *state, *dump, *out;

    void store(int c, float v) const {
        const size_t pos = size_t(c) * 3;
        const float a = previous[pos], b = previous[pos+1], d = previous[pos+2];
        const float* w = weight + size_t(c) * 4;
        float sum = sycl::fma(a,w[0],0.0f);
        sum = sycl::fma(b,w[1],sum);
        sum = sycl::fma(d,w[2],sum);
        sum = sycl::fma(v,w[3],sum);
        const float y = (v + sum) * 0.447213590145111083984375f;
        state[pos] = b; state[pos+1] = d; state[pos+2] = v;
        if (dump) dump[c] = y;
        out[c] = residual[c] + y;
    }
};
template<int Steps, bool PlaneMajor, bool Raw>
inline float segment(const uint32_t *expert_w, int block, int seg, int lane, const uint16_t *input, const uint32_t *raw) {
#ifndef __SYCL_DEVICE_ONLY__
    (void)expert_w; (void)block; (void)seg; (void)lane; (void)input; (void)raw;
    return 0.0f;
#else
    using namespace nvfp4::detail;
    constexpr int ns=(Steps+15)/16, blocks=144;
    constexpr size_t codes=size_t(blocks)*Steps*32;
    const int nk=sycl::min(16,Steps-seg*16);
    uint32_t scales[4];
    if constexpr (!Raw) {
        const auto *desc=expert_w+codes;
        const auto *payload=expert_w+((codes+blocks*ns+15)&~size_t(15));
        const uint32_t d=desc[block*ns+seg];
        cd_expand_row(cd_load_row(payload+cd_off16(d)*4u,d,nk,lane),d,nk,scales);
    }
    const uint32_t *wp=expert_w+(size_t(block)*Steps+seg*16)*32;
    float hi=0,lo=0;
    for (int pass=0;pass<nk/4;++pass) {
        const uint32_t sc=Raw ? raw[(size_t(block)*(Steps/4)+seg*4+pass)*16+lane] : scales[pass];
        #pragma unroll
        for (int k=0;k<4;++k) {
            const int ix=seg*16+pass*4+k;
            const uint16_t *a=input+ix*(PlaneMajor ? 16 : 48)+lane;
            constexpr int pitch=PlaneMajor ? Steps*16 : 16;
            uint32_t code[2];
            load_code_step(wp+(pass*4+k)*32,lane,code);
            auto b=decode_b(code[0],code[1],(sc>>(k*8))&255);
            hi=dpas<1>(static_cast<short>(a[0]),b,hi);
            lo=dpas<1>(static_cast<short>(a[pitch]),b,lo);
            lo=dpas<1>(static_cast<short>(a[2*pitch]),b,lo);
        }
    }
    return hi+lo;
#endif
}
template<bool Raw> struct Gate : dense_detail::KernelProperties {
    const uint32_t *w, *raw;
    const uint16_t* x;
    uint16_t* h;
    const int32_t* ids;
    const float* scales;
    sycl::local_accessor<float,1> partial;
    void operator()(sycl::nd_item<2> it) const {
        const auto sg=it.get_sub_group();
        const int sid=sg.get_group_linear_id(), lane=sg.get_local_linear_id();
        const int slot=it.get_group(0), feature=it.get_group(1), e=ids[slot];
        const uint32_t* we=w+size_t(e)*2304*2304/64*9;
        const int seg=sid%9;
        if constexpr (Raw) {
            const auto *ce=raw+size_t(e)*2304*2304/64;
            partial[sid*16+lane]=segment<144,true,true>(we,feature,seg,lane,x,ce);
            partial[(sid+9)*16+lane]=segment<144,true,true>(we,feature+72,seg,lane,x,ce);
        } else {
            partial[sid*16+lane]=segment<144,true,false>(we,feature+(sid/9)*72,seg,lane,x,nullptr);
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sid) return;
        float g=0,u=0;
        #pragma unroll
        for (int i=0;i<9;++i) { g+=partial[i*16+lane]; u+=partial[(9+i)*16+lane]; }
        float act=nvfp4::detail::act_eval(int(nvfp4::Act::SITU),g,u,scales[e],true,4.0f,25.0f);
        auto dst=h+(slot*72+feature)*48+lane;
        nvfp4::detail::split3(act,dst[0],dst[16],dst[32]);
    }
};
template<bool Raw> struct Down : dense_detail::KernelProperties {
    const uint32_t *w, *raw;
    const uint16_t* h;
    const int32_t* ids;
    const float *scales,*weights;
    Convolution conv;
    sycl::local_accessor<float,1> partial;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg=it.get_sub_group();
        const int slot=sg.get_group_linear_id(), lane=sg.get_local_linear_id(), feature=it.get_group_linear_id();
        const auto* we=w+size_t(ids[slot])*2304*1152/64*9;
        float total=0;
        const auto *ce=Raw ? raw+size_t(ids[slot])*2304*1152/64 : nullptr;
        for (int s=0;s<5;++s) total+=segment<72,false,Raw>(we,feature,s,lane,h+slot*72*48,ce);
        partial[slot*16+lane]=total*scales[ids[slot]]*weights[slot];
        it.barrier(sycl::access::fence_space::local_space);
        if (!slot) {
            float sum=partial[lane];
            #pragma unroll
            for (int k=1;k<8;++k) sum+=partial[k*16+lane];
            conv.store(feature*16+lane,sum);
        }
    }
};
inline void launch(sycl::queue& q,nvfp4::Workspace& ws,const uint8_t* gu,const uint8_t* dn,
                   const float* gs,const float* ds,const uint16_t* x,const int32_t* ids,const float* wt,Convolution conv,
                   const uint32_t *raw_gu=nullptr,const uint32_t *raw_dn=nullptr) {
    auto run = [&]<bool Raw>() {
        constexpr int wg = Raw ? 144 : 288;
        prof_emit(q.submit([&](sycl::handler &ch) {
            sycl::local_accessor<float,1> partial(288,ch);
            ch.parallel_for(sycl::nd_range<2>({8,72*wg},{1,wg}),
                Gate<Raw>{{},reinterpret_cast<const uint32_t*>(gu),raw_gu,x,ws.hparts,ids,gs,partial});
        }));
        prof_emit(q.submit([&](sycl::handler &ch) {
            sycl::local_accessor<float,1> partial(128,ch);
            ch.parallel_for(sycl::nd_range<1>(144*128,128),
                Down<Raw>{{},reinterpret_cast<const uint32_t*>(dn),raw_dn,ws.hparts,ids,ds,wt,conv,partial});
        }));
    };
    if (raw_gu && raw_dn) run.template operator()<true>();
    else run.template operator()<false>();
}

// ---- Exact tensor-parallel split of launch() (TP = 2 or 4 ranks) ----------------------------------------------
// Rank r of TP computes gate/up features [r*NF, (r+1)*NF) (NF = 72/TP) of all eight selected experts into its own
// part of the rank-major hidden buffer h[((s*8 + slot)*NF + j)*48] (s: the rank that owns feature s*NF + j; at
// NF = 72 this is launch()'s layout). Once the caller has gathered h, rank r computes output tiles
// [r*NT, (r+1)*NT) (NT = 144/TP) of all eight slots and stores their slot-ordered weighted sum, the value launch()
// passes to Convolution::store, in sums. Once the caller has gathered sums, store_tail applies the convolution
// tail to every channel. Every value is produced by launch()'s per-lane arithmetic in launch()'s order, and the
// gathers move bytes only, so all ranks hold launch()'s bits.
template<int NF, bool Raw>
inline float split_segment(const uint32_t *expert_w, int block, int seg, int lane, const uint16_t *h, int slot,
                           const uint32_t *raw) {
#ifndef __SYCL_DEVICE_ONLY__
    (void)expert_w; (void)block; (void)seg; (void)lane; (void)h; (void)slot; (void)raw;
    return 0.0f;
#else
    // segment<72, false, Raw> with the hidden step ix read from h's rank-major layout.
    using namespace nvfp4::detail;
    constexpr int Steps = 72, ns = (Steps + 15) / 16, blocks = 144;
    constexpr size_t codes = size_t(blocks) * Steps * 32;
    const int nk = sycl::min(16, Steps - seg * 16);
    uint32_t scales[4];
    if constexpr (!Raw) {
        const auto *desc = expert_w + codes;
        const auto *payload = expert_w + ((codes + blocks * ns + 15) & ~size_t(15));
        const uint32_t d = desc[block * ns + seg];
        cd_expand_row(cd_load_row(payload + cd_off16(d) * 4u, d, nk, lane), d, nk, scales);
    }
    const uint32_t *wp = expert_w + (size_t(block) * Steps + seg * 16) * 32;
    float hi = 0, lo = 0;
    for (int pass = 0; pass < nk / 4; ++pass) {
        const uint32_t sc = Raw ? raw[(size_t(block) * (Steps / 4) + seg * 4 + pass) * 16 + lane] : scales[pass];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ix = seg * 16 + pass * 4 + k;
            const uint16_t *a = h + (((ix / NF) * 8 + slot) * NF + ix % NF) * 48 + lane;
            uint32_t code[2];
            load_code_step(wp + (pass * 4 + k) * 32, lane, code);
            auto b = decode_b(code[0], code[1], (sc >> (k * 8)) & 255);
            hi = dpas<1>(static_cast<short>(a[0]), b, hi);
            lo = dpas<1>(static_cast<short>(a[16]), b, lo);
            lo = dpas<1>(static_cast<short>(a[32]), b, lo);
        }
    }
    return hi + lo;
#endif
}
template<bool Raw> struct SplitGate : dense_detail::KernelProperties {
    const uint32_t *w, *raw;
    const uint16_t *x;
    uint16_t *h;
    const int32_t *ids;
    const float *scales;
    int f0, nf, rank;
    sycl::local_accessor<float,1> partial;
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int sid = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int slot = it.get_group(0), j = it.get_group(1), feature = f0 + j;
        const int raw_e = ids[slot];
        const int e = (raw_e >= 0 && raw_e < 128) ? raw_e : 0;
        const uint32_t *we = w + size_t(e) * 2304 * 2304 / 64 * 9;
        const int seg = sid % 9;
        if constexpr (Raw) {
            const auto *ce = raw + size_t(e) * 2304 * 2304 / 64;
            partial[sid * 16 + lane] = segment<144, true, true>(we, feature, seg, lane, x, ce);
            partial[(sid + 9) * 16 + lane] = segment<144, true, true>(we, feature + 72, seg, lane, x, ce);
        } else {
            partial[sid * 16 + lane] = segment<144, true, false>(we, feature + (sid / 9) * 72, seg, lane, x, nullptr);
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sid) return;
        float g = 0, u = 0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) { g += partial[i * 16 + lane]; u += partial[(9 + i) * 16 + lane]; }
        float act = nvfp4::detail::act_eval(int(nvfp4::Act::SITU), g, u, scales[e], true, 4.0f, 25.0f);
        auto dst = h + ((size_t(rank) * 8 + slot) * nf + j) * 48 + lane;
        nvfp4::detail::split3(act, dst[0], dst[16], dst[32]);
    }
};
template<int NF, bool Raw> struct SplitDown : dense_detail::KernelProperties {
    const uint32_t *w, *raw;
    const uint16_t *h;
    const int32_t *ids;
    const float *scales, *weights;
    float *sums;
    int t0;
    sycl::local_accessor<float,1> partial;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int slot = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int feature = t0 + int(it.get_group_linear_id());
        const int raw_e = ids[slot];
        const int e = (raw_e >= 0 && raw_e < 128) ? raw_e : 0;
        const auto *we = w + size_t(e) * 2304 * 1152 / 64 * 9;
        float total = 0;
        const auto *ce = Raw ? raw + size_t(e) * 2304 * 1152 / 64 : nullptr;
        for (int s = 0; s < 5; ++s) total += split_segment<NF, Raw>(we, feature, s, lane, h, slot, ce);
        partial[slot * 16 + lane] = total * scales[e] * weights[slot];
        it.barrier(sycl::access::fence_space::local_space);
        if (!slot) {
            float sum = partial[lane];
            #pragma unroll
            for (int k = 1; k < 8; ++k) sum += partial[k * 16 + lane];
            sums[feature * 16 + lane] = sum;
        }
    }
};
struct SplitTail : dense_detail::KernelProperties {
    const float *sums;
    Convolution conv;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_linear_id());
        conv.store(c, sums[c]);
    }
};
// Bytes of h and of sums that rank r owns (contiguous ranges [r*bytes, (r+1)*bytes)).
inline size_t split_hidden_bytes(int tp) { return size_t(8) * (72 / tp) * 48 * sizeof(uint16_t); }
inline size_t split_sum_bytes(int tp) { return size_t(144 / tp) * 16 * sizeof(float); }
inline size_t split_hidden_cells() { return size_t(8) * 72 * 48; }
inline void split_gate(sycl::queue &q, int tp, int rank, const uint8_t *gu, const float *gs, const uint16_t *x,
                       const int32_t *ids, uint16_t *h, const uint32_t *raw_gu = nullptr) {
    if ((tp != 2 && tp != 4) || rank < 0 || rank >= tp || !gu || !gs || !x || !ids || !h)
        throw std::invalid_argument("Inkling split expert gate");
    const int nf = 72 / tp;
    auto run = [&]<bool Raw>() {
        constexpr int wg = Raw ? 144 : 288;
        prof_emit(q.submit([&](sycl::handler &ch) {
            sycl::local_accessor<float,1> partial(288, ch);
            ch.parallel_for(sycl::nd_range<2>({8, size_t(nf) * wg}, {1, wg}),
                SplitGate<Raw>{{}, reinterpret_cast<const uint32_t*>(gu), raw_gu, x, h, ids, gs, rank * nf, nf, rank,
                               partial});
        }));
    };
    if (raw_gu) run.template operator()<true>();
    else run.template operator()<false>();
}
inline void split_down(sycl::queue &q, int tp, int rank, const uint8_t *dn, const float *ds, const uint16_t *h,
                       const int32_t *ids, const float *wt, float *sums, const uint32_t *raw_dn = nullptr) {
    if ((tp != 2 && tp != 4) || rank < 0 || rank >= tp || !dn || !ds || !h || !ids || !wt || !sums)
        throw std::invalid_argument("Inkling split expert down");
    const int nt = 144 / tp;
    auto run = [&]<int NF, bool Raw>() {
        prof_emit(q.submit([&](sycl::handler &ch) {
            sycl::local_accessor<float,1> partial(128, ch);
            ch.parallel_for(sycl::nd_range<1>(size_t(nt) * 128, 128),
                SplitDown<NF, Raw>{{}, reinterpret_cast<const uint32_t*>(dn), raw_dn, h, ids, ds, wt, sums, rank * nt,
                                   partial});
        }));
    };
    if (tp == 2) { if (raw_dn) run.template operator()<36, true>(); else run.template operator()<36, false>(); }
    else { if (raw_dn) run.template operator()<18, true>(); else run.template operator()<18, false>(); }
}
inline void store_tail(sycl::queue &q, const float *sums, Convolution conv) {
    if (!sums) throw std::invalid_argument("Inkling split expert tail");
    prof_emit(q.parallel_for(sycl::nd_range<1>(2304, 128), SplitTail{{}, sums, conv}));
}
} // namespace compact_decode

// Four consecutive tiles of one expert share each unpacked weight tile through
// SLM. At an expert boundary the partial group ends early; the remaining lanes
// still participate in producing B tiles and in the work-group barriers.
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
template<bool GU>
struct CompactSuperTile {
    const uint32_t *w, *raw;
    const uint16_t *parts;
    uint16_t *hidden;
    float *y;
    const float *scales;
    const int32_t *ntiles, *tile_exp, *tile_n, *slots, *supers;
    sycl::local_accessor<uint32_t,1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const {
        using namespace nvfp4::detail;
        constexpr int cols = GU ? 2304 : 1152, rows = 2304, ff = 1152;
        constexpr int steps = cols / 16, segments = (steps + 15) / 16;
        constexpr int blocks = rows / 16, sr = 2, kc = 4, sm = 8, r = 16;
        constexpr int buf_words = sr * 2 * kc * 128;
        const int si=int(it.get_group(0)), nt=*ntiles;
        if(si>=supers[0])return;
        const int tile0 = supers[1+si],e=tile_exp[tile0];
        const auto sg = it.get_sub_group();
        const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const int mt = sgi % sm, strip = sgi / sm, feature = int(it.get_group(1))*sr + strip;
        const int tile = tile0 + mt/2, row = (mt%2)*8;
        const bool valid = tile < nt && tile_exp[tile] == e;
        const int live = valid ? tile_n[tile] : 0;
        const int branch = mt/kc, kk = mt%kc;
        const int block = GU ? branch*(ff/16) + feature : feature*2 + branch;
        const auto *we = w + size_t(e) * (size_t(rows)*cols/64u*9u);
        const auto *codes = we + size_t(block)*steps*32;
        auto *buf = &slm[0];
        const uint16_t *pt = parts + size_t(valid ? tile : tile0)*steps*3*r*16 + row*16;
        auto load_b = [&](int bufno, int j, int step_in_chunk) {
            auto *src = buf + bufno*buf_words + ((strip*2+j)*kc+step_in_chunk)*128;
#ifdef __SYCL_DEVICE_ONLY__
            const auto addr = sycl::address_space_cast<sycl::access::address_space::local_space,sycl::access::decorated::yes>(src);
            return sycl::bit_cast<b70nv_int8>(__spirv_SubgroupBlockReadINTEL<b70nv_uint8>(addr.get_decorated()));
#else
            b70nv_int8 b;
            for (int i=0;i<8;++i) b[i] = int(src[i*16+lane]);
            return b;
#endif
        };
        auto produce = [&](int chunk, int bufno) {
            const int step = chunk*kc + kk;
            const size_t packed_row = size_t(e)*blocks + block;
            const uint32_t byte = (raw[(packed_row*(steps/4) + chunk)*16 + lane] >> (kk*8)) & 255u;
            sycl::vec<uint32_t,2> code;
            code.load(0,gptr(codes + size_t(step)*32 + 2*lane));
            const auto b = decode_b(code[0],code[1],byte);
            auto *dst = buf + bufno*buf_words + ((strip*2+branch)*kc+kk)*128;
#ifdef __SYCL_DEVICE_ONLY__
            {
                const auto addr=sycl::address_space_cast<sycl::access::address_space::local_space,sycl::access::decorated::yes>(dst);
                __spirv_SubgroupBlockWriteINTEL(addr.get_decorated(),sycl::bit_cast<b70nv_uint8>(b));
            }
#else
            {
#pragma unroll
                for (int i=0;i<8;++i) dst[i*16+lane]=uint32_t(b[i]);
            }
#endif
        };
        b70nv_float8 regsum[2]={b70nv_float8(0.0f),b70nv_float8(0.0f)};
        // Keep down's second strip in SLM across segment boundaries. Its scatter
        // epilogue otherwise makes IGC allocate a private stack on Xe2.
        volatile float *down_sum = nullptr;
        if constexpr (!GU) {
            down_sum = reinterpret_cast<volatile float *>(buf + 2*buf_words) + sgi*8*16 + lane;
#pragma unroll
            for (int i=0;i<8;++i) down_sum[i*16]=0.0f;
        }
        produce(0,0);
        sycl::group_barrier(it.get_group());
        for(int seg=0;seg<segments;++seg) {
            b70nv_float8 first[2] = {b70nv_float8(0.0f), b70nv_float8(0.0f)};
            b70nv_float8 rest[2] = {b70nv_float8(0.0f), b70nv_float8(0.0f)};
            for(int chunk=seg*4; chunk<sycl::min(seg*4+4,steps/kc); ++chunk) {
                if (chunk+1 < steps/kc) produce(chunk+1,(chunk+1)%2);
                if (row<live) {
#pragma unroll
                    for (int k=0;k<kc;++k) {
                        auto *at = pt + (chunk*kc+k)*3*r*16;
                        const auto a0=sycl::bit_cast<b70nv_short8>(block_read8(at,lane));
                        const auto a1=sycl::bit_cast<b70nv_short8>(block_read8(at+r*16,lane));
                        const auto a2=sycl::bit_cast<b70nv_short8>(block_read8(at+2*r*16,lane));
#pragma unroll
                        for (int j=0;j<2;++j) {
                            const auto b=load_b(chunk%2,j,k);
                            first[j]=dpas<8>(a0,b,first[j]);
                            rest[j]=dpas<8>(a1,b,rest[j]);
                            rest[j]=dpas<8>(a2,b,rest[j]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int j=0;j<2;++j)
#pragma unroll
                for (int i=0;i<8;++i) {
                    const float partial = first[j][i]+rest[j][i];
                    if constexpr (GU) regsum[j][i] += partial;
                    else if (j == 0) regsum[0][i] += partial;
                    else down_sum[i*16] = down_sum[i*16] + partial;
                }
        }
        if(!valid) return;
        auto sum = [&](int j,int i) {
            if constexpr (GU) return regsum[j][i];
            else return j == 0 ? regsum[0][i] : float(down_sum[i*16]);
        };
#pragma unroll
        for(int i=0;i<8;++i) {
            if constexpr(GU) {
                float v=0.0f;
                if (row+i<live) v=act_eval(int(nvfp4::Act::SITU),sum(0,i),sum(1,i),scales[e],true,4.0f,25.0f);
                auto *hp=hidden+((size_t(tile)*(ff/16)+feature)*3*r+row+i)*16+lane;
                split3(v,hp[0],hp[r*16],hp[2*r*16]);
            } else if(row+i<live) {
                auto *o=y+size_t(slots[size_t(tile)*r+row+i])*rows+feature*32+lane;
                o[0]=sum(0,i); o[16]=sum(1,i);
            }
        }
    }
};

struct CompactSuperPlan : b70::inkling_ops::dense_detail::KernelProperties {
    const int32_t *n,*exp;
    int32_t *supers;
    void operator()(sycl::nd_item<1> it) const {
        const int e=it.get_local_linear_id();
        const auto lower=[&](int needle) {
            int lo=0,hi=*n;
            while(lo<hi) {
                const int mid=(lo+hi)/2;
                if(exp[mid]<needle)lo=mid+1;
                else hi=mid;
            }
            return lo;
        };
        const int first=lower(e),count=(lower(e+1)-first+3)/4;
        const int base=sycl::exclusive_scan_over_group(it.get_group(),count,sycl::plus<int>{});
        if(e==127)supers[0]=base+count;
        for(int i=0;i<count;++i)supers[1+base+i]=first+4*i;
    }
};
inline void compact_super_plan(sycl::queue &q,nvfp4::Workspace &ws) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(128,128),
        CompactSuperPlan{{},ws.ntiles,ws.tile_exp,reinterpret_cast<int32_t*>(ws.hparts)}));
}
template<bool GU> inline void compact_super(sycl::queue &q,nvfp4::Workspace &ws,const uint8_t *w,
                                            const uint16_t *parts,uint16_t *hp,const float *gs,
                                            int max_super,const uint32_t *raw) {
    constexpr size_t wg = 256, strips = 36, slm_words = 2*2*2*4*128 + (GU ? 0 : 16*8*16);
    prof_emit(q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t,1> slm(slm_words,h);
        CompactSuperTile<GU> product{reinterpret_cast<const uint32_t*>(w),raw,parts,hp,ws.y,gs,
                                     ws.ntiles,ws.tile_exp,ws.tile_n,ws.tile_slot,
                                     reinterpret_cast<int32_t*>(ws.hparts),slm};
        h.parallel_for(sycl::nd_range<2>({size_t(max_super),strips*wg},{1,wg}),product);
    }));
}

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif

// A 256-slot block builds eight 32-bit occupancy masks per expert. Preserving
// slot order within and between blocks makes the tile list deterministic.
template<bool Scatter> struct RouteBlock : dense_detail::KernelProperties {
    const int32_t* ids;
    int32_t *offsets,*slots;
    int n;
    sycl::local_accessor<uint32_t,1> mask;
    void operator()(sycl::nd_item<1> it) const {
        int l=it.get_local_linear_id(), block=it.get_group_linear_id(), i=block*256+l;
        for (int j=l;j<128*8;j+=256) mask[j]=0;
        it.barrier(sycl::access::fence_space::local_space);
        const int e=i<n ? ids[i] : -1;
        if (e>=0 && e<128) {
            sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space> bits(mask[e*8+l/32]);
            bits.fetch_or(1u<<(l%32));
        }
        it.barrier(sycl::access::fence_space::local_space);
        if constexpr (Scatter) {
            if (e<0 || e>=128) return;
            int rank=0;
            #pragma unroll
            for (int j=0;j<8;++j) {
                uint32_t word=mask[e*8+j];
                if (j==l/32) word&=(1u<<(l%32))-1;
                if (j<=l/32) rank+=sycl::popcount(word);
            }
            slots[offsets[block*128+e]+rank]=i;
        } else if(l<128) {
            int count=0;
            #pragma unroll
            for (int j=0;j<8;++j) count+=sycl::popcount(mask[l*8+j]);
            offsets[block*128+l]=count;
        }
    }
};

struct RouteOffsets : dense_detail::KernelProperties {
    int32_t *offsets,*ntiles,*exps,*counts;
    int blocks;
    void operator()(sycl::nd_item<1> it) const {
        const int e=it.get_local_linear_id();
        int count=0;
        for (int b=0;b<blocks;++b) count+=offsets[b*128+e];
        const int tiles=(count+15)/16;
        const int base=sycl::exclusive_scan_over_group(it.get_group(),tiles,sycl::plus<int>());
        if(e==127) *ntiles=base+tiles;
        for(int t=0;t<tiles;++t) {
            exps[base+t]=e; counts[base+t]=sycl::min(16,count-t*16);
        }
        int slot=base*16;
        for(int b=0;b<blocks;++b) {
            const int n=offsets[b*128+e];
            offsets[b*128+e]=slot;
            slot+=n;
        }
    }
};

inline void group_routes(sycl::queue& q,nvfp4::Workspace& ws,const int32_t* ids,int m,int32_t* offsets) {
    if (m < 9 || !offsets) {
        nvfp4::detail::launch_group(q,ws,ids,m*8,0,128, ::b70::prof_emit);
        return;
    }
    int blocks=(m*8+255)/256;
    auto stage=[&]<bool Scatter>() {
        prof_emit(q.submit([&](sycl::handler &h) {
            sycl::local_accessor<uint32_t,1> mask(1024,h);
            h.parallel_for(sycl::nd_range<1>(size_t(blocks)*256,256),
                           RouteBlock<Scatter>{{},ids,offsets,ws.tile_slot,m*8,mask});
        }));
    };
    stage.template operator()<false>();
    prof_emit(q.parallel_for(sycl::nd_range<1>(128,128),
              RouteOffsets{{},offsets,ws.ntiles,ws.tile_exp,ws.tile_n,blocks}));
    stage.template operator()<true>();
}

// An SG16 gathers eight routed rows of sixteen features. Each output plane is
// one subgroup block write, matching the contiguous DPAS-A block reads in GU.
struct GatherExpertParts : dense_detail::KernelProperties {
    const float *x;
    const int32_t *ntiles, *counts, *slots;
    uint16_t *parts;

    void operator()(sycl::nd_item<2> it) const {
#ifdef __SYCL_DEVICE_ONLY__
        constexpr int width = 2304, steps = width / 16;
        const int tile = it.get_group(0);
        if (tile >= *ntiles) return;
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), group = it.get_global_id(1) / 16;
        const int step = group / 2, row = (group % 2) * 8;
        const int token = lane < 8 && row + lane < counts[tile] ? slots[tile * 16 + row + lane] / 8 : -1;
        b70nv_ushort8 high{}, middle{}, low{};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = sycl::select_from_group(sg, token, j);
            if (t >= 0) {
                uint16_t a, b, c;
                nvfp4::detail::split3(x[size_t(t) * width + 16 * step + lane], a, b, c);
                high[j] = a; middle[j] = b; low[j] = c;
            }
        }
        uint16_t *dst = parts + ((size_t(tile) * steps + step) * 3 * 16 + row) * 16;
        auto store = [](uint16_t *p, b70nv_ushort8 v) {
            auto ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                sycl::access::decorated::yes>(p);
            __spirv_SubgroupBlockWriteINTEL(ptr.get_decorated(), v);
        };
        store(dst, high); store(dst + 256, middle); store(dst + 512, low);
#else
        (void)it;
#endif
    }
};

inline void compact_prefill(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *gu, const uint8_t *dn,
                            const float *gs, const float *ds, const float *x, const int32_t *ids,
                            const float *wts, uint16_t *grouped_hidden, float *out, int m,
                            const uint32_t* gu_raw, const uint32_t* dn_raw, int32_t* offsets, bool skip_combine = false) {
    using namespace nvfp4::detail;
    constexpr int e = 2304, ff = 1152, k = 8, nexp = 128;
    if (!ws.parts || !grouped_hidden || !ws.y || (m >= 512 && gu_raw && dn_raw && !ws.hparts))
        throw std::invalid_argument("Inkling compact prefill workspace");
    const int mt = nvfp4::max_tiles_for(m,k,nexp);
    auto *prof = prof_sub_sink().acc;
    {
        ScopedProfSink sink(prof,"NV grouping");
        group_routes(q,ws,ids,m,offsets);
    }
    {
        ScopedProfSink sink(prof,"NV input split");
        prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(mt),size_t(e*2)},{1,256}),
                  GatherExpertParts{{},x,ws.ntiles,ws.tile_n,ws.tile_slot,ws.parts}));
    }
    auto bind = [&](auto &prod, const uint8_t *w, int rows, int cols) {
        prod.W = reinterpret_cast<const uint32_t*>(w);
        prod.estride = nvfp4::tile_words(rows,cols);
        prod.K = cols; prod.steps = cols/16; prod.nseg = (prod.steps + nvfp4::SEG-1)/nvfp4::SEG;
        prod.nw = seg_workers(prod.nseg,prod.GS);
        prod.tile_n = ws.tile_n; prod.tile_exp = ws.tile_exp; prod.tile_slot = ws.tile_slot; prod.ntiles = ws.ntiles;
    };
    if (m <= 32 && gu_raw && dn_raw) {
        // grids bounded by this step's tiles (mt, as the input split above), not the workspace capacity
        launch_wide_full_raw<KIND_GATEUP>(q, ws, reinterpret_cast<const uint32_t*>(gu), gu_raw,
                                          ff, e, ws.parts, grouped_hidden, nullptr, gs, mt, 4.0f, 25.0f, ::b70::prof_emit);
        launch_wide_full_raw<KIND_PLAIN>(q, ws, reinterpret_cast<const uint32_t*>(dn), dn_raw,
                                         e, ff, grouped_hidden, nullptr, ws.y, nullptr, mt, 4.0f, 25.0f, ::b70::prof_emit);
    } else if (m <= 32) {
        // Wide batches average only a few slots per expert. Pick DPAS 1/2/4/8 from each tile's live count and skip
        // the second RC8 half when it is empty; the partial layout and ascending segment folds are unchanged.
        ProdK<8,2,KIND_GATEUP,ROWS_TILES,1,1,0,true,true> gate;
        bind(gate, gu, 2*ff, e);
        gate.nout = ff; gate.P = ws.parts; gate.Hp = grouped_hidden; gate.escale = gs;
        launch_prod(q,gate,mt,ff/16, ::b70::prof_emit);
        ProdK<8,2,KIND_PLAIN,ROWS_TILES,1,1,0,true,true> down;
        bind(down, dn, e, ff);
        down.nout = e; down.P = grouped_hidden; down.Y = ws.y; down.ldy = e;
        launch_prod(q,down,mt,e/16, ::b70::prof_emit);
    } else if (m >= 512 && gu_raw && dn_raw) {
        const int max_super = (m*k)/64 + nexp;
        // During prefill, the small-M hidden parts are available for the plan.
        compact_super_plan(q,ws);
        {
            ScopedProfSink sink(prof,"NV gate and up");
            compact_super<true>(q,ws,gu,ws.parts,grouped_hidden,gs,max_super,gu_raw);
        }
        ScopedProfSink sink(prof,"NV down");
        compact_super<false>(q,ws,dn,grouped_hidden,grouped_hidden,gs,max_super,dn_raw);
    } else {
        compact_prefill_detail::GateTile gate;
        bind(gate, gu, 2*ff, e);
        gate.nout = ff; gate.P = ws.parts; gate.Hp = grouped_hidden; gate.escale = gs;
        launch_prod(q,gate,mt,ff/16, ::b70::prof_emit);
        ProdK<8,2,KIND_PLAIN,ROWS_TILES,1,1,0,true> down;
        bind(down, dn, e, ff);
        down.nout = e; down.P = grouped_hidden; down.Y = ws.y; down.ldy = e;
        launch_prod(q,down,mt,e/16, ::b70::prof_emit);
    }
    if (skip_combine) return;  // exact TP exchanges the unweighted slot rows in ws.y
    CombineK combine;
    combine.Y=ws.y; combine.ids=ids; combine.wts=wts; combine.escale=ds; combine.out=out;
    combine.M=m; combine.top_k=k; combine.E=e; combine.exp_hi=nexp; combine.full=true;
    prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(m),size_t(e)}, {1,256}),combine));
}

namespace general_expert_detail {

template <uint32_t T>
inline float dot(sycl::sub_group sg, int lane, const uint8_t* wrow, const float* x, int K,
                 const iquant_detail::DeviceLut* lut) {
    if constexpr (T == GGML_Q2_0) {
        return sycl::reduce_over_group(sg, iquant_detail::q20_lane(wrow, x, K, lane), sycl::plus<float>());
    } else if constexpr (T == GGML_IQ1_S || T == GGML_IQ1_M || T == GGML_IQ2_XXS ||
                         T == GGML_IQ2_XS || T == GGML_IQ2_S) {
        float acc = 0.0f;
        for (int b = 0; b < K / 256; ++b)
            iquant_detail::accumulate_moe_block<T>(wrow + static_cast<size_t>(b) * iquant_detail::block_bytes(T),
                                                   lut, x, b * 256, lane, acc);
        return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    } else {
        float acc = 0.0f;
        for (int k = lane; k < K; k += 16) {
            float w;
            if constexpr (T == GGML_Q5_0) {
                const uint8_t* block = wrow + size_t(k / 32) * 22;
                w = dense_detail::half_at(block) * expert_detail::signed_code<T>(block, 0, k % 32);
            } else {
                w = dense_detail::value<T>(wrow, k);
            }
            acc = sycl::fma(w, x[k], acc);
        }
        return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    }
}

template <uint32_t T>
struct GateUp : iquant_detail::Q20Props {
    const uint8_t* W;
    const float* X;
    const int32_t* ids;
    const float* gs;
    float* H;
    const iquant_detail::DeviceLut* lut;
    size_t rb, eb, jobs;
    int FF, K;
    float beta, lb;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * iquant_detail::WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int ff = static_cast<int>(job % static_cast<size_t>(FF));
        const size_t mk = job / static_cast<size_t>(FF);
        const int m = static_cast<int>(mk / 8);
        const int eid = ids[mk];
        const int lane = static_cast<int>(sg.get_local_linear_id());
        if (static_cast<unsigned>(eid) >= 128) {
            if (lane == 0) H[mk * static_cast<size_t>(FF) + ff] = 0;
            return;
        }
        const uint8_t* base = W + static_cast<size_t>(eid) * eb;
        const float* x = X + static_cast<size_t>(m) * K;
        const float gv = dot<T>(sg, lane, base + static_cast<size_t>(ff) * rb, x, K, lut);
        const float uv = dot<T>(sg, lane, base + static_cast<size_t>(FF + ff) * rb, x, K, lut);
        if (lane == 0)
            H[mk * static_cast<size_t>(FF) + ff] = nvfp4::detail::act_eval(
                static_cast<int>(nvfp4::Act::SITU), gv, uv, gs ? gs[eid] : 0.0f, gs != nullptr, beta, lb);
    }
};

template <uint32_t T>
struct Down : iquant_detail::Q20Props {
    const uint8_t* W;
    const float* H;
    const int32_t* ids;
    const float* wts;
    const float* ds;
    float* out;
    const iquant_detail::DeviceLut* lut;
    size_t rb, eb, jobs;
    int top_k, E, FF;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * iquant_detail::WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row = static_cast<int>(job % static_cast<size_t>(E));
        const int m = static_cast<int>(job / static_cast<size_t>(E));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        float sum = 0.0f;
        bool first = true;
        for (int k = 0; k < top_k; ++k) {
            const size_t mk = static_cast<size_t>(m) * top_k + k;
            const int eid = ids[mk];
            if (static_cast<unsigned>(eid) >= 128) continue;
            const float vdot = dot<T>(sg, lane, W + static_cast<size_t>(eid) * eb + static_cast<size_t>(row) * rb,
                                      H + mk * static_cast<size_t>(FF), FF, lut);
            if (lane == 0) {
                float v = vdot;
                if (ds) v = v * ds[eid];
                v = v * wts[mk];
                sum = first ? v : sum + v;
                first = false;
            }
        }
        if (lane == 0) out[static_cast<size_t>(m) * E + row] = sum;
    }
};

template <uint32_t T>
inline void gate(sycl::queue& q, const uint8_t* W, const float* gs, const float* X,
                 const int32_t* ids, float* H, int M, int FF, int K, float beta, float lb,
                 const iquant_detail::DeviceLut* lut) {
    const size_t rb = ggml_row_bytes(T, K), eb = rb * static_cast<size_t>(2 * FF);
    const size_t jobs = static_cast<size_t>(M) * 8 * FF;
    iquant_detail::launch_nd(q, jobs, GateUp<T>{{}, W, X, ids, gs, H, lut, rb, eb, jobs, FF, K, beta, lb});
}

template <uint32_t T>
inline void down(sycl::queue& q, const uint8_t* W, const float* ds, const float* H,
                 const int32_t* ids, const float* wts, float* out, int M, int E, int FF,
                 const iquant_detail::DeviceLut* lut) {
    const size_t rb = ggml_row_bytes(T, FF), eb = rb * static_cast<size_t>(E);
    const size_t jobs = static_cast<size_t>(M) * E;
    iquant_detail::launch_nd(q, jobs, Down<T>{{}, W, H, ids, wts, ds, out, lut, rb, eb, jobs, 8, E, FF});
}

} // namespace general_expert_detail

// Raw GGUF experts for non-NVFP4 Inkling quantizations. Gate/up rows are the GGUF's
// [expert][gate 0..FF | up FF..2*FF] layout; every row uses the same dot path for every M.
inline void general_experts(sycl::queue& q, const uint8_t* gu, uint32_t gt,
                            const uint8_t* dn, uint32_t dt, const float* gs, const float* ds,
                            const float* X, const int32_t* ids, const float* wts,
                            float* H, float* out, int M, int E, int FF, float beta, float lb,
                            const iquant_detail::DeviceLut* general_lut = nullptr) {
    if (!q.is_in_order() || !gu || !dn || !X || !ids || !wts || !H || !out ||
        M <= 0 || M > std::numeric_limits<int>::max() / 8 || E <= 0 || E > 2304 ||
        FF <= 0 || FF > 1152 || !std::isfinite(beta) || beta <= 0.0f || !std::isfinite(lb))
        throw std::invalid_argument("Inkling general expert inputs");
    auto uses_grid = [](uint32_t t) {
        return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS ||
               t == GGML_IQ2_XS || t == GGML_IQ2_S;
    };
    auto valid = [&](uint32_t t) {
        return uses_grid(t) || t == GGML_Q2_0 || t == GGML_Q8_0 || t == GGML_Q4_K ||
               t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_BF16 || t == GGML_F16 ||
               t == GGML_F32 || t == GGML_IQ4_XS || t == GGML_IQ4_NL;
    };
    if (!valid(gt) || (!valid(dt) && dt != GGML_Q5_0) ||
        E % ggml_block_elems(gt) || FF % ggml_block_elems(dt))
        throw std::invalid_argument("Inkling general expert weight type or block dimensions");
    const iquant_detail::DeviceLut* lut = general_lut;
    if (!lut && (uses_grid(gt) || uses_grid(dt))) {
        lut = iquant_detail::device_lut(q);
        if (!lut) throw std::runtime_error("Inkling I-quant table allocation failed");
    }
    auto gate = [&]<uint32_t T>() {
        general_expert_detail::gate<T>(q, gu, gs, X, ids, H, M, FF, E, beta, lb, lut);
    };
    switch (gt) {
        case GGML_Q8_0: gate.template operator()<GGML_Q8_0>(); break;
        case GGML_Q4_K: gate.template operator()<GGML_Q4_K>(); break;
        case GGML_Q5_K: gate.template operator()<GGML_Q5_K>(); break;
        case GGML_Q6_K: gate.template operator()<GGML_Q6_K>(); break;
        case GGML_BF16: gate.template operator()<GGML_BF16>(); break;
        case GGML_F16: gate.template operator()<GGML_F16>(); break;
        case GGML_F32: gate.template operator()<GGML_F32>(); break;
        case GGML_IQ4_XS: gate.template operator()<GGML_IQ4_XS>(); break;
        case GGML_IQ4_NL: gate.template operator()<GGML_IQ4_NL>(); break;
        case GGML_IQ2_XXS: gate.template operator()<GGML_IQ2_XXS>(); break;
        case GGML_IQ2_XS: gate.template operator()<GGML_IQ2_XS>(); break;
        case GGML_IQ2_S: gate.template operator()<GGML_IQ2_S>(); break;
        case GGML_IQ1_M: gate.template operator()<GGML_IQ1_M>(); break;
        case GGML_IQ1_S: gate.template operator()<GGML_IQ1_S>(); break;
        case GGML_Q2_0: gate.template operator()<GGML_Q2_0>(); break;
        default: throw std::invalid_argument("Inkling general gate/up weight type");
    }
    auto down = [&]<uint32_t T>() {
        general_expert_detail::down<T>(q, dn, ds, H, ids, wts, out, M, E, FF, lut);
    };
    switch (dt) {
        case GGML_Q8_0: down.template operator()<GGML_Q8_0>(); break;
        case GGML_Q5_0: down.template operator()<GGML_Q5_0>(); break;
        case GGML_Q4_K: down.template operator()<GGML_Q4_K>(); break;
        case GGML_Q5_K: down.template operator()<GGML_Q5_K>(); break;
        case GGML_Q6_K: down.template operator()<GGML_Q6_K>(); break;
        case GGML_BF16: down.template operator()<GGML_BF16>(); break;
        case GGML_F16: down.template operator()<GGML_F16>(); break;
        case GGML_F32: down.template operator()<GGML_F32>(); break;
        case GGML_IQ4_XS: down.template operator()<GGML_IQ4_XS>(); break;
        case GGML_IQ4_NL: down.template operator()<GGML_IQ4_NL>(); break;
        case GGML_IQ2_XXS: down.template operator()<GGML_IQ2_XXS>(); break;
        case GGML_IQ2_XS: down.template operator()<GGML_IQ2_XS>(); break;
        case GGML_IQ2_S: down.template operator()<GGML_IQ2_S>(); break;
        case GGML_IQ1_M: down.template operator()<GGML_IQ1_M>(); break;
        case GGML_IQ1_S: down.template operator()<GGML_IQ1_S>(); break;
        case GGML_Q2_0: down.template operator()<GGML_Q2_0>(); break;
        default: throw std::invalid_argument("Inkling general down weight type");
    }
}

// write_y: the fused one-token NVFP4 down kernel also stores the per-slot rows in ws.y (the exact sums of
// expert-sharded TP read them; every other path stores them anyway). Default off: one card needs only `out`.
inline void experts(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *gu, int gt, const uint8_t *dn, int dt,
                                const float *gs, const float *ds, const float *X, const int32_t *ids, const float *wt,
                                float *H, float *out, int M, int E, int FF, float beta, float lb,
                                nvfp4::WeightFormat format = nvfp4::WeightFormat::NVT, int32_t* group_offsets = nullptr,
                                bool write_y = false, bool skip_combine = false) {
    if (!gu || !dn || !X || !ids || !wt || !H || !out || E != 2304 || FF != 1152 ||
        M < 1 || M > ws.max_tokens || M > std::numeric_limits<int>::max() / 8 || ws.max_k < E ||
        ws.max_n < E || ws.n_exp != 128 || ws.top_k != 8 || !ws.y || !ws.ntiles || !ws.tile_n ||
        !ws.tile_exp || !ws.tile_slot || !ws.parts || !ws.xparts || !ws.hparts || !ws.lead ||
        !q.is_in_order() || !std::isfinite(beta) || beta <= 0.0f || !std::isfinite(lb))
        throw std::invalid_argument("Inkling expert inputs");
    if (ws.max_tiles < nvfp4::max_tiles_for(M, 8, 128)) throw std::invalid_argument("Inkling expert workspace capacity");
    if (gt == GGML_NVFP4 && dt == GGML_NVFP4) {
        nvfp4::launch_nvfp4_moe_gate_up_act(q, &ws, reinterpret_cast<const uint32_t*>(gu), X,
            ids, gs, H, M, 8, FF, E, {nvfp4::Act::SITU, beta, lb}, 0, 128, false, format, nullptr, false, ::b70::prof_emit);
        nvfp4::launch_nvfp4_moe_down_reduce(q, &ws, reinterpret_cast<const uint32_t*>(dn), H,
            ids, wt, ds, out, M, 8, E, FF, false, 0, 128, true, format, write_y, nullptr, skip_combine, ::b70::prof_emit);
        return;
    }
    if (!(gt == GGML_Q4_K || gt == GGML_Q5_K || gt == GGML_IQ4_XS) || !(dt == GGML_Q5_0 || dt == GGML_IQ4_NL))
        throw std::invalid_argument("Inkling packed tail weight formats");
    if (gt != GGML_IQ4_XS) {
        const size_t count = size_t(M) * (E / 32);
        prof_emit(q.parallel_for(sycl::nd_range<1>((count + 15) / 16 * 16,16), expert_detail::CompensatedSum{X, ws.y, count}));
    }
    auto run = [&]<int R>() {
        using namespace expert_fast_detail;
        if (gt == GGML_IQ4_XS) project<R,true,GGML_IQ4_XS>(q,ws,gu,X,nullptr,gs,ids,H,M,FF,E,beta,lb);
        else if (gt == GGML_Q5_K) project<R,true,GGML_Q5_K>(q,ws,gu,X,ws.y,gs,ids,H,M,FF,E,beta,lb);
        else project<R,true,GGML_Q4_K>(q,ws,gu,X,ws.y,gs,ids,H,M,FF,E,beta,lb);
        if (dt == GGML_IQ4_NL) project<R,false,GGML_IQ4_NL>(q,ws,dn,H,nullptr,nullptr,ids,ws.y,M,E,FF,beta,lb);
        else project<R,false,GGML_Q5_0>(q,ws,dn,H,nullptr,nullptr,ids,ws.y,M,E,FF,beta,lb);
    };
    if (M == 1) run.template operator()<1>();
    else if (M <= 8) {
        nvfp4::detail::launch_group(q,ws,ids,M*8,0,128, ::b70::prof_emit);
        using namespace expert_fast_detail;
        if (gt == GGML_IQ4_XS) check_project<true,GGML_IQ4_XS>(q,ws,gu,X,nullptr,gs,H,M,FF,E,beta,lb);
        else if (gt == GGML_Q5_K) check_project<true,GGML_Q5_K>(q,ws,gu,X,ws.y,gs,H,M,FF,E,beta,lb);
        else check_project<true,GGML_Q4_K>(q,ws,gu,X,ws.y,gs,H,M,FF,E,beta,lb);
        if (dt == GGML_IQ4_NL) check_project<false,GGML_IQ4_NL>(q,ws,dn,H,nullptr,nullptr,ws.y,M,E,FF,beta,lb);
        else check_project<false,GGML_Q5_0>(q,ws,dn,H,nullptr,nullptr,ws.y,M,E,FF,beta,lb);
    } else {
        if (M >= 256 && group_offsets) group_routes(q,ws,ids,M,group_offsets);
        else nvfp4::detail::launch_group(q,ws,ids,M*8,0,128, ::b70::prof_emit);
        if (M <= 32) {
            using namespace expert_fast_detail;
            if (gt == GGML_IQ4_XS) wide_project<true,GGML_IQ4_XS>(q,ws,gu,X,nullptr,gs,H,M,FF,E,beta,lb);
            else if (gt == GGML_Q5_K) wide_project<true,GGML_Q5_K>(q,ws,gu,X,ws.y,gs,H,M,FF,E,beta,lb);
            else wide_project<true,GGML_Q4_K>(q,ws,gu,X,ws.y,gs,H,M,FF,E,beta,lb);
            if (dt == GGML_IQ4_NL) wide_project<false,GGML_IQ4_NL>(q,ws,dn,H,nullptr,nullptr,ws.y,M,E,FF,beta,lb);
            else wide_project<false,GGML_Q5_0>(q,ws,dn,H,nullptr,nullptr,ws.y,M,E,FF,beta,lb);
        } else run.template operator()<8>();
    }
    if (skip_combine && write_y) return;  // packed tail down already populated ws.y
    nvfp4::detail::CombineK combine;
    combine.Y=ws.y; combine.ids=ids; combine.wts=wt; combine.escale=ds; combine.out=out;
    combine.M=M; combine.top_k=8; combine.E=E; combine.exp_hi=128; combine.full=true;
    prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(M),size_t(E)}, {1,256}),combine));
}
} // namespace b70::inkling_ops

// The scalar GGUF contract partitions K into 32-product FMAs, then sums chunks
// by lane before the XOR fold. Group four consecutive K values for vector
// loads and interleave the sixteen lane chunks. This also fits the short final
// group (2304 columns end with eight chunks).
namespace b70::inkling_ops {
inline bool exact_high16(const uint8_t *raw, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, raw + 4 * i, sizeof(bits));
        if (bits & 0xffffu) return false;
    }
    return true;
}

inline void pack_scalar_rows(uint32_t type, const uint8_t *raw, int rows, int cols,
                             bool high16, uint8_t *packed) {
    if ((type != GGML_F32 && type != GGML_Q5_K) || !raw || !packed ||
        rows < 1 || cols < 1 || cols % (type == GGML_Q5_K ? 256 : 32) ||
        (high16 && type != GGML_F32))
        throw std::invalid_argument("Inkling scalar row packing");
    const size_t rb = ggml_row_bytes(type, cols);
    for (int row = 0; row < rows; ++row) {
        const uint8_t *w = raw + row * rb;
        for (int chunk = 0; chunk < cols / 32; ++chunk) {
            const int turn = chunk / 16, lane = chunk % 16;
            const int span = std::min(16, cols / 32 - 16 * turn);
            for (int i = 0; i < 32; ++i) {
                const int k = chunk * 32 + i;
                uint32_t bits;
                if (type == GGML_Q5_K)
                    bits = std::bit_cast<uint32_t>(dense_detail::value<GGML_Q5_K>(w, k));
                else std::memcpy(&bits, w + 4 * k, sizeof(bits));
                const size_t dst = size_t(row) * cols + turn * 512 + (i / 4 * span + lane) * 4 + i % 4;
                if (high16) {
                    if (bits & 0xffffu) throw std::invalid_argument("Inexact Inkling router high halves");
                    const uint16_t half = uint16_t(bits >> 16);
                    std::memcpy(packed + 2 * dst, &half, sizeof(half));
                } else std::memcpy(packed + 4 * dst, &bits, sizeof(bits));
            }
        }
    }
}

namespace dense_detail {
template<bool High>
inline sycl::float4 scalar_weights4(const uint8_t *w, size_t i) {
    if constexpr (High) {
        auto v = reinterpret_cast<const sycl::ushort4 *>(w)[i / 4];
        return sycl::bit_cast<sycl::float4>(v.template convert<uint32_t>() << 16);
    } else return reinterpret_cast<const sycl::float4 *>(w)[i / 4];
}

template<bool High>
struct ScalarOne : KernelProperties {
    const uint8_t *weights;
    const float *input;
    float *out;
    int cols;
    sycl::local_accessor<float,1> partial;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int turn = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int row = it.get_group_linear_id(), nc = cols / 32;
        const int span = sycl::min(16,nc - 16 * turn);
        float part = 0.f;
        if (lane < span) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto w = scalar_weights4<High>(weights, size_t(row) * cols + 512 * turn + (i * span + lane) * 4);
                const auto x = reinterpret_cast<const sycl::float4 *>(input)[(16 * turn + lane) * 8 + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) part = sycl::fma(w[j], x[j], part);
            }
        }
        partial[turn * 16 + lane] = part;
        sycl::group_barrier(it.get_group());
        if (turn) return;
        float sum = 0.f;
        for (int j = 0; j * 16 + lane < nc; ++j) sum += partial[j * 16 + lane];
#pragma unroll
        for (int d = 8; d; d /= 2) sum += sycl::permute_group_by_xor(sg, sum, d);
        if (!lane) out[row] = sum;
    }
};

// Compute sixteen tokens per subgroup. Reverse the four chunk-index bits so
// the adjacent binary-tree additions replay the original SG16 XOR reduction.
struct ScalarInputTile : KernelProperties {
    const float* x;
    float *tiles;
    int m,cols;
    void operator()(sycl::nd_item<2> it) const {
        const int t0=it.get_group(0)*16, i=it.get_global_id(1), col=i/16, lane=i%16;
        tiles[(size_t(it.get_group(0))*cols+col)*16+lane]=
            t0+lane<m ? x[size_t(t0+lane)*cols+col] : 0.f;
    }
};

template<bool High> struct ScalarPrompt : KernelProperties {
    const uint8_t *weights;
    const float *tiles;
    float *out;
    int m,rows,cols;
    void operator()(sycl::nd_item<2> it) const {
#ifdef __SYCL_DEVICE_ONLY__
        const auto sg=it.get_sub_group();
        const int lane=sg.get_local_linear_id(), t0=it.get_group(0)*16;
        constexpr int nr=4;
        const int r0=(it.get_group(1)*32+sg.get_group_linear_id())*nr;
        if (r0>=rows) return;
        const float *in=tiles+size_t(t0)*cols;
        const int chunks=cols/32;
        float tree[nr][4]{}, result[nr]{};
        #pragma unroll
        for(int vi=0;vi<16;++vi) {
            int v=((vi&1)<<3)|((vi&2)<<1)|((vi&4)>>1)|((vi&8)>>3);
            float a[nr]{};
            for (int ck=v;ck<chunks;ck+=16) {
                const int span=sycl::min(16,chunks-(ck/16)*16);
                float lo[nr],hi[nr],part[nr]{};
                #pragma unroll
                for (int r=0;r<nr;++r) {
                    const size_t row=size_t(r0+r)*cols+(ck/16)*512+v*4;
                    const size_t p=row+(lane/4)*span*4+lane%4;
                    if constexpr(High) {
                        const auto *w=reinterpret_cast<const uint16_t*>(weights);
                        lo[r]=sycl::bit_cast<float>(uint32_t(w[p])<<16);
                        hi[r]=sycl::bit_cast<float>(uint32_t(w[p+16*span])<<16);
                    } else {
                        const auto *w=reinterpret_cast<const float*>(weights);
                        lo[r]=w[p]; hi[r]=w[p+16*span];
                    }
                }
                #pragma unroll
                for(int b=0;b<4;++b) {
                    auto *src=reinterpret_cast<const uint32_t*>(in+(ck*32+b*8)*16);
                    const auto x=sycl::bit_cast<b70nv_float8>(weight_block<b70nv_uint8>(src,lane));
                    #pragma unroll
                    for(int j=0;j<8;++j) {
                        #pragma unroll
                        for(int r=0;r<nr;++r) {
                            const float w=sycl::select_from_group(sg,b<2?lo[r]:hi[r],b%2*8+j);
                            part[r]=sycl::fma(w,x[j],part[r]);
                        }
                    }
                }
                #pragma unroll
                for(int r=0;r<nr;++r) a[r]+=part[r];
            }
            #pragma unroll
            for(int r=0;r<nr;++r) {
                float p=a[r];
                #pragma unroll
                for(int lev=0;lev<4;++lev) {
                    if (((vi+1)&((1<<lev)-1))!=0) break;
                    if ((vi&(1<<lev))==0) {tree[r][lev]=p;break;}
                    p=tree[r][lev]+p;
                }
                if(vi==15) result[r]=p;
            }
        }
        if(t0+lane<m) {
            #pragma unroll
            for(int r=0;r<nr;++r) out[size_t(t0+lane)*rows+r0+r]=result[r];
        }
#else
        (void)it;
#endif
    }
};

template<bool High, int MT = 4, int NR = 2>
struct ScalarTile : KernelProperties {
    const uint8_t *weights;
    const float *input;
    float *out;
    int cols, rows, M;
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), t0 = it.get_group(0) * MT;
        const int row0 = (it.get_group(1) * 4 + sg.get_group_linear_id()) * NR;
        if (row0 >= rows) return;
        float total[NR][MT]{};
        const int nc = cols / 32;
        for (int turn = 0; 16 * turn + lane < nc; ++turn) {
            const int span = sycl::min(16,nc - 16 * turn);
            float part[NR][MT]{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sycl::float4 w[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    w[r] = scalar_weights4<High>(weights, size_t(row0 + r) * cols + 512 * turn + (i * span + lane) * 4);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const auto *x = input + size_t(sycl::min(t0 + t,M-1)) * cols;
                    const auto xv = reinterpret_cast<const sycl::float4 *>(x)[(16 * turn + lane) * 8 + i];
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) part[r][t] = sycl::fma(w[r][j], xv[j], part[r][t]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r)
#pragma unroll
                for (int t = 0; t < MT; ++t) total[r][t] += part[r][t];
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                float sum = total[r][t];
#pragma unroll
                for (int d = 8; d; d /= 2) sum += sycl::permute_group_by_xor(sg,sum,d);
                if (!lane && t0+t < M) out[size_t(t0+t)*rows+row0+r] = sum;
            }
        }
    }
};
} // namespace dense_detail

inline void packed_scalar(sycl::queue &q, const uint8_t *w, bool high16, int rows,
                          int cols, const float *x, int M, float *y, float* tile_workspace=nullptr) {
    if (!w || !x || !y || rows < 2 || rows % 2 || cols < 32 || cols > 4096 || cols % 32 || M < 1)
        throw std::invalid_argument("Inkling packed scalar projection");
    auto launch = [&]<bool High>() {
        if (M == 1) {
            const size_t wg = size_t((cols + 511) / 512) * 16;
            prof_emit(q.submit([&](sycl::handler &h) {
                sycl::local_accessor<float,1> partial(wg,h);
                h.parallel_for(sycl::nd_range<1>(size_t(rows)*wg,wg),
                    dense_detail::ScalarOne<High>{{},w,x,y,cols,partial});
            }));
        } else if (M >= 128 && rows%4==0 && tile_workspace) {
            const size_t nt=(size_t(M)+15)/16;
            prof_emit(q.parallel_for(sycl::nd_range<2>({nt,size_t(cols)*16},{1,256}),
                      dense_detail::ScalarInputTile{{},x,tile_workspace,M,cols}));
            const size_t ng=(size_t(rows)+127)/128;
            prof_emit(q.parallel_for(sycl::nd_range<2>({nt,ng*512},{1,512}),
                      dense_detail::ScalarPrompt<High>{{},w,tile_workspace,y,M,rows,cols}));
        } else {
            const size_t ng = (size_t(rows)+7)/8, nt = (size_t(M)+3)/4;
            prof_emit(q.parallel_for(sycl::nd_range<2>({nt,ng*64},{1,64}),
                dense_detail::ScalarTile<High>{{},w,x,y,cols,rows,M}));
        }
    };
    if (high16) launch.template operator()<true>();
    else launch.template operator()<false>();
}
} // namespace b70::inkling_ops
#endif // B70_SHARED_HOST_ONLY
