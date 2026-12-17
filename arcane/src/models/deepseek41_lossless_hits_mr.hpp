#pragma once
// Wave-21M candidate 1: exact multi-hit reuse, 64 single-hit rows/WG, packed IQ1 LUTs.
// The per-row FP32 mac chain and subgroup butterfly reduction are unchanged.
// Wave-22G: -DB70_SHARED_HOST_ONLY exposes only the SYCL-free policy and prefill plan grouping.
#ifdef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#include "dsv41_ep.hpp"
#else
#include "deepseek41_moe_hits.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace b70::dsv41_lossless_hits_mr {

enum class Pass { gate_up, down };

inline constexpr bool supported_format(uint32_t type) noexcept {
    return type == GGML_IQ1_M || type == GGML_IQ1_S || type == GGML_IQ2_XXS ||
           type == GGML_IQ2_XS || type == GGML_IQ2_S || type == GGML_IQ3_XXS;
}

// A caller supplies its matched cold-DRAM ABBA ratio for this format+pass.
// Ratios below 1.05 stay on the reference, whose effective ratio is 1.00.
inline constexpr bool eligible(uint32_t type, Pass pass, double speedup) noexcept {
    return supported_format(type) && (pass == Pass::gate_up || pass == Pass::down) && speedup >= 1.05;
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace detail {
using namespace b70::dsv41_hits_detail;
using b70::dsv41_graph_detail::HitKernelProperties;
using b70::iquant_detail::DeviceLut;

struct PackedIq1LutEntry {
    sycl::context ctx;
    sycl::device dev;
    const uint16_t* ptr;
};

inline const uint16_t* packed_iq1_lut(sycl::queue& q) {
    static std::mutex mu;
    static std::vector<PackedIq1LutEntry> cache;
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache)
        if (e.ctx == q.get_context() && e.dev == q.get_device()) return e.ptr;
    std::vector<uint16_t> host(2048);
    for (int i = 0; i < 2048; ++i) {
        const uint64_t grid = b70::iquant_detail::iq1s_grid[i];
        uint16_t packed = 0;
        for (int j = 0; j < 8; ++j) {
            const int value = static_cast<int>(static_cast<int8_t>((grid >> (8 * j)) & 255u)) + 1;
            packed |= uint16_t(value) << (2 * j);
        }
        host[i] = packed;
    }
    auto* p = sycl::malloc_device<uint16_t>(host.size(), q.get_device(), q.get_context());
    if (!p) throw std::runtime_error("DSV41 packed IQ1 LUT allocation failed");
    try {
        sycl::queue init_q(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
        init_q.memcpy(p, host.data(), host.size() * sizeof(uint16_t));
        init_q.wait_and_throw();
        cache.push_back({q.get_context(), q.get_device(), p});
    } catch (...) {
        sycl::free(p, q.get_context());
        throw;
    }
    return p;
}

template<uint32_t T>
struct Grid {
    using Type = typename HitsGridTraits<T>::T;
    static constexpr int N = HitsGridTraits<T>::N;
    static const Type* global(const DeviceLut* lut, const uint16_t*) { return HitsGridTraits<T>::global(lut); }
};

template<>
struct Grid<GGML_IQ1_M> {
    using Type = uint16_t;
    static constexpr int N = 2048;
    static const Type* global(const DeviceLut*, const uint16_t* packed) { return packed; }
};

template<>
struct Grid<GGML_IQ1_S> : Grid<GGML_IQ1_M> {};

template<uint32_t T, int MaxCnt>
struct Slm {
    alignas(16) float x[MaxCnt][16 * 17];
    typename Grid<T>::Type grid[Grid<T>::N];
};

template<uint32_t T, class GridT, class Visit>
[[gnu::always_inline]] inline void visit_block(const uint8_t* blk, const DeviceLut* lut, const GridT* gridt,
                                               int k0, int lane, Visit&& visit) {
    if constexpr (T != GGML_IQ1_M && T != GGML_IQ1_S) {
        b70::iquant_detail::visit_block_g<T, true>(blk, lut, gridt, k0, lane, visit);
    } else if constexpr (T == GGML_IQ1_S) {
        const int ib = lane >> 1;
        const int lbase = (lane & 1) * 2;
        const uint16_t qh = b70::iquant_detail::load_u16(blk + 34 + 2 * ib);
        const float dl = b70::iquant_detail::iq1s_scale(blk, qh);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const unsigned idx = blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
            const uint16_t packed = gridt[idx];
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int value = int((packed >> (2 * j)) & 3u) - 1;
                const float w = static_cast<float>(value) + delta;
                visit(k0 + ib * 32 + l * 8 + j, dl * w);
            }
        }
    } else {
        const int ib = lane >> 1;
        const int lbase = (lane & 1) * 2;
        const uint16_t sc0 = b70::iquant_detail::load_u16(blk + 48);
        const uint16_t sc1 = b70::iquant_detail::load_u16(blk + 50);
        const uint16_t sc2 = b70::iquant_detail::load_u16(blk + 52);
        const uint16_t sc3 = b70::iquant_detail::load_u16(blk + 54);
        const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) |
            ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = b70::iquant_detail::half_float(dbits);
        const uint16_t sc = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const int shift = 6 * (ib & 1);
        const float dl1 = d * static_cast<float>(2 * ((sc >> shift) & 7) + 1);
        const float dl2 = d * static_cast<float>(2 * ((sc >> (shift + 3)) & 7) + 1);
        const uint8_t qh0 = blk[32 + ib * 2];
        const uint8_t qh1 = blk[33 + ib * 2];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint8_t q = blk[ib * 4 + l];
            const uint8_t qh = (l < 2) ? qh0 : qh1;
            const uint32_t idx = static_cast<uint32_t>(q) |
                ((l & 1) ? ((static_cast<uint32_t>(qh) << 4) & 0x700u)
                         : ((static_cast<uint32_t>(qh) << 8) & 0x700u));
            const bool neg = (l & 1) ? ((qh & 0x80u) != 0) : ((qh & 0x08u) != 0);
            const float delta = neg ? -0.125f : 0.125f;
            const float dl = (l < 2) ? dl1 : dl2;
            const uint16_t packed = gridt[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int value = int((packed >> (2 * j)) & 3u) - 1;
                const float w = static_cast<float>(value) + delta;
                visit(k0 + ib * 32 + l * 8 + j, dl * w);
            }
        }
    }
}

template<uint32_t T>
struct SingleDot {
    const DeviceLut* lut;
    const typename Grid<T>::Type* gridt;
    int lane;
    const float* x;

    [[gnu::always_inline]] void operator()(const uint8_t* blk, int k0, float& acc) const {
        auto visit = [&](int k, float w) { acc = b70::mac(acc, w, x[k]); };
        visit_block<T>(blk, lut, gridt, k0, lane, visit);
    }
};

template<uint32_t T, int MaxCnt>
struct GroupDot {
    const DeviceLut* lut;
    const typename Grid<T>::Type* gridt;
    int lane;
    const float *sx0, *sx1, *sx2, *sx3;

    [[gnu::always_inline]] void operator()(const uint8_t* blk, int k0, float& a0, float& a1,
                                           float& a2, float& a3) const {
        const int k_lane = k0 + lane * 16;
        auto visit = [&](int k, float w) {
            const int idx = k - k_lane;
            a0 = b70::mac(a0, w, sx0[idx]);
            if constexpr (MaxCnt >= 2) a1 = b70::mac(a1, w, sx1[idx]);
            if constexpr (MaxCnt >= 3) a2 = b70::mac(a2, w, sx2[idx]);
            if constexpr (MaxCnt >= 4) a3 = b70::mac(a3, w, sx3[idx]);
        };
        visit_block<T>(blk, lut, gridt, k0, lane, visit);
    }
};

struct Layout {
    size_t rb, wgs_per_group, jobs_per_group, jobs;
    int n_groups;
    Layout(size_t row_bytes, int rows, int groups, int r) : rb(row_bytes), n_groups(groups) {
        const size_t row_tiles = b70::iquant_detail::ceil_div_sz(size_t(rows), size_t(r));
        wgs_per_group = b70::iquant_detail::ceil_div_sz(row_tiles, size_t(b70::iquant_detail::WG_SG));
        jobs_per_group = wgs_per_group * b70::iquant_detail::WG_SG;
        jobs = size_t(groups) * jobs_per_group;
    }
};

template<uint32_t T, int MaxCnt, int R>
struct GateUpKernel : HitKernelProperties {
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    Dsv41GateUpScalarPack36 spack;
    int FF, K;
    float clamp_limit;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;
    bool uniform_cnt;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = row0 < FF;
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto token = [&](int i) { return X + size_t(spack.token_idx.get(i)) * K; };
        const auto store = [&](int slot_idx, int r, float ag, float au) {
            const float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>());
            if (lane == 0 && row0 + r < FF) {
                const int slot = int(spack.meta_slot.get(slot_idx) & 0x3Fu);
                const float gg = sycl::fmin(gv, clamp_limit);
                const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                act_out[size_t(slot) * FF + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        };
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<Slm<T, MaxCnt>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        const float* x0 = token(gs);
        if constexpr (MaxCnt == 1) {
            sycl::group_barrier(it.get_group());
            if (!active) return;
            const SingleDot<T> dot{lut, slm.grid, lane, x0};
            float ag[R] = {}, au[R] = {};
            for (int b = 0; b < 20; ++b) {
                const size_t off = size_t(b) * hits_block_bytes(T);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r < FF ? row0 + r : row0;
                    dot(W_gate + le * exp_bytes_gate + size_t(row) * layout.rb + off, b * 256, ag[r]);
                    dot(W_up + le * exp_bytes_up + size_t(row) * layout.rb + off, b * 256, au[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) store(gs, r, ag[r], au[r]);
        } else {
            const int row_safe = active ? row0 : 0;
            const float* x1 = (MaxCnt >= 2 && cnt > 1) ? token(gs + 1) : x0;
            const float* x2 = (MaxCnt >= 3 && cnt > 2) ? token(gs + 2) : x0;
            const float* x3 = (MaxCnt >= 4 && cnt > 3) ? token(gs + 3) : x0;
            const int lane_slm = lane * 17;
            const GroupDot<T, MaxCnt> dot{lut, slm.grid, lane,
                &slm.x[0][lane_slm], &slm.x[MaxCnt >= 2 ? 1 : 0][lane_slm],
                &slm.x[MaxCnt >= 3 ? 2 : 0][lane_slm], &slm.x[MaxCnt >= 4 ? 3 : 0][lane_slm]};
            float ag[MaxCnt][R] = {}, au[MaxCnt][R] = {};
            const int i0 = tid, i1 = tid + 128;
            const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
            for (int b = 0; b < 20; ++b) {
                if (b > 0) sycl::group_barrier(it.get_group());
                const int k0 = b * 256;
                slm.x[0][s0] = x0[k0 + i0]; slm.x[0][s1] = x0[k0 + i1];
                if constexpr (MaxCnt >= 2) { slm.x[1][s0] = x1[k0 + i0]; slm.x[1][s1] = x1[k0 + i1]; }
                if constexpr (MaxCnt >= 3) { slm.x[2][s0] = x2[k0 + i0]; slm.x[2][s1] = x2[k0 + i1]; }
                if constexpr (MaxCnt >= 4) { slm.x[3][s0] = x3[k0 + i0]; slm.x[3][s1] = x3[k0 + i1]; }
                sycl::group_barrier(it.get_group());
                if (active) {
                    const size_t off = size_t(b) * hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* g = W_gate + le * exp_bytes_gate + size_t(row_safe + r) * layout.rb + off;
                        const uint8_t* u = W_up + le * exp_bytes_up + size_t(row_safe + r) * layout.rb + off;
                        dot(g, k0, ag[0][r], ag[MaxCnt >= 2 ? 1 : 0][r], ag[MaxCnt >= 3 ? 2 : 0][r],
                            ag[MaxCnt >= 4 ? 3 : 0][r]);
                        dot(u, k0, au[0][r], au[MaxCnt >= 2 ? 1 : 0][r], au[MaxCnt >= 3 ? 2 : 0][r],
                            au[MaxCnt >= 4 ? 3 : 0][r]);
                    }
                }
            }
            if (!active) return;
            #pragma unroll
            for (int c = 0; c < MaxCnt; ++c) if (cnt > c) {
                #pragma unroll
                for (int r = 0; r < R; ++r) store(gs + c, r, ag[c][r], au[c][r]);
            }
        }
    }
};

template<uint32_t T, int MaxCnt, int R>
struct DownKernel : HitKernelProperties {
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    Dsv41DownScalarPack36 spack;
    int E, FF;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;
    bool uniform_cnt;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG + sg.get_group_linear_id()) * R;
        const bool active = row0 < E;
        const int group = int(wg / layout.wgs_per_group);
        const size_t le = spack.local_expert.get(group);
        const uint16_t meta = spack.meta_slot.get(group);
        const int gs = int((meta >> 6) & 0x3Fu), cnt = int((meta >> 12) & 0xFu);
        const auto activation = [&](int i) { return act_in + size_t(spack.meta_slot.get(i) & 0x3Fu) * FF; };
        const auto store = [&](int slot_idx, int r, float acc) {
            const float dv = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0 && row0 + r < E) {
                const int oslot = int(spack.out_slot.get(slot_idx));
                out[size_t(oslot) * E + row0 + r] = dv * spack.weight.get(slot_idx);
            }
        };
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<Slm<T, MaxCnt>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        const float* x0 = activation(gs);
        if constexpr (MaxCnt == 1) {
            sycl::group_barrier(it.get_group());
            if (!active) return;
            const SingleDot<T> dot{lut, slm.grid, lane, x0};
            float acc[R] = {};
            for (int b = 0; b < 9; ++b) {
                const size_t off = size_t(b) * hits_block_bytes(T);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r < E ? row0 + r : row0;
                    dot(W_down + le * exp_bytes_down + size_t(row) * layout.rb + off, b * 256, acc[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) store(gs, r, acc[r]);
        } else {
            const int row_safe = active ? row0 : 0;
            const float* x1 = (MaxCnt >= 2 && cnt > 1) ? activation(gs + 1) : x0;
            const float* x2 = (MaxCnt >= 3 && cnt > 2) ? activation(gs + 2) : x0;
            const float* x3 = (MaxCnt >= 4 && cnt > 3) ? activation(gs + 3) : x0;
            const int lane_slm = lane * 17;
            const GroupDot<T, MaxCnt> dot{lut, slm.grid, lane,
                &slm.x[0][lane_slm], &slm.x[MaxCnt >= 2 ? 1 : 0][lane_slm],
                &slm.x[MaxCnt >= 3 ? 2 : 0][lane_slm], &slm.x[MaxCnt >= 4 ? 3 : 0][lane_slm]};
            float acc[MaxCnt][R] = {};
            const int i0 = tid, i1 = tid + 128;
            const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
            for (int b = 0; b < 9; ++b) {
                if (b > 0) sycl::group_barrier(it.get_group());
                const int k0 = b * 256;
                slm.x[0][s0] = x0[k0 + i0]; slm.x[0][s1] = x0[k0 + i1];
                if constexpr (MaxCnt >= 2) { slm.x[1][s0] = x1[k0 + i0]; slm.x[1][s1] = x1[k0 + i1]; }
                if constexpr (MaxCnt >= 3) { slm.x[2][s0] = x2[k0 + i0]; slm.x[2][s1] = x2[k0 + i1]; }
                if constexpr (MaxCnt >= 4) { slm.x[3][s0] = x3[k0 + i0]; slm.x[3][s1] = x3[k0 + i1]; }
                sycl::group_barrier(it.get_group());
                if (active) {
                    const size_t off = size_t(b) * hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        dot(W_down + le * exp_bytes_down + size_t(row_safe + r) * layout.rb + off, k0,
                            acc[0][r], acc[MaxCnt >= 2 ? 1 : 0][r], acc[MaxCnt >= 3 ? 2 : 0][r],
                            acc[MaxCnt >= 4 ? 3 : 0][r]);
                    }
                }
            }
            if (!active) return;
            #pragma unroll
            for (int c = 0; c < MaxCnt; ++c) if (cnt > c) {
                #pragma unroll
                for (int r = 0; r < R; ++r) store(gs + c, r, acc[c][r]);
            }
        }
    }
};

template<class Fn>
inline void dispatch_type(sycl::queue& q, uint32_t type, Fn fn) {
    const auto* lut = b70::iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("DSV41 I-quant LUT allocation failed");
    const uint16_t* packed = (type == GGML_IQ1_M || type == GGML_IQ1_S) ? packed_iq1_lut(q) : nullptr;
    if (type == GGML_IQ1_M) fn.template operator()<GGML_IQ1_M>(lut, packed);
    else if (type == GGML_IQ1_S) fn.template operator()<GGML_IQ1_S>(lut, packed);
    else if (type == GGML_IQ2_XXS) fn.template operator()<GGML_IQ2_XXS>(lut, packed);
    else if (type == GGML_IQ2_XS) fn.template operator()<GGML_IQ2_XS>(lut, packed);
    else if (type == GGML_IQ2_S) fn.template operator()<GGML_IQ2_S>(lut, packed);
    else fn.template operator()<GGML_IQ3_XXS>(lut, packed);
}

template<class Fn>
inline void dispatch_shape(int max_group_len, Fn fn) {
    if (max_group_len <= 1) fn.template operator()<1, 8>();
    else if (max_group_len == 2) fn.template operator()<2, 2>();
    else if (max_group_len == 3) fn.template operator()<3, 2>();
    else fn.template operator()<4, 2>();
}

inline sycl::event launch_nd(sycl::queue& q, size_t jobs, auto kernel) {
    const size_t groups = b70::iquant_detail::ceil_div_sz(jobs, size_t(b70::iquant_detail::WG_SG));
    return q.parallel_for(sycl::nd_range<1>(groups * 128, 128), kernel);
}
} // namespace detail
#endif

#ifndef B70_SHARED_HOST_ONLY
inline bool try_launch_dsv41_routed_hits_gate_up_clamp(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const Dsv41HitPack36& pack, int n_hits, int M, int n_local_experts, int FF, int K, float clamp_limit,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled()) {
#ifdef B70_XE_LPG
    return false;
#else
    if (!q.is_in_order() || FF != 2304 || K != 5120 || n_local_experts != 64 ||
        (wtype != GGML_IQ1_M && wtype != GGML_IQ1_S &&
         wtype != GGML_IQ2_XXS && wtype != GGML_IQ2_XS &&
         wtype != GGML_IQ2_S && wtype != GGML_IQ3_XXS)) return false;
    using namespace detail;
    const size_t rb = dsv41_hits_detail::validate(q, wtype, X, act_out, pack, n_hits, n_local_experts, FF, K, M, true);
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    const auto spack = make_gate_up_scalar_pack(gpack, n_hits);
    check_bank(W_gate, exp_bytes_gate, n_local_experts, rb, act_out, n_hits, FF);
    check_bank(W_up, exp_bytes_up, n_local_experts, rb, act_out, n_hits, FF);
    dispatch_shape(gpack.max_group_len, [&]<int MaxCnt, int R>() {
        const Layout layout(rb, FF, gpack.n_groups, R);
        dispatch_type(q, wtype, [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_nd(q, layout.jobs, GateUpKernel<T, MaxCnt, R>{{}, W_gate, W_up, exp_bytes_gate, exp_bytes_up,
                X, act_out, spack, FF, K, clamp_limit, layout, lut, packed, uniform_cnt});
        });
    });
    return true;
#endif
}

inline bool try_launch_dsv41_routed_hits_down_scale(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const Dsv41HitPack36& pack, int n_hits, int n_local_experts, int E, int FF,
    bool group_hits = dsv41_group_expert_hits_enabled(),
    bool uniform_cnt = dsv41_hits_uniform_cnt_enabled(),
    const uint16_t* out_slots = nullptr, int out_rows = 0) {
#ifdef B70_XE_LPG
    return false;
#else
    if (!q.is_in_order() || E != 5120 || FF != 2304 || n_local_experts != 64 ||
        (wtype != GGML_IQ1_M && wtype != GGML_IQ1_S &&
         wtype != GGML_IQ2_XXS && wtype != GGML_IQ2_XS &&
         wtype != GGML_IQ2_S && wtype != GGML_IQ3_XXS)) return false;
    using namespace detail;
    const size_t rb = dsv41_hits_detail::validate(q, wtype, act_in, out, pack, n_hits, n_local_experts, E, FF, n_hits, false);
    const int effective_out_rows = out_slots ? out_rows : n_hits;
    if (effective_out_rows < n_hits) throw std::invalid_argument("DSV41 invalid routed down output row extent");
    if (out_slots) {
        for (int j = 0; j < n_hits; ++j) {
            if (int(out_slots[j]) >= effective_out_rows) throw std::invalid_argument("DSV41 routed down out_slot out of range");
            for (int k = 0; k < j; ++k)
                if (out_slots[k] == out_slots[j]) throw std::invalid_argument("DSV41 routed down duplicate out_slot");
        }
        if (effective_out_rows > n_hits)
            dsv41::moe_detail::disjoint(out, dsv41::moe_detail::product(effective_out_rows, E), act_in,
                                        dsv41::moe_detail::product(n_hits, FF));
    }
    const auto gpack = make_grouped_hit_pack(pack, n_hits, group_hits);
    const auto spack = make_down_scalar_pack(gpack, n_hits, out_slots);
    check_bank(W_down, exp_bytes_down, n_local_experts, rb, out, effective_out_rows, E);
    dispatch_shape(gpack.max_group_len, [&]<int MaxCnt, int R>() {
        const Layout layout(rb, E, gpack.n_groups, R);
        dispatch_type(q, wtype, [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_nd(q, layout.jobs, DownKernel<T, MaxCnt, R>{{}, W_down, exp_bytes_down, act_in, out, spack,
                E, FF, layout, lut, packed, uniform_cnt});
        });
    });
    return true;
#endif
}
#endif // !B70_SHARED_HOST_ONLY

// Wave-21Y prefill: one launch over a fixed-capacity device metadata plan.
// This path is deliberately separate from the 36-hit decode/verify kernels.
inline constexpr int kMaxPrefillHits = 4096;
inline constexpr double prefill_speedup(uint32_t wtype, Pass pass) noexcept {
    const bool gate_up = pass == Pass::gate_up;
    if (pass != Pass::gate_up && pass != Pass::down) return 0.0;
    switch (wtype) {
        case GGML_IQ1_M:   return gate_up ? 1.153588 : 1.210967;
        case GGML_IQ1_S:   return gate_up ? 1.148495 : 1.115135;
        case GGML_IQ2_XXS: return gate_up ? 1.046541 : 1.027420;
        case GGML_IQ2_XS:  return gate_up ? 1.113040 : 1.104184;
        case GGML_IQ2_S:   return gate_up ? 1.214044 : 1.102835;
        case GGML_IQ3_XXS: return gate_up ? 1.037226 : 1.045136;
        default:           return 0.0;
    }
}

inline constexpr bool prefill_eligible(uint32_t wtype, Pass pass) noexcept {
    return supported_format(wtype) && (pass == Pass::gate_up || pass == Pass::down) &&
           prefill_speedup(wtype, pass) >= 1.05;
}

// Wave-22A hybrid per-pass policy. A block whose gate/up and down formats do not BOTH clear
// prefill_eligible still runs the pinned pair (prefill gate_up + prefill down, one plan upload)
// when the whole block's matched Card-4 cold-DRAM ABBA against the production global grouped
// 36-hit fallback (Zipf, 512 hits, minimum of two processes) is >= 1.03. Per-hit FP32 chains
// are unchanged, so the pair is 0-ULP against that fallback. The single-pass hybrids (prefill
// gate_up + grouped sliced down, sliced gate_up + prefill down) were measured and lose to the
// pair on every mix: test_dsv41_w22a_hybrid_moe_prefill_gpu.cpp.
inline constexpr double kPrefillPairThreshold = 1.03;
inline constexpr double prefill_pair_speedup(uint32_t gate, uint32_t down) noexcept {
    // Card 4, 2026-12-16: run 1 / run 2 PAIR block ratios, recorded value = floor(min).
    if (gate == GGML_IQ2_S && down == GGML_IQ3_XXS) return 1.105131;    // 1.1282 / 1.1051, gate_up-only
    if (gate == GGML_IQ1_S && down == GGML_IQ2_XXS) return 1.086524;    // 1.0919 / 1.0865, gate_up-only
    if (gate == GGML_IQ2_XXS && down == GGML_IQ2_S) return 1.056692;    // 1.0579 / 1.0567, down-only
    if (gate == GGML_IQ2_XXS && down == GGML_IQ3_XXS) return 1.045900;  // 1.0543 / 1.0459, neither pass
    return 0.0;
}

// Wave-21Z both-pass rule, widened by the measured block table when hybrid is on.
inline constexpr bool prefill_pair_eligible(uint32_t gate, uint32_t down, bool hybrid) noexcept {
    if (!supported_format(gate) || !supported_format(down)) return false;
    if (prefill_eligible(gate, Pass::gate_up) && prefill_eligible(down, Pass::down)) return true;
    return hybrid && prefill_pair_speedup(gate, down) >= kPrefillPairThreshold;
}
static_assert(!prefill_pair_eligible(GGML_Q2_K, GGML_IQ2_S, true) &&
              !prefill_pair_eligible(GGML_IQ2_S, GGML_Q2_K, true));
static_assert(prefill_pair_eligible(GGML_IQ2_S, GGML_IQ2_S, false) &&
              prefill_pair_eligible(GGML_IQ1_S, GGML_IQ2_XS, false));
static_assert(prefill_pair_eligible(GGML_IQ2_S, GGML_IQ3_XXS, true) &&
              !prefill_pair_eligible(GGML_IQ2_S, GGML_IQ3_XXS, false));

// Wave-22G hot-expert prefill bucket. With max=4 an expert carrying 5..32 hits in one prefill
// chunk is split into several groups that each re-read its weight rows; max=8 lets one launch
// group read them once for up to 8 hits. Each hit keeps its own FP32 mac chain in the same
// visit order and the same subgroup reduction, so outputs are bitwise the shipped max=4 ones.
// The recorded value is min(run 1, run 2) of matched Card-4 cold-DRAM ABBA (Zipf s=0.5, M=512,
// 512 hits/rank = EP=6 density, >= 256 MiB weight ring), hot8 vs the shipped max=4 prefill pass
// (test_dsv41_w22g_moe_prefill_hot8_gpu.cpp); M=256 (256 hits) must not regress either. It is
// 0.0 where a hot8 kernel spills or the pass was not measured. Enabled only at >= 1.03.
inline constexpr int kPrefillHot4Max = 4;
inline constexpr int kPrefillHot8Max = 8;
inline constexpr double kPrefillHot8Threshold = 1.03;
inline constexpr double prefill_hot8_speedup(uint32_t wtype, Pass pass) noexcept {
    const bool gate_up = pass == Pass::gate_up;
    if (pass != Pass::gate_up && pass != Pass::down) return 0.0;
    switch (wtype) {
        // Card 4, 2026-12-17, gate_up rows=2 / down rows=4: M=512 run 1 / run 2 (M=256 min).
        case GGML_IQ1_M:   return gate_up ? 1.180500 : 1.366800;  // 1.2016/1.1805 (1.106), 1.3807/1.3668 (1.191)
        case GGML_IQ1_S:   return gate_up ? 1.119700 : 1.354100;  // 1.1344/1.1197 (1.068), 1.3541/1.3745 (1.209)
        case GGML_IQ2_XXS: return gate_up ? 1.076400 : 1.210300;  // 1.0834/1.0764 (1.038), 1.2140/1.2103 (1.101)
        case GGML_IQ2_XS:  return gate_up ? 1.485700 : 1.526400;  // 1.4857/1.5263 (1.223), 1.5264/1.5672 (1.237)
        case GGML_IQ2_S:   return gate_up ? 1.222700 : 1.406900;  // 1.2227/1.2246 (1.109), 1.4069/1.4070 (1.180)
        case GGML_IQ3_XXS: return gate_up ? 1.259900 : 1.281800;  // 1.2912/1.2599 (1.140), 1.3038/1.2818 (1.152)
        default:           return 0.0;
    }
}
inline constexpr bool prefill_hot8_eligible(uint32_t wtype, Pass pass) noexcept {
    return supported_format(wtype) && (pass == Pass::gate_up || pass == Pass::down) &&
           prefill_hot8_speedup(wtype, pass) >= kPrefillHot8Threshold;
}
inline constexpr bool prefill_any_hot8(Pass pass) noexcept {
    for (uint32_t t : {GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS})
        if (prefill_hot8_eligible(t, pass)) return true;
    return false;
}
// B70_DSV41_LOSSLESS_HITS_PF_HOT8=0 forces the shipped max=4 grouping for every format and pass.
inline bool prefill_hot8_env_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_PF_HOT8");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline constexpr int prefill_hot_max(uint32_t wtype, Pass pass, bool hot8_env) noexcept {
    return hot8_env && prefill_hot8_eligible(wtype, pass) ? kPrefillHot8Max : kPrefillHot4Max;
}
inline int prefill_hot_max(uint32_t wtype, Pass pass) noexcept {
    return prefill_hot_max(wtype, pass, prefill_hot8_env_enabled());
}

// Wave-22J: WG_SG=16 (256 work-items) hot8 (5..8) and hot12 (9..12 where SlmHot12 <= 16 KiB).
inline constexpr int kPrefillHot12Max = 12;
inline constexpr size_t prefill_w22j_grid_bytes(uint32_t wtype) noexcept {
    switch (wtype) {
        case GGML_IQ1_M:
        case GGML_IQ1_S:   return 2048u * sizeof(uint16_t);  // 4096 B
        case GGML_IQ2_XXS: return 256u * sizeof(uint64_t);   // 2048 B
        case GGML_IQ2_XS:  return 512u * sizeof(uint64_t);   // 4096 B
        case GGML_IQ2_S:   return 1024u * sizeof(uint64_t);  // 8192 B
        case GGML_IQ3_XXS: return 256u * sizeof(uint32_t);   // 1024 B
        default:           return 65536u;
    }
}
inline constexpr bool prefill_w22j_hot12_fits(uint32_t wtype) noexcept {
    return size_t(kPrefillHot12Max) * 256u * sizeof(float) + prefill_w22j_grid_bytes(wtype) <= 16384u;
}
inline bool prefill_w22j_env_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_W22J");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline constexpr bool prefill_w22j_wg16_eligible(uint32_t wtype, Pass pass) noexcept {
    if (!prefill_hot8_eligible(wtype, pass)) return false;
    return supported_format(wtype);
}
inline constexpr bool prefill_w22j_hot12_eligible(uint32_t wtype, Pass pass) noexcept {
    return prefill_w22j_wg16_eligible(wtype, pass) && prefill_w22j_hot12_fits(wtype);
}
inline constexpr int prefill_w22j_hot_max(uint32_t wtype, Pass pass, bool hot8_env, bool w22j_env) noexcept {
    if (!hot8_env) return kPrefillHot4Max;
    if (!w22j_env || !prefill_w22j_wg16_eligible(wtype, pass)) return prefill_hot_max(wtype, pass, true);
    return prefill_w22j_hot12_eligible(wtype, pass) ? kPrefillHot12Max : kPrefillHot8Max;
}
static_assert(!prefill_w22j_hot12_fits(GGML_IQ2_S) && prefill_w22j_hot12_fits(GGML_IQ2_XXS) &&
              prefill_w22j_hot12_fits(GGML_IQ3_XXS));
static_assert(!prefill_hot8_eligible(GGML_Q2_K, Pass::gate_up) && !prefill_hot8_eligible(GGML_Q2_K, Pass::down));
static_assert(prefill_hot_max(GGML_IQ2_XXS, Pass::gate_up, false) == kPrefillHot4Max &&
              prefill_hot_max(GGML_IQ2_XXS, Pass::down, false) == kPrefillHot4Max);
static_assert(prefill_hot_max(GGML_IQ2_XXS, Pass::gate_up, true) == kPrefillHot8Max &&
              prefill_hot_max(GGML_IQ2_XXS, Pass::down, true) == kPrefillHot8Max);

// Wave-22K: a WG_SG=16 (16-thread) work-group is already thread-capped at 4 per Xe2 core (64 HW
// threads), so SLM up to 24,576 B (4 x 24 KiB = 96 KiB <= 128 KiB) costs no occupancy. That admits
// hot12 for IQ2_S (12 KiB x-cache + 8 KiB grid = 20,480 B) and hot16 (13..16 hits, 16 KiB x-cache +
// <= 8 KiB grid) for all six formats. Each hit keeps the Wave-22G/22J FP32 chain: 0-ULP.
// Recorded value: min(run 1, run 2) over every two-process Card-4 cold-DRAM ABBA cell of the tier
// (W22K=1 vs W22K=0, >= 256 MiB weight ring; hitsN and Zipf s=0.5 512 hits at M=512 and M=256),
// test_dsv41_w22k_moe_prefill_hot16_iq2s_gpu.cpp. A tier is enabled only at >= 1.05; 0.0 = gated out.
inline constexpr int kPrefillHot16Max = 16;
inline constexpr size_t kPrefillW22KSlmCap = 24576;
inline constexpr double kPrefillW22KThreshold = 1.05;
inline constexpr size_t prefill_w22k_slm_bytes(uint32_t wtype, int tier) noexcept {
    return size_t(tier) * 256u * sizeof(float) + prefill_w22j_grid_bytes(wtype);
}
inline constexpr double prefill_w22k_speedup(uint32_t wtype, Pass pass, int tier) noexcept {
    const bool gate_up = pass == Pass::gate_up;
    if (pass != Pass::gate_up && pass != Pass::down) return 0.0;
    // Card 4, 2026-12-17, run 1 / run 2 per cell: hitsN, zipf512 M=512, zipf512 M=256.
    // IQ2_S hot12 gate_up: 1.3107/1.3103, 1.0878/1.0975, 1.1114/1.0689 -> on.
    // IQ2_S hot12 down:    1.2224/1.2253, 1.0742/1.0824, 1.0954/1.0498 -> off (M=256 run 2 < 1.05).
    if (tier == kPrefillHot12Max) return wtype == GGML_IQ2_S ? (gate_up ? 1.068900 : 1.049800) : 0.0;
    if (tier != kPrefillHot16Max) return 0.0;
    // hot16 (split subgroup pairs) loses on every format and pass: hits16 0.70-0.80x, Zipf 0.88-1.04x.
    // Wave-22J already runs an expert's 8 + 8 groups back to back, so their weight rows share L2;
    // hot16 saves no DRAM traffic and doubles per-WG x staging. All gated out.
    switch (wtype) {
        case GGML_IQ1_M:   return gate_up ? 0.714500 : 0.715100;
        case GGML_IQ1_S:   return gate_up ? 0.763300 : 0.703900;
        case GGML_IQ2_XXS: return gate_up ? 0.790100 : 0.716000;
        case GGML_IQ2_XS:  return gate_up ? 0.799100 : 0.755900;
        case GGML_IQ2_S:   return gate_up ? 0.790200 : 0.750700;
        case GGML_IQ3_XXS: return gate_up ? 0.753600 : 0.721800;
        default:           return 0.0;
    }
}
inline constexpr bool prefill_w22k_tier_fits(uint32_t wtype, int tier) noexcept {
    return supported_format(wtype) && (tier == kPrefillHot12Max || tier == kPrefillHot16Max) &&
           prefill_w22k_slm_bytes(wtype, tier) <= kPrefillW22KSlmCap;
}
// Whether the Wave-22K kernel runs this tier. Force (ABBA / parity gates) admits every fitting tier.
// hot12 stays on the Wave-22J kernel where that fits; hot16 needs a kernel for the 9..12 groups it
// still produces (e.g. 17 -> 9 + 8).
template<bool Force = false>
inline constexpr bool prefill_w22k_tier_on(uint32_t wtype, Pass pass, int tier) noexcept {
    if (!prefill_w22j_wg16_eligible(wtype, pass) || !prefill_w22k_tier_fits(wtype, tier)) return false;
    if (tier == kPrefillHot12Max && prefill_w22j_hot12_eligible(wtype, pass)) return false;
    if (tier == kPrefillHot16Max && !prefill_w22j_hot12_eligible(wtype, pass) &&
        !prefill_w22k_tier_on<Force>(wtype, pass, kPrefillHot12Max))
        return false;
    return Force || prefill_w22k_speedup(wtype, pass, tier) >= kPrefillW22KThreshold;
}
// B70_DSV41_LOSSLESS_HITS_W22K=0 restores the exact Wave-22J grouping and kernels.
inline bool prefill_w22k_env_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_LOSSLESS_HITS_W22K");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline constexpr int prefill_w22k_hot_max(uint32_t wtype, Pass pass, bool hot8_env, bool w22j_env,
                                          bool w22k_env) noexcept {
    const int base = prefill_w22j_hot_max(wtype, pass, hot8_env, w22j_env);
    if (!hot8_env || !w22j_env || !w22k_env) return base;
    if (prefill_w22k_tier_on(wtype, pass, kPrefillHot16Max)) return kPrefillHot16Max;
    if (prefill_w22k_tier_on(wtype, pass, kPrefillHot12Max)) return kPrefillHot12Max;
    return base;
}
inline int prefill_effective_hot_max(uint32_t wtype, Pass pass) noexcept {
    return prefill_w22k_hot_max(wtype, pass, prefill_hot8_env_enabled(), prefill_w22j_env_enabled(),
                                prefill_w22k_env_enabled());
}
// Complementary down view staged with a gate_up plan (one upload per block): the same format's
// down hot max when it differs from gate_hot, else the most common other down hot max (ties to the
// larger); 0 when every format's down pass reuses the gate_up view. Under Wave-22J alone this is
// the 8 <-> 12 rule of launch_gate_up().
inline constexpr int prefill_w22k_extra_hot(uint32_t wtype, bool hot8_env, bool w22j_env, bool w22k_env) noexcept {
    const int gate = prefill_w22k_hot_max(wtype, Pass::gate_up, hot8_env, w22j_env, w22k_env);
    const int own = prefill_w22k_hot_max(wtype, Pass::down, hot8_env, w22j_env, w22k_env);
    if (own != gate) return own > kPrefillHot4Max ? own : 0;
    int best = 0, best_n = 0;
    for (int v : {kPrefillHot8Max, kPrefillHot12Max, kPrefillHot16Max}) {
        int n = 0;
        for (uint32_t t : {GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS})
            n += v != gate && prefill_w22k_hot_max(t, Pass::down, hot8_env, w22j_env, w22k_env) == v;
        if (n && n >= best_n) best = v, best_n = n;
    }
    return best;
}
static_assert(prefill_w22k_slm_bytes(GGML_IQ2_S, kPrefillHot12Max) == 20480 &&
              prefill_w22k_slm_bytes(GGML_IQ2_S, kPrefillHot16Max) == kPrefillW22KSlmCap);
static_assert(prefill_w22k_tier_on<true>(GGML_IQ2_S, Pass::gate_up, kPrefillHot12Max) &&
              !prefill_w22k_tier_on<true>(GGML_IQ2_XXS, Pass::down, kPrefillHot12Max) &&
              prefill_w22k_tier_on<true>(GGML_IQ1_M, Pass::down, kPrefillHot16Max));
static_assert(prefill_w22k_hot_max(GGML_IQ2_S, Pass::gate_up, true, true, true) == kPrefillHot12Max &&
              prefill_w22k_hot_max(GGML_IQ2_S, Pass::down, true, true, true) == kPrefillHot8Max &&
              prefill_w22k_hot_max(GGML_IQ2_S, Pass::gate_up, true, true, false) == kPrefillHot8Max);
static_assert(prefill_w22k_extra_hot(GGML_IQ2_S, true, true, false) == kPrefillHot12Max &&
              prefill_w22k_extra_hot(GGML_IQ3_XXS, true, true, false) == kPrefillHot8Max);

namespace prefill_detail {
struct Group {
    uint16_t local_expert;
    uint16_t first;
    uint8_t count;
    uint8_t reserved[3];
};
struct Hit {
    uint16_t token_idx;
    uint16_t hit_slot;
    float weight;
};
static_assert(sizeof(Group) == 8 && sizeof(Hit) == 8);

enum class Bucket : uint8_t { hot = 0, medium = 1, single = 2 };
struct BucketRange {
    uint32_t first = 0;
    uint32_t count = 0;
};
struct PassPlan {
    size_t group_offset = 0;
    std::array<BucketRange, 3> buckets{};
    BucketRange hot12{};
    BucketRange hot16{};    // Wave-22K 13..16-hit groups
    uint32_t n_groups = 0;
};
struct SlotPlan {
    PassPlan gate_up;
    PassPlan down;          // shipped max=4 down view
    PassPlan down8;         // 4th view: hot_max = down_extra_hot (8, 12 or 16), valid when has_down8
    size_t hit_offset = 0;
    size_t bytes = 0;
    int gate_hot = 4;       // hot max the gate_up view was built with
    int down_extra_hot = 0; // hot max stored in down8 (0 if !has_down8)
    bool has_down8 = false;
};

// Pass-specific Group views share one sorted Hit array, uploaded in one contiguous pinned-USM
// copy: [gate_up groups][max=4 down groups][hits][max=8 down groups, Wave-22G]. The fourth view
// fits whenever n_hits <= kMaxDown8Hits; production prefill (M <= 512, top-6) has <= 3072 hits.
inline constexpr size_t kMetaBytes = 3 * size_t(kMaxPrefillHits) * sizeof(Group);
static_assert(kMetaBytes == 98304);
inline constexpr int kMaxDown8Hits = int(kMetaBytes / (4 * sizeof(Group)));
static_assert(kMaxDown8Hits == 3072);
inline constexpr size_t kRingSlots = 8;
// Shipped grouping. Wave-22G passes kPrefillHot8Max per (format, pass) from prefill_hot_max().
inline constexpr int kGateHotMax = kPrefillHot4Max;
inline constexpr int kDownHotMax = kPrefillHot4Max;

inline constexpr Bucket bucket_of(int count) noexcept {
    return count >= 5 ? Bucket::hot : (count >= 2 ? Bucket::medium : Bucket::single);
}

inline constexpr uint8_t bucket_code(int count) noexcept {
    return count >= 13 ? 4u : (count >= 9 ? 3u : uint8_t(bucket_of(count)));
}

// Consecutive group sizes carved from one expert's run of n hits. hot_max=4 is the shipped
// split; with hot_max=8/12 a tail shorter than 5 is balanced against the previous group.
template<class Emit>
inline void split_run(int n, int hot_max, Emit&& emit) {
    for (int at = 0; at < n;) {
        const int remaining = n - at;
        int count = std::min(hot_max, remaining);
        if (remaining > hot_max && remaining - count < 5)
            count = std::min(hot_max, (remaining + 1) / 2);
        emit(at, count);
        at += count;
    }
}

// Stable counting sort by expert, then independent chunk views per pass into a host staging
// slot of kMetaBytes. Hit::hit_slot preserves the original row, including exact duplicate hits.
inline void build_plan(SlotPlan& plan, uint8_t* h_slot, const dsv41_ep::EpRankHit* src, int n_hits,
                       int gate_hot, bool want_down8, std::vector<uint16_t>& order,
                       std::vector<Group>& scratch, int down_extra_hot = 0) {
    std::array<int, 64> counts{};
    for (int i = 0; i < n_hits; ++i) ++counts[size_t(src[i].local_expert)];
    std::array<int, 64> cursor{};
    int total = 0;
    for (int e = 0; e < 64; ++e) {
        cursor[size_t(e)] = total;
        total += counts[size_t(e)];
    }
    order.resize(size_t(n_hits));
    for (int i = 0; i < n_hits; ++i)
        order[size_t(cursor[size_t(src[i].local_expert)]++)] = uint16_t(i);

    const int extra = down_extra_hot > 0 ? down_extra_hot : (want_down8 ? kPrefillHot8Max : 0);
    plan.hit_offset = 2 * size_t(n_hits) * sizeof(Group);
    plan.bytes = plan.hit_offset + size_t(n_hits) * sizeof(Hit);
    plan.gate_hot = gate_hot;
    plan.has_down8 = extra > kDownHotMax && n_hits <= kMaxDown8Hits;
    plan.down_extra_hot = plan.has_down8 ? extra : 0;
    auto* sorted_hits = reinterpret_cast<Hit*>(h_slot + plan.hit_offset);
    for (int i = 0; i < n_hits; ++i) {
        const int original = order[size_t(i)];
        const auto& h = src[original];
        sorted_hits[i] = Hit{uint16_t(h.token_idx), uint16_t(original), h.weight};
    }

    auto build_pass = [&](PassPlan& pass, int hot_max, size_t group_offset) {
        pass = PassPlan{};
        pass.group_offset = group_offset;
        scratch.clear();
        for (int first = 0; first < n_hits;) {
            const int expert = src[order[size_t(first)]].local_expert;
            int end = first + 1;
            while (end < n_hits && src[order[size_t(end)]].local_expert == expert) ++end;
            split_run(end - first, hot_max, [&](int at, int count) {
                scratch.push_back(Group{uint16_t(expert), uint16_t(first + at), uint8_t(count),
                                        {bucket_code(count), 0, 0}});
            });
            first = end;
        }
        auto* dst = reinterpret_cast<Group*>(h_slot + group_offset);
        for (auto bucket : {Bucket::hot, Bucket::medium, Bucket::single}) {
            auto& range = pass.buckets[uint8_t(bucket)];
            range.first = pass.n_groups;
            for (const Group& g : scratch) {
                if (g.reserved[0] != uint8_t(bucket)) continue;
                dst[pass.n_groups++] = g;
                ++range.count;
            }
        }
        pass.hot12.first = pass.n_groups;
        for (const Group& g : scratch) {
            if (g.reserved[0] != 3u) continue;
            dst[pass.n_groups++] = g;
            ++pass.hot12.count;
        }
        pass.hot16.first = pass.n_groups;
        for (const Group& g : scratch) {
            if (g.reserved[0] != 4u) continue;
            dst[pass.n_groups++] = g;
            ++pass.hot16.count;
        }
    };
    build_pass(plan.gate_up, gate_hot, 0);
    build_pass(plan.down, kDownHotMax, size_t(n_hits) * sizeof(Group));
    plan.down8 = PassPlan{};
    if (plan.has_down8) {
        build_pass(plan.down8, plan.down_extra_hot, plan.bytes);
        plan.bytes += size_t(n_hits) * sizeof(Group);
    }
}
} // namespace prefill_detail

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace prefill_detail {
using b70::dsv41_lossless_hits_mr::detail::DeviceLut;
using b70::dsv41_lossless_hits_mr::detail::Grid;
using b70::dsv41_lossless_hits_mr::detail::Layout;
using b70::dsv41_lossless_hits_mr::detail::SingleDot;
using b70::dsv41_lossless_hits_mr::detail::Slm;
using b70::dsv41_graph_detail::HitKernelProperties;

struct CacheEntry {
    sycl::context ctx;
    sycl::device dev;
    std::unique_ptr<std::mutex> mu;
    uint8_t* meta_ring = nullptr;
    uint8_t* host_ring = nullptr;
    std::array<SlotPlan, kRingSlots> plans{};
    std::array<sycl::event, kRingSlots> ev_k{};
    std::array<bool, kRingSlots> pending{};
    size_t next_slot = 0;
    const dsv41_ep::EpRankHit* last_hits = nullptr;
    int last_n_hits = 0;
    uint64_t last_digest = 0;
    size_t last_q_hash = 0;
    size_t last_slot = 0;
    bool last_valid = false;
    uint64_t plan_count = 0;
    uint64_t upload_count = 0;
    uint64_t down_reuse_count = 0;
    std::vector<uint16_t> order;
    std::vector<Group> group_scratch;

    CacheEntry(sycl::context c, sycl::device d, std::unique_ptr<std::mutex> m, uint8_t* mr, uint8_t* hr)
        : ctx(std::move(c)), dev(std::move(d)), mu(std::move(m)), meta_ring(mr), host_ring(hr) {
        order.reserve(kMaxPrefillHits);
        group_scratch.reserve(kMaxPrefillHits);
    }
    CacheEntry(const CacheEntry&) = delete;
    CacheEntry& operator=(const CacheEntry&) = delete;
};

inline std::mutex& cache_mutex() {
    static std::mutex mu;
    return mu;
}

inline CacheEntry& cache(sycl::queue& q) {
    std::lock_guard<std::mutex> lock(cache_mutex());
    static std::deque<CacheEntry> entries;
    for (auto& e : entries)
        if (e.ctx == q.get_context() && e.dev == q.get_device()) return e;
    auto* meta_ring = sycl::malloc_device<uint8_t>(kRingSlots * kMetaBytes, q.get_device(), q.get_context());
    if (!meta_ring) throw std::runtime_error("DSV41 prefill device metadata allocation failed");
    auto* host_ring = sycl::malloc_host<uint8_t>(kRingSlots * kMetaBytes, q.get_context());
    if (!host_ring) {
        sycl::free(meta_ring, q.get_context());
        throw std::runtime_error("DSV41 prefill pinned metadata allocation failed");
    }
    try {
        entries.emplace_back(q.get_context(), q.get_device(), std::make_unique<std::mutex>(), meta_ring, host_ring);
        return entries.back();
    } catch (...) {
        sycl::free(host_ring, q.get_context());
        sycl::free(meta_ring, q.get_context());
        throw;
    }
}

inline uint64_t hits_digest(const dsv41_ep::EpRankHit* hits, int n_hits) noexcept {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n_hits; ++i) {
        const auto& v = hits[i];
        h = (h ^ (uint64_t(uint32_t(v.token_idx)) << 32 | uint32_t(v.local_expert))) * 1099511628211ULL;
        h = (h ^ std::bit_cast<uint32_t>(v.weight)) * 1099511628211ULL;
    }
    return h ^ (h >> 32);
}

inline SlotPlan& make_plan(CacheEntry& c, size_t slot, const dsv41_ep::EpRankHit* src, int n_hits,
                           int gate_hot = kGateHotMax, bool want_down8 = false, int down_extra_hot = 0) {
    SlotPlan& plan = c.plans[slot];
    build_plan(plan, c.host_ring + slot * kMetaBytes, src, n_hits, gate_hot, want_down8, c.order, c.group_scratch,
               down_extra_hot);
    return plan;
}

inline const Group* device_groups(const CacheEntry& c, size_t slot, const PassPlan& plan) {
    return reinterpret_cast<const Group*>(c.meta_ring + slot * kMetaBytes + plan.group_offset);
}
inline const Hit* device_hits(const CacheEntry& c, size_t slot, const SlotPlan& plan) {
    return reinterpret_cast<const Hit*>(c.meta_ring + slot * kMetaBytes + plan.hit_offset);
}

inline size_t validate_common(sycl::queue& q, uint32_t wtype, const float* in, float* out,
                              const dsv41_ep::EpRankHit* hits, int n_hits, int input_rows,
                              int n_local_experts, int rows, int cols, bool by_token) {
    using namespace dsv41::moe_detail;
    if (!q.is_in_order() || !supported_format(wtype) || !hits || n_hits < 1 ||
        n_hits > kMaxPrefillHits || input_rows < 1 || input_rows > (by_token ? 512 : kMaxPrefillHits) ||
        n_local_experts != 64 || rows <= 0 || cols <= 0 || cols % 256 || !in || !out ||
        !iquant_detail::aligned4(in) || !iquant_detail::aligned4(out))
        throw std::invalid_argument("DSV41 invalid routed prefill projection");
    for (int i = 0; i < n_hits; ++i) {
        const auto& h = hits[i];
        if ((by_token && (h.token_idx < 0 || h.token_idx >= input_rows)) ||
            h.local_expert < 0 || h.local_expert >= n_local_experts || !std::isfinite(h.weight))
            throw std::invalid_argument("DSV41 invalid routed prefill hit");
    }
    disjoint(out, product(n_hits, rows), in, product(input_rows, cols));
    return dsv41_hits_detail::hits_row_bytes(wtype, cols);
}

template<uint32_t T, int MaxCnt>
struct GroupDot {
    const DeviceLut* lut;
    const typename Grid<T>::Type* gridt;
    int lane;
    const float *sx0, *sx1, *sx2, *sx3, *sx4, *sx5, *sx6, *sx7;

    [[gnu::always_inline]] void operator()(const uint8_t* blk, int k0, float& a0, float& a1,
                                           float& a2, float& a3, float& a4, float& a5,
                                           float& a6, float& a7) const {
        const int k_lane = k0 + lane * 16;
        auto visit = [&](int k, float w) {
            const int idx = k - k_lane;
            a0 = b70::mac(a0, w, sx0[idx]);
            if constexpr (MaxCnt >= 2) a1 = b70::mac(a1, w, sx1[idx]);
            if constexpr (MaxCnt >= 3) a2 = b70::mac(a2, w, sx2[idx]);
            if constexpr (MaxCnt >= 4) a3 = b70::mac(a3, w, sx3[idx]);
            if constexpr (MaxCnt >= 5) a4 = b70::mac(a4, w, sx4[idx]);
            if constexpr (MaxCnt >= 6) a5 = b70::mac(a5, w, sx5[idx]);
            if constexpr (MaxCnt >= 7) a6 = b70::mac(a6, w, sx6[idx]);
            if constexpr (MaxCnt >= 8) a7 = b70::mac(a7, w, sx7[idx]);
        };
        b70::dsv41_lossless_hits_mr::detail::visit_block<T>(blk, lut, gridt, k0, lane, visit);
    }
};

template<int MaxCnt>
struct ActivationPtrs {
    const float *x0, *x1, *x2, *x3, *x4, *x5, *x6, *x7;
};

template<int MaxCnt, class Token>
[[gnu::always_inline]] inline ActivationPtrs<MaxCnt> activations(const Hit* hits, const Group& g, Token token) {
    const Hit* h = hits + g.first;
    const float* x0 = token(h[0]);
    return {x0,
        (MaxCnt >= 2 && g.count > 1) ? token(h[MaxCnt >= 2 ? 1 : 0]) : x0,
        (MaxCnt >= 3 && g.count > 2) ? token(h[MaxCnt >= 3 ? 2 : 0]) : x0,
        (MaxCnt >= 4 && g.count > 3) ? token(h[MaxCnt >= 4 ? 3 : 0]) : x0,
        (MaxCnt >= 5 && g.count > 4) ? token(h[MaxCnt >= 5 ? 4 : 0]) : x0,
        (MaxCnt >= 6 && g.count > 5) ? token(h[MaxCnt >= 6 ? 5 : 0]) : x0,
        (MaxCnt >= 7 && g.count > 6) ? token(h[MaxCnt >= 7 ? 6 : 0]) : x0,
        (MaxCnt >= 8 && g.count > 7) ? token(h[7]) : x0};
}

template<uint32_t T, int MaxCnt, int R>
struct PrefillGateUpKernel : HitKernelProperties {
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    const Group* groups;
    const Hit* hits;
    float clamp_limit;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;

    void operator()(sycl::nd_item<1> it) const {
        constexpr int FF = 2304, K = 5120;
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG +
                             sg.get_group_linear_id()) * R;
        const bool active = row0 < FF;
        const Group g = groups[wg / layout.wgs_per_group];
        const size_t le = g.local_expert;
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<Slm<T, MaxCnt>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        if constexpr (MaxCnt == 1) {
            sycl::group_barrier(it.get_group());
            if (!active) return;
            const Hit h = hits[g.first];
            const float* x = X + size_t(h.token_idx) * K;
            const SingleDot<T> dot{lut, slm.grid, lane, x};
            float ag[R] = {}, au[R] = {};
            for (int b = 0; b < 20; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r < FF ? row0 + r : row0;
                    dot(W_gate + le * exp_bytes_gate + size_t(row) * layout.rb + off, b * 256, ag[r]);
                    dot(W_up + le * exp_bytes_up + size_t(row) * layout.rb + off, b * 256, au[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float gv = sycl::reduce_over_group(sg, ag[r], sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, au[r], sycl::plus<float>());
                if (lane == 0 && row0 + r < FF) {
                    const float gg = sycl::fmin(gv, clamp_limit);
                    const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                    act_out[size_t(h.hit_slot) * FF + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
            }
            return;
        }
        auto run_grouped = [&]<int CurCnt>() {
            const auto xp = activations<CurCnt>(hits, g, [&](const Hit& h) { return X + size_t(h.token_idx) * K; });
            const int lane_slm = lane * 17;
            const GroupDot<T, CurCnt> dot{lut, slm.grid, lane,
                &slm.x[0][lane_slm], &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm],
                &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm], &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm],
                &slm.x[CurCnt >= 5 ? 4 : 0][lane_slm], &slm.x[CurCnt >= 6 ? 5 : 0][lane_slm],
                &slm.x[CurCnt >= 7 ? 6 : 0][lane_slm], &slm.x[CurCnt >= 8 ? 7 : 0][lane_slm]};
            float ag[CurCnt][R] = {}, au[CurCnt][R] = {};
            const int row_safe = active ? row0 : 0;
            const int i0 = tid, i1 = tid + 128;
            const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
            for (int b = 0; b < 20; ++b) {
                if (b > 0) sycl::group_barrier(it.get_group());
                const int k0 = b * 256;
                slm.x[0][s0] = xp.x0[k0 + i0]; slm.x[0][s1] = xp.x0[k0 + i1];
                if constexpr (CurCnt >= 2) { slm.x[1][s0] = xp.x1[k0 + i0]; slm.x[1][s1] = xp.x1[k0 + i1]; }
                if constexpr (CurCnt >= 3) { slm.x[2][s0] = xp.x2[k0 + i0]; slm.x[2][s1] = xp.x2[k0 + i1]; }
                if constexpr (CurCnt >= 4) { slm.x[3][s0] = xp.x3[k0 + i0]; slm.x[3][s1] = xp.x3[k0 + i1]; }
                if constexpr (CurCnt >= 5) { slm.x[4][s0] = xp.x4[k0 + i0]; slm.x[4][s1] = xp.x4[k0 + i1]; }
                if constexpr (CurCnt >= 6) { slm.x[5][s0] = xp.x5[k0 + i0]; slm.x[5][s1] = xp.x5[k0 + i1]; }
                if constexpr (CurCnt >= 7) { slm.x[6][s0] = xp.x6[k0 + i0]; slm.x[6][s1] = xp.x6[k0 + i1]; }
                if constexpr (CurCnt >= 8) { slm.x[7][s0] = xp.x7[k0 + i0]; slm.x[7][s1] = xp.x7[k0 + i1]; }
                sycl::group_barrier(it.get_group());
                if (active) {
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* gw = W_gate + le * exp_bytes_gate + size_t(row_safe + r) * layout.rb + off;
                        const uint8_t* uw = W_up + le * exp_bytes_up + size_t(row_safe + r) * layout.rb + off;
                        dot(gw, k0, ag[0][r], ag[CurCnt >= 2 ? 1 : 0][r], ag[CurCnt >= 3 ? 2 : 0][r],
                            ag[CurCnt >= 4 ? 3 : 0][r], ag[CurCnt >= 5 ? 4 : 0][r],
                            ag[CurCnt >= 6 ? 5 : 0][r], ag[CurCnt >= 7 ? 6 : 0][r], ag[CurCnt >= 8 ? 7 : 0][r]);
                        dot(uw, k0, au[0][r], au[CurCnt >= 2 ? 1 : 0][r], au[CurCnt >= 3 ? 2 : 0][r],
                            au[CurCnt >= 4 ? 3 : 0][r], au[CurCnt >= 5 ? 4 : 0][r],
                            au[CurCnt >= 6 ? 5 : 0][r], au[CurCnt >= 7 ? 6 : 0][r], au[CurCnt >= 8 ? 7 : 0][r]);
                    }
                }
            }
            if (!active) return;
            #pragma unroll
            for (int c = 0; c < CurCnt; ++c) if (g.count > c) {
                const Hit h = hits[g.first + c];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float gv = sycl::reduce_over_group(sg, ag[c][r], sycl::plus<float>());
                    const float uv = sycl::reduce_over_group(sg, au[c][r], sycl::plus<float>());
                    if (lane == 0 && row0 + r < FF) {
                        const float gg = sycl::fmin(gv, clamp_limit);
                        const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                        act_out[size_t(h.hit_slot) * FF + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                    }
                }
            }
        };
        if constexpr (MaxCnt >= 3) if (g.count == 2) { run_grouped.template operator()<2>(); return; }
        if constexpr (MaxCnt == 4) if (g.count == 3) { run_grouped.template operator()<3>(); return; }
        run_grouped.template operator()<MaxCnt>();
    }
};

template<uint32_t T, int MaxCnt, int R>
struct PrefillDownKernel : HitKernelProperties {
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    const Group* groups;
    const Hit* hits;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;

    void operator()(sycl::nd_item<1> it) const {
        constexpr int E = 5120, FF = 2304;
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int lane = int(sg.get_local_linear_id());
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG +
                             sg.get_group_linear_id()) * R;
        const bool active = row0 < E;
        const Group g = groups[wg / layout.wgs_per_group];
        const size_t le = g.local_expert;
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<Slm<T, MaxCnt>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        if constexpr (MaxCnt == 1) {
            sycl::group_barrier(it.get_group());
            if (!active) return;
            const Hit h = hits[g.first];
            const float* x = act_in + size_t(h.hit_slot) * FF;
            const SingleDot<T> dot{lut, slm.grid, lane, x};
            float acc[R] = {};
            for (int b = 0; b < 9; ++b) {
                const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r < E ? row0 + r : row0;
                    dot(W_down + le * exp_bytes_down + size_t(row) * layout.rb + off, b * 256, acc[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dv = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0 && row0 + r < E)
                    out[size_t(h.hit_slot) * E + row0 + r] = dv * h.weight;
            }
            return;
        }
        auto run_grouped = [&]<int CurCnt>() {
            const auto xp = activations<CurCnt>(hits, g, [&](const Hit& h) {
                return act_in + size_t(h.hit_slot) * FF;
            });
            const int lane_slm = lane * 17;
            const GroupDot<T, CurCnt> dot{lut, slm.grid, lane,
                &slm.x[0][lane_slm], &slm.x[CurCnt >= 2 ? 1 : 0][lane_slm],
                &slm.x[CurCnt >= 3 ? 2 : 0][lane_slm], &slm.x[CurCnt >= 4 ? 3 : 0][lane_slm],
                &slm.x[CurCnt >= 5 ? 4 : 0][lane_slm], &slm.x[CurCnt >= 6 ? 5 : 0][lane_slm],
                &slm.x[CurCnt >= 7 ? 6 : 0][lane_slm], &slm.x[CurCnt >= 8 ? 7 : 0][lane_slm]};
            float acc[CurCnt][R] = {};
            const int row_safe = active ? row0 : 0;
            const int i0 = tid, i1 = tid + 128;
            const int s0 = (i0 >> 4) * 17 + (i0 & 15), s1 = (i1 >> 4) * 17 + (i1 & 15);
            for (int b = 0; b < 9; ++b) {
                if (b > 0) sycl::group_barrier(it.get_group());
                const int k0 = b * 256;
                slm.x[0][s0] = xp.x0[k0 + i0]; slm.x[0][s1] = xp.x0[k0 + i1];
                if constexpr (CurCnt >= 2) { slm.x[1][s0] = xp.x1[k0 + i0]; slm.x[1][s1] = xp.x1[k0 + i1]; }
                if constexpr (CurCnt >= 3) { slm.x[2][s0] = xp.x2[k0 + i0]; slm.x[2][s1] = xp.x2[k0 + i1]; }
                if constexpr (CurCnt >= 4) { slm.x[3][s0] = xp.x3[k0 + i0]; slm.x[3][s1] = xp.x3[k0 + i1]; }
                if constexpr (CurCnt >= 5) { slm.x[4][s0] = xp.x4[k0 + i0]; slm.x[4][s1] = xp.x4[k0 + i1]; }
                if constexpr (CurCnt >= 6) { slm.x[5][s0] = xp.x5[k0 + i0]; slm.x[5][s1] = xp.x5[k0 + i1]; }
                if constexpr (CurCnt >= 7) { slm.x[6][s0] = xp.x6[k0 + i0]; slm.x[6][s1] = xp.x6[k0 + i1]; }
                if constexpr (CurCnt >= 8) { slm.x[7][s0] = xp.x7[k0 + i0]; slm.x[7][s1] = xp.x7[k0 + i1]; }
                sycl::group_barrier(it.get_group());
                if (active) {
                    const size_t off = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        dot(W_down + le * exp_bytes_down + size_t(row_safe + r) * layout.rb + off, k0,
                            acc[0][r], acc[CurCnt >= 2 ? 1 : 0][r], acc[CurCnt >= 3 ? 2 : 0][r],
                            acc[CurCnt >= 4 ? 3 : 0][r], acc[CurCnt >= 5 ? 4 : 0][r],
                            acc[CurCnt >= 6 ? 5 : 0][r], acc[CurCnt >= 7 ? 6 : 0][r], acc[CurCnt >= 8 ? 7 : 0][r]);
                    }
                }
            }
            if (!active) return;
            #pragma unroll
            for (int c = 0; c < CurCnt; ++c) if (g.count > c) {
                const Hit h = hits[g.first + c];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dv = sycl::reduce_over_group(sg, acc[c][r], sycl::plus<float>());
                    if (lane == 0 && row0 + r < E)
                        out[size_t(h.hit_slot) * E + row0 + r] = dv * h.weight;
                }
            }
        };
        if constexpr (MaxCnt >= 3) if (g.count == 2) { run_grouped.template operator()<2>(); return; }
        if constexpr (MaxCnt == 4) if (g.count == 3) { run_grouped.template operator()<3>(); return; }
        run_grouped.template operator()<MaxCnt>();
    }
};

// Wave-22G hot8 bucket: groups of 5..8 hits of one expert. x is staged transposed,
// x[c][j * 16 + lane] = element lane * 16 + j of the 256-wide block, so each of a lane's 16 reads
// per hit is one conflict-free 64-byte SLM row and 8 hits plus the largest grid (IQ2_S, 8 KiB)
// fit in 16 KiB.
template<uint32_t T>
struct SlmHot8 {
    alignas(64) float x[kPrefillHot8Max][256];
    typename Grid<T>::Type grid[Grid<T>::N];
};
static_assert(sizeof(SlmHot8<GGML_IQ2_S>) == 16384 && sizeof(SlmHot8<GGML_IQ2_XS>) <= 16384 &&
              sizeof(SlmHot8<GGML_IQ2_XXS>) <= 16384 && sizeof(SlmHot8<GGML_IQ3_XXS>) <= 16384 &&
              sizeof(SlmHot8<GGML_IQ1_S>) <= 16384 && sizeof(SlmHot8<GGML_IQ1_M>) <= 16384);

// Offset (k - lane * 16) of the p-th weight one lane visits in a block (visit_block order).
template<uint32_t T>
inline constexpr int visit_slot(int p) {
    if constexpr (T == GGML_IQ3_XXS) return (p & 8) + ((p & 7) >> 1) + 4 * (p & 1);
    else return p;
}

// Weights P0..P0+N-1 of the lane's 16 in visit order, computed by the same visit_block code (the
// other visits are dead and fold away once the visit loops are unrolled).
template<uint32_t T, int P0, int N>
[[gnu::always_inline]] inline void decode_part(const uint8_t* blk, const DeviceLut* lut,
                                               const typename Grid<T>::Type* gridt, int lane, float (&w)[N]) {
    int p = 0;
    b70::dsv41_lossless_hits_mr::detail::visit_block<T>(blk, lut, gridt, 0, lane, [&](int, float v) {
        if (p >= P0 && p < P0 + N) w[p - P0] = v;
        ++p;
    });
}

// NM weight rows held per x read: 2 decodes a block in two 8-weight halves (NM * 8 weight
// registers instead of NM * 16); each hit still sees p = 0..15 in order.
inline constexpr int hot8_parts(int nm) noexcept { return nm >= 4 ? 2 : 1; }

// One staged block: decode NM weight rows once per part, then run every hit's FP32 chain over them
// in the lane's visit order (exactly GroupDot's per-hit sequence), sharing each x read across NM rows.
template<uint32_t T, int Cnt, int NM, int Part = 0, int NP = hot8_parts(NM)>
[[gnu::always_inline]] inline void hot8_block(const DeviceLut* lut, const typename Grid<T>::Type* gridt, int lane,
                                              const uint8_t* (&rows)[NM], const float* sxl,
                                              float (&acc)[Cnt][NM]) {
    static_assert(NP == 1 || NP == 2 || NP == 4);
    constexpr int N = 16 / NP, P0 = Part * N;
    float w[NM][N];
    #pragma unroll
    for (int m = 0; m < NM; ++m) decode_part<T, P0, N>(rows[m], lut, gridt, lane, w[m]);
    #pragma unroll
    for (int c = 0; c < Cnt; ++c) {
        #pragma unroll
        for (int p = 0; p < N; ++p) {
            const float xv = sxl[c * 256 + visit_slot<T>(P0 + p) * 16];
            #pragma unroll
            for (int m = 0; m < NM; ++m) acc[c][m] = b70::mac(acc[c][m], w[m][p], xv);
        }
    }
    if constexpr (P0 + N < 16) hot8_block<T, Cnt, NM, Part + 1, NP>(lut, gridt, lane, rows, sxl, acc);
}

template<int Cnt>
[[gnu::always_inline]] inline void hot8_stage(float (&x)[kPrefillHot8Max][256], const float* src,
                                              const int (&off)[Cnt], int k0, int tid) {
    const int i0 = tid, i1 = tid + 128;
    const int s0 = (i0 & 15) * 16 + (i0 >> 4), s1 = (i1 & 15) * 16 + (i1 >> 4);
    #pragma unroll
    for (int c = 0; c < Cnt; ++c) {
        x[c][s0] = src[off[c] + k0 + i0];
        x[c][s1] = src[off[c] + k0 + i1];
    }
}

template<uint32_t T, int R>
struct PrefillGateUpHot8Kernel : HitKernelProperties {
    const uint8_t *W_gate, *W_up;
    size_t exp_bytes_gate, exp_bytes_up;
    const float* X;
    float* act_out;
    const Group* groups;
    const Hit* hits;
    float clamp_limit;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;

    template<int Cnt>
    [[gnu::always_inline]] void run(sycl::nd_item<1> it, const Group& g, SlmHot8<T>& slm, int row0,
                                    bool active) const {
        constexpr int FF = 2304, K = 5120, NM = 2 * R;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tid = int(it.get_local_linear_id());
        const size_t le = g.local_expert;
        int off[Cnt];
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) off[c] = int(hits[g.first + c].token_idx) * K;
        const int row_safe = active ? row0 : 0;
        const float* sxl = &slm.x[0][lane];
        float acc[Cnt][NM] = {};
        for (int b = 0; b < 20; ++b) {
            if (b > 0) sycl::group_barrier(it.get_group());
            hot8_stage<Cnt>(slm.x, X, off, b * 256, tid);
            sycl::group_barrier(it.get_group());
            if (active) {
                const size_t off_b = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const uint8_t* rows[NM];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    rows[2 * r] = W_gate + le * exp_bytes_gate + size_t(row_safe + r) * layout.rb + off_b;
                    rows[2 * r + 1] = W_up + le * exp_bytes_up + size_t(row_safe + r) * layout.rb + off_b;
                }
                hot8_block<T, Cnt, NM>(lut, slm.grid, lane, rows, sxl, acc);
            }
        }
        if (!active) return;
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) {
            const Hit h = hits[g.first + c];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float gv = sycl::reduce_over_group(sg, acc[c][2 * r], sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, acc[c][2 * r + 1], sycl::plus<float>());
                if (lane == 0 && row0 + r < FF) {
                    const float gg = sycl::fmin(gv, clamp_limit);
                    const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                    act_out[size_t(h.hit_slot) * FF + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG +
                             sg.get_group_linear_id()) * R;
        const bool active = row0 < 2304;
        const Group g = groups[wg / layout.wgs_per_group];
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<SlmHot8<T>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        // The bucket holds 5..8-hit groups only; each runs exactly its own hits (WG-uniform branch).
        if (g.count == 5) run<5>(it, g, slm, row0, active);
        else if (g.count == 6) run<6>(it, g, slm, row0, active);
        else if (g.count == 7) run<7>(it, g, slm, row0, active);
        else run<8>(it, g, slm, row0, active);
    }
};

template<uint32_t T, int R>
struct PrefillDownHot8Kernel : HitKernelProperties {
    const uint8_t* W_down;
    size_t exp_bytes_down;
    const float* act_in;
    float* out;
    const Group* groups;
    const Hit* hits;
    Layout layout;
    const DeviceLut* lut;
    const uint16_t* packed;

    template<int Cnt>
    [[gnu::always_inline]] void run(sycl::nd_item<1> it, const Group& g, SlmHot8<T>& slm, int row0,
                                    bool active) const {
        constexpr int E = 5120, FF = 2304;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tid = int(it.get_local_linear_id());
        const size_t le = g.local_expert;
        int off[Cnt];
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) off[c] = int(hits[g.first + c].hit_slot) * FF;
        const int row_safe = active ? row0 : 0;
        const float* sxl = &slm.x[0][lane];
        float acc[Cnt][R] = {};
        for (int b = 0; b < 9; ++b) {
            if (b > 0) sycl::group_barrier(it.get_group());
            hot8_stage<Cnt>(slm.x, act_in, off, b * 256, tid);
            sycl::group_barrier(it.get_group());
            if (active) {
                const size_t off_b = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const uint8_t* rows[R];
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    rows[r] = W_down + le * exp_bytes_down + size_t(row_safe + r) * layout.rb + off_b;
                hot8_block<T, Cnt, R>(lut, slm.grid, lane, rows, sxl, acc);
            }
        }
        if (!active) return;
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) {
            const Hit h = hits[g.first + c];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dv = sycl::reduce_over_group(sg, acc[c][r], sycl::plus<float>());
                if (lane == 0 && row0 + r < E)
                    out[size_t(h.hit_slot) * E + row0 + r] = dv * h.weight;
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int row0 = int((wg % layout.wgs_per_group) * b70::iquant_detail::WG_SG +
                             sg.get_group_linear_id()) * R;
        const bool active = row0 < 5120;
        const Group g = groups[wg / layout.wgs_per_group];
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<SlmHot8<T>>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += int(b70::iquant_detail::WG_SG * b70::iquant_detail::SG))
            slm.grid[i] = gsrc[i];
        if (g.count == 5) run<5>(it, g, slm, row0, active);
        else if (g.count == 6) run<6>(it, g, slm, row0, active);
        else if (g.count == 7) run<7>(it, g, slm, row0, active);
        else run<8>(it, g, slm, row0, active);
    }
};

inline SlotPlan& upload_plan(CacheEntry& c, sycl::queue& q, size_t slot,
                             const dsv41_ep::EpRankHit* hits, int n_hits, uint64_t digest,
                             int gate_hot = kGateHotMax, bool want_down8 = false, int down_extra_hot = 0) {
    if (c.pending[slot]) {
        c.ev_k[slot].wait_and_throw();
        c.pending[slot] = false;
    }
    SlotPlan& plan = make_plan(c, slot, hits, n_hits, gate_hot, want_down8, down_extra_hot);
    const size_t offset = slot * kMetaBytes;
    c.ev_k[slot] = q.memcpy(c.meta_ring + offset, c.host_ring + offset, plan.bytes);
    c.pending[slot] = true;
    ++c.plan_count;
    ++c.upload_count;
    c.last_hits = hits;
    c.last_n_hits = n_hits;
    c.last_digest = digest;
    c.last_q_hash = std::hash<sycl::queue>{}(q);
    c.last_slot = slot;
    c.last_valid = true;
    return plan;
}

// Wave-22J: WG_SG=16 (256 work-items) hot8 (5..8) and hot12 (9..12) kernels sharing
// visit_slot / decode_part / hot8_block for bit-exact 0-ULP output.
template<uint32_t T, int CMAX>
struct SlmHotW22J {
    alignas(64) float x[CMAX][256];
    typename Grid<T>::Type grid[Grid<T>::N];
};

static_assert(sizeof(typename Grid<GGML_IQ1_M>::Type) * Grid<GGML_IQ1_M>::N == prefill_w22j_grid_bytes(GGML_IQ1_M) &&
              sizeof(typename Grid<GGML_IQ1_S>::Type) * Grid<GGML_IQ1_S>::N == prefill_w22j_grid_bytes(GGML_IQ1_S) &&
              sizeof(typename Grid<GGML_IQ2_XXS>::Type) * Grid<GGML_IQ2_XXS>::N == prefill_w22j_grid_bytes(GGML_IQ2_XXS) &&
              sizeof(typename Grid<GGML_IQ2_XS>::Type) * Grid<GGML_IQ2_XS>::N == prefill_w22j_grid_bytes(GGML_IQ2_XS) &&
              sizeof(typename Grid<GGML_IQ2_S>::Type) * Grid<GGML_IQ2_S>::N == prefill_w22j_grid_bytes(GGML_IQ2_S) &&
              sizeof(typename Grid<GGML_IQ3_XXS>::Type) * Grid<GGML_IQ3_XXS>::N == prefill_w22j_grid_bytes(GGML_IQ3_XXS));

template<uint32_t T, bool GATE, int R, int WGSG, int CMIN, int CMAX>
struct PrefillHotW22JKernel : HitKernelProperties {
    static constexpr int ROWS = GATE ? 2304 : 5120;
    static constexpr int KD = GATE ? 5120 : 2304;
    static constexpr int NB = KD / 256;
    static constexpr int NM = GATE ? 2 * R : R;
    static constexpr int NT = WGSG * 16;
    using S = SlmHotW22J<T, CMAX>;
    static_assert(NT == 256 && R >= 1 && NM >= 1 && CMIN >= 5 && CMAX >= CMIN && sizeof(S) <= 16384);

    const uint8_t* W0;
    const uint8_t* W1;
    size_t eb0, eb1;
    const float* src;
    float* out;
    const Group* groups;
    const Hit* hits;
    float clamp_limit;
    size_t rb, wgs_per_group;
    const DeviceLut* lut;
    const uint16_t* packed;

    template<int Cnt>
    [[gnu::always_inline]] void run(sycl::nd_item<1> it, const Group& g, S& slm, int row0, bool active) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tid = int(it.get_local_linear_id());
        const size_t le = g.local_expert;
        int off[Cnt];
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) {
            const Hit h = hits[g.first + c];
            off[c] = (GATE ? int(h.token_idx) : int(h.hit_slot)) * KD;
        }
        const int row_safe = active ? row0 : 0;
        const float* sxl = &slm.x[0][lane];
        const int s0 = (tid & 15) * 16 + (tid >> 4);
        float acc[Cnt][NM] = {};
        for (int b = 0; b < NB; ++b) {
            const int k0 = b * 256;
            if (b > 0) sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int c = 0; c < Cnt; ++c) slm.x[c][s0] = src[off[c] + k0 + tid];
            sycl::group_barrier(it.get_group());
            if (active) {
                const size_t off_b = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const uint8_t* rows[NM];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if constexpr (GATE) {
                        rows[2 * r] = W0 + le * eb0 + size_t(row_safe + r) * rb + off_b;
                        rows[2 * r + 1] = W1 + le * eb1 + size_t(row_safe + r) * rb + off_b;
                    } else {
                        rows[r] = W0 + le * eb0 + size_t(row_safe + r) * rb + off_b;
                    }
                }
                hot8_block<T, Cnt, NM>(lut, slm.grid, lane, rows, sxl, acc);
            }
        }
        if (!active) return;
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) {
            const Hit h = hits[g.first + c];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (GATE) {
                    const float gv = sycl::reduce_over_group(sg, acc[c][2 * r], sycl::plus<float>());
                    const float uv = sycl::reduce_over_group(sg, acc[c][2 * r + 1], sycl::plus<float>());
                    if (lane == 0 && row0 + r < ROWS) {
                        const float gg = sycl::fmin(gv, clamp_limit);
                        const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                        out[size_t(h.hit_slot) * ROWS + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                    }
                } else {
                    const float dv = sycl::reduce_over_group(sg, acc[c][r], sycl::plus<float>());
                    if (lane == 0 && row0 + r < ROWS) out[size_t(h.hit_slot) * ROWS + row0 + r] = dv * h.weight;
                }
            }
        }
    }

    template<int C>
    [[gnu::always_inline]] void dispatch(sycl::nd_item<1> it, const Group& g, S& slm, int row0, bool active) const {
        if constexpr (C < CMAX) {
            if (g.count == C) { run<C>(it, g, slm, row0, active); return; }
            dispatch<C + 1>(it, g, slm, row0, active);
        } else {
            run<CMAX>(it, g, slm, row0, active);
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int row0 = int((wg % wgs_per_group) * WGSG + sg.get_group_linear_id()) * R;
        const bool active = row0 < ROWS;
        const Group g = groups[wg / wgs_per_group];
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<S>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += NT) slm.grid[i] = gsrc[i];
        dispatch<CMIN>(it, g, slm, row0, active);
    }
};

// Wave-22K: WG_SG=16 hot12 (IQ2_S) / hot16 kernel, SLM <= 24,576 B. Same staging, visit order,
// hot8_block chain and subgroup reduction as PrefillHotW22JKernel (0-ULP); NP splits the block
// decode into NP parts to bound live weight registers. SPLIT (hot16): 16 hits x 4 rows of FP32
// accumulators spill at GRF128, so subgroup pairs share the same R weight rows and each runs
// H = ceil(Cnt/2) hits (pair half 1 takes hits [Cnt-H, Cnt) and skips the store of a shared
// middle hit): the expert's rows leave DRAM once, the second read hits cache, and every hit keeps
// its own unchanged chain. The distinct name keeps Wave-22J's 16 KiB .ze_info audit scoped to its
// own kernels; the Wave-22K gate audits these at <= 24,576 B.
template<uint32_t T, bool GATE, int R, int NP, int CMIN, int CMAX, bool SPLIT>
struct RoutedHotW22KKernel : HitKernelProperties {
    static constexpr int ROWS = GATE ? 2304 : 5120;
    static constexpr int KD = GATE ? 5120 : 2304;
    static constexpr int NB = KD / 256;
    static constexpr int NM = GATE ? 2 * R : R;
    static constexpr int WGSG = 16;
    static constexpr int NT = WGSG * 16;
    static constexpr int ROW_SG = SPLIT ? WGSG / 2 : WGSG;  // subgroups per WG owning distinct rows
    using S = SlmHotW22J<T, CMAX>;
    static_assert(R >= 1 && CMIN >= 9 && CMAX >= CMIN && CMAX <= kPrefillHot16Max &&
                  sizeof(S) == prefill_w22k_slm_bytes(T, CMAX) && sizeof(S) <= kPrefillW22KSlmCap);
    static_assert(ROWS % (ROW_SG * R) == 0);

    const uint8_t* W0;
    const uint8_t* W1;
    size_t eb0, eb1;
    const float* src;
    float* out;
    const Group* groups;
    const Hit* hits;
    float clamp_limit;
    size_t rb, wgs_per_group;
    const DeviceLut* lut;
    const uint16_t* packed;

    template<int Cnt>
    [[gnu::always_inline]] void run(sycl::nd_item<1> it, const Group& g, S& slm, int row0, bool active,
                                    int half) const {
        constexpr int H = SPLIT ? (Cnt + 1) / 2 : Cnt;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tid = int(it.get_local_linear_id());
        const size_t le = g.local_expert;
        int off[Cnt];
        #pragma unroll
        for (int c = 0; c < Cnt; ++c) {
            const Hit h = hits[g.first + c];
            off[c] = (GATE ? int(h.token_idx) : int(h.hit_slot)) * KD;
        }
        const int row_safe = active ? row0 : 0;
        const int hbase = half ? Cnt - H : 0;
        const float* sxl = &slm.x[hbase][lane];
        const int s0 = (tid & 15) * 16 + (tid >> 4);
        float acc[H][NM] = {};
        for (int b = 0; b < NB; ++b) {
            const int k0 = b * 256;
            if (b > 0) sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int c = 0; c < Cnt; ++c) slm.x[c][s0] = src[off[c] + k0 + tid];
            sycl::group_barrier(it.get_group());
            if (active) {
                const size_t off_b = size_t(b) * dsv41_hits_detail::hits_block_bytes(T);
                const uint8_t* rows[NM];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if constexpr (GATE) {
                        rows[2 * r] = W0 + le * eb0 + size_t(row_safe + r) * rb + off_b;
                        rows[2 * r + 1] = W1 + le * eb1 + size_t(row_safe + r) * rb + off_b;
                    } else {
                        rows[r] = W0 + le * eb0 + size_t(row_safe + r) * rb + off_b;
                    }
                }
                hot8_block<T, H, NM, 0, NP>(lut, slm.grid, lane, rows, sxl, acc);
            }
        }
        if (!active) return;
        #pragma unroll
        for (int c = 0; c < H; ++c) {
            if (SPLIT && (Cnt & 1) && half && c == 0) continue;  // shared middle hit: half 0 stores it
            const Hit h = hits[g.first + hbase + c];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (GATE) {
                    const float gv = sycl::reduce_over_group(sg, acc[c][2 * r], sycl::plus<float>());
                    const float uv = sycl::reduce_over_group(sg, acc[c][2 * r + 1], sycl::plus<float>());
                    if (lane == 0 && row0 + r < ROWS) {
                        const float gg = sycl::fmin(gv, clamp_limit);
                        const float uu = sycl::fmax(-clamp_limit, sycl::fmin(uv, clamp_limit));
                        out[size_t(h.hit_slot) * ROWS + row0 + r] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                    }
                } else {
                    const float dv = sycl::reduce_over_group(sg, acc[c][r], sycl::plus<float>());
                    if (lane == 0 && row0 + r < ROWS) out[size_t(h.hit_slot) * ROWS + row0 + r] = dv * h.weight;
                }
            }
        }
    }

    template<int C>
    [[gnu::always_inline]] void dispatch(sycl::nd_item<1> it, const Group& g, S& slm, int row0, bool active,
                                         int half) const {
        if constexpr (C < CMAX) {
            if (g.count == C) { run<C>(it, g, slm, row0, active, half); return; }
            dispatch<C + 1>(it, g, slm, row0, active, half);
        } else {
            run<CMAX>(it, g, slm, row0, active, half);
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const int sgid = int(sg.get_group_linear_id());
        const int half = SPLIT ? (sgid & 1) : 0;
        const int row0 = int((wg % wgs_per_group) * ROW_SG + (SPLIT ? sgid >> 1 : sgid)) * R;
        const bool active = row0 < ROWS;
        const Group g = groups[wg / wgs_per_group];
        auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<S>(it.get_group());
        const int tid = int(it.get_local_linear_id());
        const auto* gsrc = Grid<T>::global(lut, packed);
        for (int i = tid; i < Grid<T>::N; i += NT) slm.grid[i] = gsrc[i];
        dispatch<CMIN>(it, g, slm, row0, active, half);
    }
};

// Wave-22K rows per subgroup (gate_up R rows of gate+up, down R rows); hot16 runs split pairs.
inline constexpr int w22k_rows(Pass pass) noexcept { return pass == Pass::gate_up ? 2 : 4; }
inline constexpr bool w22k_split(int tier) noexcept { return tier >= kPrefillHot16Max; }

template<uint32_t T, bool GATE, int Tier>
inline sycl::event launch_w22k_tier(sycl::queue& q, const uint8_t* W0, const uint8_t* W1, size_t eb0, size_t eb1,
    const float* src, float* out, const Group* groups, const Hit* hits, uint32_t n_groups, float clamp_limit,
    size_t rb, const DeviceLut* lut, const uint16_t* packed) {
    constexpr int R = w22k_rows(GATE ? Pass::gate_up : Pass::down);
    using Kern = RoutedHotW22KKernel<T, GATE, R, 2, Tier == kPrefillHot16Max ? 13 : 9, Tier, w22k_split(Tier)>;
    constexpr size_t wpg = Kern::ROWS / (Kern::ROW_SG * R);
    return q.parallel_for(sycl::nd_range<1>(wpg * size_t(n_groups) * 256, 256),
        Kern{{}, W0, W1, eb0, eb1, src, out, groups, hits, clamp_limit, rb, wpg, lut, packed});
}

// Wave-22G hot8 rows per subgroup: gate_up decodes gate+up of R rows (2R weight rows per x read),
// down decodes R rows. The pass is bound by SLM x reads, so each read must feed 4 weight rows like
// the shipped <4,2> gate_up: gate_up R=1 / down R=2 (2 rows per read) lost 0.82-0.97x / 0.87-1.10x
// on Card 4; gate_up R=2 / down R=4 (half-block decode, all 12 kernels 0-spill) is the table above.
inline constexpr int hot8_rows(uint32_t wtype, Pass pass) noexcept {
    (void)wtype;
    return pass == Pass::gate_up ? 2 : 4;
}

// AllHot8 instantiates the hot8 kernels for every format (forced-max ABBA and parity tests);
// production instantiates them only where prefill_hot8_eligible() holds. HotR=0 uses hot8_rows().
template<uint32_t T, bool AllHot8 = false, int HotR = 0, bool ForceW22K = false>
inline void launch_gate_buckets(sycl::queue& q, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out, const CacheEntry& c,
    size_t slot, const SlotPlan& plan, size_t rb, float clamp_limit, const DeviceLut* lut,
    const uint16_t* packed, sycl::event& last, bool w22j = false, bool w22k = false) {
    const Hit* d_hits = device_hits(c, slot, plan);
    const Group* d_groups = device_groups(c, slot, plan.gate_up);
    auto launch = [&]<int MaxCnt, int R>(Bucket bucket) {
        const BucketRange range = plan.gate_up.buckets[uint8_t(bucket)];
        if (!range.count) return;
        const Layout layout(rb, 2304, int(range.count), R);
        last = b70::dsv41_lossless_hits_mr::detail::launch_nd(q, layout.jobs,
            PrefillGateUpKernel<T, MaxCnt, R>{{}, W_gate, W_up, exp_bytes_gate, exp_bytes_up,
                X, act_out, d_groups + range.first, d_hits, clamp_limit, layout, lut, packed});
    };
    const BucketRange hot16 = plan.gate_up.hot16;
    if (hot16.count) {
        if constexpr (prefill_w22k_tier_on<ForceW22K>(T, Pass::gate_up, kPrefillHot16Max)) {
            if (!w22k) throw std::logic_error("DSV41 prefill gate_up hot16 requested with w22k disabled");
            last = launch_w22k_tier<T, true, kPrefillHot16Max>(q, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X,
                act_out, d_groups + hot16.first, d_hits, hot16.count, clamp_limit, rb, lut, packed);
        } else {
            throw std::logic_error("DSV41 prefill gate_up hot16 without kernel");
        }
    }
    const BucketRange hot12 = plan.gate_up.hot12;
    if (hot12.count && prefill_w22k_tier_on<ForceW22K>(T, Pass::gate_up, kPrefillHot12Max)) {
        if constexpr (prefill_w22k_tier_on<ForceW22K>(T, Pass::gate_up, kPrefillHot12Max)) {
            if (!w22k) throw std::logic_error("DSV41 prefill gate_up W22K hot12 requested with w22k disabled");
            last = launch_w22k_tier<T, true, kPrefillHot12Max>(q, W_gate, W_up, exp_bytes_gate, exp_bytes_up, X,
                act_out, d_groups + hot12.first, d_hits, hot12.count, clamp_limit, rb, lut, packed);
        }
    } else if (hot12.count) {
        if constexpr (prefill_w22j_hot12_eligible(T, Pass::gate_up)) {
            if (!w22j) throw std::logic_error("DSV41 prefill gate_up hot12 requested with w22j disabled");
            constexpr size_t wpg = 2304 / (16 * 2);
            last = q.parallel_for(sycl::nd_range<1>(wpg * size_t(hot12.count) * 256, 256),
                PrefillHotW22JKernel<T, true, 2, 16, 9, kPrefillHot12Max>{{}, W_gate, W_up, exp_bytes_gate,
                    exp_bytes_up, X, act_out, d_groups + hot12.first, d_hits, clamp_limit, rb, wpg, lut, packed});
        } else {
            throw std::logic_error("DSV41 prefill gate_up hot12 without kernel");
        }
    }
    const BucketRange hot = plan.gate_up.buckets[uint8_t(Bucket::hot)];
    if (hot.count) {
        if (w22j && prefill_w22j_wg16_eligible(T, Pass::gate_up)) {
            if constexpr (prefill_w22j_wg16_eligible(T, Pass::gate_up)) {
                constexpr size_t wpg = 2304 / (16 * 2);
                last = q.parallel_for(sycl::nd_range<1>(wpg * size_t(hot.count) * 256, 256),
                    PrefillHotW22JKernel<T, true, 2, 16, 5, kPrefillHot8Max>{{}, W_gate, W_up, exp_bytes_gate,
                        exp_bytes_up, X, act_out, d_groups + hot.first, d_hits, clamp_limit, rb, wpg, lut, packed});
            }
        } else if constexpr (AllHot8 || prefill_hot8_eligible(T, Pass::gate_up)) {
            constexpr int R = HotR ? HotR : hot8_rows(T, Pass::gate_up);
            const Layout layout(rb, 2304, int(hot.count), R);
            last = b70::dsv41_lossless_hits_mr::detail::launch_nd(q, layout.jobs,
                PrefillGateUpHot8Kernel<T, R>{{}, W_gate, W_up, exp_bytes_gate, exp_bytes_up,
                    X, act_out, d_groups + hot.first, d_hits, clamp_limit, layout, lut, packed});
        } else {
            throw std::logic_error("DSV41 prefill gate_up hot8 groups without a hot8 kernel");
        }
    }
    launch.template operator()<4, 2>(Bucket::medium);
    if constexpr (T == GGML_IQ1_S) launch.template operator()<1, 4>(Bucket::single);
    else launch.template operator()<1, 8>(Bucket::single);
}

template<uint32_t T, bool AllHot8 = false, int HotR = 0, bool ForceW22K = false>
inline void launch_down_buckets(sycl::queue& q, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const CacheEntry& c, size_t slot, const SlotPlan& plan,
    const PassPlan& view, size_t rb, const DeviceLut* lut, const uint16_t* packed, sycl::event& last,
    bool w22j = false, bool w22k = false) {
    const Hit* d_hits = device_hits(c, slot, plan);
    const Group* d_groups = device_groups(c, slot, view);
    auto launch = [&]<int MaxCnt, int R>(Bucket bucket) {
        const BucketRange range = view.buckets[uint8_t(bucket)];
        if (!range.count) return;
        const Layout layout(rb, 5120, int(range.count), R);
        last = b70::dsv41_lossless_hits_mr::detail::launch_nd(q, layout.jobs,
            PrefillDownKernel<T, MaxCnt, R>{{}, W_down, exp_bytes_down, act_in, out,
                d_groups + range.first, d_hits, layout, lut, packed});
    };
    const BucketRange hot16 = view.hot16;
    if (hot16.count) {
        if constexpr (prefill_w22k_tier_on<ForceW22K>(T, Pass::down, kPrefillHot16Max)) {
            if (!w22k) throw std::logic_error("DSV41 prefill down hot16 requested with w22k disabled");
            last = launch_w22k_tier<T, false, kPrefillHot16Max>(q, W_down, nullptr, exp_bytes_down, 0, act_in, out,
                d_groups + hot16.first, d_hits, hot16.count, 0.0f, rb, lut, packed);
        } else {
            throw std::logic_error("DSV41 prefill down hot16 without kernel");
        }
    }
    const BucketRange hot12 = view.hot12;
    if (hot12.count && prefill_w22k_tier_on<ForceW22K>(T, Pass::down, kPrefillHot12Max)) {
        if constexpr (prefill_w22k_tier_on<ForceW22K>(T, Pass::down, kPrefillHot12Max)) {
            if (!w22k) throw std::logic_error("DSV41 prefill down W22K hot12 requested with w22k disabled");
            last = launch_w22k_tier<T, false, kPrefillHot12Max>(q, W_down, nullptr, exp_bytes_down, 0, act_in, out,
                d_groups + hot12.first, d_hits, hot12.count, 0.0f, rb, lut, packed);
        }
    } else if (hot12.count) {
        if constexpr (prefill_w22j_hot12_eligible(T, Pass::down)) {
            if (!w22j) throw std::logic_error("DSV41 prefill down hot12 requested with w22j disabled");
            constexpr size_t wpg = 5120 / (16 * 4);
            last = q.parallel_for(sycl::nd_range<1>(wpg * size_t(hot12.count) * 256, 256),
                PrefillHotW22JKernel<T, false, 4, 16, 9, kPrefillHot12Max>{{}, W_down, nullptr, exp_bytes_down,
                    0, act_in, out, d_groups + hot12.first, d_hits, 0.0f, rb, wpg, lut, packed});
        } else {
            throw std::logic_error("DSV41 prefill down hot12 without kernel");
        }
    }
    const BucketRange hot = view.buckets[uint8_t(Bucket::hot)];
    if (hot.count) {
        if (w22j && prefill_w22j_wg16_eligible(T, Pass::down)) {
            if constexpr (prefill_w22j_wg16_eligible(T, Pass::down)) {
                constexpr size_t wpg = 5120 / (16 * 4);
                last = q.parallel_for(sycl::nd_range<1>(wpg * size_t(hot.count) * 256, 256),
                    PrefillHotW22JKernel<T, false, 4, 16, 5, kPrefillHot8Max>{{}, W_down, nullptr, exp_bytes_down,
                        0, act_in, out, d_groups + hot.first, d_hits, 0.0f, rb, wpg, lut, packed});
            }
        } else if constexpr (AllHot8 || prefill_hot8_eligible(T, Pass::down)) {
            constexpr int R = HotR ? HotR : hot8_rows(T, Pass::down);
            const Layout layout(rb, 5120, int(hot.count), R);
            last = b70::dsv41_lossless_hits_mr::detail::launch_nd(q, layout.jobs,
                PrefillDownHot8Kernel<T, R>{{}, W_down, exp_bytes_down, act_in, out,
                    d_groups + hot.first, d_hits, layout, lut, packed});
        } else {
            throw std::logic_error("DSV41 prefill down hot8 groups without a hot8 kernel");
        }
    }
    launch.template operator()<4, 2>(Bucket::medium);
    if constexpr (T == GGML_IQ1_S || T == GGML_IQ1_M) launch.template operator()<1, 4>(Bucket::single);
    else launch.template operator()<1, 8>(Bucket::single);
}

// Largest tier this (format, pass) runs at or below hot: 16 / 12 (Wave-22K), 12 (Wave-22J), else 8.
template<bool ForceW22K>
inline int normalize_hot(uint32_t wtype, Pass pass, int hot, bool w22j, bool w22k) noexcept {
    if (hot == kPrefillHot16Max && !(w22k && prefill_w22k_tier_on<ForceW22K>(wtype, pass, kPrefillHot16Max)))
        hot = kPrefillHot12Max;
    if (hot == kPrefillHot12Max && !(w22j && prefill_w22j_hot12_eligible(wtype, pass)) &&
        !(w22k && prefill_w22k_tier_on<ForceW22K>(wtype, pass, kPrefillHot12Max)))
        hot = kPrefillHot8Max;
    return hot;
}

// gate_hot: 4 (shipped), 8 (Wave-22G hot8), 12 (Wave-22J/22K hot12) or 16 (Wave-22K hot16).
template<bool AllHot8 = false, int HotR = 0, bool ForceW22K = false>
inline bool launch_gate_up_hot(sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts, int FF, int K,
    float clamp_limit, int gate_hot, bool want_down8, bool w22j = false, int down_extra_hot = 0,
    bool w22k = false) {
    if (!q.is_in_order() || FF != 2304 || K != 5120 || n_local_experts != 64 || !supported_format(wtype))
        return false;
    if (!(clamp_limit > 0.0f) || !std::isfinite(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed prefill SwiGLU clamp");
    if (gate_hot != kPrefillHot4Max && gate_hot != kPrefillHot8Max && gate_hot != kPrefillHot12Max &&
        gate_hot != kPrefillHot16Max)
        throw std::invalid_argument("DSV41 invalid routed prefill hot group size");
    w22k = w22k && w22j;
    gate_hot = normalize_hot<ForceW22K>(wtype, Pass::gate_up, gate_hot, w22j, w22k);
    if (!AllHot8 && !prefill_hot8_eligible(wtype, Pass::gate_up)) gate_hot = kPrefillHot4Max;
    const size_t rb = validate_common(q, wtype, X, act_out, hits, n_hits, M, n_local_experts, FF, K, true);
    dsv41_hits_detail::check_bank(W_gate, exp_bytes_gate, n_local_experts, rb, act_out, n_hits, FF);
    dsv41_hits_detail::check_bank(W_up, exp_bytes_up, n_local_experts, rb, act_out, n_hits, FF);
    auto& c = cache(q);
    std::lock_guard<std::mutex> lock(*c.mu);
    const uint64_t digest = hits_digest(hits, n_hits);
    const size_t slot = (c.next_slot++) % kRingSlots;
    SlotPlan& plan = upload_plan(c, q, slot, hits, n_hits, digest, gate_hot, want_down8, down_extra_hot);
    b70::dsv41_lossless_hits_mr::detail::dispatch_type(q, wtype,
        [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_gate_buckets<T, AllHot8, HotR, ForceW22K>(q, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X,
                act_out, c, slot, plan, rb, clamp_limit, lut, packed, c.ev_k[slot], w22j, w22k);
        });
    return true;
}

inline bool launch_gate_up(sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts, int FF, int K,
    float clamp_limit) {
    const bool hot8 = prefill_hot8_env_enabled();
    const bool w22j = hot8 && prefill_w22j_env_enabled();
    const bool w22k = w22j && prefill_w22k_env_enabled();
    const int gate_hot = prefill_w22k_hot_max(wtype, Pass::gate_up, hot8, w22j, w22k);
    // Stage the complementary hot view in down8 when hybrid blocks (e.g., IQ2_S gate + IQ3_XXS down) pair 8 <-> 12
    // (Wave-22J) or 8 <-> 12 <-> 16 (Wave-22K, prefill_w22k_extra_hot).
    const int extra_hot = !hot8 ? 0
        : w22k ? prefill_w22k_extra_hot(wtype, hot8, w22j, w22k)
        : (w22j && gate_hot == kPrefillHot8Max ? kPrefillHot12Max
           : (prefill_any_hot8(Pass::down) && gate_hot != kPrefillHot8Max ? kPrefillHot8Max : 0));
    return launch_gate_up_hot(q, wtype, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X, act_out, hits, n_hits,
        M, n_local_experts, FF, K, clamp_limit, gate_hot, extra_hot == kPrefillHot8Max, w22j, extra_hot, w22k);
}

// down_hot: 4 (shipped), 8 (Wave-22G hot8), 12 (Wave-22J/22K hot12) or 16 (Wave-22K hot16). Reuses
// gate_up view when gate_hot == down_hot > 4, down8 when down_hot == down_extra_hot, or down when 4.
template<bool AllHot8 = false, int HotR = 0, bool ForceW22K = false>
inline bool launch_down_hot(sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const dsv41_ep::EpRankHit* hits, int n_hits,
    int n_local_experts, int E, int FF, int down_hot, bool w22j = false, bool w22k = false) {
    if (!q.is_in_order() || E != 5120 || FF != 2304 || n_local_experts != 64 || !supported_format(wtype))
        return false;
    if (down_hot != kPrefillHot4Max && down_hot != kPrefillHot8Max && down_hot != kPrefillHot12Max &&
        down_hot != kPrefillHot16Max)
        throw std::invalid_argument("DSV41 invalid routed prefill hot group size");
    w22k = w22k && w22j;
    down_hot = normalize_hot<ForceW22K>(wtype, Pass::down, down_hot, w22j, w22k);
    if (!AllHot8 && !prefill_hot8_eligible(wtype, Pass::down)) down_hot = kPrefillHot4Max;
    if (n_hits > kMaxDown8Hits) down_hot = kPrefillHot4Max;
    const size_t rb = validate_common(q, wtype, act_in, out, hits, n_hits, n_hits, n_local_experts, E, FF, false);
    dsv41_hits_detail::check_bank(W_down, exp_bytes_down, n_local_experts, rb, out, n_hits, E);
    auto& c = cache(q);
    std::lock_guard<std::mutex> lock(*c.mu);
    const uint64_t digest = hits_digest(hits, n_hits);
    const size_t q_hash = std::hash<sycl::queue>{}(q);
    size_t slot;
    SlotPlan* plan;
    const PassPlan* view_ptr = nullptr;
    if (c.last_valid && c.last_q_hash == q_hash && c.last_hits == hits &&
        c.last_n_hits == n_hits && c.last_digest == digest) {
        SlotPlan& prev = c.plans[c.last_slot];
        if (down_hot == kPrefillHot4Max) view_ptr = &prev.down;
        else if (down_hot == prev.gate_hot) view_ptr = &prev.gate_up;
        else if (prev.has_down8 && down_hot == prev.down_extra_hot) view_ptr = &prev.down8;
    }
    if (view_ptr) {
        slot = c.last_slot;
        plan = &c.plans[slot];
        ++c.down_reuse_count;
    } else {
        const bool want8 = down_hot == kPrefillHot8Max;
        const int g_hot = down_hot >= kPrefillHot12Max ? down_hot : kGateHotMax;
        slot = (c.next_slot++) % kRingSlots;
        plan = &upload_plan(c, q, slot, hits, n_hits, digest, g_hot, want8);
        view_ptr = down_hot >= kPrefillHot12Max ? &plan->gate_up : (want8 ? &plan->down8 : &plan->down);
    }
    const PassPlan& view = *view_ptr;
    b70::dsv41_lossless_hits_mr::detail::dispatch_type(q, wtype,
        [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_down_buckets<T, AllHot8, HotR, ForceW22K>(q, W_down, exp_bytes_down, act_in, out, c, slot,
                *plan, view, rb, lut, packed, c.ev_k[slot], w22j, w22k);
        });
    return true;
}

inline bool launch_down(sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const dsv41_ep::EpRankHit* hits, int n_hits,
    int n_local_experts, int E, int FF) {
    const bool hot8 = prefill_hot8_env_enabled();
    const bool w22j = hot8 && prefill_w22j_env_enabled();
    const bool w22k = w22j && prefill_w22k_env_enabled();
    return launch_down_hot(q, wtype, W_down, exp_bytes_down, act_in, out, hits, n_hits, n_local_experts, E, FF,
        prefill_w22k_hot_max(wtype, Pass::down, hot8, w22j, w22k), w22j, w22k);
}
} // namespace prefill_detail
#endif

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts, int FF, int K,
    float clamp_limit) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W_gate; (void)exp_bytes_gate; (void)W_up; (void)exp_bytes_up;
    (void)X; (void)act_out; (void)hits; (void)n_hits; (void)M; (void)n_local_experts;
    (void)FF; (void)K; (void)clamp_limit;
    return false;
#else
    return prefill_detail::launch_gate_up(q, wtype, W_gate, exp_bytes_gate, W_up, exp_bytes_up,
        X, act_out, hits, n_hits, M, n_local_experts, FF, K, clamp_limit);
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_routed_hits_prefill_down_scale(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const dsv41_ep::EpRankHit* hits, int n_hits,
    int n_local_experts, int E, int FF) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W_down; (void)exp_bytes_down; (void)act_in; (void)out;
    (void)hits; (void)n_hits; (void)n_local_experts; (void)E; (void)FF;
    return false;
#else
    return prefill_detail::launch_down(q, wtype, W_down, exp_bytes_down, act_in, out, hits, n_hits,
        n_local_experts, E, FF);
#endif
}
#endif // !B70_SHARED_HOST_ONLY
} // namespace b70::dsv41_lossless_hits_mr
