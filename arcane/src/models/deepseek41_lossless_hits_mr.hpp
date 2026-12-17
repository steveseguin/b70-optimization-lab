#pragma once
// Wave-21M candidate 1: exact multi-hit reuse, 64 single-hit rows/WG, packed IQ1 LUTs.
// The per-row FP32 mac chain and subgroup butterfly reduction are unchanged.
#include "deepseek41_moe_hits.hpp"

#include <array>
#include <bit>
#include <cstdint>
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

#ifndef B70_XE_LPG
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

#ifndef B70_XE_LPG
namespace prefill_detail {
using b70::dsv41_lossless_hits_mr::detail::DeviceLut;
using b70::dsv41_lossless_hits_mr::detail::Grid;
using b70::dsv41_lossless_hits_mr::detail::Layout;
using b70::dsv41_lossless_hits_mr::detail::SingleDot;
using b70::dsv41_lossless_hits_mr::detail::Slm;
using b70::dsv41_graph_detail::HitKernelProperties;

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
    uint32_t n_groups = 0;
};
struct SlotPlan {
    PassPlan gate_up;
    PassPlan down;
    size_t hit_offset = 0;
    size_t bytes = 0;
};

// Two pass-specific Group views share one sorted Hit array. At most three
// eight-byte records per hit are uploaded in one contiguous pinned-USM copy.
inline constexpr size_t kMetaBytes = 3 * size_t(kMaxPrefillHits) * sizeof(Group);
static_assert(kMetaBytes == 98304);
inline constexpr size_t kRingSlots = 8;
inline constexpr int kGateHotMax = 4;
inline constexpr int kDownHotMax = 4;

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

// Stable counting sort by expert, then independent GateUp/Down chunk views.
// Hit::hit_slot preserves the original row, including exact duplicate hits.
inline SlotPlan& make_plan(CacheEntry& c, size_t slot, const dsv41_ep::EpRankHit* src, int n_hits) {
    std::array<int, 64> counts{};
    for (int i = 0; i < n_hits; ++i) ++counts[size_t(src[i].local_expert)];
    std::array<int, 64> cursor{};
    int total = 0;
    for (int e = 0; e < 64; ++e) {
        cursor[size_t(e)] = total;
        total += counts[size_t(e)];
    }
    c.order.resize(size_t(n_hits));
    for (int i = 0; i < n_hits; ++i)
        c.order[size_t(cursor[size_t(src[i].local_expert)]++)] = uint16_t(i);

    SlotPlan& plan = c.plans[slot];
    plan.hit_offset = 2 * size_t(n_hits) * sizeof(Group);
    plan.bytes = plan.hit_offset + size_t(n_hits) * sizeof(Hit);
    uint8_t* h_slot = c.host_ring + slot * kMetaBytes;
    auto* sorted_hits = reinterpret_cast<Hit*>(h_slot + plan.hit_offset);
    for (int i = 0; i < n_hits; ++i) {
        const int original = c.order[size_t(i)];
        const auto& h = src[original];
        sorted_hits[i] = Hit{uint16_t(h.token_idx), uint16_t(original), h.weight};
    }

    auto build_pass = [&](PassPlan& pass, int hot_max, size_t group_offset) {
        pass = PassPlan{};
        pass.group_offset = group_offset;
        c.group_scratch.clear();
        for (int first = 0; first < n_hits;) {
            const int expert = src[c.order[size_t(first)]].local_expert;
            int end = first + 1;
            while (end < n_hits && src[c.order[size_t(end)]].local_expert == expert) ++end;
            int at = first;
            while (at < end) {
                const int remaining = end - at;
                int count = std::min(hot_max, remaining);
                if (remaining > hot_max && remaining - count < 5)
                    count = std::min(hot_max, (remaining + 1) / 2);
                const auto bucket = count >= 5 ? Bucket::hot : (count >= 2 ? Bucket::medium : Bucket::single);
                c.group_scratch.push_back(Group{uint16_t(expert), uint16_t(at), uint8_t(count),
                                               {uint8_t(bucket), 0, 0}});
                at += count;
            }
            first = end;
        }
        auto* dst = reinterpret_cast<Group*>(h_slot + group_offset);
        for (auto bucket : {Bucket::hot, Bucket::medium, Bucket::single}) {
            auto& range = pass.buckets[uint8_t(bucket)];
            range.first = pass.n_groups;
            for (const Group& g : c.group_scratch) {
                if (g.reserved[0] != uint8_t(bucket)) continue;
                dst[pass.n_groups++] = g;
                ++range.count;
            }
        }
    };
    build_pass(plan.gate_up, kGateHotMax, 0);
    build_pass(plan.down, kDownHotMax, size_t(n_hits) * sizeof(Group));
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

inline SlotPlan& upload_plan(CacheEntry& c, sycl::queue& q, size_t slot,
                             const dsv41_ep::EpRankHit* hits, int n_hits, uint64_t digest) {
    if (c.pending[slot]) {
        c.ev_k[slot].wait_and_throw();
        c.pending[slot] = false;
    }
    SlotPlan& plan = make_plan(c, slot, hits, n_hits);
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

template<uint32_t T>
inline void launch_gate_buckets(sycl::queue& q, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out, const CacheEntry& c,
    size_t slot, const SlotPlan& plan, size_t rb, float clamp_limit, const DeviceLut* lut,
    const uint16_t* packed, sycl::event& last) {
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
    launch.template operator()<4, 2>(Bucket::hot);
    launch.template operator()<4, 2>(Bucket::medium);
    if constexpr (T == GGML_IQ1_S) launch.template operator()<1, 4>(Bucket::single);
    else launch.template operator()<1, 8>(Bucket::single);
}

template<uint32_t T>
inline void launch_down_buckets(sycl::queue& q, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const CacheEntry& c, size_t slot, const SlotPlan& plan,
    size_t rb, const DeviceLut* lut, const uint16_t* packed, sycl::event& last) {
    const Hit* d_hits = device_hits(c, slot, plan);
    const Group* d_groups = device_groups(c, slot, plan.down);
    auto launch = [&]<int MaxCnt, int R>(Bucket bucket) {
        const BucketRange range = plan.down.buckets[uint8_t(bucket)];
        if (!range.count) return;
        const Layout layout(rb, 5120, int(range.count), R);
        last = b70::dsv41_lossless_hits_mr::detail::launch_nd(q, layout.jobs,
            PrefillDownKernel<T, MaxCnt, R>{{}, W_down, exp_bytes_down, act_in, out,
                d_groups + range.first, d_hits, layout, lut, packed});
    };
    launch.template operator()<4, 2>(Bucket::hot);
    launch.template operator()<4, 2>(Bucket::medium);
    if constexpr (T == GGML_IQ1_S || T == GGML_IQ1_M) launch.template operator()<1, 4>(Bucket::single);
    else launch.template operator()<1, 8>(Bucket::single);
}

inline bool launch_gate_up(sycl::queue& q, uint32_t wtype, const uint8_t* W_gate, size_t exp_bytes_gate,
    const uint8_t* W_up, size_t exp_bytes_up, const float* X, float* act_out,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts, int FF, int K,
    float clamp_limit) {
    if (!q.is_in_order() || FF != 2304 || K != 5120 || n_local_experts != 64 || !supported_format(wtype))
        return false;
    if (!(clamp_limit > 0.0f) || !std::isfinite(clamp_limit))
        throw std::invalid_argument("DSV41 invalid routed prefill SwiGLU clamp");
    const size_t rb = validate_common(q, wtype, X, act_out, hits, n_hits, M, n_local_experts, FF, K, true);
    dsv41_hits_detail::check_bank(W_gate, exp_bytes_gate, n_local_experts, rb, act_out, n_hits, FF);
    dsv41_hits_detail::check_bank(W_up, exp_bytes_up, n_local_experts, rb, act_out, n_hits, FF);
    auto& c = cache(q);
    std::lock_guard<std::mutex> lock(*c.mu);
    const uint64_t digest = hits_digest(hits, n_hits);
    const size_t slot = (c.next_slot++) % kRingSlots;
    SlotPlan& plan = upload_plan(c, q, slot, hits, n_hits, digest);
    b70::dsv41_lossless_hits_mr::detail::dispatch_type(q, wtype,
        [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_gate_buckets<T>(q, W_gate, exp_bytes_gate, W_up, exp_bytes_up, X, act_out,
                                   c, slot, plan, rb, clamp_limit, lut, packed, c.ev_k[slot]);
        });
    return true;
}

inline bool launch_down(sycl::queue& q, uint32_t wtype, const uint8_t* W_down, size_t exp_bytes_down,
    const float* act_in, float* out, const dsv41_ep::EpRankHit* hits, int n_hits,
    int n_local_experts, int E, int FF) {
    if (!q.is_in_order() || E != 5120 || FF != 2304 || n_local_experts != 64 || !supported_format(wtype))
        return false;
    const size_t rb = validate_common(q, wtype, act_in, out, hits, n_hits, n_hits, n_local_experts, E, FF, false);
    dsv41_hits_detail::check_bank(W_down, exp_bytes_down, n_local_experts, rb, out, n_hits, E);
    auto& c = cache(q);
    std::lock_guard<std::mutex> lock(*c.mu);
    const uint64_t digest = hits_digest(hits, n_hits);
    const size_t q_hash = std::hash<sycl::queue>{}(q);
    size_t slot;
    SlotPlan* plan;
    if (c.last_valid && c.last_q_hash == q_hash && c.last_hits == hits &&
        c.last_n_hits == n_hits && c.last_digest == digest) {
        slot = c.last_slot;
        plan = &c.plans[slot];
        ++c.down_reuse_count;
    } else {
        slot = (c.next_slot++) % kRingSlots;
        plan = &upload_plan(c, q, slot, hits, n_hits, digest);
    }
    b70::dsv41_lossless_hits_mr::detail::dispatch_type(q, wtype,
        [&]<uint32_t T>(const DeviceLut* lut, const uint16_t* packed) {
            launch_down_buckets<T>(q, W_down, exp_bytes_down, act_in, out, c, slot, *plan,
                                   rb, lut, packed, c.ev_k[slot]);
        });
    return true;
}
} // namespace prefill_detail
#endif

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
} // namespace b70::dsv41_lossless_hits_mr
