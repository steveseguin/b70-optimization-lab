#pragma once
// Wave-22P: Qwen4 IQ3_S/IQ3_XXS decode/verify (M=1..8) routed experts.
// One launch for gate/up+SwiGLU and one for down+ordered top-k reduction.
// No xe2_gemv.hpp dependency: this header is safe in a per_source standalone TU.

#include "device.hpp"
#include "gguf.hpp"
#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace b70::qwen4_lossless_iq3_hits_dec {

inline constexpr int SG = 16;
inline constexpr int WG_SG = 8;
inline constexpr int WG = SG * WG_SG;
inline constexpr int MAX_PAIRS = 64;
inline constexpr int DOWN_ROWS = 16;

inline bool env_enabled() noexcept {
    const char* v = std::getenv("B70_QWEN4_LOSSLESS_IQ3_HITS_DEC");
    return v && std::strcmp(v, "0") != 0;
}

inline constexpr bool supported_type(uint32_t t) noexcept {
    return t == GGML_IQ3_S || t == GGML_IQ3_XXS;
}

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

namespace detail {

inline bool aligned4(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
inline bool aligned2(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 1u) == 0; }

inline uint16_t ld16a2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
    return v;
}
inline uint32_t ld32a2(const uint8_t* p) noexcept {
    return uint32_t(ld16a2(p)) | (uint32_t(ld16a2(p + 2)) << 16);
}

struct Iq3sHeader { float d; uint32_t qh_lo, qh_hi, sc32; };
inline Iq3sHeader header_a2(const uint8_t* b) noexcept {
    return {iquant_detail::half_float(ld16a2(b)), ld32a2(b + 66), ld32a2(b + 70), ld32a2(b + 106)};
}

[[gnu::always_inline]] inline sycl::float4 load_f4_global(const float* p) noexcept {
    auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p);
    sycl::float4 v;
    v.load(0, mp);
    return v;
}

template<int CNT>
[[gnu::always_inline]] inline void load_x4(const float* const* xp, int b, int p, int lane,
                                           sycl::float4* x) noexcept {
    const int k = b * 256 + p * 64 + lane * 4;
    #pragma unroll
    for (int c = 0; c < CNT; ++c) x[c] = load_f4_global(xp[c] + k);
}

template<int CNT>
[[gnu::always_inline]] inline void iq3s_mac(const uint8_t* blk, const Iq3sHeader& h,
                                            const uint32_t* grid, int p, int lane,
                                            const sycl::float4* x, float* acc) noexcept {
    const int r8 = lane & 7, second = r8 & 1, ib = 2 * p + (lane >> 3);
    const uint32_t qh = ((ib < 4 ? h.qh_lo : h.qh_hi) >> (8 * (ib & 3))) & 255u;
    const uint32_t idx = blk[2 + 16 * p + lane] | ((qh << (8 - r8)) & 256u);
    const uint32_t packed = grid[idx];
    const uint32_t signs = blk[74 + 8 * p + (lane >> 1)];
    const uint32_t sc = (h.sc32 >> (8 * (ib >> 1))) & 255u;
    const uint32_t sn = (ib & 1) ? (sc >> 4) : (sc & 15u);
    const float db = h.d * static_cast<float>(1 + 2 * sn);
    float w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = int((packed >> (8 * j)) & 255u);
        w[j] = float((signs & (1u << (second * 4 + j))) ? -v : v);
    }
    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        float dot = ::b70::mac(0.0f, w[0], x[c].x());
        dot = ::b70::mac(dot, w[1], x[c].y());
        dot = ::b70::mac(dot, w[2], x[c].z());
        dot = ::b70::mac(dot, w[3], x[c].w());
        acc[c] = ::b70::mac(acc[c], db, dot);
    }
}

template<uint32_t T> struct GridSlm { typename iquant_detail::IqGrid<T>::T v[iquant_detail::IqGrid<T>::N]; };
template<> struct GridSlm<GGML_IQ3_S> { uint32_t v[512]; };

struct GuMeta {
    int n_u, u_exp[MAX_PAIRS], u_cnt[MAX_PAIRS], u_start[MAX_PAIRS], u_slot[MAX_PAIRS];
};

} // namespace detail

// Gate/up: a representative route owns all hits of its expert. Duplicate work-groups
// retire after the common grid barrier; OOB routes only zero their own activation slot.
template<uint32_t T, int R, int MaxCnt>
struct GateUpHitsKernel : Props {
    const uint8_t *Wg, *Wu;
    const float* X;
    const int32_t* ids;
    float* out;
    const iquant_detail::DeviceLut* lut;
    size_t rb, ebg, ebu;
    int pairs, top_k, FF, K, row_groups, exp_lo, exp_hi;

    template<int CNT, class Grid>
    void eval(const sycl::sub_group& sg, int lane, int u, int ff0, detail::GuMeta& meta, const Grid* grid, int c0 = 0) const {
        const int u0 = meta.u_start[u];
        int sp[CNT];
        const float* xp[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            sp[c] = c0 + c < meta.u_cnt[u] ? meta.u_slot[u0 + c0 + c] : -1;
            const int safe = sp[c] >= 0 ? sp[c] : 0;
            xp[c] = X + size_t(safe / top_k) * K;
        }
        const size_t le = size_t(meta.u_exp[u]);
        const uint8_t* gp[R];
        const uint8_t* up[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ff = std::min(ff0 + r, FF - 1);
            gp[r] = Wg + le * ebg + size_t(ff) * rb;
            up[r] = Wu ? Wu + le * ebu + size_t(ff) * rb : Wg + le * ebg + size_t(FF + ff) * rb;
        }
        float ag[R][CNT] = {}, au[R][CNT] = {};
        for (int b = 0; b < K / 256; ++b) {
            const size_t off = size_t(b) * iquant_detail::block_bytes(T);
            if constexpr (T == GGML_IQ3_S) {
                detail::Iq3sHeader gh[R], uh[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) { gh[r] = detail::header_a2(gp[r] + off); uh[r] = detail::header_a2(up[r] + off); }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    sycl::float4 x[CNT];
                    detail::load_x4<CNT>(xp, b, p, lane, x);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        detail::iq3s_mac<CNT>(gp[r] + off, gh[r], grid, p, lane, x, ag[r]);
                        detail::iq3s_mac<CNT>(up[r] + off, uh[r], grid, p, lane, x, au[r]);
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    auto gv = [&](int k, float w) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) ag[r][c] = ::b70::mac(ag[r][c], w, xp[c][k]);
                    };
                    auto uv = [&](int k, float w) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) au[r][c] = ::b70::mac(au[r][c], w, xp[c][k]);
                    };
                    iquant_detail::visit_block_g<T, true>(gp[r] + off, lut, grid, b * 256, lane, gv);
                    iquant_detail::visit_block_g<T, true>(up[r] + off, lut, grid, b * 256, lane, uv);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const float gv = sycl::reduce_over_group(sg, ag[r][c], sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, au[r][c], sycl::plus<float>());
                if (lane == 0 && c < CNT && sp[c] >= 0 && ff0 + r < FF) {
                    out[size_t(sp[c]) * FF + ff0 + r] = gv / (1.0f + sycl::exp(-gv)) * uv;
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<detail::GridSlm<T>>(it.get_group());
        auto& meta = *sycl::ext::oneapi::group_local_memory_for_overwrite<detail::GuMeta>(it.get_group());
        const int lid = int(it.get_local_linear_id());
        constexpr int N = T == GGML_IQ3_S ? 512 : iquant_detail::IqGrid<T>::N;
        const auto* src = T == GGML_IQ3_S ? lut->iq3s : iquant_detail::IqGrid<T>::global(lut);
        for (int i = lid; i < N; i += WG) sm.v[i] = src[i];
        if (lid == 0) {
            meta.n_u = 0;
            int off = 0;
            for (int i = 0; i < pairs; ++i) {
                const int e = ids[i];
                if (e >= exp_lo && e < exp_hi) {
                    bool seen = false;
                    for (int j = 0; j < i; ++j) seen |= ids[j] == e;
                    if (seen) continue;
                }
                const int u = meta.n_u++;
                meta.u_exp[u] = (e >= exp_lo && e < exp_hi) ? e - exp_lo : -1;
                meta.u_start[u] = off;
                int cnt = 0;
                if (meta.u_exp[u] >= 0) {
                    for (int j = i; j < pairs; ++j) if (ids[j] == e) { meta.u_slot[off + cnt] = j; ++cnt; }
                } else {
                    meta.u_slot[off] = i; cnt = 1;
                }
                meta.u_cnt[u] = cnt;
                off += cnt;
            }
        }
        sycl::group_barrier(it.get_group());
        const auto sg = it.get_sub_group();
        const int sid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const int g = int(it.get_group(0));
        const int u = g / row_groups;
        const int ff0 = ((g % row_groups) * WG_SG + sid) * R;
        if (u >= meta.n_u || ff0 >= FF) return;
        if (meta.u_exp[u] < 0) {
            if (lane == 0) for (int r = 0; r < R; ++r) if (ff0 + r < FF)
                out[size_t(meta.u_slot[meta.u_start[u]]) * FF + ff0 + r] = 0.0f;
            return;
        }
        const int cnt = meta.u_cnt[u];
        const auto* grid = sm.v;
        if constexpr (MaxCnt == 1) {
            if (cnt == 1) eval<1>(sg, lane, u, ff0, meta, grid);
            else for (int c0 = 0; c0 < cnt; ++c0) eval<1>(sg, lane, u, ff0, meta, grid, c0);
        } else if constexpr (MaxCnt == 2) {
            if (cnt == 1) eval<1>(sg, lane, u, ff0, meta, grid);
            else if (cnt == 2) eval<2>(sg, lane, u, ff0, meta, grid);
            else for (int c0 = 0; c0 < cnt; c0 += 2) eval<2>(sg, lane, u, ff0, meta, grid, c0);
        } else {
            if (cnt == 1) eval<1>(sg, lane, u, ff0, meta, grid);
            else if (cnt == 2) eval<2>(sg, lane, u, ff0, meta, grid);
            else if (cnt <= 4) eval<4>(sg, lane, u, ff0, meta, grid);
            else for (int c0 = 0; c0 < cnt; c0 += 4) eval<4>(sg, lane, u, ff0, meta, grid, c0);
        }
    }
};

struct DownMeta {
    int n_u, u_exp[MAX_PAIRS], u_cnt[MAX_PAIRS], u_start[MAX_PAIRS], u_slot[MAX_PAIRS];
    int ids[MAX_PAIRS];
    float wts[MAX_PAIRS];
    float dots[MAX_PAIRS][DOWN_ROWS + 1];
};

// Fused SLM dedup + expert-parallel dot products + original ki=0..top_k-1 fold.
// SlotVariant additionally supports an expert-major down_slot output for the standalone (b) comparison.
template<uint32_t T, bool SlotVariant>
struct DownHitsKernel : Props {
    const uint8_t* W;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    float* down_slot;
    const iquant_detail::DeviceLut* lut;
    size_t rb, eb;
    int M, top_k, E, FF, exp_lo, exp_hi;
    bool add;

    template<int CNT, class Grid>
    void eval(const sycl::sub_group& sg, int lane, int u, int r0, DownMeta& sm, const Grid* grid, int c0 = 0) const {
        const uint8_t* we = W + size_t(sm.u_exp[u]) * eb;
        const int u0 = sm.u_start[u];
        int sp[CNT];
        const float* xp[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            sp[c] = c0 + c < sm.u_cnt[u] ? sm.u_slot[u0 + c0 + c] : -1;
            const int safe = sp[c] >= 0 ? sp[c] : 0;
            xp[c] = act + size_t(safe) * FF;
        }
        #pragma nounroll
        for (int rp = 0; rp < DOWN_ROWS; rp += 4) {
            const uint8_t* wp[4];
            float acc[4][CNT] = {};
            #pragma unroll
            for (int r = 0; r < 4; ++r) wp[r] = we + size_t(std::min(r0 + rp + r, E - 1)) * rb;
            for (int b = 0; b < FF / 256; ++b) {
                const size_t off = size_t(b) * iquant_detail::block_bytes(T);
                if constexpr (T == GGML_IQ3_S) {
                    detail::Iq3sHeader h[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) h[r] = detail::header_a2(wp[r] + off);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        sycl::float4 x[CNT];
                        detail::load_x4<CNT>(xp, b, p, lane, x);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) detail::iq3s_mac<CNT>(wp[r] + off, h[r], grid, p, lane, x, acc[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        auto visit = [&](int k, float w) {
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) acc[r][c] = ::b70::mac(acc[r][c], w, xp[c][k]);
                        };
                        iquant_detail::visit_block_g<T, true>(wp[r] + off, lut, grid, b * 256, lane, visit);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float dot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                    if (lane == 0 && sp[c] >= 0) sm.dots[sp[c]][rp + r] = dot;
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        auto& gs = *sycl::ext::oneapi::group_local_memory_for_overwrite<detail::GridSlm<T>>(it.get_group());
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<DownMeta>(it.get_group());
        const int lid = int(it.get_local_linear_id()), pairs = M * top_k;
        constexpr int N = T == GGML_IQ3_S ? 512 : iquant_detail::IqGrid<T>::N;
        const auto* src = T == GGML_IQ3_S ? lut->iq3s : iquant_detail::IqGrid<T>::global(lut);
        for (int i = lid; i < N; i += WG) gs.v[i] = src[i];
        if (lid == 0) {
            sm.n_u = 0;
            int off = 0;
            for (int i = 0; i < pairs; ++i) {
                const int e = ids[i];
                if (e < exp_lo || e >= exp_hi) continue;
                bool seen = false;
                for (int j = 0; j < i; ++j) seen |= ids[j] == e;
                if (seen) continue;
                const int u = sm.n_u++;
                sm.u_exp[u] = e - exp_lo;
                sm.u_start[u] = off;
                int cnt = 0;
                for (int j = i; j < pairs; ++j) if (ids[j] == e) { sm.u_slot[off + cnt] = j; ++cnt; }
                sm.u_cnt[u] = cnt;
                off += cnt;
            }
        }
        if (lid < pairs) {
            sm.ids[lid] = ids[lid]; sm.wts[lid] = wts[lid];
            #pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) sm.dots[lid][r] = 0.0f;
        }
        sycl::group_barrier(it.get_group());
        const auto sg = it.get_sub_group();
        const int sid = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const int r0 = int(it.get_group(0)) * DOWN_ROWS;
        for (int u = sid; u < sm.n_u; u += WG_SG) {
            const int cnt = sm.u_cnt[u];
            if (cnt == 1) eval<1>(sg, lane, u, r0, sm, gs.v);
            else if (cnt == 2) eval<2>(sg, lane, u, r0, sm, gs.v);
            else if (cnt <= 4) eval<4>(sg, lane, u, r0, sm, gs.v);
            else for (int c0 = 0; c0 < cnt; c0 += 4) eval<4>(sg, lane, u, r0, sm, gs.v, c0);
        }
        sycl::group_barrier(it.get_group());
        if constexpr (SlotVariant) {
            for (int idx = lid; idx < pairs * DOWN_ROWS; idx += WG) {
                const int r = idx & (DOWN_ROWS - 1);
                if (r0 + r < E)
                    down_slot[size_t(idx / DOWN_ROWS) * E + r0 + r] = sm.dots[idx / DOWN_ROWS][r];
            }
        } else if (sid < M && lane < DOWN_ROWS && r0 + lane < E) {
            float sum = 0.0f;
            for (int ki = 0; ki < top_k; ++ki) {
                const int mk = sid * top_k + ki;
                if (sm.ids[mk] < exp_lo || sm.ids[mk] >= exp_hi) continue;
                sum = ::b70::mac(sum, sm.wts[mk], sm.dots[mk][lane]);
            }
            float& dst = out[size_t(sid) * E + r0 + lane];
            if (add) dst += sum; else dst = sum;
        }
    }
};

struct OrderedReduceKernel : Props {
    const float* slots; const int32_t* ids; const float* wts; float* out;
    int M, top_k, E, exp_lo, exp_hi; bool add;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= size_t(M) * E) return;
        const int m = int(i / E);
        float sum = 0.0f;
        for (int ki = 0; ki < top_k; ++ki) {
            const int mk = m * top_k + ki;
            if (ids[mk] < exp_lo || ids[mk] >= exp_hi) continue;
            sum = ::b70::mac(sum, wts[mk], slots[size_t(mk) * E + (i % E)]);
        }
        if (add) out[i] += sum; else out[i] = sum;
    }
};

namespace detail {

inline bool common(sycl::queue& q, const float* x, const int32_t* ids, float* out,
                   int M, int top_k, int rows, int K, int elo, int ehi) {
    return q.is_in_order() && x && ids && out && aligned4(x) && aligned4(ids) && aligned4(out) &&
           M >= 1 && M <= 8 && top_k >= 1 && top_k <= 8 && M * top_k <= MAX_PAIRS &&
           rows > 0 && rows <= (1 << 24) && K > 0 && K % 256 == 0 && rows % 4 == 0 &&
           elo >= 0 && ehi > elo && ehi - elo <= 512;
}

template<uint32_t T, int R, int MaxCnt>
void launch_gu_cell(sycl::queue& q, const uint8_t* wg, const uint8_t* wu, const float* x, const int32_t* ids,
                    float* out, int M, int top_k, int FF, int K, int elo, int ehi) {
    const size_t rb = iquant_detail::row_bytes(T, K), ebg = rb * FF * (wu ? 1 : 2), ebu = rb * FF;
    const size_t rg = (size_t(FF) + WG_SG * R - 1u) / (WG_SG * R);
    const size_t groups = size_t(M * top_k) * rg;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * WG, WG),
        GateUpHitsKernel<T, R, MaxCnt>{{}, wg, wu, x, ids, out, iquant_detail::device_lut(q), rb, ebg, ebu,
                                        M * top_k, top_k, FF, K, int(rg), elo, ehi}));
}

template<uint32_t T>
void launch_gu_t(sycl::queue& q, const uint8_t* wg, const uint8_t* wu, const float* x, const int32_t* ids,
                 float* out, int M, int top_k, int FF, int K, int elo, int ehi) {
    if (M == 1) launch_gu_cell<T, 4, 1>(q, wg, wu, x, ids, out, M, top_k, FF, K, elo, ehi);
    else if (M == 2) launch_gu_cell<T, 4, 2>(q, wg, wu, x, ids, out, M, top_k, FF, K, elo, ehi);
    else launch_gu_cell<T, 2, 4>(q, wg, wu, x, ids, out, M, top_k, FF, K, elo, ehi);
}

template<uint32_t T, bool Slot>
void launch_dn_t(sycl::queue& q, const uint8_t* w, const float* act, const int32_t* ids, const float* wts,
                 float* out, float* slots, int M, int top_k, int E, int FF, bool add, int elo, int ehi) {
    const size_t rb = iquant_detail::row_bytes(T, FF), groups = (size_t(E) + DOWN_ROWS - 1u) / DOWN_ROWS;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * WG, WG),
        DownHitsKernel<T, Slot>{{}, w, act, ids, wts, out, slots, iquant_detail::device_lut(q), rb, rb * E,
                                M, top_k, E, FF, elo, ehi, add}));
}

template<class F> void dispatch_type(uint32_t t, F&& f) {
    if (t == GGML_IQ3_S) f.template operator()<GGML_IQ3_S>();
    else f.template operator()<GGML_IQ3_XXS>();
}

} // namespace detail

inline bool can_launch_gate_up(sycl::queue& q, uint32_t t, const uint8_t* wg, const uint8_t* wu,
                               const float* x, const int32_t* ids, float* out, int M, int top_k,
                               int FF, int K, int elo, int ehi) {
    return supported_type(t) && wg && (t != GGML_IQ3_S || (detail::aligned2(wg) && (!wu || detail::aligned2(wu)))) &&
           detail::common(q, x, ids, out, M, top_k, FF, K, elo, ehi) && iquant_detail::device_lut(q);
}

inline void launch_gate_up(sycl::queue& q, uint32_t t, const uint8_t* wg, const uint8_t* wu,
                           const float* x, const int32_t* ids, float* out, int M, int top_k,
                           int FF, int K, int elo = 0, int ehi = 512) {
    if (!can_launch_gate_up(q, t, wg, wu, x, ids, out, M, top_k, FF, K, elo, ehi))
        throw std::invalid_argument("Qwen4 W22P invalid gate_up");
    detail::dispatch_type(t, [&]<uint32_t T>() { detail::launch_gu_t<T>(q, wg, wu, x, ids, out, M, top_k, FF, K, elo, ehi); });
}

inline bool can_launch_down(sycl::queue& q, uint32_t t, const uint8_t* w, const float* act,
                            const int32_t* ids, const float* wts, float* out, int M, int top_k,
                            int E, int FF, int elo, int ehi) {
    return supported_type(t) && w && wts && (t != GGML_IQ3_S || detail::aligned2(w)) && detail::aligned4(wts) &&
           detail::common(q, act, ids, out, M, top_k, E, FF, elo, ehi) && iquant_detail::device_lut(q);
}

// slot_variant=false is the production fused kernel. slot_variant=true measures expert-major down_slot + reduce.
inline void launch_down(sycl::queue& q, uint32_t t, const uint8_t* w, const float* act,
                        const int32_t* ids, const float* wts, float* out, int M, int top_k,
                        int E, int FF, bool add = false, int elo = 0, int ehi = 512,
                        bool slot_variant = false, float* slots = nullptr) {
    if (!can_launch_down(q, t, w, act, ids, wts, out, M, top_k, E, FF, elo, ehi) || (slot_variant && !slots))
        throw std::invalid_argument("Qwen4 W22P invalid down");
    detail::dispatch_type(t, [&]<uint32_t T>() {
        if (slot_variant) {
            detail::launch_dn_t<T, true>(q, w, act, ids, wts, out, slots, M, top_k, E, FF, add, elo, ehi);
            const size_t n = size_t(M) * E, groups = (n + WG - 1) / WG;
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                OrderedReduceKernel{{}, slots, ids, wts, out, M, top_k, E, elo, ehi, add}));
        } else {
            detail::launch_dn_t<T, false>(q, w, act, ids, wts, out, slots, M, top_k, E, FF, add, elo, ehi);
        }
    });
}

} // namespace b70::qwen4_lossless_iq3_hits_dec
