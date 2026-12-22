#pragma once
// Wave-25F Track B: 1-plane FP16 XMX DPAS NVFP4 MoE for Inkling-2-Mini Wide (M = 1..512, --mode balanced/speed).
//
// Reads the exact pack_tiles_compact_host expert layout already in VRAM (no extra weight bytes, no raw scales) and
// reuses the zero-spill helpers of nvfp4_dpas_m8. Lossy vs the 3-part lossless path in one place only: X and the SITU
// activations enter the DPAS as FP16 (FP32 accumulation, the 2^-8 weight-scale factor restored once per output).
//
// Pipeline (one in-order queue; every launch is deterministic, so two runs give the same bytes):
//   1. prep:     X -> FP16 [M][E] once, and route grouping into groups of up to GRP (8 or 16) rows per expert.
//                M <= 32: one launch (1-WG SLM bitmask); M > 32: count / scan / scatter (RouteBlock-style, 3 launches).
//                Rows are ordered by expert, then by slot index; groups by expert, then row.
//   2. GateUp:   each (16-output tile, group) work-group reads its W_gu tile once and gathers the group's token rows
//                straight from the FP16 X (no per-group X copy); SITU in FP32; FP16 activation rows.
//   3. Down:     each (group, 32-output tile) work-group reads its W_dn tiles once; FP32 per-slot rows in down_slot.
//   4. Reduce:   nvfp4_dpas_m8::EsimdNvf4SlotReduceKernel (route weight x down scale, ascending k).
//
// The DPAS repeat count follows each group's live row count (2 / 4 / 8 / 2x8) inside the kernel.
#ifndef B70_XE_LPG
#include "xe2_nvfp4_moe_dpas_m8.hpp"
#endif

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace b70::nvfp4_dpas_wide {

using hf = sycl::half;

inline constexpr int width = 2304, expert_width = 1152, top_k = 8, local_experts = 128;
inline constexpr int max_tokens = 512;     // hard cap of this suite
inline constexpr int small_tokens = 32;    // <= 256 slots: one-work-group grouping
inline constexpr int row_pad = 16;         // metadata / activation rows past the last slot (clamped reads never need them)
inline constexpr int steps_gu = width / 16, nseg_gu = (steps_gu + 15) / 16;         // 144, 9
inline constexpr int steps_dn = expert_width / 16, nseg_dn = (steps_dn + 15) / 16;  // 72, 5
inline constexpr size_t gu_stride = size_t(2 * expert_width) * (width / 64) * 9;    // pack_tiles_compact_host words
inline constexpr size_t dn_stride = size_t(width) * (expert_width / 64) * 9;

// One slot opens each active expert; every further group costs grp more slots (nvfp4_dpas_m8::max_groups_for_slots).
inline constexpr size_t max_groups_for(int m, int grp) {
    const size_t slots = size_t(m) * top_k, active = std::min(slots, size_t(local_experts));
    return active + (slots - active) / size_t(grp);
}
inline constexpr int route_blocks(int m) { return (m * top_k + 255) / 256; }

// All buffers are sized for max_tokens_cap and the RC = 8 group bound (which covers RC = 16). down_slot is the
// caller's existing per-slot FP32 buffer (nvfp4::Workspace::y, [M * 8][E]) and is not owned here.
struct Workspace {
    int max_tokens_cap = 0;
    int32_t* d_n_groups  = nullptr;  // [1]
    int32_t* d_g_exp     = nullptr;  // [max_groups]   local expert of each group
    int32_t* d_g_cnt     = nullptr;  // [max_groups]   live rows 1..GRP
    int32_t* d_g_off     = nullptr;  // [max_groups]   first compact row
    int32_t* d_row_tok   = nullptr;  // [slots + pad]  compact row -> token
    int32_t* d_slot_pos  = nullptr;  // [slots]        slot -> compact row, -1 for a non-local slot
    int32_t* d_block_off = nullptr;  // [16 * 128]     per-256-slot-block counts, then row bases (M > 32)
    hf*      d_x_f16     = nullptr;  // [M][E]         FP16 X
    hf*      d_act_hf    = nullptr;  // [slots + pad][FF] FP16 SITU activations
};

struct WorkspaceSizes {
    size_t n_groups, g_exp, g_cnt, g_off, row_tok, slot_pos, block_off, x_f16, act_hf;
    size_t total() const { return n_groups + g_exp + g_cnt + g_off + row_tok + slot_pos + block_off + x_f16 + act_hf; }
};
inline constexpr WorkspaceSizes workspace_sizes(int cap) {
    const size_t slots = size_t(cap) * top_k, groups = max_groups_for(cap, 8);
    const int blocks = route_blocks(cap);
    auto r64 = [](size_t b) { return (b + 63) & ~size_t(63); };
    return WorkspaceSizes{r64(4), r64(groups * 4), r64(groups * 4), r64(groups * 4), r64((slots + row_pad) * 4),
                          r64(slots * 4), r64(size_t(blocks) * local_experts * 4), r64(size_t(cap) * width * 2),
                          r64((slots + row_pad) * expert_width * 2)};
}
inline constexpr size_t workspace_bytes(int cap) { return workspace_sizes(cap).total(); }

inline void free_workspace(sycl::queue& q, Workspace& w) {
    if (w.d_n_groups) { q.wait(); sycl::free(w.d_n_groups, q); }
    w = Workspace{};
}
// One device allocation, carved at 64-byte boundaries. Metadata and activations are zeroed once, so a clamped or
// padded read can never see uninitialized memory.
inline Workspace alloc_workspace(sycl::queue& q, int cap) {
    if (cap < 1 || cap > max_tokens) throw std::invalid_argument("nvfp4_dpas_wide: workspace capacity must be 1..512");
    const WorkspaceSizes s = workspace_sizes(cap);
    auto* base = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, s.total(), q));
    if (!base) throw std::runtime_error("nvfp4_dpas_wide: out of device memory");
    q.memset(base, 0, s.total()).wait();
    Workspace w;
    w.max_tokens_cap = cap;
    size_t at = 0;
    auto carve = [&](auto*& p, size_t bytes) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at); at += bytes; };
    carve(w.d_n_groups, s.n_groups); carve(w.d_g_exp, s.g_exp); carve(w.d_g_cnt, s.g_cnt); carve(w.d_g_off, s.g_off);
    carve(w.d_row_tok, s.row_tok); carve(w.d_slot_pos, s.slot_pos); carve(w.d_block_off, s.block_off);
    carve(w.d_x_f16, s.x_f16); carve(w.d_act_hf, s.act_hf);
    return w;
}

// Kernel geometry of one launch. The defaults (default_config) come from the Card-5 cold ABBA in
// arcane/tests/test_w25f_inkling_nvfp4_dpas_wide_gpu.cpp.
struct Config {
    int grp = 8;     // rows per group: 8 or 16 (16 shares each unpacked weight tile between two DPAS)
    int gu_wg = 3;   // GateUp threads per work-group splitting the 9 K segments: 1, 3 or 9
    int dn_wg = 5;   // Down threads per work-group splitting the 5 K segments: 1 or 5
    int minr = 4;    // smallest DPAS repeat count branch: 2 or 4
};

#ifndef B70_XE_LPG
namespace detail {

namespace es  = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using nvfp4_dpas_m8::load_stream_cached;
using nvfp4_dpas_m8::scale_hf_from_u8;
using nvfp4_dpas_m8::unpack_nvfp4_vnni_f16;
using nvfp4_dpas_m8::load_compact_scales_seg;
using nvfp4_dpas_m8::situ_eval_16;

struct SpmdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
};
struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// Four floats -> four clamped halves per work-item.
inline void convert_x4(const float* x, hf* x16, size_t item, size_t n4) {
    if (item >= n4) return;
    const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + item * 4);
    sycl::vec<hf, 4> h;
    #pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = static_cast<hf>(sycl::clamp(v[i], -65504.0f, 65504.0f));
    *reinterpret_cast<sycl::vec<hf, 4>*>(x16 + item * 4) = h;
}

// M <= 32: work-groups [0, nx) convert X; the last one groups all <= 256 slots with one SLM bit per slot.
template <int GRP>
struct PrepSmall : SpmdProps {
    static constexpr int WG = 128;
    const int32_t* ids;
    const float* x;
    int M;
    Workspace ws;
    sycl::local_accessor<uint32_t, 1> mask;  // [128 * 8]
    void operator()(sycl::nd_item<1> it) const {
        const int wg = static_cast<int>(it.get_group(0)), nwg = static_cast<int>(it.get_group_range(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (wg < nwg - 1) {
            convert_x4(x, ws.d_x_f16, static_cast<size_t>(wg) * WG + tid, static_cast<size_t>(M) * (width / 4));
            return;
        }
        const int n = M * top_k;
        for (int j = tid; j < local_experts * 8; j += WG) mask[j] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        for (int s = tid; s < n; s += WG) {
            const int e = ids[s];
            if (e >= 0 && e < local_experts) local_atomic(mask[e * 8 + s / 32]).fetch_or(1u << (s % 32));
            else ws.d_slot_pos[s] = -1;
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int e = tid;
        int count = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) count += sycl::popcount(mask[e * 8 + j]);
        const int groups = (count + GRP - 1) / GRP;
        const int gbase = sycl::exclusive_scan_over_group(it.get_group(), groups, sycl::plus<int>());
        const int rbase = sycl::exclusive_scan_over_group(it.get_group(), count, sycl::plus<int>());
        if (e == local_experts - 1) ws.d_n_groups[0] = gbase + groups;
        for (int g = 0; g < groups; ++g) {
            ws.d_g_exp[gbase + g] = e;
            ws.d_g_off[gbase + g] = rbase + g * GRP;
            ws.d_g_cnt[gbase + g] = sycl::min(GRP, count - g * GRP);
        }
        int c = 0;
        for (int j = 0; j < 8; ++j) {
            uint32_t word = mask[e * 8 + j];
            while (word) {
                const int s = j * 32 + sycl::ctz(word);
                word &= word - 1u;
                ws.d_slot_pos[s] = rbase + c;
                ws.d_row_tok[rbase + c] = s / top_k;
                ++c;
            }
        }
    }
};

// M > 32, pass 1: work-groups [0, blocks) count each 256-slot block's slots per expert (RouteBlock<false>);
// the rest convert X.
struct RouteCountX : SpmdProps {
    static constexpr int WG = 256;
    const int32_t* ids;
    const float* x;
    int M, blocks;
    Workspace ws;
    sycl::local_accessor<uint32_t, 1> mask;  // [128 * 8]
    void operator()(sycl::nd_item<1> it) const {
        const int block = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
        if (block >= blocks) {
            convert_x4(x, ws.d_x_f16, static_cast<size_t>(block - blocks) * WG + l, static_cast<size_t>(M) * (width / 4));
            return;
        }
        const int i = block * 256 + l, n = M * top_k;
        for (int j = l; j < local_experts * 8; j += WG) mask[j] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        const int e = i < n ? ids[i] : -1;
        if (e >= 0 && e < local_experts) local_atomic(mask[e * 8 + l / 32]).fetch_or(1u << (l % 32));
        else if (i < n) ws.d_slot_pos[i] = -1;
        it.barrier(sycl::access::fence_space::local_space);
        if (l < local_experts) {
            int count = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) count += sycl::popcount(mask[l * 8 + j]);
            ws.d_block_off[block * local_experts + l] = count;
        }
    }
};

// Pass 2 (one work-group, one lane per expert): groups of up to GRP rows; block counts -> block row bases.
template <int GRP>
struct RouteScan : SpmdProps {
    int blocks;
    Workspace ws;
    void operator()(sycl::nd_item<1> it) const {
        const int e = static_cast<int>(it.get_local_id(0));
        int count = 0;
        for (int b = 0; b < blocks; ++b) count += ws.d_block_off[b * local_experts + e];
        const int groups = (count + GRP - 1) / GRP;
        const int gbase = sycl::exclusive_scan_over_group(it.get_group(), groups, sycl::plus<int>());
        const int rbase = sycl::exclusive_scan_over_group(it.get_group(), count, sycl::plus<int>());
        if (e == local_experts - 1) ws.d_n_groups[0] = gbase + groups;
        for (int g = 0; g < groups; ++g) {
            ws.d_g_exp[gbase + g] = e;
            ws.d_g_off[gbase + g] = rbase + g * GRP;
            ws.d_g_cnt[gbase + g] = sycl::min(GRP, count - g * GRP);
        }
        int row = rbase;
        for (int b = 0; b < blocks; ++b) {
            const int c = ws.d_block_off[b * local_experts + e];
            ws.d_block_off[b * local_experts + e] = row;
            row += c;
        }
    }
};

// Pass 3: each slot's row = its block's row base + its rank among the block's earlier slots of the same expert.
struct RouteScatter : SpmdProps {
    static constexpr int WG = 256;
    const int32_t* ids;
    int M;
    Workspace ws;
    sycl::local_accessor<uint32_t, 1> mask;
    void operator()(sycl::nd_item<1> it) const {
        const int block = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
        const int i = block * 256 + l, n = M * top_k;
        for (int j = l; j < local_experts * 8; j += WG) mask[j] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        const int e = i < n ? ids[i] : -1;
        const bool live = e >= 0 && e < local_experts;
        if (live) local_atomic(mask[e * 8 + l / 32]).fetch_or(1u << (l % 32));
        it.barrier(sycl::access::fence_space::local_space);
        if (!live) return;
        int rank = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t word = mask[e * 8 + j];
            if (j == l / 32) word &= (1u << (l % 32)) - 1u;
            if (j <= l / 32) rank += sycl::popcount(word);
        }
        const int row = ws.d_block_off[block * local_experts + e] + rank;
        ws.d_slot_pos[i] = row;
        ws.d_row_tok[row] = i / top_k;
    }
};

// Up to four 64-float SLM stores of an accumulator tile.
template <int N>
ESIMD_INLINE void slm_store_tile(uint32_t at, es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    if constexpr (N <= 64) {
        es::slm_block_store<float, N>(at, v);
    } else {
        #pragma unroll
        for (int i = 0; i < N / 64; ++i) es::slm_block_store<float, 64>(at + i * 256u, v.template select<64, 1>(i * 64));
    }
}

// GateUp: grid {FF / 16, max_groups * WG_TH}, work-group {1, WG_TH}. Groups vary fastest, so the work-groups of one
// expert's consecutive groups read the same weight tile back to back (L2).
template <int GRP, int WG_TH, int MINR>
struct EsimdNvf4WideGateUpDpasKernel : EsimdProps {
    static_assert(GRP == 8 || GRP == 16);
    static_assert(WG_TH == 1 || WG_TH == 3 || WG_TH == 9);
    static_assert(MINR == 2 || MINR == 4 || MINR == 8);
    static constexpr uint32_t part_bytes = GRP * 16 * sizeof(float);
    static constexpr uint32_t slm_half = WG_TH * part_bytes;
    const uint32_t* W_gu;
    const hf* x16;
    const float* gs;
    const int32_t *d_n_groups, *d_g_exp, *d_g_cnt, *d_g_off, *d_row_tok;
    hf* act_hf;

    template <int R, int H>
    ESIMD_INLINE void run(int tid, int wg_n, int le, int cnt, int off) const SYCL_ESIMD_FUNCTION {
        constexpr int ROWS = R * H, FF = expert_width;
        const uint32_t* we = W_gu + static_cast<size_t>(le) * gu_stride;
        const uint32_t* wg_code = we + static_cast<size_t>(wg_n) * steps_gu * 32u;
        const uint32_t* wu_code = we + static_cast<size_t>(FF / 16 + wg_n) * steps_gu * 32u;
        constexpr size_t code_words = static_cast<size_t>(2 * (FF / 16)) * steps_gu * 32u;
        const uint32_t* desc = we + code_words;
        const uint32_t* pay = we + ((code_words + static_cast<size_t>(2 * (FF / 16)) * nseg_gu + 15u) & ~size_t(15));

        // Token rows past cnt repeat the last live token: in bounds, and their output rows are never stored.
        uint32_t xoff[ROWS];
        #pragma unroll
        for (int c = 0; c < ROWS; ++c) xoff[c] = static_cast<uint32_t>(d_row_tok[off + (c < cnt ? c : cnt - 1)]) * width;

        es::simd<float, R * 16> tg[H], tu[H];
        #pragma unroll
        for (int h = 0; h < H; ++h) { tg[h] = 0.0f; tu[h] = 0.0f; }

        for (int sgm = tid; sgm < nseg_gu; sgm += WG_TH) {
            const int k0 = sgm * 16;
            es::simd<uint32_t, 16> sg0, sg1, sg2, sg3, su0, su1, su2, su3;
            load_compact_scales_seg(desc, pay, wg_n, sgm, nseg_gu, 16, sg0, sg1, sg2, sg3);
            load_compact_scales_seg(desc, pay, FF / 16 + wg_n, sgm, nseg_gu, 16, su0, su1, su2, su3);
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const es::simd<uint32_t, 16> sc_g = pass == 0 ? sg0 : pass == 1 ? sg1 : pass == 2 ? sg2 : sg3;
                const es::simd<uint32_t, 16> sc_u = pass == 0 ? su0 : pass == 1 ? su1 : pass == 2 ? su2 : su3;
                const int kp = k0 + pass * 4;
                es::simd<uint32_t, 128> cwg = load_stream_cached<uint32_t, 128>(wg_code + static_cast<size_t>(kp) * 32u);
                es::simd<uint32_t, 128> cwu = load_stream_cached<uint32_t, 128>(wu_code + static_cast<size_t>(kp) * 32u);
                es::simd<hf, ROWS * 64> xa;
                #pragma unroll
                for (int c = 0; c < ROWS; ++c)
                    xa.template select<64, 1>(c * 64) = es::block_load<hf, 64>(x16 + xoff[c] + static_cast<uint32_t>(kp) * 16u);
                auto xv = xa.template bit_cast_view<hf, ROWS, 64>();
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const es::simd<hf, 16> dg = scale_hf_from_u8((sc_g >> (8u * i)) & 0xFFu);
                    const es::simd<hf, 16> du = scale_hf_from_u8((sc_u >> (8u * i)) & 0xFFu);
                    es::simd<hf, 256> bw;
                    unpack_nvfp4_vnni_f16(cwg.template select<32, 1>(i * 32), dg, bw);
                    #pragma unroll
                    for (int h = 0; h < H; ++h) {
                        const es::simd<hf, R * 16> a = xv.template select<R, 1, 16, 1>(h * R, i * 16);
                        tg[h] = xmx::dpas<8, R, float>(tg[h], bw, a);
                    }
                    unpack_nvfp4_vnni_f16(cwu.template select<32, 1>(i * 32), du, bw);
                    #pragma unroll
                    for (int h = 0; h < H; ++h) {
                        const es::simd<hf, R * 16> a = xv.template select<R, 1, 16, 1>(h * R, i * 16);
                        tu[h] = xmx::dpas<8, R, float>(tu[h], bw, a);
                    }
                }
            }
        }

        const bool has_sc = gs != nullptr;
        const float sv = has_sc ? gs[le] : 1.0f;
        const int n0 = wg_n * 16;
        auto emit = [&](int c, es::simd<float, 16> g, es::simd<float, 16> u) SYCL_ESIMD_FUNCTION {
            g *= 256.0f;
            u *= 256.0f;
            const es::simd<float, 16> val = situ_eval_16(g, u, sv, has_sc, 4.0f, 25.0f);
            es::block_store<hf, 16>(act_hf + static_cast<size_t>(off + c) * FF + n0,
                                    es::simd<hf, 16>(es::min(es::max(val, -65504.0f), 65504.0f)));
        };
        if constexpr (WG_TH == 1) {
            #pragma unroll
            for (int c = 0; c < ROWS; ++c)
                if (c < cnt) emit(c, tg[c / R].template select<16, 1>((c % R) * 16), tu[c / R].template select<16, 1>((c % R) * 16));
        } else {
            const uint32_t base = static_cast<uint32_t>(tid) * part_bytes;
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                slm_store_tile<R * 16>(base + h * R * 64u, tg[h]);
                slm_store_tile<R * 16>(slm_half + base + h * R * 64u, tu[h]);
            }
            es::barrier();
            for (int c = tid; c < cnt; c += WG_TH) {
                es::simd<float, 16> g = es::slm_block_load<float, 16>(static_cast<uint32_t>(c * 64));
                es::simd<float, 16> u = es::slm_block_load<float, 16>(slm_half + static_cast<uint32_t>(c * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    const uint32_t ro = t * part_bytes + static_cast<uint32_t>(c * 64);
                    g += es::slm_block_load<float, 16>(ro);
                    u += es::slm_block_load<float, 16>(slm_half + ro);
                }
                emit(c, g, u);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int wg_n = static_cast<int>(it.get_group(0));
        const int g = static_cast<int>(it.get_group(1));
        if (g >= d_n_groups[0]) return;
        if constexpr (WG_TH > 1) es::slm_init<2 * slm_half>();
        const int tid = static_cast<int>(it.get_local_id(1));
        const int le = d_g_exp[g], cnt = d_g_cnt[g], off = d_g_off[g];
        if (MINR <= 2 && cnt <= 2) run<2, 1>(tid, wg_n, le, cnt, off);
        else if (MINR <= 4 && cnt <= 4) run<4, 1>(tid, wg_n, le, cnt, off);
        else if (GRP == 8 || cnt <= 8) run<8, 1>(tid, wg_n, le, cnt, off);
        else run<8, 2>(tid, wg_n, le, cnt, off);
    }
};

// Down: grid {max_groups, E / 32 * WG_TH}, work-group {1, WG_TH}; two 16-output tiles per work-group.
template <int GRP, int WG_TH, int MINR>
struct EsimdNvf4WideDownDpasKernel : EsimdProps {
    static_assert(GRP == 8 || GRP == 16);
    static_assert(WG_TH == 1 || WG_TH == 5);
    static_assert(MINR == 2 || MINR == 4 || MINR == 8);
    static constexpr int N_TILES = 2;
    static constexpr uint32_t part_bytes = GRP * 16 * sizeof(float);
    const uint32_t* W_dn;
    const hf* act_hf;
    const int32_t *d_n_groups, *d_g_exp, *d_g_cnt, *d_g_off;
    float* down_slot;

    template <int R, int H>
    ESIMD_INLINE void run(int tid, int wg_n, int le, int cnt, int off) const SYCL_ESIMD_FUNCTION {
        constexpr int ROWS = R * H, FF = expert_width, E = width, nblk = E / 16;
        const uint32_t* we = W_dn + static_cast<size_t>(le) * dn_stride;
        constexpr size_t code_words = static_cast<size_t>(nblk) * steps_dn * 32u;
        const uint32_t* desc = we + code_words;
        const uint32_t* pay = we + ((code_words + static_cast<size_t>(nblk) * nseg_dn + 15u) & ~size_t(15));

        uint32_t aoff[ROWS];
        #pragma unroll
        for (int c = 0; c < ROWS; ++c) aoff[c] = static_cast<uint32_t>(off + (c < cnt ? c : cnt - 1)) * FF;

        es::simd<float, R * 16> acc[N_TILES][H];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            #pragma unroll
            for (int h = 0; h < H; ++h) acc[nt][h] = 0.0f;

        for (int sgm = tid; sgm < nseg_dn; sgm += WG_TH) {
            const int k0 = sgm * 16;
            const int ns = (k0 + 16 <= steps_dn) ? 16 : (steps_dn - k0);
            es::simd<uint32_t, 16> s0[N_TILES], s1[N_TILES], s2[N_TILES], s3[N_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                load_compact_scales_seg(desc, pay, wg_n * N_TILES + nt, sgm, nseg_dn, ns, s0[nt], s1[nt], s2[nt], s3[nt]);
            for (int pass = 0; pass < ns / 4; ++pass) {
                const int kp = k0 + pass * 4;
                es::simd<hf, ROWS * 64> xa;
                #pragma unroll
                for (int c = 0; c < ROWS; ++c)
                    xa.template select<64, 1>(c * 64) = es::block_load<hf, 64>(act_hf + aoff[c] + static_cast<uint32_t>(kp) * 16u);
                auto xv = xa.template bit_cast_view<hf, ROWS, 64>();
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int bi = wg_n * N_TILES + nt;
                    const es::simd<uint32_t, 16> sc = pass == 0 ? s0[nt] : pass == 1 ? s1[nt] : pass == 2 ? s2[nt] : s3[nt];
                    es::simd<uint32_t, 128> cw = load_stream_cached<uint32_t, 128>(we + (static_cast<size_t>(bi) * steps_dn + kp) * 32u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        es::simd<hf, 256> bw;
                        unpack_nvfp4_vnni_f16(cw.template select<32, 1>(i * 32), scale_hf_from_u8((sc >> (8u * i)) & 0xFFu), bw);
                        #pragma unroll
                        for (int h = 0; h < H; ++h) {
                            const es::simd<hf, R * 16> a = xv.template select<R, 1, 16, 1>(h * R, i * 16);
                            acc[nt][h] = xmx::dpas<8, R, float>(acc[nt][h], bw, a);
                        }
                    }
                }
            }
        }

        if constexpr (WG_TH == 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = (wg_n * N_TILES + nt) * 16;
                #pragma unroll
                for (int c = 0; c < ROWS; ++c)
                    if (c < cnt)
                        es::block_store<float, 16>(down_slot + static_cast<size_t>(off + c) * E + n0,
                                                   acc[nt][c / R].template select<16, 1>((c % R) * 16) * 256.0f);
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                #pragma unroll
                for (int h = 0; h < H; ++h)
                    slm_store_tile<R * 16>(static_cast<uint32_t>((nt * WG_TH + tid) * part_bytes + h * R * 64), acc[nt][h]);
            es::barrier();
            for (int task = tid; task < cnt * N_TILES; task += WG_TH) {
                const int c = task / N_TILES, nt = task % N_TILES;
                const int n0 = (wg_n * N_TILES + nt) * 16;
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(static_cast<uint32_t>(nt * WG_TH * part_bytes + c * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t)
                    sum += es::slm_block_load<float, 16>(static_cast<uint32_t>((nt * WG_TH + t) * part_bytes + c * 64));
                es::block_store<float, 16>(down_slot + static_cast<size_t>(off + c) * E + n0, sum * 256.0f);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= d_n_groups[0]) return;
        if constexpr (WG_TH > 1) es::slm_init<WG_TH * N_TILES * part_bytes>();
        const int wg_n = static_cast<int>(it.get_group(1));
        const int tid = static_cast<int>(it.get_local_id(1));
        const int le = d_g_exp[g], cnt = d_g_cnt[g], off = d_g_off[g];
        if (MINR <= 2 && cnt <= 2) run<2, 1>(tid, wg_n, le, cnt, off);
        else if (MINR <= 4 && cnt <= 4) run<4, 1>(tid, wg_n, le, cnt, off);
        else if (GRP == 8 || cnt <= 8) run<8, 1>(tid, wg_n, le, cnt, off);
        else run<8, 2>(tid, wg_n, le, cnt, off);
    }
};

inline bool overlaps(const void* a, size_t an, const void* b, size_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}

} // namespace detail

inline constexpr bool supported = true;

// Card-5 cold ABBA, uniform and Zipf routing (test_w25f_inkling_nvfp4_dpas_wide_gpu.cpp, Wave-25F Track B):
//   M <= 96:      RC 8,  GateUp 3 / Down 5 K-split threads (RC 8 vs RC 16 within ~1 % at 64..96);
//   M 97..191:    RC 16, 3 / 5 (uniform best through 192, Zipf through 128);
//   M >= 192:     RC 16, 1 / 1 (Zipf best from 160, uniform from 224; <= 4 % off the best variant at 160..224).
// RC 32 (four DPAS per unpacked tile) was slower everywhere (2.60 vs 1.97 ms at M = 512) and spilled: not kept.
inline Config default_config(int m) {
    Config c;
    c.grp = m <= 96 ? 8 : 16;
    c.gu_wg = m < 192 ? 3 : 1;
    c.dn_wg = m < 192 ? 5 : 1;
    c.minr = 4;
    return c;
}

// x [M][E] FP32, ids / route_weights [M][8] (local expert ids; anything outside 0..127 is not local and skipped),
// down_slot [>= M * 8][E] FP32 scratch (the caller's nvfp4::Workspace::y), out [M][E] FP32 (null: leave the
// unweighted per-slot rows in down_slot, row = ws.d_slot_pos[slot], for an external combine).
template <int GRP, int GU_WG, int DN_WG, int MINR, class RecordEvent>
inline void launch_cfg(sycl::queue& q, const Workspace& ws, const uint32_t* W_gu, const uint32_t* W_dn,
                       const float* gs, const float* ds, const float* x, const int32_t* ids,
                       const float* route_weights, float* down_slot, float* out, int m, int n_local_experts,
                       RecordEvent record) {
    using namespace detail;
    if (!q.is_in_order()) throw std::invalid_argument("nvfp4_dpas_wide requires an in-order queue");
    if (m < 1 || m > max_tokens || m > ws.max_tokens_cap)
        throw std::invalid_argument("nvfp4_dpas_wide: M must be 1..512 and within the workspace capacity");
    if (n_local_experts != local_experts) throw std::invalid_argument("nvfp4_dpas_wide requires 128 local experts");
    if (!W_gu || !W_dn || !x || !ids || !down_slot || (out && !route_weights) || !ws.d_n_groups)
        throw std::invalid_argument("nvfp4_dpas_wide: null input");
    const size_t slot_bytes = size_t(m) * top_k * width * sizeof(float), out_bytes = size_t(m) * width * sizeof(float);
    if (out && overlaps(down_slot, slot_bytes, out, out_bytes))
        throw std::invalid_argument("nvfp4_dpas_wide: down_slot must not overlap out");
    if (overlaps(down_slot, slot_bytes, x, out_bytes)) throw std::invalid_argument("nvfp4_dpas_wide: down_slot overlaps x");

    const size_t groups = max_groups_for(m, GRP);
    if (m <= small_tokens) {
        const size_t nx = (size_t(m) * (width / 4) + PrepSmall<GRP>::WG - 1) / PrepSmall<GRP>::WG;
        record(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> mask(local_experts * 8, h);
            h.parallel_for(sycl::nd_range<1>((nx + 1) * PrepSmall<GRP>::WG, PrepSmall<GRP>::WG),
                           PrepSmall<GRP>{{}, ids, x, m, ws, mask});
        }));
    } else {
        const int blocks = route_blocks(m);
        const size_t nx = (size_t(m) * (width / 4) + RouteCountX::WG - 1) / RouteCountX::WG;
        record(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> mask(local_experts * 8, h);
            h.parallel_for(sycl::nd_range<1>((size_t(blocks) + nx) * RouteCountX::WG, RouteCountX::WG),
                           RouteCountX{{}, ids, x, m, blocks, ws, mask});
        }));
        record(q.parallel_for(sycl::nd_range<1>(local_experts, local_experts), RouteScan<GRP>{{}, blocks, ws}));
        record(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> mask(local_experts * 8, h);
            h.parallel_for(sycl::nd_range<1>(size_t(blocks) * RouteScatter::WG, RouteScatter::WG),
                           RouteScatter{{}, ids, m, ws, mask});
        }));
    }
    record(q.parallel_for(sycl::nd_range<2>({size_t(expert_width / 16), groups * GU_WG}, {1, size_t(GU_WG)}),
                          EsimdNvf4WideGateUpDpasKernel<GRP, GU_WG, MINR>{{}, W_gu, ws.d_x_f16, gs, ws.d_n_groups,
                                                                          ws.d_g_exp, ws.d_g_cnt, ws.d_g_off,
                                                                          ws.d_row_tok, ws.d_act_hf}));
    record(q.parallel_for(sycl::nd_range<2>({groups, size_t(width / 32) * DN_WG}, {1, size_t(DN_WG)}),
                          EsimdNvf4WideDownDpasKernel<GRP, DN_WG, MINR>{{}, W_dn, ws.d_act_hf, ws.d_n_groups,
                                                                        ws.d_g_exp, ws.d_g_cnt, ws.d_g_off, down_slot}));
    if (out) {
        record(q.parallel_for(sycl::nd_range<2>({size_t(m), size_t(width / 32)}, {1, 1}),
                              nvfp4_dpas_m8::EsimdNvf4SlotReduceKernel{down_slot, ws.d_slot_pos, ids, route_weights, ds, out}));
    }
}

template <class RecordEvent>
inline void launch(sycl::queue& q, const Workspace& ws, const uint32_t* W_gu, const uint32_t* W_dn,
                   const float* gs, const float* ds, const float* x, const int32_t* ids, const float* route_weights,
                   float* down_slot, float* out, int m, int n_local_experts, RecordEvent record, bool fast_small = false) {
    // Wave-25W (Card-4 cold ABBA, M = 16 / 32, Zipf and uniform): one K segment per GateUp thread and 2-row groups at R = 2.
    // The K split changes the FP32 summation order only.
    if (fast_small && m >= 9 && m <= small_tokens) {
        launch_cfg<8, 9, 5, 2>(q, ws, W_gu, W_dn, gs, ds, x, ids, route_weights, down_slot, out, m, n_local_experts, record);
        return;
    }
    const Config c = default_config(m);
    if (c.grp == 8) launch_cfg<8, 3, 5, 4>(q, ws, W_gu, W_dn, gs, ds, x, ids, route_weights, down_slot, out, m, n_local_experts, record);
    else if (c.gu_wg == 3) launch_cfg<16, 3, 5, 4>(q, ws, W_gu, W_dn, gs, ds, x, ids, route_weights, down_slot, out, m, n_local_experts, record);
    else launch_cfg<16, 1, 1, 4>(q, ws, W_gu, W_dn, gs, ds, x, ids, route_weights, down_slot, out, m, n_local_experts, record);
}

#else  // B70_XE_LPG: no Xe2 XMX DPAS; callers must keep their existing path.

inline constexpr bool supported = false;
inline Config default_config(int) { return Config{}; }
template <class RecordEvent>
inline void launch(sycl::queue&, const Workspace&, const uint32_t*, const uint32_t*, const float*, const float*,
                   const float*, const int32_t*, const float*, float*, float*, int, int, RecordEvent, bool = false) {
    throw std::logic_error("nvfp4_dpas_wide: Xe2 XMX DPAS is not available on Xe-LPG");
}

#endif  // B70_XE_LPG

} // namespace b70::nvfp4_dpas_wide
