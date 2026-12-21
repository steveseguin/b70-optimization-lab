#pragma once
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_gemv.hpp"
#endif

namespace b70::qwen4_wide {

// Wave-25P. The graph already checks plain grouped decode, mode, TP=1 and queue order.
// A whole expert bank fits in 32 bits (largest is 256 * 1,118,208 bytes).
constexpr bool use_grouped_mt1(int rows, int top_k, int ff, int emb, int lo, int hi,
                               int experts, int forced_mt, int chosen_mt) {
    return (rows == 16 || rows == 32) && (top_k == 6 || top_k == 8) &&
           ff == 512 && emb == 2048 && lo == 0 && hi == 256 && experts == 256 &&
           (forced_mt == 1 || (forced_mt == 0 && chosen_mt == 1));
}

#ifndef B70_SHARED_HOST_ONLY
// MT=1 specialization of MoeGroupedXmxXeBit4Kernel. Uniform base broadcast
// inspired by steveseguin/b70-soft-mxfp4@63b3d0be csrc/prefill.cpp:136.
// Keep the USM pointers full width. Advance packed row indices by addition
// so IGC need not reconstruct 64-bit products for each of the nine loads.
struct GroupedMoeMt1 {
    static constexpr int NSG = 8;
    const uint8_t* W;
    const sycl::half* P_rot;
    float* Y;
    const int32_t *num_tiles, *tile_exp, *tile_start, *tile_len;
    size_t exp_bytes, u_off, d_off;
    int N, K;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using A = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;
        const int tile = it.get_group(0);
        if (tile >= num_tiles[0]) return;
        auto sg = it.get_sub_group();
        const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int n0 = (it.get_group(1) * NSG + s) * 16;
        const int row = tile_start[tile], len = tile_len[tile];
        const uint32_t stride = N, col = n0 + lane;
        const auto* ew = W + sycl::group_broadcast(sg, uint32_t(tile_exp[tile]) * uint32_t(exp_bytes), 0);
        const auto* q = reinterpret_cast<const uint32_t*>(ew);
        const auto* u = reinterpret_cast<const uint16_t*>(ew + u_off);
        const auto* d = reinterpret_cast<const float*>(ew + d_off);
        const auto* p = P_rot + sycl::group_broadcast(sg, uint32_t(row) * uint32_t(K), 0);

        C acc;
        B b;
        jm::joint_matrix_fill(sg, acc, 0.f);
        jm::joint_matrix_fill(sg, b, sycl::half(0.f));
        for (uint32_t k = 0, qi = 0, ui = 0; k < uint32_t(K); k += 64, qi += 8 * stride, ui += stride) {
            const uint16_t scales = u[ui + col];
            // Issue the panel loads together, ahead of the dependent DPAS chain.
            uint32_t panel[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) panel[j] = q[qi + j * stride + col];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int scale = ((scales >> (4 * g)) & 15) + 1;
                ::b70::detail::unpack_xebit4_matb_0x6400(sg, b, panel[2 * g], panel[2 * g + 1], scale);
                A a;
                jm::joint_matrix_load(sg, a,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        p + k + 16 * g), K);
                jm::joint_matrix_mad(sg, acc, a, b, acc);
            }
        }
        const float dr = d[col];
        jm::joint_matrix_apply(sg, acc, [=](float& v) { v *= dr; });
        // The plan packs rows contiguously. Only complete tiles can store directly.
        if (len == 8) {
            jm::joint_matrix_store(sg, acc,
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    Y + row * N + n0), N, jm::layout::row_major);
        } else {
            auto tmp = slm.template get_multi_ptr<sycl::access::decorated::no>() + s * 128;
            jm::joint_matrix_store(sg, acc, tmp, 16, jm::layout::row_major);
            sycl::group_barrier(sg);
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                if (e < len) Y[(row + e) * stride + col] = slm[s * 128 + e * 16 + lane];
        }
    }
};

// Reuse the same grouping, scratch pools, rotation, activation and reduction as
// launch_moe_ffn_xebit4_xmx. Only the two grouped matrix products change.
// Called exclusively from the in-order wide XeBit4 branch after MoeBatch::grouped.
inline bool try_grouped_mt1(sycl::queue& q, const uint8_t* gate_up, const uint8_t* down,
                            const float* x, const int32_t* ids, const float* weights, float* out,
                            int rows, int top_k, int ff, int emb, int lo, int hi, int experts,
                            bool reuse_rot) {
    static const int forced = env_int("B70_XEBIT4_MOE_MT", 0);
    if (!use_grouped_mt1(rows, top_k, ff, emb, lo, hi, experts, forced,
                         moe_choose_mt(rows, top_k, lo, hi, experts))) return false;

    constexpr int tile = 8;
    const int pairs = rows * top_k;
    const int padded = pairs + tile;
    const size_t capacity = size_t(padded) * emb; // emb >= 2*ff and emb >= ff
    MoeGroupPlan plan;
    plan.m_tile = tile;
    float* work = nullptr;
    moe_scratch_pool().acquire(q, moe_max_tiles_bound(pairs, tile, lo, hi), pairs, capacity, plan, work);
    sycl::ext::oneapi::bfloat16* packed = nullptr;
    float* sx = nullptr;
    xmx_scratch_pool().acquire(q, capacity, 0, packed, sx);
    auto* ph = reinterpret_cast<sycl::half*>(packed);
    const auto gu_meta = XeBit4MetaRegistry::instance().get(gate_up, emb);
    const auto dn_meta = XeBit4MetaRegistry::instance().get(down, ff);

    prof_set_sub_phase("moe_gate_up", double(pairs) * xebit4_expert_bytes(2 * ff, emb));
    launch_moe_group_plan(q, ids, rows, top_k, lo, hi, tile, plan);
    if (reuse_rot) {
        const auto* rot = xebit4_scratch_pool().acquire_rot_f16(q, size_t(xebit4_xmx_mpad(rows)) * emb);
        launch_xebit4_gather_f16(q, rot, plan.d_sorted_tok, plan.d_num_tiles, ph, padded, emb);
    } else {
        auto* rot = xebit4_scratch_pool().acquire_rot_f32(q, size_t(rows) * emb);
        launch_xebit4_fwht_f32(q, x, rot, rows, emb, gu_meta);
        launch_xmx_split_x_gathered<1>(q, rot, plan.d_sorted_tok, plan.d_num_tiles, packed, nullptr, padded, emb);
    }

    auto grouped = [&](const uint8_t* w, int n, int k) {
        constexpr size_t groups = GroupedMoeMt1::NSG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(groups * 128, h);
            h.parallel_for(sycl::nd_range<2>({plan.max_tiles * groups, size_t(n / 128) * 16}, {groups, 16}),
                GroupedMoeMt1{w, ph, work, plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start,
                              plan.d_tile_len, xebit4_expert_bytes(n, k), xebit4_u_offset(n, k),
                              xebit4_d_offset(n, k), n, k, slm});
        }));
    };
    grouped(gate_up, 2 * ff, emb);
    const auto* signs = xebit4_scratch_pool().get_signs(
        q, dn_meta.had_seed, dn_meta.had_k_global > 0 ? dn_meta.had_k_global : ff);
    auto activate = [&]<int Block>() {
        const int blocks = ff / Block;
        constexpr int wg = 8;
        const int global = ((padded * blocks + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(global, wg),
            MoeSwigluFwhtF16EsimdKernel<Block>{work, signs, plan.d_num_tiles, ph, padded,
                                               ff, blocks, dn_meta.had_k_off}));
    };
    if (dn_meta.had_block == 64) activate.template operator()<64>();
    else activate.template operator()<128>();

    prof_set_sub_phase("moe_down", double(pairs) * xebit4_expert_bytes(emb, ff));
    grouped(down, emb, ff);
    launch_moe_weighted_reduce(q, work, plan.d_slot_to_pos, weights, out, rows, top_k, emb, false);
    return true;
}
#endif
} // namespace b70::qwen4_wide
