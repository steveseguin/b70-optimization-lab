#pragma once
#ifndef B70_SHARED_HOST_ONLY
#include "gemv_plan_runtime.hpp"
#include "platform.hpp"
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

// Wave-39 A2: the 16..64 rows of a multi-slot verify step, which otherwise read every route's expert on its own (M = 1
// kernels). One plan covers all rows. Rows no longer have the bits of a serial M = 1 step: never in Lossless.
// At most 512 routes, so moe_choose_mt gives 1; a forced B70_MOE_MT / B70_XEBIT4_MOE_MT of 2 or more keeps the M = 1 kernels.
constexpr bool use_wide_verify_mt1(int rows, int top_k, int ff, int emb, int lo, int hi,
                                   int experts, int forced_mt, int chosen_mt) {
    return rows >= 16 && rows <= 64 && use_grouped_mt1(16, top_k, ff, emb, lo, hi, experts, forced_mt, chosen_mt);
}

#ifndef B70_SHARED_HOST_ONLY
inline bool wide_verify_moe_enabled() {
    static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_XB_MOE", true) &&
                           env_flag("B70_MOE_XMX", true) &&
                           env_flag("B70_XMX_PREFILL", true);
    return on;
}

// Finite-only FP32 -> FP16 saturation so Inf/NaN stay intact in wide-verify grouped MoE.
template <int N>
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, N> to_half_keep_nf(
    sycl::ext::intel::esimd::simd<float, N> v) {
    namespace es = sycl::ext::intel::esimd;
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu, top = (u & 0x80000000u) | 0x477fe000u;
    u.merge(top, (a > 0x477fe000u) & (a < 0x7f800000u));
    return es::simd<sycl::half, N>(u.template bit_cast_view<float>());
}

// Gather FP32 rows to FP16 while preserving Inf/NaN and zeroing padded rows [active, Mpad).
struct GatherF16NfKernel {
    const float* X;
    const int32_t* d_row_idx;
    const int32_t* d_num_tiles;
    sycl::half* out_f16;
    int Mpad, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int n_blk = K / 64;
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= Mpad * n_blk) return;
        const int pos = gid / n_blk, k0 = (gid % n_blk) * 64;
        const int active = d_num_tiles[1];
        const size_t dst = static_cast<size_t>(pos) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        if (pos >= active) {
            es::block_store<sycl::half, 64>(out_f16 + dst, es::simd<sycl::half, 64>(sycl::half(0.0f)), al);
            return;
        }
        const int src_row = d_row_idx[pos];
        const es::simd<float, 64> v = es::block_load<float, 64>(
            X + static_cast<size_t>(src_row) * static_cast<size_t>(K) + static_cast<size_t>(k0), al);
        es::block_store<sycl::half, 64>(out_f16 + dst, to_half_keep_nf<64>(v), al);
    }
};

// SwiGLU + FWHT + FP16 pack preserving Inf/NaN and zeroing padded rows [active, Mpad).
template <int BLOCK>
struct MoeSwigluFwhtF16NfKernel {
    const float* gu_work;
    const int8_t* signs;
    const int32_t* d_num_tiles;
    sycl::half* out_f16;
    int Mpad, FF_exp, n_blks_k, k_sign_off;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= Mpad * n_blks_k) return;
        const int row = gid / n_blks_k, blk = gid % n_blks_k, k0 = blk * BLOCK;
        const int active = d_num_tiles[1];
        const size_t dst = static_cast<size_t>(row) * static_cast<size_t>(FF_exp) + static_cast<size_t>(k0);
        if (row >= active) {
            es::block_store<sycl::half, BLOCK>(out_f16 + dst, es::simd<sycl::half, BLOCK>(sycl::half(0.0f)), al);
            return;
        }
        const size_t src = static_cast<size_t>(row) * static_cast<size_t>(2 * FF_exp) + static_cast<size_t>(k0);
        es::simd<float, BLOCK> gv = es::block_load<float, BLOCK>(gu_work + src, al);
        es::simd<float, BLOCK> uv = es::block_load<float, BLOCK>(gu_work + src + FF_exp, al);
        es::simd<float, BLOCK> v = (gv / (1.0f + es::exp(-gv))) * uv;
        es::simd<int8_t, BLOCK> s8 = es::block_load<int8_t, BLOCK>(signs + k_sign_off + k0);
        ::b70::detail::fwht_inplace_esimd<BLOCK>(v, s8);
        es::block_store<sycl::half, BLOCK>(out_f16 + dst, to_half_keep_nf<BLOCK>(v), al);
    }
};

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
// Called from the in-order wide XeBit4 branch after MoeBatch::grouped, and with wide_verify from the verify branch.
// reuse_rot: the FP16 pool holds the rotated rows. rot_f32_ready: the FP32 pool does. Without reuse_rot, the FP32 pool
// holds FWHT(x) of all rows afterwards: nothing here writes it again, so the shared expert may read it next.
inline bool try_grouped_mt1(sycl::queue& q, const uint8_t* gate_up, const uint8_t* down,
                            const float* x, const int32_t* ids, const float* weights, float* out,
                            int rows, int top_k, int ff, int emb, int lo, int hi, int experts,
                            bool reuse_rot, bool wide_verify = false, bool rot_f32_ready = false) {
    static const int forced = env_int("B70_XEBIT4_MOE_MT", 0);
    const int chosen = moe_choose_mt(rows, top_k, lo, hi, experts, kernel_plan::gemv_runtime_plan());
    if (!(wide_verify ? use_wide_verify_mt1(rows, top_k, ff, emb, lo, hi, experts, forced, chosen)
                      : use_grouped_mt1(rows, top_k, ff, emb, lo, hi, experts, forced, chosen))) return false;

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
        if (!rot_f32_ready) launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), x, rot, rows, emb, gu_meta);
        if (wide_verify) {
            const int total = padded * (emb / 64);
            constexpr int wg = 8;
            const int global = ((total + wg - 1) / wg) * wg;
            prof_emit(q.parallel_for(sycl::nd_range<1>(global, wg),
                GatherF16NfKernel{rot, plan.d_sorted_tok, plan.d_num_tiles, ph, padded, emb}));
        } else {
            launch_xmx_split_x_gathered<1>(q, rot, plan.d_sorted_tok, plan.d_num_tiles, packed, nullptr, padded, emb);
        }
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
        if (wide_verify) {
            prof_emit(q.parallel_for(sycl::nd_range<1>(global, wg),
                MoeSwigluFwhtF16NfKernel<Block>{work, signs, plan.d_num_tiles, ph, padded,
                                                ff, blocks, dn_meta.had_k_off}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(global, wg),
                MoeSwigluFwhtF16EsimdKernel<Block>{work, signs, plan.d_num_tiles, ph, padded,
                                                   ff, blocks, dn_meta.had_k_off}));
        }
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
