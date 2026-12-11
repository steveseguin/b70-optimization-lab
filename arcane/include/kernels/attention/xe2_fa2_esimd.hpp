#pragma once
// Xe2 ESIMD XMX FlashAttention-2 for HD=256, FP16 and GGUF Q8_0 KV.
// FP16: eight threads cover four heads and two 128-wide D-slices, with three
// register Q tiles and five packed-SLM Q tiles. Q8 GQA=8: each thread owns four
// queries and a full head; GQA=4 uses the D-sliced path. Q8 K/V share a 16 KiB
// VNNI-packed SLM buffer. Both use online FP32 softmax and reverse-causal LPT.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>

#ifndef B70_FA2_ESIMD_GRF
#define B70_FA2_ESIMD_GRF 128
#endif

namespace b70 {

template <bool Q8_KV, int H_WG = 8, int GRF = B70_FA2_ESIMD_GRF>
struct EsimdFa2Attn256Kernel {
    static_assert(H_WG == 8 || H_WG == 4, "Only Qwen4 GQA=8 and GQA=4 are supported");
    static_assert(GRF == 128 || GRF == 256, "Xe2 supports 128/256 GRF modes");

    static constexpr int SG = 16;
    static constexpr int GQA_RATIO = H_WG;
    static constexpr bool FULL_HEAD = Q8_KV && H_WG == 8;
    static constexpr int WG_THREADS = FULL_HEAD ? H_WG : 8;
    static constexpr int HEADS_PER_WG = FULL_HEAD ? H_WG : 4;
    static constexpr int D_SLICES = FULL_HEAD ? 1 : 2;
    static constexpr int D_TILES = FULL_HEAD ? 16 : 8;
    static constexpr int BQ = FULL_HEAD ? 4 : 8;
    static constexpr int BK = 32;
    static constexpr int HD = 256;
    static constexpr int Q_TILES = HD / 16;
    static constexpr int KH_TILES = BK / 16;
    static constexpr int KV_TILES = KH_TILES * Q_TILES;
    static constexpr uint32_t K_SLM_OFFSET = 0;
    static constexpr uint32_t V_SLM_OFFSET = 0;
    static constexpr uint32_t KV_SLM_BYTES = Q8_KV ? BK * HD * sizeof(sycl::half) : 0;
    static constexpr uint32_t Q_SLM_OFFSET = KV_SLM_BYTES;
    static constexpr int Q_REG_TILES = FULL_HEAD ? D_TILES : (Q8_KV ? 0 : 3);
    static constexpr int Q_SLM_TILES = D_TILES - Q_REG_TILES;
    static constexpr uint32_t Q_SLM_BYTES =
        WG_THREADS * Q_SLM_TILES * BQ * 16 * sizeof(sycl::half);
    static constexpr uint32_t S_SLM_OFFSET = Q_SLM_OFFSET + Q_SLM_BYTES;
    static constexpr uint32_t S_SLM_BYTES = FULL_HEAD ? 0 :
        HEADS_PER_WG * D_SLICES * BQ * BK * sizeof(float);
    static constexpr uint32_t SLM_BYTES = FULL_HEAD ? KV_SLM_BYTES : S_SLM_OFFSET + S_SLM_BYTES;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;

        es::slm_init<SLM_BYTES>();
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT reverse causal order: the longest query blocks launch first.
        const int q_blk = n_q_blocks - 1 - static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int h_sub = FULL_HEAD ? 0 : (lid >> 1);
        const int d_sub = FULL_HEAD ? 0 : (lid & 1);
        const int d_base = d_sub * (HD / D_SLICES);
        const int head_group = static_cast<int>(it.get_group(1));
        const int qh = FULL_HEAD ? (head_group * GQA_RATIO + lid)
                                 : (head_group * HEADS_PER_WG + h_sub);
        const int kvh = FULL_HEAD ? head_group : (qh / GQA_RATIO);
        const int m0 = q_blk * BQ;
        const int last_m = std::min(m0 + BQ - 1, M - 1);
        const int max_k = pos0 + last_m;
        const int kv_dim = n_kv_heads * HD;
        const int kv_blks = n_kv_heads * (HD / 32);

        // FP16: three Q tiles in registers, five in SLM. Q8 GQA=8: all 16 in registers.
        const unsigned q_pitch = static_cast<unsigned>(n_heads * HD * sizeof(float)) - 1u;
        const float* q_head = Q + static_cast<size_t>(qh) * HD;
        const uint32_t q_base = Q_SLM_OFFSET +
            static_cast<uint32_t>(lid * Q_SLM_TILES * BQ * 16 * sizeof(hf));
        es::simd<hf, BQ * 16> q[Q_REG_TILES > 0 ? Q_REG_TILES : 1];
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            const int d = d_base + dt * 16;
            es::simd<float, BQ * 16> qf;
            if (m0 + BQ <= M) {
                qf = esx::lsc_load_2d<float, 16, BQ>(
                    q_head, q_pitch, static_cast<unsigned>(M - 1), q_pitch, d, m0);
            } else {
                qf = 0.0f;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        const float* src = Q + (static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d;
                        qf.template select<16, 1>(r * 16) = es::block_load<float, 16>(src);
                    }
                }
            }
            if (dt < Q_REG_TILES) {
                q[dt] = es::convert<hf>(qf);
            } else {
                const int sd = dt - Q_REG_TILES;
                es::slm_block_store<hf, BQ * 16>(
                    q_base + static_cast<uint32_t>(sd * BQ * 16 * sizeof(hf)), es::convert<hf>(qf));
            }
        }

        auto load_scales = [&](const hf* sc, int key0, int d_block)
            SYCL_ESIMD_FUNCTION -> es::simd<hf, 16> {
            if constexpr (Q8_KV) {
                es::simd<uint32_t, 16> rows(static_cast<uint32_t>(key0), 1u);
                const es::simd<uint32_t, 16> offsets = rows * static_cast<uint32_t>(kv_blks * sizeof(hf));
                const es::simd_mask<16> valid = rows <= static_cast<uint32_t>(max_k);
                const es::simd<hf, 16> zero = hf(0.0f);
                return es::gather<hf, 16>(sc + kvh * (HD / 32) + d_block,
                                           offsets, valid, zero);
            } else {
                (void)sc; (void)key0; (void)d_block;
                return es::simd<hf, 16>(hf(0.0f));
            }
        };

        auto load_k_b_with_scale = [&](int key0, int d, es::simd<hf, 16> dh)
            SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            if constexpr (Q8_KV) {
                const auto* base = reinterpret_cast<const uint32_t*>(k_q8 + kvh * HD);
                es::simd<uint32_t, 64> w = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    base, static_cast<unsigned>(kv_dim - 1), static_cast<unsigned>(max_k),
                    static_cast<unsigned>(kv_dim - 1), d >> 2, key0);
                es::simd<hf, 256> b;
                // Transposed dwords are [4-byte d group][16 keys]. Expand each
                // byte pair directly into DPAS VNNI [d/2][key][2].
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const es::simd<uint32_t, 16> u = w.template select<16, 1>(g * 16);
                    const es::simd<int8_t, 16> q0 = (u & 0xFFu);
                    const es::simd<int8_t, 16> q1 = ((u >> 8) & 0xFFu);
                    const es::simd<int8_t, 16> q2 = ((u >> 16) & 0xFFu);
                    const es::simd<int8_t, 16> q3 = (u >> 24);
                    b.template select<16, 2>(g * 64 + 0)  = es::simd<hf, 16>(q0) * dh;
                    b.template select<16, 2>(g * 64 + 1)  = es::simd<hf, 16>(q1) * dh;
                    b.template select<16, 2>(g * 64 + 32) = es::simd<hf, 16>(q2) * dh;
                    b.template select<16, 2>(g * 64 + 33) = es::simd<hf, 16>(q3) * dh;
                }
                return b;
            } else {
                const auto* base = reinterpret_cast<const uint32_t*>(k_f16 + kvh * HD);
                const unsigned pitch = static_cast<unsigned>(kv_dim * sizeof(hf)) - 1u;
                es::simd<uint32_t, 128> raw = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    base, pitch, static_cast<unsigned>(max_k), pitch, d >> 1, key0);
                return raw.template bit_cast_view<hf>().read();
            }
        };

        auto load_k_b = [&](int key0, int d) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            return load_k_b_with_scale(key0, d, load_scales(k_sc, key0, d >> 5));
        };

        auto load_v_b_with_scale = [&](int key0, int d, es::simd<hf, 16> dh)
            SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            if constexpr (Q8_KV) {
                es::simd<int8_t, 256> raw = esx::lsc_load_2d<int8_t, 16, 16, 1, false, false>(
                    v_q8 + kvh * HD, static_cast<unsigned>(kv_dim - 1), static_cast<unsigned>(max_k),
                    static_cast<unsigned>(kv_dim - 1), d, key0);
                es::simd<hf, 256> b;
                // Natural loads are [16 keys][16 dims]. Pack adjacent keys
                // into FP16 DPAS VNNI [key/2][dim][2].
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const hf d0 = dh[2 * p];
                    const hf d1 = dh[2 * p + 1];
                    b.template select<16, 2>(p * 32) =
                        es::simd<hf, 16>(raw.template select<16, 1>((2 * p) * 16)) * d0;
                    b.template select<16, 2>(p * 32 + 1) =
                        es::simd<hf, 16>(raw.template select<16, 1>((2 * p + 1) * 16)) * d1;
                }
                return b;
            } else {
                const unsigned pitch = static_cast<unsigned>(kv_dim * sizeof(hf)) - 1u;
                return esx::lsc_load_2d<hf, 16, 16, 1, false, true>(
                    v_f16 + kvh * HD, pitch, static_cast<unsigned>(max_k), pitch, d, key0);
            }
        };

        auto load_v_b = [&](int key0, int d) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            return load_v_b_with_scale(key0, d, load_scales(v_sc, key0, d >> 5));
        };

        if constexpr (FULL_HEAD) {
            es::simd<float, BQ * 16> acc[D_TILES];
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) acc[dt] = 0.0f;
            es::simd<float, BQ> ms = -1.0e38f;
            es::simd<float, BQ> se = 0.0f;
            const es::simd<int32_t, 16> columns(0, 1);

            for (int k0 = 0; k0 <= max_k; k0 += BK) {
                for (int j = 2 * lid; j < KV_TILES; j += 2 * WG_THREADS) {
                    const int kh = j / Q_TILES;
                    const int dt = j - kh * Q_TILES;
                    const int key0 = k0 + kh * 16;
                    const es::simd<hf, 16> dh = load_scales(k_sc, key0, dt >> 1);
                    es::simd<hf, 256> b = load_k_b_with_scale(key0, dt * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(j * 256 * sizeof(hf)), b);
                    b = load_k_b_with_scale(key0, (dt + 1) * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((j + 1) * 256 * sizeof(hf)), b);
                }
                es::barrier();

                es::simd<float, BQ * 16> sc0 = 0.0f;
                es::simd<float, BQ * 16> sc1 = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(dt * 256 * sizeof(hf)));
                    sc0 = xmx::dpas<8, BQ, float>(sc0, kb, q[dt]);
                    kb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((Q_TILES + dt) * 256 * sizeof(hf)));
                    sc1 = xmx::dpas<8, BQ, float>(sc1, kb, q[dt]);
                }
                es::barrier(); // all K reads before reusing the single buffer

                for (int j = 2 * lid; j < KV_TILES; j += 2 * WG_THREADS) {
                    const int kh = j / Q_TILES;
                    const int dt = j - kh * Q_TILES;
                    const int key0 = k0 + kh * 16;
                    const es::simd<hf, 16> dh = load_scales(v_sc, key0, dt >> 1);
                    es::simd<hf, 256> b = load_v_b_with_scale(key0, dt * 16, dh);
                    es::slm_block_store<hf, 256>(
                        V_SLM_OFFSET + static_cast<uint32_t>(j * 256 * sizeof(hf)), b);
                    b = load_v_b_with_scale(key0, (dt + 1) * 16, dh);
                    es::slm_block_store<hf, 256>(
                        V_SLM_OFFSET + static_cast<uint32_t>((j + 1) * 256 * sizeof(hf)), b);
                }

                es::simd<hf, BQ * 16> p0;
                es::simd<hf, BQ * 16> p1;
                es::simd<float, BQ> alpha = 1.0f;
                bool need_rescale = false;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const es::simd<int32_t, 16> key0 = columns + k0;
                    const es::simd<int32_t, 16> key1 = key0 + 16;
                    es::simd_mask<16> valid0 = key0 <= q_pos;
                    es::simd_mask<16> valid1 = key1 <= q_pos;
                    if (mr >= M) { valid0 = 0; valid1 = 0; }
                    es::simd<float, 16> x0 = sc0.template select<16, 1>(r * 16).read() * scale;
                    es::simd<float, 16> x1 = sc1.template select<16, 1>(r * 16).read() * scale;
                    x0.merge(-1.0e38f, !valid0);
                    x1.merge(-1.0e38f, !valid1);
                    const float tile_max = std::max(es::hmax<float>(x0), es::hmax<float>(x1));
                    if (tile_max > -1.0e30f) {
                        const float old_max = ms[r];
                        const float old_sum = se[r];
                        const float new_max = std::max(old_max, tile_max);
                        float a = 0.0f;
                        if (old_sum > 0.0f) {
                            a = (old_max == new_max) ? 1.0f : es::exp(old_max - new_max);
                        }
                        need_rescale = need_rescale || (a != 1.0f);
                        es::simd<float, 16> e0 = es::exp(x0 - new_max);
                        es::simd<float, 16> e1 = es::exp(x1 - new_max);
                        e0.merge(0.0f, !valid0);
                        e1.merge(0.0f, !valid1);
                        se[r] = old_sum * a + es::reduce<float>(e0 + e1, std::plus<>{});
                        ms[r] = new_max;
                        alpha[r] = a;
                        p0.template select<16, 1>(r * 16) = es::convert<hf>(e0);
                        p1.template select<16, 1>(r * 16) = es::convert<hf>(e1);
                    } else {
                        p0.template select<16, 1>(r * 16) = hf(0.0f);
                        p1.template select<16, 1>(r * 16) = hf(0.0f);
                    }
                }
                if (need_rescale) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        const float a = alpha[r];
                        #pragma unroll
                        for (int dt = 0; dt < D_TILES; ++dt) {
                            acc[dt].template select<16, 1>(r * 16) *= a;
                        }
                    }
                }

                es::barrier();
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(
                        V_SLM_OFFSET + static_cast<uint32_t>(dt * 256 * sizeof(hf)));
                    acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], vb, p0);
                    vb = es::slm_block_load<hf, 256>(
                        V_SLM_OFFSET + static_cast<uint32_t>((Q_TILES + dt) * 256 * sizeof(hf)));
                    acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], vb, p1);
                }
                es::barrier(); // all V reads before the next K stage
            }

            es::simd<float, BQ> inv;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float sum = se[r];
                inv[r] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            }
            const unsigned out_pitch = static_cast<unsigned>(n_heads * HD * sizeof(float)) - 1u;
            float* out_head = out + static_cast<size_t>(qh) * HD;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                es::simd<float, BQ * 16> result = acc[dt];
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float iv = inv[r];
                    result.template select<16, 1>(r * 16) *= iv;
                }
                if (m0 + BQ <= M) {
                    esx::lsc_store_2d<float, 16, BQ>(
                        out_head, out_pitch, static_cast<unsigned>(M - 1), out_pitch,
                        dt * 16, m0, result);
                } else {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        if (m0 + r < M) {
                            float* dst = out + (static_cast<size_t>(m0 + r) * n_heads + qh) * HD + dt * 16;
                            es::block_store<float, 16>(dst, result.template select<16, 1>(r * 16).read());
                        }
                    }
                }
            }
        } else {
        es::simd<float, BQ * 16> acc[D_TILES];
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> ms = -1.0e38f;
        es::simd<float, BQ> se = 0.0f;
        const es::simd<int32_t, 16> columns(0, 1);
        const uint32_t s_self = S_SLM_OFFSET + static_cast<uint32_t>(lid * BQ * BK * sizeof(float));

        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            if constexpr (Q8_KV) {
                for (int j = 2 * lid; j < KV_TILES; j += 2 * WG_THREADS) {
                    const int kh = j / Q_TILES;
                    const int dt = j - kh * Q_TILES;
                    const int key0 = k0 + kh * 16;
                    const es::simd<hf, 16> dh = load_scales(k_sc, key0, dt >> 1);
                    es::simd<hf, 256> b = load_k_b_with_scale(key0, dt * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(j * 256 * sizeof(hf)), b);
                    b = load_k_b_with_scale(key0, (dt + 1) * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((j + 1) * 256 * sizeof(hf)), b);
                }
                es::barrier();
            }

            es::simd<float, BQ * 16> sc0 = 0.0f;
            es::simd<float, BQ * 16> sc1 = 0.0f;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int d = d_base + dt * 16;
                const int kd = d_sub * D_TILES + dt;
                es::simd<hf, BQ * 16> qa;
                if (dt < Q_REG_TILES) {
                    qa = q[dt];
                } else {
                    const int sd = dt - Q_REG_TILES;
                    qa = es::slm_block_load<hf, BQ * 16>(
                        q_base + static_cast<uint32_t>(sd * BQ * 16 * sizeof(hf)));
                }
                es::simd<hf, 256> kb;
                if constexpr (Q8_KV) {
                    kb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(kd * 256 * sizeof(hf)));
                } else {
                    kb = load_k_b(k0, d);
                }
                sc0 = xmx::dpas<8, BQ, float>(sc0, kb, qa);
                if constexpr (Q8_KV) {
                    kb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((Q_TILES + kd) * 256 * sizeof(hf)));
                } else {
                    kb = load_k_b(k0 + 16, d);
                }
                sc1 = xmx::dpas<8, BQ, float>(sc1, kb, qa);
            }
            es::slm_block_store<float, BQ * 16>(s_self, sc0);
            es::slm_block_store<float, BQ * 16>(s_self + BQ * 16 * sizeof(float), sc1);
            es::barrier();

            if constexpr (Q8_KV) {
                // Reuse K storage for V; the score barrier proves all K reads done.
                for (int j = 2 * lid; j < KV_TILES; j += 2 * WG_THREADS) {
                    const int kh = j / Q_TILES;
                    const int dt = j - kh * Q_TILES;
                    const int key0 = k0 + kh * 16;
                    const es::simd<hf, 16> dh = load_scales(v_sc, key0, dt >> 1);
                    es::simd<hf, 256> b = load_v_b_with_scale(key0, dt * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(j * 256 * sizeof(hf)), b);
                    b = load_v_b_with_scale(key0, (dt + 1) * 16, dh);
                    es::slm_block_store<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((j + 1) * 256 * sizeof(hf)), b);
                }
            }

            const uint32_t s_head = S_SLM_OFFSET +
                static_cast<uint32_t>(h_sub * D_SLICES * BQ * BK * sizeof(float));
                constexpr uint32_t S_SLICE = BQ * BK * sizeof(float);
                constexpr uint32_t S_HALF = BQ * 16 * sizeof(float);
                es::simd<float, BQ * 16> sum0 =
                    es::slm_block_load<float, BQ * 16>(s_head) +
                    es::slm_block_load<float, BQ * 16>(s_head + S_SLICE);
                es::simd<float, BQ * 16> sum1 =
                    es::slm_block_load<float, BQ * 16>(s_head + S_HALF) +
                    es::slm_block_load<float, BQ * 16>(s_head + S_SLICE + S_HALF);
                es::simd<hf, BQ * 16> p0;
                es::simd<hf, BQ * 16> p1;
                es::simd<float, BQ> alpha = 1.0f;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const es::simd<int32_t, 16> key0 = columns + k0;
                    const es::simd<int32_t, 16> key1 = key0 + 16;
                    es::simd_mask<16> valid0 = key0 <= q_pos;
                    es::simd_mask<16> valid1 = key1 <= q_pos;
                    if (mr >= M) { valid0 = 0; valid1 = 0; }
                    es::simd<float, 16> x0 = sum0.template select<16, 1>(r * 16).read() * scale;
                    es::simd<float, 16> x1 = sum1.template select<16, 1>(r * 16).read() * scale;
                    x0.merge(-1.0e38f, !valid0);
                    x1.merge(-1.0e38f, !valid1);
                    const float tile_max = std::max(es::hmax<float>(x0), es::hmax<float>(x1));
                    if (tile_max > -1.0e30f) {
                        const float old_max = ms[r];
                        const float old_sum = se[r];
                        const float new_max = std::max(old_max, tile_max);
                        float a = 0.0f;
                        if (old_sum > 0.0f) {
                            a = (old_max == new_max) ? 1.0f : es::exp(old_max - new_max);
                        }
                        es::simd<float, 16> e0 = es::exp(x0 - new_max);
                        es::simd<float, 16> e1 = es::exp(x1 - new_max);
                        e0.merge(0.0f, !valid0);
                        e1.merge(0.0f, !valid1);
                        se[r] = old_sum * a + es::reduce<float>(e0 + e1, std::plus<>{});
                        ms[r] = new_max;
                        alpha[r] = a;
                        p0.template select<16, 1>(r * 16) = es::convert<hf>(e0);
                        p1.template select<16, 1>(r * 16) = es::convert<hf>(e1);
                    } else {
                        p0.template select<16, 1>(r * 16) = hf(0.0f);
                        p1.template select<16, 1>(r * 16) = hf(0.0f);
                    }
                }
            // Unconditional barrier: finishes all S_SLM partner score reads (preventing next-tile S_SLM overwrite
            // race in FP16 D-sliced mode) AND publishes the staged Q8 V tile before the V DPAS loop.
            es::barrier();

            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float a = alpha[r];
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    acc[dt].template select<16, 1>(r * 16) *= a;
                }
            }

            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int d = d_base + dt * 16;
                const int vd = d_sub * D_TILES + dt;
                es::simd<hf, 256> vb;
                if constexpr (Q8_KV) {
                    vb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>(vd * 256 * sizeof(hf)));
                } else {
                    vb = load_v_b(k0, d);
                }
                acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], vb, p0);
                if constexpr (Q8_KV) {
                    vb = es::slm_block_load<hf, 256>(
                        K_SLM_OFFSET + static_cast<uint32_t>((Q_TILES + vd) * 256 * sizeof(hf)));
                } else {
                    vb = load_v_b(k0 + 16, d);
                }
                acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], vb, p1);
            }
            if constexpr (Q8_KV) es::barrier();
        }

        es::simd<float, BQ> inv;
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const float sum = se[r];
            inv[r] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        }
        const unsigned out_pitch = static_cast<unsigned>(n_heads * HD * sizeof(float)) - 1u;
        float* out_head = out + static_cast<size_t>(qh) * HD;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            const int d = d_base + dt * 16;
            es::simd<float, BQ * 16> result = acc[dt];
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float iv = inv[r];
                result.template select<16, 1>(r * 16) *= iv;
            }
            if (m0 + BQ <= M) {
                esx::lsc_store_2d<float, 16, BQ>(
                    out_head, out_pitch, static_cast<unsigned>(M - 1), out_pitch,
                    d, m0, result);
            } else {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        float* dst = out + (static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d;
                        es::block_store<float, 16>(dst, result.template select<16, 1>(r * 16).read());
                    }
                }
            }
        }
        }
    }
};

namespace detail {

template <bool Q8_KV, int GRF>
inline bool try_launch_esimd_fa2_256_grf(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale,
    sycl::event* out_ev = nullptr
) {
    static const bool enabled = [] {
        const char* v = std::getenv("B70_FA2_ESIMD");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    if (!enabled || M <= 0 || pos0 < 0 || n_kv_heads <= 0 || n_heads <= 0) return false;
    if (n_heads % n_kv_heads != 0) return false;
    const int gqa = n_heads / n_kv_heads;
    if (gqa != 8 && gqa != 4) return false;
    const int64_t last_key = static_cast<int64_t>(pos0) + M - 1;
    constexpr uint64_t LSC_SURF_MAX = 1ull << 24; // 16 MiB LSC 2D descriptor pitch/width/height ceiling
    if (last_key > std::numeric_limits<int>::max() ||
        static_cast<uint64_t>(M) > LSC_SURF_MAX ||
        static_cast<uint64_t>(last_key + 1) > LSC_SURF_MAX) return false;
    const uint64_t q_pitch_bytes = static_cast<uint64_t>(n_heads) * 256u * sizeof(float);
    const uint64_t kv_pitch_bytes = static_cast<uint64_t>(n_kv_heads) * 256u * (Q8_KV ? sizeof(int8_t) : sizeof(sycl::half));
    if (q_pitch_bytes > LSC_SURF_MAX || kv_pitch_bytes > LSC_SURF_MAX) return false;
    const uint64_t scale_span = static_cast<uint64_t>(last_key + 1) *
                                (static_cast<uint64_t>(n_kv_heads) * 8u) * sizeof(sycl::half);
    if (scale_span > std::numeric_limits<uint32_t>::max()) return false;

    auto aligned64 = [](const void* p) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u;
    };
    if (!aligned64(Q) || !aligned64(out)) return false;
    if constexpr (Q8_KV) {
        if (!aligned64(k_q8) || !aligned64(v_q8) || !aligned64(k_sc) || !aligned64(v_sc)) return false;
    } else {
        if (!aligned64(k_f16) || !aligned64(v_f16)) return false;
    }

    auto submit = [&](auto kernel_tag) {
        using Kernel = decltype(kernel_tag);
        const int n_q_blocks = (M + Kernel::BQ - 1) / Kernel::BQ;
        sycl::event ev = q.submit([&](sycl::handler& h) {
            const sycl::nd_range<2> nr(
                sycl::range<2>(static_cast<size_t>(n_q_blocks) * Kernel::WG_THREADS,
                               static_cast<size_t>(Kernel::FULL_HEAD ? n_kv_heads
                                                                    : n_heads / Kernel::HEADS_PER_WG)),
                sycl::range<2>(Kernel::WG_THREADS, 1));
            h.parallel_for(nr, Kernel{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                                      out, M, pos0, n_heads, n_kv_heads, scale});
        });
        if (out_ev) *out_ev = std::move(ev);
    };
    if (gqa == 8) submit(EsimdFa2Attn256Kernel<Q8_KV, 8, GRF>{});
    else          submit(EsimdFa2Attn256Kernel<Q8_KV, 4, GRF>{});
    return true;
}

} // namespace detail

template <bool Q8_KV>
inline bool try_launch_esimd_fa2_256(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale,
    sycl::event* out_ev = nullptr
) {
    return detail::try_launch_esimd_fa2_256_grf<Q8_KV, B70_FA2_ESIMD_GRF>(
        q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
        out, M, pos0, n_heads, n_kv_heads, scale, out_ev);
}

} // namespace b70
