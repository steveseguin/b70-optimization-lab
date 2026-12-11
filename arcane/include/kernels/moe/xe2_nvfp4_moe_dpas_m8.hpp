#pragma once
// Carbon Pro, Wave-15K Track C: compact NVFP4 FP16 DPAS for the official
// Inkling-2-Mini expert layout. All matrices keep pack_tiles_compact_host's
// original expert stride. Only the activation and routing workspace is new.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b70::nvfp4_dpas_m8 {

namespace es  = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;


inline constexpr int width = 2304, expert_width = 1152, top_k = 8, max_tokens = 8;

// Borrowed from the rank's device context. Capacities assume RC=8; each launch packs at its own RC stride.
struct Workspace {
    int32_t* d_n_unique = nullptr;  // [1]
    int32_t* d_u_exp    = nullptr;  // [64] local expert index 0..ne-1
    int32_t* d_u_cnt    = nullptr;  // [64] tokens routed to unique expert u (1..8)
    int32_t* d_u_tok    = nullptr;  // [64 * 8] token indices m (0..M-1)
    int32_t* d_u_slot   = nullptr;  // [64 * 8] original slots for an external combine
    int32_t* d_u_off    = nullptr;  // [64] first compact row of each group
    int32_t* d_slot_pos = nullptr;  // [64] original slot -> compact row, -1 for peers
    hf*      d_px_f16   = nullptr;  // [(E/16) * 8 * 16] FP16 X
    hf*      d_act_hf   = nullptr;  // [64 * FF] FP16 intermediate
};

template <typename T, int N>
ESIMD_INLINE es::simd<T, N> load_stream_cached(const T* p) SYCL_ESIMD_FUNCTION {
    if constexpr (N <= 64) {
        return es::block_load<T, N>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
    } else {
        es::simd<T, N> res;
        res.template select<64, 1>(0) = es::block_load<T, 64>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        res.template select<64, 1>(64) = es::block_load<T, 64>(p + 64, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        return res;
    }
}

// The first K/32 workgroups pad/pack X; the last groups the local routing slots.
template <int RC>
struct FusedDedupPackXNvf4 {
    static_assert(RC == 4 || RC == 8);
    static constexpr int WG = 128;
    const int32_t* exp_ids;
    const float* X;
    int M, local_experts;
    Workspace ws;
    sycl::local_accessor<uint32_t, 1> mlo, mhi;
    sycl::local_accessor<int32_t, 1> sg_uniq_sum, sg_cnt_sum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int steps = width / 16;
        const int total_pairs = M * top_k;
        const int wg  = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (wg < steps / 2) {
            const int m = tid >> 4;
            if (m >= RC) return;
            const int j = tid & 15;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int step = wg * 2 + s;
                const float v = (m < M) ? X[static_cast<size_t>(m) * width + size_t(step) * 16 + j] : 0.0f;
                const hf h = static_cast<hf>(sycl::clamp(v, -65504.0f, 65504.0f));
                ws.d_px_f16[(static_cast<size_t>(step) * RC + m) * 16u + j] = h;
            }
            return;
        }

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        if (tid < local_experts) { mlo[tid] = 0; mhi[tid] = 0; }
        it.barrier(sycl::access::fence_space::local_space);

        if (tid < total_pairs) {
            const int eid = exp_ids[tid];
            if (eid >= 0 && eid < local_experts) {
                if (tid < 32) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ref(mlo[eid]);
                    ref.fetch_or(1u << tid);
                } else {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ref(mhi[eid]);
                    ref.fetch_or(1u << (tid - 32));
                }
            } else {
                ws.d_slot_pos[tid] = -1;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // One lane per expert, one bit per routed slot. Inactive lanes in a
        // 32/64-expert shard still participate in the subgroup scans/barriers.
        const int e = tid;
        const uint32_t lo = (e < local_experts) ? mlo[e] : 0u;
        const uint32_t hi = (e < local_experts) ? mhi[e] : 0u;
        const int count = sycl::popcount(lo) + sycl::popcount(hi);
        const int groups = (count + RC - 1) / RC;
        const int u_ex = sycl::exclusive_scan_over_group(sg, groups, sycl::plus<int32_t>());
        const int cnt_ex = sycl::exclusive_scan_over_group(sg, count, sycl::plus<int32_t>());
        if (lane == 15) {
            sg_uniq_sum[sg_id] = u_ex + groups;
            sg_cnt_sum[sg_id] = cnt_ex + count;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const int v = (lane < 8) ? sg_uniq_sum[lane] : 0;
            const int pfx = sycl::exclusive_scan_over_group(sg, v, sycl::plus<int32_t>());
            const int rows = (lane < 8) ? sg_cnt_sum[lane] : 0;
            const int row_pfx = sycl::exclusive_scan_over_group(sg, rows, sycl::plus<int32_t>());
            if (lane < 8) sg_cnt_sum[lane] = row_pfx;
            if (lane < 8) sg_uniq_sum[lane] = pfx;
            if (lane == 7) sg_uniq_sum[8] = pfx + v;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (e < local_experts && groups) {
            const int u = sg_uniq_sum[sg_id] + u_ex;
            // Only token metadata has RC padding. Expert activations occupy exactly count rows.
            const int row_base = sg_cnt_sum[sg_id] + cnt_ex;
            int c = 0;
            uint32_t t0 = lo;
            while (t0) {
                const int j = sycl::ctz(t0);
                t0 &= (t0 - 1u);
                ws.d_u_tok[size_t(u) * RC + c]  = j / top_k;
                if (ws.d_u_slot) ws.d_u_slot[size_t(u) * RC + c] = j;
                ws.d_slot_pos[j] = row_base + c;
                ++c;
            }
            uint32_t t1 = hi;
            while (t1) {
                const int j = 32 + sycl::ctz(t1);
                t1 &= (t1 - 1u);
                ws.d_u_tok[size_t(u) * RC + c]  = j / top_k;
                if (ws.d_u_slot) ws.d_u_slot[size_t(u) * RC + c] = j;
                ws.d_slot_pos[j] = row_base + c;
                ++c;
            }
            for (int g = 0; g < groups; ++g) {
                ws.d_u_exp[u + g] = e;
                ws.d_u_off[u + g] = row_base + g * RC;
                ws.d_u_cnt[u + g] = sycl::min(RC, c - g * RC);
            }
        }
        if (tid == 0) ws.d_n_unique[0] = sg_uniq_sum[8];
    }
};

// Keep UE4M3 scales in range in FP16. Each DPAS product includes 2^-8,
// restored once in FP32 after the accumulation.
ESIMD_INLINE es::simd<hf, 16> scale_hf_from_u8(es::simd<uint32_t, 16> sc) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> hb = (sc << 7u) & 0x3F80u;
    es::simd<hf, 16> h = hb.template bit_cast_view<hf>().template select<16, 2>(0);
    es::simd<hf, 16> d = h * hf(16384.0f);
    d.merge(hf(0.0f), (sc & 0xFFu) == 0x7Fu);
    return d;
}

ESIMD_INLINE void unpack_nvfp4_vnni_f16(
    es::simd<uint32_t, 32> cw,
    es::simd<hf, 16> d_hf,
    es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> lo = cw.template select<16, 2>(0);
    es::simd<uint32_t, 16> hi = cw.template select<16, 2>(1);
    es::simd<hf, 32> d2;
    d2.template select<16, 2>(0) = d_hf;
    d2.template select<16, 2>(1) = d_hf;

    auto emit_dword = [&](int p_base, es::simd<uint32_t, 16> w) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 16> p9 = ((w << 9u) & 0x0E000E00u) | ((w << 12u) & 0x80008000u);
        es::simd<uint32_t, 16> p1 = ((w << 1u) & 0x0E000E00u) | ((w << 4u)  & 0x80008000u);
        es::simd<uint32_t, 16> p5 = ((w << 5u) & 0x0E000E00u) | ((w << 8u)  & 0x80008000u);
        es::simd<uint32_t, 16> pm = ((w >> 3u) & 0x0E000E00u) | (w          & 0x80008000u);

        es::simd<hf, 32> f9 = p9.template bit_cast_view<hf>() * d2;
        es::simd<hf, 32> f1 = p1.template bit_cast_view<hf>() * d2;
        es::simd<hf, 32> f5 = p5.template bit_cast_view<hf>() * d2;
        es::simd<hf, 32> fm = pm.template bit_cast_view<hf>() * d2;

        b.template select<16, 2>((p_base + 0) * 32 + 0) = f9.template select<16, 2>(0);
        b.template select<16, 2>((p_base + 0) * 32 + 1) = f1.template select<16, 2>(0);
        b.template select<16, 2>((p_base + 1) * 32 + 0) = f9.template select<16, 2>(1);
        b.template select<16, 2>((p_base + 1) * 32 + 1) = f1.template select<16, 2>(1);
        b.template select<16, 2>((p_base + 4) * 32 + 0) = f5.template select<16, 2>(0);
        b.template select<16, 2>((p_base + 4) * 32 + 1) = fm.template select<16, 2>(0);
        b.template select<16, 2>((p_base + 5) * 32 + 0) = f5.template select<16, 2>(1);
        b.template select<16, 2>((p_base + 5) * 32 + 1) = fm.template select<16, 2>(1);
    };
    emit_dword(0, lo);
    emit_dword(2, hi);
}

ESIMD_INLINE void load_compact_scales_seg(
    const uint32_t* desc, const uint32_t* pay, int blk_idx, int sgm, int nseg, int ns,
    es::simd<uint32_t, 16>& sw0, es::simd<uint32_t, 16>& sw1,
    es::simd<uint32_t, 16>& sw2, es::simd<uint32_t, 16>& sw3
) SYCL_ESIMD_FUNCTION {
    const uint32_t d = desc[static_cast<size_t>(blk_idx) * nseg + sgm];
    const uint32_t base = d & 0xFFu;
    const uint32_t w    = (d >> 8) & 0xFu;
    const uint32_t off  = d >> 12;
    const uint32_t b4   = base * 0x01010101u;
    if (w == 0u) {
        sw0 = b4; sw1 = b4; sw2 = b4; sw3 = b4;
        return;
    }
    const uint32_t* pg = pay + static_cast<size_t>(off) * 4u;
    es::simd<uint32_t, 16> lo0 = 0u, lo1 = 0u, hi0 = 0u, hi1 = 0u;
    if (ns > 8) {
        es::simd<uint32_t, 32> lv = load_stream_cached<uint32_t, 32>(pg);
        lo0 = lv.template select<16, 2>(0);
        lo1 = lv.template select<16, 2>(1);
        const uint32_t* hp = pg + 32;
        const uint32_t hbits = static_cast<uint32_t>(16) * (w - 4u);
        if (hbits == 64u) {
            es::simd<uint32_t, 32> hv = load_stream_cached<uint32_t, 32>(hp);
            hi0 = hv.template select<16, 2>(0);
            hi1 = hv.template select<16, 2>(1);
        } else if (hbits == 32u) {
            hi0 = load_stream_cached<uint32_t, 16>(hp);
        } else if (hbits == 16u) {
            es::simd<uint32_t, 8> hv = load_stream_cached<uint32_t, 8>(hp);
            hi0 = hv.template bit_cast_view<uint16_t>();
        }
    } else {
        lo0 = load_stream_cached<uint32_t, 16>(pg);
        const uint32_t* hp = pg + 16;
        const uint32_t hbits = static_cast<uint32_t>(ns) * (w - 4u);
        if (hbits == 32u) {
            hi0 = load_stream_cached<uint32_t, 16>(hp);
        } else if (hbits == 16u) {
            es::simd<uint32_t, 8> hv = load_stream_cached<uint32_t, 8>(hp);
            hi0 = hv.template bit_cast_view<uint16_t>();
        } else if (hbits == 8u) {
            es::simd<uint32_t, 4> hv = load_stream_cached<uint32_t, 4>(hp);
            hi0 = hv.template bit_cast_view<uint8_t>();
        }
    }
    sw0 = lo0 & 0x0F0F0F0Fu;
    sw1 = (lo0 >> 4u) & 0x0F0F0F0Fu;
    sw2 = lo1 & 0x0F0F0F0Fu;
    sw3 = (lo1 >> 4u) & 0x0F0F0F0Fu;
    if (w == 8u) {
        sw0 |= (hi0 << 4u) & 0xF0F0F0F0u;
        sw1 |= hi0 & 0xF0F0F0F0u;
        sw2 |= (hi1 << 4u) & 0xF0F0F0F0u;
        sw3 |= hi1 & 0xF0F0F0F0u;
    } else if (w == 6u) {
        es::simd<uint32_t, 16> f = hi0;
        if (ns < 12) {
            es::simd<uint32_t, 16> x = hi0 & 0xFFFFu;
            x = (x | (x << 8u)) & 0x00FF00FFu;
            f = (x | (x << 4u)) & 0x0F0F0F0Fu;
        }
        sw0 |= (f << 4u) & 0x30303030u;
        sw1 |= (f << 2u) & 0x30303030u;
        sw2 |= f & 0x30303030u;
        sw3 |= (f >> 2u) & 0x30303030u;
    } else if (w == 5u) {
        es::simd<uint32_t, 16> f;
        if (ns >= 12) {
            es::simd<uint32_t, 16> x = hi0 & 0xFFFFu;
            x = (x | (x << 8u)) & 0x00FF00FFu;
            f = (x | (x << 4u)) & 0x0F0F0F0Fu;
        } else {
            es::simd<uint32_t, 16> x = hi0 & 0xFFu;
            x = (x | (x << 12u)) & 0x000F000Fu;
            f = (x | (x << 6u)) & 0x03030303u;
        }
        sw0 |= (f << 4u) & 0x10101010u;
        sw1 |= (f << 3u) & 0x10101010u;
        sw2 |= (f << 2u) & 0x10101010u;
        sw3 |= (f << 1u) & 0x10101010u;
    }
    sw0 += b4; sw1 += b4; sw2 += b4; sw3 += b4;
}

ESIMD_INLINE es::simd<float, 16> situ_eval_16(
    es::simd<float, 16> g, es::simd<float, 16> u, float sv, bool has_sc, float beta, float lb
) SYCL_ESIMD_FUNCTION {
    if (has_sc) { g *= sv; u *= sv; }
    auto fast_tanh = [](es::simd<float, 16> z) SYCL_ESIMD_FUNCTION {
        es::simd<float, 16> zc = es::min(es::max(z, -10.0f), 10.0f);
        es::simd<float, 16> e2 = es::exp(2.0f * zc);
        return (e2 - 1.0f) / (e2 + 1.0f);
    };
    const es::simd<float, 16> a = (fast_tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + es::exp(-g)));
    if (lb > 0.0f) u = fast_tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

template <int RC>
struct EsimdNvf4GateUpDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static constexpr uint32_t tile_bytes = RC * 16 * sizeof(float);
    static constexpr int WG_TH = 3;
    const uint32_t* W_gu;
    const hf* P_x_f16;
    const float* gs;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_off;
    hf* act_hf;
    size_t estride_dw;
    int FF, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int wg_n = static_cast<int>(it.get_group(0));
        const int u    = static_cast<int>(it.get_group(1));
        if (u >= d_n_unique[0]) return;

        es::slm_init<WG_TH * 2 * tile_bytes>();

        const int tid   = static_cast<int>(it.get_local_id(1));
        const int le    = d_u_exp[u];
        const int n0    = wg_n * 16;
        const int steps = K / 16;
        const int nseg  = (steps + 15) / 16;
        const int nblk  = 2 * (FF / 16);

        const uint32_t* we = W_gu + static_cast<size_t>(le) * estride_dw;
        const uint32_t* wg_code = we + static_cast<size_t>(wg_n) * steps * 32u;
        const uint32_t* wu_code = we + static_cast<size_t>(FF / 16 + wg_n) * steps * 32u;

        const size_t code_words = static_cast<size_t>(nblk) * steps * 32u;
        const uint32_t* desc = we + code_words;
        const uint32_t* pay = we + ((code_words + static_cast<size_t>(nblk) * nseg + 15u) & ~size_t(15));

        es::simd<float, RC * 16> tot_g = 0.0f;
        es::simd<float, RC * 16> tot_u = 0.0f;

        for (int sgm = tid; sgm < nseg; sgm += WG_TH) {
            const int k0 = sgm * 16;
            const int ns = (k0 + 16 <= steps) ? 16 : (steps - k0);
            es::simd<uint32_t, 16> sg0, sg1, sg2, sg3, su0, su1, su2, su3;
            load_compact_scales_seg(desc, pay, wg_n, sgm, nseg, ns, sg0, sg1, sg2, sg3);
            load_compact_scales_seg(desc, pay, FF / 16 + wg_n, sgm, nseg, ns, su0, su1, su2, su3);
            for (int pass = 0; pass < ns / 4; ++pass) {
                const es::simd<uint32_t, 16> sc_g = (pass == 0) ? sg0 : (pass == 1) ? sg1 : (pass == 2) ? sg2 : sg3;
                const es::simd<uint32_t, 16> sc_u = (pass == 0) ? su0 : (pass == 1) ? su1 : (pass == 2) ? su2 : su3;
                const int kp = k0 + pass * 4;
                es::simd<uint32_t, 128> cwg = load_stream_cached<uint32_t, 128>(wg_code + static_cast<size_t>(kp) * 32u);
                es::simd<uint32_t, 128> cwu = load_stream_cached<uint32_t, 128>(wu_code + static_cast<size_t>(kp) * 32u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k = kp + i;
                    const es::simd<hf, RC * 16> a = es::block_load<hf, RC * 16>(P_x_f16 + static_cast<size_t>(k) * RC * 16);
                    const es::simd<hf, 16> dg = scale_hf_from_u8((sc_g >> (8u * i)) & 0xFFu);
                    const es::simd<hf, 16> du = scale_hf_from_u8((sc_u >> (8u * i)) & 0xFFu);
                    es::simd<hf, 256> bw;
                    unpack_nvfp4_vnni_f16(cwg.template select<32, 1>(i * 32), dg, bw);
                    tot_g = xmx::dpas<8, RC, float>(tot_g, bw, a);
                    unpack_nvfp4_vnni_f16(cwu.template select<32, 1>(i * 32), du, bw);
                    tot_u = xmx::dpas<8, RC, float>(tot_u, bw, a);
                }
            }
        }

        const int cnt = d_u_cnt[u];
        const bool has_sc = (gs != nullptr);
        const float sv = has_sc ? gs[le] : 1.0f;

        constexpr uint32_t SLM_HALF = WG_TH * tile_bytes;
        const uint32_t base = static_cast<uint32_t>(tid) * tile_bytes;
        es::slm_block_store<float, 64>(base, tot_g.template select<64, 1>(0));
        es::slm_block_store<float, 64>(SLM_HALF + base, tot_u.template select<64, 1>(0));
        if constexpr (RC == 8) {
            es::slm_block_store<float, 64>(base + 256u, tot_g.template select<64, 1>(64));
            es::slm_block_store<float, 64>(SLM_HALF + base + 256u, tot_u.template select<64, 1>(64));
        }
        es::barrier();
        const size_t u_off = d_u_off[u];
        for (int c = tid; c < cnt; c += WG_TH) {
            const int m    = d_u_tok[size_t(u) * RC + c];
            es::simd<float, 16> sg = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 64));
            es::simd<float, 16> su = es::slm_block_load<float, 16>(SLM_HALF + static_cast<uint32_t>(m * 64));
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                const uint32_t ro = static_cast<uint32_t>(t * tile_bytes + m * 64);
                sg += es::slm_block_load<float, 16>(ro);
                su += es::slm_block_load<float, 16>(SLM_HALF + ro);
            }
            sg *= 256.0f;
            su *= 256.0f;
            const es::simd<float, 16> val = situ_eval_16(sg, su, sv, has_sc, 4.0f, 25.0f);
            es::block_store<hf, 16>(
                act_hf + (u_off + c) * FF + n0,
                es::simd<hf, 16>(es::min(es::max(val, -65504.0f), 65504.0f)));
        }
    }
};


template <int N_TILES, int WG_TH, int RC>
struct EsimdNvf4DownDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static constexpr uint32_t tile_bytes = RC * 16 * sizeof(float);
    static_assert((N_TILES == 2 && (WG_TH == 1 || WG_TH == 5)) || (N_TILES == 1 && WG_TH == 5));
    const uint32_t* W_dn;
    const hf* act_hf;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_off;
    const int32_t* external_slots;  // null for the fused slot reduction
    float* down_slot;
    size_t estride_dw;
    int E, FF;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;
        if constexpr (WG_TH > 1) {
            es::slm_init<WG_TH * N_TILES * tile_bytes>();
        }
        const int wg_n  = static_cast<int>(it.get_group(1));
        const int tid   = static_cast<int>(it.get_local_id(1));
        const int le    = d_u_exp[u];
        const int cnt   = d_u_cnt[u];
        const int steps = FF / 16;
        const int nseg  = (steps + 15) / 16;
        const int nblk  = E / 16;

        const size_t u_off = d_u_off[u];

        const uint32_t* we = W_dn + static_cast<size_t>(le) * estride_dw;
        const size_t code_words = static_cast<size_t>(nblk) * steps * 32u;
        const uint32_t* desc = we + code_words;
        const uint32_t* pay = we + ((code_words + static_cast<size_t>(nblk) * nseg + 15u) & ~size_t(15));

        es::simd<float, RC * 16> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        for (int sgm = tid; sgm < nseg; sgm += WG_TH) {
            const int k0 = sgm * 16;
            const int ns = (k0 + 16 <= steps) ? 16 : (steps - k0);
            es::simd<uint32_t, 16> s0[N_TILES], s1[N_TILES], s2[N_TILES], s3[N_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                load_compact_scales_seg(desc, pay, wg_n * N_TILES + nt, sgm, nseg, ns, s0[nt], s1[nt], s2[nt], s3[nt]);
            for (int pass = 0; pass < ns / 4; ++pass) {
                const int kp = k0 + pass * 4;
                es::simd<hf, RC * 16> a0 = hf(0.0f), a1 = hf(0.0f), a2 = hf(0.0f), a3 = hf(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    es::simd<hf, 64> xc = es::block_load<hf, 64>(act_hf + (u_off + c) * FF + size_t(kp) * 16);
                    a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
                    a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
                    a2.template select<16, 1>(c * 16) = xc.template select<16, 1>(32);
                    a3.template select<16, 1>(c * 16) = xc.template select<16, 1>(48);
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int bi = wg_n * N_TILES + nt;
                    const es::simd<uint32_t, 16> sc = (pass == 0) ? s0[nt] : (pass == 1) ? s1[nt] : (pass == 2) ? s2[nt] : s3[nt];
                    es::simd<uint32_t, 128> cw = load_stream_cached<uint32_t, 128>(we + (static_cast<size_t>(bi) * steps + kp) * 32u);
                    es::simd<hf, 256> bw;
                    unpack_nvfp4_vnni_f16(cw.template select<32, 1>(0),  scale_hf_from_u8(sc & 0xFFu), bw);
                    acc[nt] = xmx::dpas<8, RC, float>(acc[nt], bw, a0);
                    unpack_nvfp4_vnni_f16(cw.template select<32, 1>(32), scale_hf_from_u8((sc >> 8u) & 0xFFu), bw);
                    acc[nt] = xmx::dpas<8, RC, float>(acc[nt], bw, a1);
                    unpack_nvfp4_vnni_f16(cw.template select<32, 1>(64), scale_hf_from_u8((sc >> 16u) & 0xFFu), bw);
                    acc[nt] = xmx::dpas<8, RC, float>(acc[nt], bw, a2);
                    unpack_nvfp4_vnni_f16(cw.template select<32, 1>(96), scale_hf_from_u8((sc >> 24u) & 0xFFu), bw);
                    acc[nt] = xmx::dpas<8, RC, float>(acc[nt], bw, a3);
                }
            }
        }

        if constexpr (WG_TH == 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                acc[nt] *= 256.0f;
                const int n0 = (wg_n * N_TILES + nt) * 16;
                for (int c = 0; c < cnt; ++c) {
                    const size_t row = external_slots ? size_t(external_slots[size_t(u) * RC + c]) : u_off + c;
                    es::block_store<float, 16>(
                        down_slot + row * E + n0,
                        acc[nt].template select<16, 1>(c * 16));
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t rbase = static_cast<uint32_t>((nt * WG_TH + tid) * tile_bytes);
                es::slm_block_store<float, 64>(rbase, acc[nt].template select<64, 1>(0));
                if constexpr (RC == 8)
                    es::slm_block_store<float, 64>(rbase + 256u, acc[nt].template select<64, 1>(64));
            }
            es::barrier();
            const int total_tasks = cnt * N_TILES;
            for (int task = tid; task < total_tasks; task += WG_TH) {
                const int c = task / N_TILES, nt = task % N_TILES;
                const int n0 = (wg_n * N_TILES + nt) * 16;
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(static_cast<uint32_t>(nt * WG_TH * tile_bytes + c * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    sum += es::slm_block_load<float, 16>(static_cast<uint32_t>((nt * WG_TH + t) * tile_bytes + c * 64));
                }
                sum *= 256.0f;
                const size_t row = external_slots ? size_t(external_slots[size_t(u) * RC + c]) : u_off + c;
                es::block_store<float, 16>(down_slot + row * E + n0, sum);
            }
        }
    }
};

struct EsimdNvf4SlotReduceKernel {
    const float* down_slot;
    const int32_t* d_slot_pos;
    const int32_t* exp_ids;
    const float* exp_wts;
    const float* ds;
    float* out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t m = it.get_group(0);
        const size_t e0 = it.get_global_id(1) * 32u;
        const size_t base = m * top_k;
        es::simd<float, 32> sum = 0.0f;
        bool first = true;
        for (int k = 0; k < top_k; ++k) {
            const int pos = d_slot_pos[base + k];
            if (pos >= 0) {
                const int eid = exp_ids[base + k];
                const float wt = exp_wts[base + k] * (ds ? ds[eid] : 1.0f);
                const es::simd<float, 32> v = es::block_load<float, 32>(down_slot + size_t(pos) * width + e0);
                const es::simd<float, 32> term = v * wt;
                sum = first ? term : (sum + term);
                first = false;
            }
        }
        float* op = out + static_cast<size_t>(m) * width + e0;
        es::block_store<float, 32>(op, sum);
    }
};

inline constexpr size_t max_groups_for_slots(size_t slots, size_t local_experts, int rc) {
    const size_t active = std::min(slots, local_experts);
    // One slot opens each active expert; each additional group costs rc more slots.
    return active + (slots - active) / rc;
}

// A null out leaves unweighted per-slot products in down_slot for an external
// combine. Otherwise sum only local slots, writing zero for an empty route.
// Queue order provides all inter-kernel dependencies, including with discard_events.
template<class RecordEvent>
inline void launch(sycl::queue& q, const Workspace& ws, const uint32_t* W_gu, const uint32_t* W_dn,
                   const float* gs, const float* ds, const float* x, const int32_t* ids,
                   const float* route_weights, float* down_slot, float* out, int m,
                   int local_experts, RecordEvent record, bool down_2x5 = true) {
    if (!q.is_in_order()) throw std::invalid_argument("Inkling NVFP4 DPAS requires an in-order queue");
    if (m < 1 || m > max_tokens || (local_experts != 32 && local_experts != 64 && local_experts != 128))
        throw std::invalid_argument("Inkling NVFP4 DPAS requires 1..8 tokens and 32/64/128 local experts");
    constexpr size_t gu_stride = size_t(2 * expert_width) * (width / 64) * 9;
    constexpr size_t dn_stride = size_t(width) * (expert_width / 64) * 9;
    const size_t slots = size_t(m) * top_k;
    Workspace pack_ws = ws;
    if (out) pack_ws.d_u_slot = nullptr;
    auto project = [&]<int RC>() {
        const size_t max_groups = max_groups_for_slots(slots, local_experts, RC);
        constexpr size_t wg = FusedDedupPackXNvf4<RC>::WG;
        constexpr size_t gu_wg = EsimdNvf4GateUpDpasKernel<RC>::WG_TH;
        record(q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((width / 32 + 1) * wg, wg),
                           FusedDedupPackXNvf4<RC>{ids, x, m, local_experts, pack_ws, {wg, h}, {wg, h}, {9, h}, {8, h}});
        }));
        record(q.parallel_for(sycl::nd_range<2>({expert_width / 16, max_groups * gu_wg}, {1, gu_wg}),
                              EsimdNvf4GateUpDpasKernel<RC>{W_gu, ws.d_px_f16, gs, ws.d_n_unique, ws.d_u_exp,
                                                           ws.d_u_cnt, ws.d_u_tok, ws.d_u_off, ws.d_act_hf,
                                                           gu_stride, expert_width, width}));
        auto down = [&]<int nt, int wg_th>() {
            record(q.parallel_for(sycl::nd_range<2>({max_groups, width / (16 * nt) * wg_th}, {1, wg_th}),
                                  EsimdNvf4DownDpasKernel<nt, wg_th, RC>{W_dn, ws.d_act_hf, ws.d_n_unique,
                                                                       ws.d_u_exp, ws.d_u_cnt, ws.d_u_off, pack_ws.d_u_slot,
                                                                       down_slot, dn_stride, width, expert_width}));
        };
        if (down_2x5) down.template operator()<2, 5>();
        else if (local_experts == 128) down.template operator()<2, 1>();
        else down.template operator()<1, 5>();
    };
    if (m <= 4) project.template operator()<4>();
    else project.template operator()<8>();
    if (out) {
        record(q.parallel_for(sycl::nd_range<2>({size_t(m), width / 32}, {1, 1}),
                              EsimdNvf4SlotReduceKernel{down_slot, ws.d_slot_pos, ids, route_weights, ds, out}));
    }
}

} // namespace b70::nvfp4_dpas_m8
