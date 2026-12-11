#pragma once
// dflash2.hpp: Native DFlash2 speculative drafter for Inkling-2 (incoai/Inkling-2-Mini-DFlash2) on Intel Arc Pro B70.
//
// Architecture (verified against config.json, sglang_inkling_dflash2.py, dflash.cpp, dflash2.cpp):
//   - 5-layer non-causal Qwen3 SWA-2048 backbone (E=2304, F=6912, HQ=32, HKV=8, HD=128, B=8, WIN=2048,
//     conv_k=2, conv_g=16, R=256, top_k=16, RoPE theta=10000.0, rms_eps=1e-6, softcap=30.0 AfterCorrection).
//   - Target feature taps (Engine::feat [4][T][E]): visits {5, 23, 41} + final normed row (visit 48).
//     Normalizes 1-based GGUF dflash.target_layers = [6, 24, 42, 49] -> [5, 23, 41, 48] with an explicit log warning
//     and fails closed on any other mismatch.
//   - Shares target's token_embd + tok_norm (mask_token_id=200056 precomputed once at load) and output.weight
//     (full valid_vocab_size=200058 OR optional 48K dsp_vocab hsub shortlist via INK_DSP_VOCAB).
//   - All 5x9 = 45 8-slot Q8_0 projections repacked once at load into ink::dspreg (FP16-DPAS, 0 spills, 4 KiB SLM).
//   - 5x 4096-slot FP16 SWA KV rings (80 MiB total, e.drafter_ring=4096), preserving Engine's dead-prefix pruning.
//   - Selector (topk16 -> selector_gate -> selector_score[AfterCorrection] -> 7.6 KB D2H -> CPU walk_lattice)
//     uses raw GGUF Q8_0 (or F32) weights without planarization.
//   - Every custom SYCL kernel is pinned to grf_size<128> and reqd_sub_group_size(16) with fail-closed validation.

#include "dspark.hpp"
#ifndef INK_WIDE_MULTI
#include "dflash2_kernels.hpp"
#include "dflash2_fast.hpp"
#include "df2_conv_fuse.hpp"
#include "df2_inj_batch.hpp"
#include "df2_qkv_fuse.hpp"
#include "df2_q4_reg.hpp"
#include "df2_attn_xmx.hpp"
#include "df2_packed_side0.hpp"
#include "df2_attn_short1c.hpp"
#include "df2_inj_coalesced.hpp"
#include "df2_packed_chain.hpp"
#include "w60c_router_df2_fuse.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

// Detect whether a GGUF is a DFlash2 drafter (matches llama.cpp dflash.cpp:40-45).
inline bool is_dflash2_gguf(const GGUF &g) {
    return g.has("general.architecture") && g.s("general.architecture") == "dflash" &&
           g.find("selector_hidden.weight") != nullptr;
}

inline bool is_dflash2_file(const std::string &path) {
    GGUF g(path);
    return is_dflash2_gguf(g);
}

#ifndef INK_WIDE_MULTI
namespace df2_detail {

inline constexpr int GRF = 128;

// Concatenate 4 Engine::feat planes [4][T][E] at offset c0 into [nc][4*E].
struct ConcatFeatK {
    static constexpr int WG = 128;
    const float *feat;
    float *out;
    int T;
    int E;
    int c0;
    int nc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t row_w = static_cast<size_t>(4) * static_cast<size_t>(E);
        const size_t total = static_cast<size_t>(nc) * row_w;
        if (idx >= total) return;
        const size_t t = idx / row_w;
        const size_t rem = idx % row_w;
        const size_t j = rem / static_cast<size_t>(E);
        const size_t c = rem % static_cast<size_t>(E);
        out[idx] = feat[(j * static_cast<size_t>(T) + static_cast<size_t>(c0) + t) * static_cast<size_t>(E) + c];
    }
};

// Per-head RMSNorm over HD=128 + NeoX RoPE (pairs j, j+64) helper shared by context injection and block Q/K.
template <int HD>
inline void head_norm_rope_df2(sycl::nd_item<1> it, float xv, const float *wn, int pos, float theta, float eps,
                               float *slm, float &out) {
    const int dd = static_cast<int>(it.get_local_id(0));
    const float ss = ops::wg_sum<HD>(it, xv * xv, slm);
    const float xn = xv * (1.0f / sycl::sqrt(ss / static_cast<float>(HD) + eps)) * wn[dd];
    slm[HD / SG + dd] = xn;
    sycl::group_barrier(it.get_group());
    const int j = dd & (HD / 2 - 1);
    const float fr = sycl::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(HD)) * static_cast<float>(pos);
    const float c = sycl::cos(fr);
    const float sn = sycl::sin(fr);
    const float a = slm[HD / SG + j];
    const float b = slm[HD / SG + j + HD / 2];
    out = (dd < HD / 2) ? (a * c - b * sn) : (a * sn + b * c);
}

// Context K/V injection: per-head k_norm + NeoX RoPE at pos0 + t, cast K and V to FP16 in ring [(pos0+t) & km].
template <int HKV, int HD>
struct CtxKvK {
    const float *kc;
    const float *vc;
    const float *kn;
    sycl::half *K;
    sycl::half *V;
    int p0;
    int km;
    int kd;
    float theta;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int t = gi / HKV;
        const int hh = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));
        const size_t i = static_cast<size_t>(t) * static_cast<size_t>(kd) + static_cast<size_t>(hh * HD + dd);
        float ko = 0.0f;
        head_norm_rope_df2<HD>(it, kc[i], kn, p0 + t, theta, eps, &slm[0], ko);
        const size_t o =
            static_cast<size_t>((p0 + t) & km) * static_cast<size_t>(kd) + static_cast<size_t>(hh * HD + dd);
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(vc[i]);
    }
};

// Fill block slots 1..B-1 of x with precomputed tok_norm-normalized mask_vec.
struct MaskFillK {
    static constexpr int WG = 128;
    float *x;
    const float *mask_vec;
    int B;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B - 1) * static_cast<size_t>(E);
        if (idx >= total) return;
        const size_t s = idx / static_cast<size_t>(E) + 1u;
        const size_t c = idx % static_cast<size_t>(E);
        x[s * static_cast<size_t>(E) + c] = mask_vec[c];
    }
};

// RMSNorm [B][E] writing BOTH exact FP32 (for dflash2_conv) and FP16 (for dspreg conv_proj) in one launch.
struct NormBothK {
    static constexpr int WG = 256;
    const float *x;
    const float *wn;
    float *out_f32;
    sycl::half *out_h16;
    int E;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(t) * static_cast<size_t>(E);
        float *of = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(E);
        sycl::half *oh = out_h16 + static_cast<size_t>(t) * static_cast<size_t>(E);
        float ss = 0.0f;
        for (int i = li; i < E; i += WG) {
            const float xv = xr[i];
            ss += xv * xv;
        }
        const float tot = ops::wg_sum<WG>(it, ss, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + eps);
        for (int i = li; i < E; i += WG) {
            const float v = (xr[i] * scale) * wn[i];
            of[i] = v;
            oh[i] = static_cast<sycl::half>(v);
        }
    }
};

// In-place per-head Q/K RMSNorm + NeoX RoPE for the B block slots at positions P0 + slot.
template <int HQ, int HKV, int HD>
struct QkNormRopeK {
    float *q;
    float *k;
    const float *qn;
    const float *kn;
    int P0;
    float theta;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int dd = static_cast<int>(it.get_local_id(0));
        const int t = gi / (HQ + HKV);
        const int hh = gi % (HQ + HKV);
        const bool isq = hh < HQ;
        float *p = isq ? (q + (static_cast<size_t>(t) * HQ + static_cast<size_t>(hh)) * HD)
                       : (k + (static_cast<size_t>(t) * HKV + static_cast<size_t>(hh - HQ)) * HD);
        const float xv = p[dd];
        float o = 0.0f;
        head_norm_rope_df2<HD>(it, xv, isq ? qn : kn, P0 + t, theta, eps, &slm[0], o);
        sycl::group_barrier(it.get_group());
        p[dd] = o;
    }
};

// Parameterized non-causal SWA span attention for DFlash2 (HQ=32, HKV=8, G=4, B=8, NR=32).
// Splits NR=32 rows per KV head into NRH=2 row-halves of RH=16 rows per WG (WG=128, 8 SG16s) so peak GRF usage stays
// well below grf_size<128> (0 spills) and SLM is only 16.2 KiB (or 48.2 KiB with VAR&1 value staging).
// Output partials keep the exact [HKV][NR][nch][HD] layout expected by AttnCombK.
template <int VAR, int HQ = 32, int HKV = 8, int HD = 128, int B = 8>
struct AttnSpanK {
    static constexpr int G = HQ / HKV;
    static constexpr int NR = B * G;
    static constexpr int RH = 16;
    static constexpr int NRH = NR / RH;
    static constexpr int CH = 128;
    static constexpr int WG = 128;
    static constexpr int NSG = WG / SG;
    static_assert(HQ % HKV == 0 && NR % RH == 0 && WG == HD && CH == NSG * SG, "AttnSpanK: geometry mismatch");

    const float *q;
    const float *k;
    const float *v;
    const sycl::half *K;
    const sycl::half *Vv;
    int P0;
    int win;
    int lo;
    int nctx;
    int nk;
    int km;
    int kd;
    int span;
    int nch;
    float scale;
    float *pO;
    float *pM;
    float *pL;
    sycl::local_accessor<float, 1> qs;                  // [RH * HD]
    sycl::local_accessor<float, 1> ps;                  // [RH * CH]
    sycl::local_accessor<float, 1> rs;                  // [3 * RH]
    sycl::local_accessor<sycl::vec<sycl::half, 8>, 1> vs; // [CH * (HD/8)] when VAR&1, else 1

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % NRH;
        const int tmp = gi / NRH;
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        for (int i = li; i < RH * HD; i += WG) {
            const int r = i / HD;
            const int dd = i % HD;
            const int rg = r_base + r;
            qs[i] = q[(static_cast<size_t>(rg / G) * HQ + static_cast<size_t>(kvh * G + (rg % G))) * HD + dd] * scale;
        }
        if (li < RH) {
            rs[li] = -INFINITY;
            rs[RH + li] = 0.0f;
            rs[2 * RH + li] = 0.0f;
        }

        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;

        const int j0 = c * span;
        const int j1 = sycl::min(nk, j0 + span);

        for (int sb = j0; sb < j1; sb += CH) {
            const int nkc = sycl::min(CH, j1 - sb);
            sycl::group_barrier(it.get_group());

            if constexpr ((VAR & 1) != 0) {
                const int j = sb + sycl::min(li, nkc - 1);
                if (j < nctx) {
                    const sycl::half *vp =
                        Vv + static_cast<size_t>((lo + j) & km) * static_cast<size_t>(kd) + kvh * HD;
#pragma unroll 4
                    for (int u = 0; u < HD / 8; ++u) {
                        sycl::vec<sycl::half, 8> h8;
#pragma unroll
                        for (int w = 0; w < 8; ++w) h8[w] = vp[8 * u + w];
                        vs[li * (HD / 8) + u] = h8;
                    }
                }
            }

            { // Scores: lane ln computes key sb + 16*sgi + ln against the RH=16 rows of this half-WG.
                const int kk = SG * sgi + ln;
                const int j = sb + sycl::min(kk, nkc - 1);
                const bool cache = j < nctx;
                const sycl::half *kp = K + static_cast<size_t>((lo + j) & km) * static_cast<size_t>(kd) + kvh * HD;
                const float *kf = k + (static_cast<size_t>(cache ? 0 : j - nctx) * HKV + kvh) * HD;

                float sv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;

                for (int d0 = 0; d0 < HD; d0 += SG) {
                    float kv[SG];
                    if (cache) {
#pragma unroll
                        for (int w = 0; w < SG; ++w) kv[w] = static_cast<float>(kp[d0 + w]);
                    } else {
#pragma unroll
                        for (int w = 0; w < SG; ++w) kv[w] = kf[d0 + w];
                    }
#pragma unroll
                    for (int rb = 0; rb < RH; rb += 8) {
                        float qv[8];
#pragma unroll
                        for (int r = 0; r < 8; ++r) qv[r] = qs[(rb + r) * HD + d0 + ln];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                                if constexpr ((VAR & 2) != 0) sv[rb + r] = sycl::fma(q_val, kv[u], sv[rb + r]);
                                else sv[rb + r] += q_val * kv[u];
                            }
                        }
                    }
                }
                // Per-query standard SWA cutoff (llama-hparams.h:598): mask cached key kp when (P0 + slot) - kp >= win.
                // All 8 non-causal block keys (j_raw >= nctx) are ALWAYS admitted.
                // Widen to int64 and evaluate kp_pos ONLY for valid cached lanes (zero signed overflow on padded lanes).
                const bool valid_key = (kk < nkc);
                const int64_t j_raw64 = static_cast<int64_t>(sb) + static_cast<int64_t>(kk);
                const bool is_cached = valid_key && (j_raw64 < static_cast<int64_t>(nctx));
                const int64_t kp_pos = is_cached ? (static_cast<int64_t>(lo) + j_raw64) : 0;
#pragma unroll
                for (int r = 0; r < RH; ++r) {
                    const int slot = (r_base + r) / G;
                    const bool swa_masked =
                        is_cached &&
                        ((static_cast<int64_t>(P0) + static_cast<int64_t>(slot) - kp_pos) >= static_cast<int64_t>(win));
                    ps[r * CH + kk] = (valid_key && !swa_masked) ? sv[r] : -INFINITY;
                }
            }

            sycl::group_barrier(it.get_group());

            // Running max and sum per row (2 rows per SG16, zero idle sub-groups).
            for (int r = sgi; r < RH; r += NSG) {
                float m = -INFINITY;
                for (int i = ln; i < CH; i += SG) m = sycl::max(m, ps[r * CH + i]);
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = rs[r];
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
                for (int i = ln; i < CH; i += SG) {
                    const float pv = (mn > -INFINITY) ? sycl::exp(ps[r * CH + i] - mn) : 0.0f;
                    ps[r * CH + i] = pv;
                    su += pv;
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                if (ln == 0) {
                    const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                    rs[r] = mn;
                    rs[RH + r] = rs[RH + r] * f + su;
                    rs[2 * RH + r] = f;
                }
            }

            sycl::group_barrier(it.get_group());

            // P.V for dimension li across RH=16 rows.
#pragma unroll
            for (int r = 0; r < RH; ++r) acc[r] *= rs[2 * RH + r];

            for (int k0 = 0; k0 < nkc; k0 += SG) {
                float pv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const int ku = sycl::min(k0 + u, nkc - 1);
                    const int j = sb + ku;
                    float vv;
                    if constexpr ((VAR & 1) != 0) {
                        if (j < nctx) {
                            const sycl::vec<sycl::half, 8> v8 = vs[ku * (HD / 8) + (li >> 3)];
                            vv = static_cast<float>(v8[li & 7]);
                        } else {
                            vv = v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                        }
                    } else {
                        vv = (j < nctx) ? static_cast<float>(
                                              Vv[static_cast<size_t>((lo + j) & km) * static_cast<size_t>(kd) +
                                                 kvh * HD + li])
                                        : v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + li];
                    }
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                        if constexpr ((VAR & 2) != 0) acc[r] = sycl::fma(p_val, vv, acc[r]);
                        else acc[r] += p_val * vv;
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            pO[((static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
                static_cast<size_t>(c)) *
                   HD +
               li] = acc[r];
        }
        if (li < RH) {
            const int rg = r_base + li;
            pM[(static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
               static_cast<size_t>(c)] = rs[li];
            pL[(static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * static_cast<size_t>(nch) +
               static_cast<size_t>(c)] = rs[RH + li];
        }
    }
};

// Combine attention spans per (kvh, rg) directly into FP16 ah[B][HQ*HD] for dspreg wo.
template <int HQ = 32, int HKV = 8, int HD = 128, int B = 8>
struct AttnCombK {
    static constexpr int G = HQ / HKV;
    static constexpr int NR = B * G;

    const float *pO;
    const float *pM;
    const float *pL;
    sycl::half *ah;
    int nch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / NR;
        const int rg = gi % NR;
        const int dd = static_cast<int>(it.get_local_id(0));
        const float *m = pM + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *lsum = pL + static_cast<size_t>(gi) * static_cast<size_t>(nch);
        const float *o = pO + static_cast<size_t>(gi) * static_cast<size_t>(nch) * HD;

        float mx = -INFINITY;
        for (int cc = 0; cc < nch; ++cc) mx = sycl::max(mx, m[cc]);
        float su = 0.0f;
        float ov = 0.0f;
        for (int cc = 0; cc < nch; ++cc) {
            const float f = (m[cc] > -INFINITY && mx > -INFINITY) ? sycl::exp(m[cc] - mx) : 0.0f;
            su += lsum[cc] * f;
            ov += o[static_cast<size_t>(cc) * HD + dd] * f;
        }
        const float out_v = (su > 0.0f) ? (ov / su) : 0.0f;
        ah[static_cast<size_t>(rg / G) * (HQ * HD) + static_cast<size_t>(kvh * G + (rg % G)) * HD + dd] =
            static_cast<sycl::half>(out_v);
    }
};

// In-place residual add: a[i] += b[i].
struct AddInplaceK {
    static constexpr int WG = 128;
    float *a;
    const float *b;
    size_t n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) a[i] += b[i];
    }
};

// SiLU(gt[i]) * up[i] -> FP16 gh[i] for dspreg ffn_down.
struct SiluMulH16K {
    static constexpr int WG = 128;
    const float *gt;
    const float *up;
    sycl::half *gh;
    size_t n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float gv = gt[i];
        gh[i] = static_cast<sycl::half>((gv / (1.0f + sycl::exp(-gv))) * up[i]);
    }
};

// Shortlist row gather for hsub (word-copy when row_bytes % 4 == 0, byte-copy otherwise).
template <bool WORD>
struct GatherRowsK {
    static constexpr int WG = 128;
    const uint8_t *src;
    uint8_t *dst;
    const int32_t *hmap;
    size_t nrows;
    size_t row_units;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = nrows * row_units;
        if (idx >= total) return;
        const size_t r = idx / row_units;
        const size_t u = idx % row_units;
        const size_t sr = static_cast<size_t>(hmap[r]);
        if constexpr (WORD) {
            const auto *s32 = reinterpret_cast<const uint32_t *>(src);
            auto *d32 = reinterpret_cast<uint32_t *>(dst);
            d32[r * row_units + u] = s32[sr * row_units + u];
        } else {
            dst[r * row_units + u] = src[sr * row_units + u];
        }
    }
};

} // namespace df2_detail

template <int VAR, int HQ = 32, int HKV = 8, int HD = 128, int B = 8>
inline sycl::event dflash2_attn_span(sycl::queue &dq, const float *q_, const float *k_, const float *v_,
                                     const sycl::half *K, const sycl::half *Vv, int P0, int win, int lo, int nctx,
                                     int km, int kd_, int span, int nch, float *pO_, float *pM_, float *pL_) {
    using KTy = df2_detail::AttnSpanK<VAR, HQ, HKV, HD, B>;
    const int nk = nctx + B;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const size_t ngroups = static_cast<size_t>(HKV) * static_cast<size_t>(nch) * static_cast<size_t>(KTy::NRH);
    return dq.submit([&](sycl::handler &hd) {
        sycl::local_accessor<float, 1> qs(KTy::RH * HD, hd);
        sycl::local_accessor<float, 1> ps(KTy::RH * KTy::CH, hd);
        sycl::local_accessor<float, 1> rs(3 * KTy::RH, hd);
        sycl::local_accessor<sycl::vec<sycl::half, 8>, 1> vs((VAR & 1) ? KTy::CH * (HD / 8) : 1, hd);
        hd.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(ngroups * KTy::WG), sycl::range<1>(KTy::WG)),
            KTy{q_, k_, v_, K, Vv, P0, win, lo, nctx, nk, km, kd_, span, nch, scale, pO_, pM_, pL_, qs, ps, rs, vs});
    });
}

struct DFlash2Drafter {
    static constexpr int B = 8;
    static constexpr int NL = 5;
    static constexpr int HQ = 32;
    static constexpr int HKV = 8;
    static constexpr int HD = 128;
    static constexpr int WIN = 2048;
    static constexpr int RING = 4096; // Power-of-2 ring >= WIN + B; 5 x 2 x 4096 x 1024 x 2B = 80 MiB
    static constexpr int CONV_K = 2;
    static constexpr int CONV_G = 16;
    static constexpr int R = 256;
    static constexpr int TOP_K = 16;
    static constexpr int NPROJ = 9; // attn_cproj, wq, wk, wv, wo, ffn_cproj, gate, up, down
    static constexpr int NR = B * (HQ / HKV); // 32
    static constexpr int CH = 128;
    static constexpr int NCH_MAX = 1024;

    // API parity with Drafter (src/dspark.hpp) for adaptive speculation in ink_run.cpp.
    // Calibrated (Win #44) from 4,904 real checked DFlash2 guesses on the 12-prompt realistic suite
    // (0.3+: 0.365, 0.4+: 0.410, 0.5+: 0.477, 0.6+: 0.577, 0.7+: 0.638, 0.8+: 0.744, 0.9+: 0.935).
    static constexpr KeepTable QK_LEGACY{{0.12f, 0.15f, 0.22f, 0.32f, 0.42f, 0.52f, 0.62f, 0.72f, 0.82f, 0.94f}};
    static constexpr KeepTable QK{{0.12f, 0.16f, 0.25f, 0.35f, 0.41f, 0.48f, 0.58f, 0.64f, 0.74f, 0.935f}};
    KeepTable keep = QK;
    float stop_thr = 0.0f;
    float stop_hi = 0.0f;
    std::vector<float> probs;

    Engine &e;
    Device &d;
    GGUF g;
    Weights w;
    std::map<std::string, WView> views;

    struct DL {
        W attn_norm, attn_conv_base, attn_conv_proj, wq, wk, wv, q_norm, k_norm, wo;
        W ffn_norm, ffn_conv_base, ffn_conv_proj, gate, up, down;
    };
    DL L[NL];
    W fc, enc_onorm, onorm;

    // Selector weights: raw GGUF Q8_0/F32 (fallback / codebooks) OR dspreg-repacked selector_hidden (Win #38).
    uint8_t *sel_hidden_p = nullptr;
    uint8_t *sel_hidden_rp = nullptr;
    uint8_t *sel_prev_p = nullptr;
    uint8_t *sel_next_p = nullptr;
    size_t sel_hidden_bytes = 0, sel_hidden_rp_bytes = 0, sel_prev_bytes = 0, sel_next_bytes = 0;
    bool sel_hidden_q8 = false, sel_cb_q8 = false;
    int sel_vocab = 0;

    // 5 x 9 dspreg repacked 8-slot matrices (Q8_0 544 B/tile or Win #41 Q4_0 288 B/tile, 0 spills).
    uint8_t *X8[NL][NPROJ] = {};
    size_t x8_bytes[NL][NPROJ] = {};
    int x8_ks[NL][NPROJ] = {};
    int x8_N[NL][NPROJ] = {};
    int x8_K[NL][NPROJ] = {};
    bool x_is_q4[NL][NPROJ] = {};

    // Model geometry & runtime config.
    int E = 0, F = 0, Vp = 0, V = 0, cap = 0, T = 0, kd = 0;
    int n_groups = 0, conv_proj_dim = 0;
    int32_t mask_token_id = -1;
    float eps = 1e-6f;
    float theta = 10000.0f;
    float softcap_val = 30.0f;
    dflash2::SoftcapMode softcap_mode = dflash2::SoftcapMode::AfterCorrection;
    float p_min = 0.0f;
    int inj = 128;
    int NCH = 64;
    int attn_var = df2fast::DEFAULT_USE_FMA ? 2 : 0; // bit 0: stage V in SLM, bit 1: FMA (default 2 in FMA builds, 0 in INK_NO_FMA builds)
    bool attn_var_explicit = false;
    bool df2_fast_on = live_env_flag("INK_DF2_FAST", true); // Win #38 kill-switch (default 1; 0 = Win #36 path)
    bool df2_attn_xmx_on = df2_fast_on && live_env_flag("INK_DF2_ATTN_XMX", true); // Win #41 coalesced XMX attn (nk > 320)
    bool df2_lm_q4_on = df2_fast_on && live_env_flag("INK_DF2_LM_Q4", true);       // Win #41 48K Q4_0 LM head (-29 MB)
    bool df2_conv_fuse_on = live_env_flag("INK_DF2_CONV_FUSE", true);              // Win #57B side-0 FP16-only & side-1 residual conv
    bool df2_inj_batch_on = live_env_flag("INK_DF2_INJ_BATCH", true);              // Win #57C 5-layer batched inject KV + CtxKv (15 -> 2)
    bool df2_qkv_fuse_on = live_env_flag("INK_DF2_QKV_FUSE", true);                // Win #58B fused Q+K+V projection (15 -> 5)
    bool df2_conv1_fuse_on = live_env_flag("INK_DF2_CONV1_FUSE", true);            // Win #60C-2 fused df2_o/df2_down + side-1 conv + residual
    bool df2_norm_reg_on = live_env_flag("INK_DF2_NORM_REG", true);                // Win #60C-3 register-resident NormBothRegK + FinalNormCast16K
    bool df2_inj_accepted_on = live_env_flag("INK_DF2_INJ_ACCEPTED", true);        // Win #61C-1 defer check-step feature injection until accept(a+1)
    bool df2_packed_side0_on = live_env_flag("INK_DF2_PACKED_SIDE0", true);        // Win #61C-2 packed side-0 conv -> QKV/GUS DPAS (2 vs 8 block reads)
    bool df2_attn_short1c_on = live_env_flag("INK_DF2_ATTN_SHORT1C", true);        // Win #61C-3 single-chunk short attention (nk<=320 && span==CH)
    bool df2_inj_coalesced_on = live_env_flag("INK_DF2_INJ_COALESCED", true);      // Win #62C-2 coalesced xlane + SG block-read Q8_0P injection (nc<=8)
    bool df2_packed_chain_on = live_env_flag("INK_DF2_PACKED_CHAIN", true);        // Win #62C-3 full-chain packed FP16 + 1-bar conv1 + fast sel_score
    struct PendingInj {
        bool active = false;
        int pos0 = 0;
        int orig_n = 0;
    } pending_inj{};
    int df2_q4_mode = 0; // Win #41 backbone Q4 mode (0=Q8, 1=FFN-only Q4 default, 2=all-45 Q4; forced 0 if !df2_fast_on)

    // Optional 48K vocab shortlist (exact same INK_DSP_VOCAB contract as dspark.hpp).
    std::vector<int32_t> extra_ids;
    size_t head_nx = 0;
    int Vh = 0, Vs = 0;
    int32_t *hmap = nullptr;
    size_t hmap_elems = 0;
    Tensor hsub_t{};
    uint8_t *hsub = nullptr;
    uint8_t *hsub_q4 = nullptr;
    size_t hsub_q4_bytes = 0;
    bool hsub_word_copy = false;
    WView hv{};

    // 5 x 4096-slot FP16 SWA KV rings (80 MiB total).
    sycl::half *Kc[NL] = {};
    sycl::half *Vc[NL] = {};
    int kmask[NL] = {};

    // Precomputed tok_norm-normalized mask embedding [E] + 1-int device staging for anchor token.
    float *mask_vec = nullptr;
    int32_t *anchor_dev = nullptr;

    // Injection buffers.
    float *fcat = nullptr;  // [inj][4 * E]
    float *inp_g = nullptr; // [inj][E]
    float *kc = nullptr;    // [inj][kd]
    float *vc = nullptr;    // [inj][kd]
    float *kc5 = nullptr;   // [NL][8][kd] Win #57C batched 5-layer K staging (160 KiB)
    float *vc5 = nullptr;   // [NL][8][kd] Win #57C batched 5-layer V staging (160 KiB)
    size_t kc5_elems = 0, vc5_elems = 0;

    // 8-slot forward buffers + verified capacities.
    float *x = nullptr, *hh = nullptr, *hh2 = nullptr, *conv_dyn = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr;
    float *gt = nullptr, *upb = nullptr, *y = nullptr, *yl = nullptr;
    sycl::half *xh16 = nullptr, *ah = nullptr, *gh = nullptr;
    float *pO = nullptr, *pM = nullptr, *pL = nullptr;
    float *base = nullptr; // [B - 1][Vh] un-softcapped unary logits

    size_t x_elems = 0, hh_elems = 0, hh2_elems = 0, conv_dyn_elems = 0;
    size_t q_elems = 0, k_elems = 0, v_elems = 0, ao_elems = 0;
    size_t gt_elems = 0, upb_elems = 0, y_elems = 0, yl_elems = 0;
    size_t xh16_elems = 0, ah_elems = 0, gh_elems = 0;
    size_t ring_elems_v = 0, pO_elems = 0, pM_elems = 0, pL_elems = 0;
    size_t base_elems = 0;

    // Selector scratch & outputs on device.
    float *topk_sv = nullptr;    // [(B-1) * TOPK_AG * 16]
    int32_t *topk_si = nullptr;  // [(B-1) * TOPK_AG * 16]
    int32_t *cand_ids = nullptr; // [(B-1) * 16]
    float *unary = nullptr;      // [(B-1) * 16]
    float *sel_gate = nullptr;   // [(B-1) * R]
    float *sel_scores = nullptr; // [(B-1) * 16 * 16]

    size_t topk_sv_elems = 0, topk_si_elems = 0;
    size_t cand_ids_elems = 0, unary_elems = 0;
    size_t sel_gate_elems = 0, sel_scores_elems = 0;

    static constexpr int CANON_E = 2304;
    static constexpr int CANON_F = 6912;
    static constexpr int CANON_N_APP = 48;
    static constexpr int CANON_V = 200058;
    static constexpr int CANON_VP = 201024;
    static constexpr int32_t CANON_MASK_ID = 200056;
    static constexpr float CANON_EPS = 1e-6f;
    static constexpr float CANON_THETA = 10000.0f;
    static constexpr float CANON_SOFTCAP = 30.0f;

    // Exact expected row stride (bytes) for any supported WView layout kind.
    static size_t expected_row_stride(const WView &v) {
        if (!v.t) throw std::runtime_error("dflash2: null tensor descriptor in WView");
        const Tensor &t = *v.t;
        switch (v.kind) {
        case K_RAW:
            return static_cast<size_t>(t.row_bytes());
        case K_Q8_0P:
        case K_NVFP4P:
        case K_Q6_KP:
            if (planar_kind(t) != v.kind) throw std::runtime_error("dflash2: WView planar kind/type mismatch");
            return planar_stride(t);
        case K_Q5_0P:
        case K_IQ4_NLP:
        case K_IQ4_XSP:
        case K_Q4_KP:
        case K_Q5_KP:
            if (dec_kind(t) != v.kind) throw std::runtime_error("dflash2: WView dec kind/type mismatch");
            return dec_stride(t);
        case K_F32H:
            if (t.type != G_F32) throw std::runtime_error("dflash2: K_F32H requires F32 tensor");
            return static_cast<size_t>(t.ne[0]) * 2u;
        default:
            throw std::runtime_error("dflash2: unsupported output.weight layout kind " + std::to_string(v.kind));
        }
    }

    bool has_injected = false;
    int saved_vis[3] = {-1, -1, -1};
    std::vector<void *> owned_ptrs;

    // Exception-safe RAII chunked upload (<= 32 MiB/copy) for raw non-planar GGUF tensors (zero raw malloc / fd leaks).
    static void upload_raw_tensor(Device &d, const GGUF &g, const Tensor &t, uint8_t *dst) {
        constexpr size_t CHUNK = static_cast<size_t>(32) << 20;
        const size_t total = static_cast<size_t>(t.bytes);
        if (total == 0) return;
        std::vector<uint8_t> stage(std::min(CHUNK, total));
        for (size_t done = 0; done < total;) {
            const size_t n = std::min(stage.size(), total - done);
            g.read_at(stage.data(), n, g.data_off + t.off + static_cast<uint64_t>(done));
            d.q.memcpy(dst + done, stage.data(), n).wait_and_throw();
            done += n;
        }
    }

    static W wof(const WView &v) {
        W r;
        r.t = v.t;
        r.p = v.p;
        r.rb = v.rb;
        r.kind = v.kind;
        return r;
    }

    W get(const std::string &n) const {
        auto it = views.find(n);
        if (it == views.end()) throw std::runtime_error("dflash2: missing tensor " + n);
        return wof(it->second);
    }

    const float *f32(const W &t) const { return e.f32(t); }

    void check_usm(const void *p, const char *name) const {
        if (!p) throw std::runtime_error(std::string("dflash2: null device pointer: ") + name);
        if (sycl::get_pointer_type(p, d.ctx) != sycl::usm::alloc::device) {
            throw std::runtime_error(std::string("dflash2: non-device USM pointer: ") + name);
        }
        if (d.owned_rem(p) == 0) {
            throw std::runtime_error(std::string("dflash2: pointer not tracked by Device: ") + name);
        }
    }

    template <class Elem>
    size_t verified_elems(const Elem *p, size_t expected, const char *name) const {
        check_usm(p, name);
        const size_t avail = d.owned_rem(p) / sizeof(Elem);
        if (avail < expected) {
            throw std::runtime_error(std::string("dflash2: undersized device buffer: ") + name);
        }
        return expected;
    }

    size_t verified_bytes(const void *p, size_t expected, const char *name) const {
        check_usm(p, name);
        const size_t avail = d.owned_rem(p);
        if (avail < expected) {
            throw std::runtime_error(std::string("dflash2: undersized device byte buffer: ") + name);
        }
        return expected;
    }

    static int choose_ks(int N, int K) {
        const int KB = K / dspreg::TILE_K;
        const int pref = dspreg::ks_for_shape(N);
        if (dspreg::ks_ok(pref) && (KB % pref) == 0) return pref;
        if ((KB % 8) == 0) return 8;
        if ((KB % 2) == 0) return 2;
        throw std::runtime_error("dflash2: K/32 not divisible by supported dspreg KS (2 or 8)");
    }

    static int parse_df2_q4_mode_env() {
        const char *ev = std::getenv("INK_DF2_Q4");
        if (!ev) return 1; // Win #41 default: FFN-only Q4 (15 matrices, -119.4 MB VRAM)
        if (std::strcmp(ev, "0") == 0) return 0;
        if (std::strcmp(ev, "1") == 0) return 1;
        if (std::strcmp(ev, "2") == 0) return 2;
        throw std::runtime_error(std::string("dflash2: invalid INK_DF2_Q4=") + ev + " (expected 0, 1, or 2)");
    }

    static dflash2::SoftcapMode parse_softcap_mode_env() {
        const char *ev = std::getenv("INK_DFLASH2_SOFTCAP_MODE");
        if (!ev || !*ev) return dflash2::SoftcapMode::AfterCorrection;
        if (std::strcmp(ev, "after") == 0 || std::strcmp(ev, "after_correction") == 0)
            return dflash2::SoftcapMode::AfterCorrection;
        if (std::strcmp(ev, "before") == 0 || std::strcmp(ev, "before_correction") == 0)
            return dflash2::SoftcapMode::BeforeCorrection;
        if (std::strcmp(ev, "none") == 0 || std::strcmp(ev, "0") == 0)
            return dflash2::SoftcapMode::None;
        throw std::runtime_error(std::string("dflash2: invalid INK_DFLASH2_SOFTCAP_MODE=") + ev);
    }

    DFlash2Drafter(const DFlash2Drafter &) = delete;
    DFlash2Drafter &operator=(const DFlash2Drafter &) = delete;
    DFlash2Drafter(DFlash2Drafter &&) = delete;
    DFlash2Drafter &operator=(DFlash2Drafter &&) = delete;

    DFlash2Drafter(Engine &eng, const std::string &path, const std::vector<int32_t> *extra = nullptr)
        : e(eng), d(eng.d), g(path) {
        if (extra) extra_ids = *extra;
        if (e.feat != nullptr || e.on_drafter_step) {
            throw std::runtime_error("dflash2: engine already has an attached drafter");
        }

        // ---- 1. Strict GGUF metadata validation (fail-closed before any device allocation) --------------------
        if (!is_dflash2_gguf(g)) {
            throw std::runtime_error("dflash2: file is not a DFlash2 GGUF (missing arch=dflash or selector_hidden.weight)");
        }
        const HParams &h = e.m.hp;
        E = h.n_embd;
        Vp = h.vocab_padded;
        V = h.vocab;
        cap = e.cap;
        T = e.T;
        kd = HKV * HD;
        Vh = Vp;
        Vs = V;
        hv = e.m.output.view();

        if (E != CANON_E || h.n_app != CANON_N_APP)
            throw std::runtime_error("dflash2: target model must have n_embd=2304 and n_app=48");
        if (V != CANON_V || Vp != CANON_VP)
            throw std::runtime_error("dflash2: target vocab must be canonical 200058 / 201024");
        if (T <= 0 || cap < B || cap > INT_MAX - B)
            throw std::runtime_error("dflash2: invalid engine capacity for block_size=8");

        // Validate borrowed target tensors (token_embd, token_embd_norm, output.weight) shapes, strides & USM extents.
        if (!e.m.tok_norm.t || e.m.tok_norm.t->type != G_F32 || e.m.tok_norm.kind != K_RAW ||
            e.m.tok_norm.t->n_dims != 1 || e.m.tok_norm.t->ne[0] != E || e.m.tok_norm.t->nel() != E) {
            throw std::runtime_error("dflash2: incompatible target token_embd_norm.weight (expected 1D F32 [2304])");
        }
        (void)verified_elems(e.f32(e.m.tok_norm), static_cast<size_t>(E), "target.tok_norm");

        if (!e.m.tok_embd.t || e.m.tok_embd.t->n_dims != 2 || e.m.tok_embd.t->ne[0] != E ||
            e.m.tok_embd.t->rows() != Vp) {
            throw std::runtime_error("dflash2: incompatible target token_embd.weight shape (expected [2304, 201024])");
        }
        {
            size_t embd_bytes = 0;
            const size_t embd_rb = e.m.tok_embd.t->row_bytes();
            if (embd_rb == 0 ||
                !dflash2::detail::mul_ok(static_cast<size_t>(e.m.tok_embd.t->rows()), embd_rb, embd_bytes)) {
                throw std::runtime_error("dflash2: target token_embd byte size overflow");
            }
            if (e.m.tok_embd.p != nullptr) {
                if (e.m.tok_embd.kind != K_RAW) {
                    throw std::runtime_error("dflash2: device token_embd must be K_RAW for get_rows");
                }
                (void)verified_bytes(e.m.tok_embd.p, embd_bytes, "target.tok_embd");
            } else {
                const Engine *te = &e;
                while (te->embd_tab.empty() && te->prev) te = te->prev;
                if (te->embd_tab.size() < embd_bytes) {
                    throw std::runtime_error("dflash2: host token_embd table missing or undersized");
                }
            }
        }

        if (!hv.t || !hv.p || hv.t->n_dims != 2 || hv.t->ne[0] != E || hv.t->rows() != Vp) {
            throw std::runtime_error("dflash2: incompatible target output.weight shape (expected 2D [2304, 201024])");
        }
        {
            const size_t want_rb = expected_row_stride(hv);
            if (want_rb == 0 || hv.rb != want_rb) {
                throw std::runtime_error("dflash2: target output.weight row stride mismatch for layout kind");
            }
            size_t out_bytes = 0;
            if (!dflash2::detail::mul_ok(static_cast<size_t>(hv.t->rows()), hv.rb, out_bytes)) {
                throw std::runtime_error("dflash2: target output.weight byte size overflow");
            }
            (void)verified_bytes(hv.p, out_bytes, "target.output");
        }

        if (g.i("dflash.block_count") != NL ||
            g.i("dflash.embedding_length") != CANON_E ||
            g.i("dflash.feed_forward_length") != CANON_F ||
            g.i("dflash.block_size") != B ||
            g.i("dflash.attention.head_count") != HQ ||
            g.i("dflash.attention.head_count_kv") != HKV ||
            g.i("dflash.attention.key_length") != HD ||
            g.i("dflash.attention.value_length") != HD ||
            g.i("dflash.attention.sliding_window") != WIN ||
            g.i("dflash.conv_kernel_size") != CONV_K ||
            g.i("dflash.conv_group_size") != CONV_G ||
            g.i("dflash.selector_rank") != R ||
            g.i("dflash.selector_top_k") != TOP_K) {
            throw std::runtime_error("dflash2: unexpected model hyperparameters");
        }
        if (g.has("dflash.attention.causal") && g.i("dflash.attention.causal") != 0) {
            throw std::runtime_error("dflash2: causal attention is not supported");
        }
        F = CANON_F;
        n_groups = E / CONV_G;
        conv_proj_dim = 2 * CONV_K * n_groups;
        if ((conv_proj_dim % dspreg::TILE_ROWS) != 0) {
            throw std::runtime_error("dflash2: conv_proj output dim must be a multiple of 16");
        }

        const double eps_d = g.f("dflash.attention.layer_norm_rms_epsilon");
        const double theta_d = g.f("dflash.rope.freq_base");
        if (!g.has("dflash.final_logit_softcapping")) {
            throw std::runtime_error("dflash2: missing dflash.final_logit_softcapping");
        }
        const double softcap_d = g.f("dflash.final_logit_softcapping");
        softcap_mode = parse_softcap_mode_env();
        df2_q4_mode = df2_fast_on ? parse_df2_q4_mode_env() : 0;
        if (!std::isfinite(eps_d) || eps_d != static_cast<double>(CANON_EPS))
            throw std::runtime_error("dflash2: unexpected rms epsilon (expected exact 1e-6f)");
        if (!std::isfinite(theta_d) || theta_d != static_cast<double>(CANON_THETA))
            throw std::runtime_error("dflash2: unexpected rope freq_base (expected exact 10000.0f)");
        if (!std::isfinite(softcap_d) || softcap_d != static_cast<double>(CANON_SOFTCAP))
            throw std::runtime_error("dflash2: unexpected final_logit_softcapping (expected exact 30.0f)");
        eps = static_cast<float>(eps_d);
        theta = static_cast<float>(theta_d);
        softcap_val = static_cast<float>(softcap_d);

        if (const char *ev = std::getenv("INK_DFLASH2_P_MIN")) {
            char *end = nullptr;
            const float pm = std::strtof(ev, &end);
            if (!end || *end != '\0' || !std::isfinite(pm) || pm < 0.0f || pm > 1.0f)
                throw std::runtime_error(std::string("dflash2: invalid INK_DFLASH2_P_MIN=") + ev);
            p_min = pm;
        }
        if (const char *ev = std::getenv("INK_DSP_AVAR")) {
            char *end = nullptr;
            const long av = std::strtol(ev, &end, 10);
            if (!*ev || !end || *end != '\0' || av < 0 || av > 3) {
                throw std::runtime_error("dflash2: INK_DSP_AVAR must be in 0..3");
            }
#ifdef INK_NO_FMA
            if (av >= 2) {
                throw std::runtime_error("dflash2: INK_DSP_AVAR=2/3 (FMA) is forbidden in INK_NO_FMA builds");
            }
#endif
            attn_var = static_cast<int>(av);
            attn_var_explicit = true;
        }
        if (const char *ev = std::getenv("INK_DSP_NCH")) {
            NCH = std::max(1, std::min(NCH_MAX, std::atoi(ev)));
        }

        const int64_t raw_mask_id = g.i("tokenizer.ggml.mask_token_id");
        if (raw_mask_id != CANON_MASK_ID || raw_mask_id >= V) {
            throw std::runtime_error("dflash2: unexpected mask_token_id (expected 200056)");
        }
        mask_token_id = static_cast<int32_t>(raw_mask_id);

        // Sliding window pattern: all NL=5 layers must be SWA-2048.
        const auto &swp = g.arr<std::vector<int64_t>>("dflash.attention.sliding_window_pattern");
        if (static_cast<int>(swp.size()) != NL) {
            throw std::runtime_error("dflash2: sliding_window_pattern length mismatch");
        }
        for (int l = 0; l < NL; ++l) {
            if (swp[l] == 0) {
                throw std::runtime_error("dflash2: expected all layers to use sliding_window=2048");
            }
        }

        // Pin target_layers strictly to canonical {5, 23, 41, 48} OR 1-based GGUF {6, 24, 42, 49} (refuse all others).
        const auto &tl_raw = g.arr<std::vector<int64_t>>("dflash.target_layers");
        static constexpr int64_t CANON_TL0[4] = {5, 23, 41, 48};
        static constexpr int64_t CANON_TL1[4] = {6, 24, 42, 49};
        const bool is_tl0 = (tl_raw.size() == 4 &&
                             tl_raw[0] == CANON_TL0[0] && tl_raw[1] == CANON_TL0[1] &&
                             tl_raw[2] == CANON_TL0[2] && tl_raw[3] == CANON_TL0[3]);
        const bool is_tl1 = (tl_raw.size() == 4 &&
                             tl_raw[0] == CANON_TL1[0] && tl_raw[1] == CANON_TL1[1] &&
                             tl_raw[2] == CANON_TL1[2] && tl_raw[3] == CANON_TL1[3]);
        if (!is_tl0 && !is_tl1) {
            throw std::runtime_error("dflash2: dflash.target_layers must be [5,23,41,48] or [6,24,42,49]");
        }
        const int64_t tl[4] = {CANON_TL0[0], CANON_TL0[1], CANON_TL0[2], CANON_TL0[3]};
        if (is_tl1) {
            std::fprintf(stderr,
                         "[dflash2] WARNING: normalizing 1-based GGUF dflash.target_layers "
                         "[6, 24, 42, 49] -> [5, 23, 41, 48] (n_app=%d)\n",
                         h.n_app);
        }

        // Validate all 81 tensors' presence, types, and exact shapes before allocating device memory.
        auto req_tensor = [&](const std::string &name, uint32_t want_type, int64_t ne0, int64_t nrows) -> const Tensor & {
            const Tensor &t = g.at(name);
            if (t.type != want_type) {
                throw std::runtime_error("dflash2: unexpected tensor type for " + name);
            }
            if (t.ne[0] != ne0 || t.rows() != nrows) {
                throw std::runtime_error("dflash2: unexpected tensor shape for " + name);
            }
            return t;
        };
        auto req_conv_base = [&](const std::string &name) {
            const Tensor &t = g.at(name);
            if (t.type != G_F32 || t.ne[0] != E || t.ne[1] != CONV_K || t.ne[2] != 2 ||
                t.nel() != static_cast<int64_t>(2) * CONV_K * E) {
                throw std::runtime_error("dflash2: unexpected conv_base tensor " + name);
            }
        };

        req_tensor("fc.weight", G_Q8_0, 4 * E, E);
        req_tensor("enc.output_norm.weight", G_F32, E, 1);
        req_tensor("output_norm.weight", G_F32, E, 1);

        const Tensor &t_sel_h = g.at("selector_hidden.weight");
        if ((t_sel_h.type != G_Q8_0 && t_sel_h.type != G_F32) || t_sel_h.ne[0] != E || t_sel_h.rows() != R) {
            throw std::runtime_error("dflash2: unexpected selector_hidden.weight type/shape");
        }
        sel_hidden_q8 = (t_sel_h.type == G_Q8_0);

        const Tensor &t_sel_p = g.at("selector_predecessor.weight");
        const Tensor &t_sel_n = g.at("selector_successor.weight");
        if ((t_sel_p.type != G_Q8_0 && t_sel_p.type != G_F32) || t_sel_p.type != t_sel_n.type ||
            t_sel_p.ne[0] != R || t_sel_n.ne[0] != R || t_sel_p.rows() != t_sel_n.rows() ||
            t_sel_p.rows() < V || t_sel_p.rows() > INT_MAX) {
            throw std::runtime_error("dflash2: unexpected selector codebook type/shape");
        }
        sel_cb_q8 = (t_sel_p.type == G_Q8_0);
        sel_vocab = static_cast<int>(t_sel_p.rows());

        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            req_tensor(p + "attn_norm.weight", G_F32, E, 1);
            req_conv_base(p + "attn_conv_base");
            req_tensor(p + "attn_conv_proj.weight", G_Q8_0, E, conv_proj_dim);
            req_tensor(p + "attn_q.weight", G_Q8_0, E, HQ * HD);
            req_tensor(p + "attn_k.weight", G_Q8_0, E, kd);
            req_tensor(p + "attn_v.weight", G_Q8_0, E, kd);
            req_tensor(p + "attn_q_norm.weight", G_F32, HD, 1);
            req_tensor(p + "attn_k_norm.weight", G_F32, HD, 1);
            req_tensor(p + "attn_output.weight", G_Q8_0, HQ * HD, E);
            req_tensor(p + "ffn_norm.weight", G_F32, E, 1);
            req_conv_base(p + "ffn_conv_base");
            req_tensor(p + "ffn_conv_proj.weight", G_Q8_0, E, conv_proj_dim);
            req_tensor(p + "ffn_gate.weight", G_Q8_0, E, F);
            req_tensor(p + "ffn_up.weight", G_Q8_0, E, F);
            req_tensor(p + "ffn_down.weight", G_Q8_0, F, E);
        }

        // ---- 2. Exception-safe device upload, repacking, and workspace allocation -----------------------------
        const size_t mark0 = d.mark();
        for (int j = 0; j < 3; ++j) saved_vis[j] = e.feat_vis[j];
        bool committed = false;
        struct RollbackGuard {
            DFlash2Drafter *self;
            size_t mark0;
            bool &committed;
            ~RollbackGuard() {
                if (!committed) {
                    try { self->d.q.wait(); } catch (...) {}
                    self->e.on_drafter_step = nullptr;
                    self->e.drafter_ring = 0;
                    self->e.feat = nullptr;
                    for (int j = 0; j < 3; ++j) self->e.feat_vis[j] = self->saved_vis[j];
                    self->d.release_to(mark0);
                }
            }
        } guard{this, mark0, committed};

        // Only upload & planarize fc, attn_k, attn_v (for inject() e.mm) plus F32 norms/conv_base.
        // Skip the 7 draft-only Q8_0 projections per layer (repacked into X8 via dspreg) AND skip the 3 selector
        // tensors (uploaded raw below so planarize NEVER mutates their GGUF Q8_0 block layout!).
        static const char *const skip_layer_projs[7] = {
            "attn_conv_proj", "attn_q", "attn_output", "ffn_conv_proj", "ffn_gate", "ffn_up", "ffn_down"
        };
        std::set<std::string> own_names = {
            "selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"
        };
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char *s : skip_layer_projs) own_names.insert(p + s + ".weight");
        }
        auto own = [&](const Tensor &t) { return own_names.count(t.name) != 0; };

        // RAII chunked arena upload for non-skipped tensors (avoids legacy Weights::copy_in raw-malloc/fd leak paths).
        {
            struct Slot {
                const Tensor *t;
                size_t arena;
                size_t off;
            };
            std::vector<Slot> slots;
            std::vector<size_t> arena_sz;
            for (const auto &t : g.tensors) {
                if (own(t)) continue;
                const size_t padded = (static_cast<size_t>(t.bytes) + 255u) & ~static_cast<size_t>(255u);
                if (padded > Weights::ARENA) {
                    throw std::runtime_error("dflash2: tensor larger than arena: " + t.name);
                }
                if (arena_sz.empty() || arena_sz.back() + padded > Weights::ARENA) arena_sz.push_back(0);
                slots.push_back({&t, arena_sz.size() - 1u, arena_sz.back()});
                arena_sz.back() += padded;
            }
            std::vector<uint8_t *> arenas;
            arenas.reserve(arena_sz.size());
            for (size_t sz : arena_sz) arenas.push_back(d.alloc_aligned<uint8_t>(256, sz));
            for (const auto &s : slots) {
                uint8_t *dst = arenas[s.arena] + s.off;
                upload_raw_tensor(d, g, *s.t, dst);
                w.ptr[s.t->name] = dst;
                w.bytes += static_cast<size_t>(s.t->bytes);
            }
        }
        views = planarize(d, g, w, false, own);

        fc = get("fc.weight");
        enc_onorm = get("enc.output_norm.weight");
        onorm = get("output_norm.weight");
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            DL &a = L[l];
            a.attn_norm = get(p + "attn_norm.weight");
            a.attn_conv_base = get(p + "attn_conv_base");
            a.attn_conv_proj = get(p + "attn_conv_proj.weight");
            a.wq = get(p + "attn_q.weight");
            a.wk = get(p + "attn_k.weight");
            a.wv = get(p + "attn_v.weight");
            a.q_norm = get(p + "attn_q_norm.weight");
            a.k_norm = get(p + "attn_k_norm.weight");
            a.wo = get(p + "attn_output.weight");
            a.ffn_norm = get(p + "ffn_norm.weight");
            a.ffn_conv_base = get(p + "ffn_conv_base");
            a.ffn_conv_proj = get(p + "ffn_conv_proj.weight");
            a.gate = get(p + "ffn_gate.weight");
            a.up = get(p + "ffn_up.weight");
            a.down = get(p + "ffn_down.weight");
        }

        // Upload selector weights (Win #38: repack Q8_0 selector_hidden directly into dspreg, 0 extra VRAM;
        // fallback / codebooks stay in raw GGUF layout via RAII chunked <= 32 MiB transfers, 0 leaks on throw).
        if (df2_fast_on && sel_hidden_q8) {
            std::vector<uint8_t> raw(t_sel_h.bytes);
            g.read_at(raw.data(), t_sel_h.bytes, g.data_off + t_sel_h.off);
            const size_t nb = dspreg::repack_q8_bytes(R, E);
            std::vector<uint8_t> rp(nb);
            dspreg::repack_from_gguf_q8(raw.data(), raw.size(), rp.data(), rp.size(), R, E);
            sel_hidden_rp = d.alloc_aligned<uint8_t>(dspreg::ALIGN_W, rp.size());
            d.q.memcpy(sel_hidden_rp, rp.data(), rp.size()).wait_and_throw();
            sel_hidden_rp_bytes = verified_bytes(sel_hidden_rp, rp.size(), "selector_hidden_rp");
        } else {
            sel_hidden_p = d.alloc_aligned<uint8_t>(64, t_sel_h.bytes);
            upload_raw_tensor(d, g, t_sel_h, sel_hidden_p);
            sel_hidden_bytes = verified_bytes(sel_hidden_p, t_sel_h.bytes, "selector_hidden");
        }

        sel_prev_p = d.alloc_aligned<uint8_t>(64, t_sel_p.bytes);
        upload_raw_tensor(d, g, t_sel_p, sel_prev_p);
        sel_prev_bytes = verified_bytes(sel_prev_p, t_sel_p.bytes, "selector_predecessor");

        sel_next_p = d.alloc_aligned<uint8_t>(64, t_sel_n.bytes);
        upload_raw_tensor(d, g, t_sel_n, sel_next_p);
        sel_next_bytes = verified_bytes(sel_next_p, t_sel_n.bytes, "selector_successor");

        // Repack all 5 x 9 = 45 projections into dspreg Q8_0 (544 B/tile) or Win #41 df2q4 Q4_0 (288 B/tile, 0 spills).
        size_t x8_tot = 0;
        for (int l = 0; l < NL; ++l) {
            const W *ws[NPROJ] = {
                &L[l].attn_conv_proj, &L[l].wq, &L[l].wk, &L[l].wv, &L[l].wo,
                &L[l].ffn_conv_proj,  &L[l].gate, &L[l].up, &L[l].down
            };
            for (int m = 0; m < NPROJ; ++m) {
                const Tensor &t = *ws[m]->t;
                const int N = static_cast<int>(t.rows());
                const int K = static_cast<int>(t.ne[0]);
                const int ks = choose_ks(N, K);
                const bool want_q4 = (df2_q4_mode == 2) || (df2_q4_mode == 1 && m >= 6);
                std::vector<uint8_t> raw(t.bytes);
                g.read_at(raw.data(), t.bytes, g.data_off + t.off);
                if (want_q4) {
                    const size_t nb = df2q4::repack_q4_bytes(N, K);
                    std::vector<uint8_t> rp(nb);
                    df2q4::repack_q4_from_gguf_q8(raw.data(), raw.size(), rp.data(), rp.size(), N, K,
                                                  df2q4::Q4Rule::LS_MSE);
                    X8[l][m] = d.alloc_aligned<uint8_t>(df2q4::ALIGN_W, rp.size());
                    d.q.memcpy(X8[l][m], rp.data(), rp.size()).wait_and_throw();
                    x8_bytes[l][m] = verified_bytes(X8[l][m], rp.size(), "X4");
                    x_is_q4[l][m] = true;
                    x8_tot += rp.size();
                } else {
                    const size_t nb = dspreg::repack_q8_bytes(N, K);
                    std::vector<uint8_t> rp(nb);
                    dspreg::repack_from_gguf_q8(raw.data(), raw.size(), rp.data(), rp.size(), N, K);
                    X8[l][m] = d.alloc_aligned<uint8_t>(dspreg::ALIGN_W, rp.size());
                    d.q.memcpy(X8[l][m], rp.data(), rp.size()).wait_and_throw();
                    x8_bytes[l][m] = verified_bytes(X8[l][m], rp.size(), "X8");
                    x_is_q4[l][m] = false;
                    x8_tot += rp.size();
                }
                x8_ks[l][m] = ks;
                x8_N[l][m] = N;
                x8_K[l][m] = K;
            }
        }

        // Allocate 5 x 4096-slot 16-byte-aligned FP16 SWA KV rings (80 MiB total).
        const size_t ring_elems = static_cast<size_t>(RING) * static_cast<size_t>(kd);
        for (int l = 0; l < NL; ++l) {
            kmask[l] = RING - 1;
            Kc[l] = d.alloc_aligned<sycl::half>(16, ring_elems);
            Vc[l] = d.alloc_aligned<sycl::half>(16, ring_elems);
            d.q.memset(Kc[l], 0, ring_elems * sizeof(sycl::half)).wait_and_throw();
            d.q.memset(Vc[l], 0, ring_elems * sizeof(sycl::half)).wait_and_throw();
        }

        // Optional 48K vocab shortlist (matches dspark.hpp INK_DSP_VOCAB semantics).
        build_vocab_shortlist();

        // Precompute tok_norm-normalized mask_vec once on device.
        mask_vec = d.alloc<float>(E);
        anchor_dev = d.alloc<int32_t>(1);
        if (e.m.tok_embd.p) {
            d.q.memcpy(anchor_dev, &mask_token_id, sizeof(int32_t)).wait_and_throw();
            ops::get_rows(d.q, *e.m.tok_embd.t, e.m.tok_embd.p, anchor_dev, mask_vec, 1).wait_and_throw();
        } else {
            e.embed(&mask_token_id, 1, mask_vec);
            d.q.wait_and_throw();
        }
        ops::rms_norm(d.q, mask_vec, mask_vec, e.f32(e.m.tok_norm), E, 1, h.eps).wait_and_throw();

        // Target feature capture + injection scratch.
        e.feat = d.alloc<float>(static_cast<size_t>(4) * static_cast<size_t>(T) * static_cast<size_t>(E));
        inj = std::getenv("INK_DSP_INJ") ? std::max(1, std::atoi(std::getenv("INK_DSP_INJ"))) : 128;
        inj = std::min(inj, std::min(T, RING));
        fcat = d.alloc_aligned<float>(16, static_cast<size_t>(inj) * static_cast<size_t>(4) * static_cast<size_t>(E));
        inp_g = d.alloc_aligned<float>(16, static_cast<size_t>(inj) * static_cast<size_t>(E));
        kc = d.alloc<float>(static_cast<size_t>(inj) * static_cast<size_t>(kd));
        vc = d.alloc<float>(static_cast<size_t>(inj) * static_cast<size_t>(kd));
        if (df2_inj_batch_on) {
            const size_t kv5_need =
                static_cast<size_t>(NL) * static_cast<size_t>(df2ib::M_BATCH_MAX) * static_cast<size_t>(kd);
            kc5 = d.alloc_aligned<float>(16, kv5_need);
            vc5 = d.alloc_aligned<float>(16, kv5_need);
        }

        // 8-slot forward activations (16-byte aligned FP16 buffers for dspreg).
        x = d.alloc<float>(static_cast<size_t>(B) * E);
        hh = d.alloc<float>(static_cast<size_t>(B) * E);
        hh2 = d.alloc<float>(static_cast<size_t>(B) * E);
        conv_dyn = d.alloc<float>(static_cast<size_t>(B) * conv_proj_dim);
        q = d.alloc<float>(static_cast<size_t>(B) * HQ * HD);
        k = d.alloc<float>(static_cast<size_t>(B) * kd);
        v = d.alloc<float>(static_cast<size_t>(B) * kd);
        ao = d.alloc<float>(static_cast<size_t>(B) * E);
        if (!df2_fast_on) {
            gt = d.alloc<float>(static_cast<size_t>(B) * F);
            upb = d.alloc<float>(static_cast<size_t>(B) * F);
        }
        y = d.alloc<float>(static_cast<size_t>(B) * E);
        yl = d.alloc_aligned<float>(16, static_cast<size_t>(B) * xlane_floats(E));

        xh16 = d.alloc_aligned<sycl::half>(dspreg::ALIGN_X, static_cast<size_t>(B) * E);
        ah = d.alloc_aligned<sycl::half>(dspreg::ALIGN_X, static_cast<size_t>(B) * HQ * HD);
        gh = d.alloc_aligned<sycl::half>(dspreg::ALIGN_X, static_cast<size_t>(B) * F);

        pO = d.alloc<float>(static_cast<size_t>(HKV) * NR * NCH * HD);
        pM = d.alloc<float>(static_cast<size_t>(HKV) * NR * NCH);
        pL = d.alloc<float>(static_cast<size_t>(HKV) * NR * NCH);

        base = d.alloc<float>(static_cast<size_t>(B - 1) * static_cast<size_t>(Vh));

        // Selector scratch and outputs (Win #38 dspreg selector_gate writes 8 slots -> B * R floats).
        const size_t sc_elems = dflash2::TopKPlan::scratch_elems_for(B - 1);
        const size_t sel_gate_cap =
            (df2_fast_on && sel_hidden_q8) ? (static_cast<size_t>(B) * R) : (static_cast<size_t>(B - 1) * R);
        topk_sv = d.alloc<float>(sc_elems);
        topk_si = d.alloc<int32_t>(sc_elems);
        cand_ids = d.alloc<int32_t>(static_cast<size_t>(B - 1) * TOP_K);
        unary = d.alloc<float>(static_cast<size_t>(B - 1) * TOP_K);
        sel_gate = d.alloc<float>(sel_gate_cap);
        sel_scores = d.alloc<float>(static_cast<size_t>(B - 1) * TOP_K * TOP_K);

        // Verify device USM ownership & capacities for every plan input.
        for (int l = 0; l < NL; ++l) {
            const size_t cb_need = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
            (void)verified_elems(f32(L[l].attn_conv_base), cb_need, "attn_conv_base");
            (void)verified_elems(f32(L[l].ffn_conv_base), cb_need, "ffn_conv_base");
            (void)verified_elems(f32(L[l].k_norm), static_cast<size_t>(HD), "k_norm");
            ring_elems_v = verified_elems(Kc[l], ring_elems, "Kc");
            (void)verified_elems(Vc[l], ring_elems, "Vc");
        }
        if (df2_inj_batch_on) {
            const size_t kv5_need =
                static_cast<size_t>(NL) * static_cast<size_t>(df2ib::M_BATCH_MAX) * static_cast<size_t>(kd);
            kc5_elems = verified_elems(kc5, kv5_need, "kc5");
            vc5_elems = verified_elems(vc5, kv5_need, "vc5");
        }
        x_elems = verified_elems(x, static_cast<size_t>(B) * E, "x");
        hh_elems = verified_elems(hh, static_cast<size_t>(B) * E, "hh");
        hh2_elems = verified_elems(hh2, static_cast<size_t>(B) * E, "hh2");
        conv_dyn_elems = verified_elems(conv_dyn, static_cast<size_t>(B) * conv_proj_dim, "conv_dyn");
        q_elems = verified_elems(q, static_cast<size_t>(B) * HQ * HD, "q");
        k_elems = verified_elems(k, static_cast<size_t>(B) * kd, "k");
        v_elems = verified_elems(v, static_cast<size_t>(B) * kd, "v");
        ao_elems = verified_elems(ao, static_cast<size_t>(B) * E, "ao");
        if (!df2_fast_on) {
            gt_elems = verified_elems(gt, static_cast<size_t>(B) * F, "gt");
            upb_elems = verified_elems(upb, static_cast<size_t>(B) * F, "upb");
        }
        y_elems = verified_elems(y, static_cast<size_t>(B) * E, "y");
        yl_elems = verified_elems(yl, static_cast<size_t>(B) * xlane_floats(E), "yl");
        xh16_elems = verified_elems(xh16, static_cast<size_t>(B) * E, "xh16");
        ah_elems = verified_elems(ah, static_cast<size_t>(B) * HQ * HD, "ah");
        gh_elems = verified_elems(gh, static_cast<size_t>(B) * F, "gh");
        pO_elems = verified_elems(pO, static_cast<size_t>(HKV) * NR * NCH * HD, "pO");
        pM_elems = verified_elems(pM, static_cast<size_t>(HKV) * NR * NCH, "pM");
        pL_elems = verified_elems(pL, static_cast<size_t>(HKV) * NR * NCH, "pL");
        base_elems = verified_elems(base, static_cast<size_t>(B - 1) * static_cast<size_t>(Vh), "base");
        topk_sv_elems = verified_elems(topk_sv, sc_elems, "topk_sv");
        topk_si_elems = verified_elems(topk_si, sc_elems, "topk_si");
        cand_ids_elems = verified_elems(cand_ids, static_cast<size_t>(B - 1) * TOP_K, "cand_ids");
        unary_elems = verified_elems(unary, static_cast<size_t>(B - 1) * TOP_K, "unary");
        sel_gate_elems = verified_elems(sel_gate, sel_gate_cap, "sel_gate");
        sel_scores_elems = verified_elems(sel_scores, static_cast<size_t>(B - 1) * TOP_K * TOP_K, "sel_scores");

        // Record every live Device allocation created by this drafter for leak-free destruction.
        for (size_t i = mark0; i < d.owned.size(); ++i) owned_ptrs.push_back(d.owned[i]);

        // Clear any load-time profiler entries (e.g. mask_vec embed) before hooking the engine.
        e.prof.rows.clear();
        e.prof.ev.clear();
        e.prof.busy_ms = e.prof.span_ms = 0;
        e.prof.steps = 0;

        // Wire target Engine hooks last (atomic commit).
        for (int j = 0; j < 3; ++j) e.feat_vis[j] = static_cast<int>(tl[j]);
        e.drafter_ring = RING;
        e.on_drafter_step = [this](int pos0, int n) { on_engine_step(pos0, n); };
        e.on_drafter_accept = [this](int n_acc) { on_engine_accept(n_acc); };
        e.on_drafter_reset = [this]() { clear_pending_inject(); };
        committed = true;

        std::fprintf(stderr,
                     "[dflash2] loaded %d layers (E=%d F=%d HQ=%d HKV=%d B=%d WIN=%d RING=%d R=%d K=%d; "
                     "repacked %.0f MB dspreg, vocab=%d%s, softcap=%.1f mode=%d, df2_fast=%d, "
                     "df2_q4=%d, df2_lm_q4=%d, df2_attn_xmx=%d, df2_conv_fuse=%d, df2_inj_batch=%d, "
                     "df2_qkv_fuse=%d, df2_inj_acc=%d, df2_ps0=%d, df2_s1c=%d)\n",
                     NL, E, F, HQ, HKV, B, WIN, RING, R, TOP_K,
                     x8_tot / 1e6, Vs, hmap ? (hsub_q4 ? " shortlist-q4" : " shortlist") : " full",
                     softcap_val, static_cast<int>(softcap_mode), df2_fast_on ? 1 : 0,
                     df2_q4_mode, hsub_q4 ? 1 : 0, df2_attn_xmx_on ? 1 : 0,
                     df2_conv_fuse_on ? 1 : 0, df2_inj_batch_on ? 1 : 0, df2_qkv_fuse_on ? 1 : 0,
                     df2_inj_accepted_on ? 1 : 0, df2_packed_side0_on ? 1 : 0, df2_attn_short1c_on ? 1 : 0);
    }

    ~DFlash2Drafter() {
        try { d.q.wait(); } catch (...) {}
        e.on_drafter_step = nullptr;
        e.on_drafter_accept = nullptr;
        e.on_drafter_reset = nullptr;
        e.drafter_ring = 0;
        e.feat = nullptr;
        for (int j = 0; j < 3; ++j) e.feat_vis[j] = saved_vis[j];
        for (auto it = owned_ptrs.rbegin(); it != owned_ptrs.rend(); ++it) {
            if (std::find(d.owned.begin(), d.owned.end(), *it) != d.owned.end()) {
                d.release(*it);
            }
        }
    }

    void build_vocab_shortlist() {
        const char *vf = std::getenv("INK_DSP_VOCAB");
        if (vf && std::strcmp(vf, "0") == 0) {
            return; // Full valid_vocab_size (Vs = V = 200058, hmap = nullptr, 0 extra VRAM)
        }
        std::set<int32_t> ids;
        if (vf && std::strcmp(vf, "1") != 0) {
            const int K_lim = std::getenv("INK_DSP_VOCAB_K") ? std::atoi(std::getenv("INK_DSP_VOCAB_K")) : V;
            if (K_lim < 1) throw std::runtime_error("dflash2: INK_DSP_VOCAB_K must be positive");
            std::ifstream f(vf);
            if (!f) throw std::runtime_error(std::string("dflash2: cannot read INK_DSP_VOCAB file ") + vf);
            std::string line;
            while (static_cast<int>(ids.size()) < K_lim && std::getline(f, line)) {
                char *end = nullptr;
                const long v = std::strtol(line.c_str(), &end, 10);
                if (end != line.c_str() && v >= 0 && v < V) ids.insert(static_cast<int32_t>(v));
            }
        } else {
            if (DSP_VOCAB_BITS < V) {
                if (vf) throw std::runtime_error("dflash2: built-in token list is smaller than target vocab");
                std::fprintf(stderr, "[dflash2] built-in token list smaller than vocab (%d < %d); using full vocab\n",
                             DSP_VOCAB_BITS, V);
                return;
            }
            for (int v = 0; v < V; ++v) {
                if ((dsp_vocab_bits[v >> 5] >> (v & 31)) & 1u) ids.insert(v);
            }
        }
        const size_t nl = ids.size();
        for (const int32_t v : extra_ids) {
            if (v >= 0 && v < V) ids.insert(v);
        }
        head_nx = ids.size() - nl;
        for (int v = 199990; v < V; ++v) ids.insert(v);
        if (ids.empty()) {
            throw std::runtime_error("dflash2: vocab shortlist is empty");
        }
        std::vector<int32_t> hs(ids.begin(), ids.end());
        Vs = static_cast<int>(hs.size());
        Vh = ((Vs + 63) / 64) * 64;
        hs.resize(static_cast<size_t>(Vh), hs.back());

        hmap = d.alloc<int32_t>(Vh);
        d.put(hmap, hs.data(), hs.size());
        hmap_elems = verified_elems(hmap, static_cast<size_t>(Vh), "hmap");

        const WView ov = e.m.output.view();
        if (!ov.t || !ov.p || ov.t->n_dims != 2 || ov.t->ne[0] != E || ov.t->rows() != Vp) {
            throw std::runtime_error("dflash2: target output.weight incompatible for shortlist");
        }
        const size_t want_rb = expected_row_stride(ov);
        if (want_rb == 0 || ov.rb != want_rb) {
            throw std::runtime_error("dflash2: target output.weight stride mismatch for shortlist");
        }
        size_t ov_bytes = 0;
        if (!dflash2::detail::mul_ok(static_cast<size_t>(ov.t->rows()), ov.rb, ov_bytes)) {
            throw std::runtime_error("dflash2: target output.weight byte size overflow");
        }
        (void)verified_bytes(ov.p, ov_bytes, "target.output");
        size_t hsub_bytes = 0;
        if (!dflash2::detail::mul_ok(static_cast<size_t>(Vh), ov.rb, hsub_bytes)) {
            throw std::runtime_error("dflash2: shortlist output byte size overflow");
        }
        const bool use_lm_q4 = df2_lm_q4_on && ov.t->type == G_Q6_K && (ov.kind == K_Q6_KP || ov.kind == K_RAW) &&
                               (Vh % df2q4::TILE_ROWS) == 0 && (E % (df2q4::TILE_K * 8)) == 0 && (E % 256) == 0;

        auto gather_to_dev = [&](uint8_t *dst_dev) {
            hsub_word_copy = (ov.rb % 4) == 0 && dflash2::detail::aligned_ok(ov.p, 4) &&
                             dflash2::detail::aligned_ok(dst_dev, 4);
            if (hsub_word_copy) {
                const size_t rw = ov.rb / 4;
                const size_t total = static_cast<size_t>(Vh) * rw;
                const size_t nwg = (total + df2_detail::GatherRowsK<true>::WG - 1u) / df2_detail::GatherRowsK<true>::WG;
                d.q.submit([&](sycl::handler &hd) {
                    hd.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::GatherRowsK<true>::WG),
                                          sycl::range<1>(df2_detail::GatherRowsK<true>::WG)),
                        df2_detail::GatherRowsK<true>{ov.p, dst_dev, hmap, static_cast<size_t>(Vh), rw});
                }).wait_and_throw();
            } else {
                const size_t total = static_cast<size_t>(Vh) * ov.rb;
                const size_t nwg = (total + df2_detail::GatherRowsK<false>::WG - 1u) / df2_detail::GatherRowsK<false>::WG;
                d.q.submit([&](sycl::handler &hd) {
                    hd.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::GatherRowsK<false>::WG),
                                          sycl::range<1>(df2_detail::GatherRowsK<false>::WG)),
                        df2_detail::GatherRowsK<false>{ov.p, dst_dev, hmap, static_cast<size_t>(Vh), ov.rb});
                }).wait_and_throw();
            }
        };

        if (use_lm_q4) {
            // Win #41: gather Q6 shortlist temporarily, copy D2H, immediately free 91 MB temp VRAM, then upload 62 MB Q4_0!
            uint8_t *hsub_tmp = d.alloc_aligned<uint8_t>(16, hsub_bytes);
            struct TmpRelease {
                Device &dev;
                uint8_t *&ptr;
                ~TmpRelease() {
                    if (ptr) {
                        try { dev.q.wait(); } catch (...) {}
                        dev.release(ptr);
                        ptr = nullptr;
                    }
                }
            } tmp_guard{d, hsub_tmp};
            (void)verified_bytes(hsub_tmp, hsub_bytes, "hsub_tmp");
            gather_to_dev(hsub_tmp);
            std::vector<uint8_t> h_sub(hsub_bytes);
            d.q.memcpy(h_sub.data(), hsub_tmp, hsub_bytes).wait_and_throw();
            d.check_async();
            d.release(hsub_tmp);
            hsub_tmp = nullptr;

            const size_t q4_bytes = df2q4::repack_q4_bytes(Vh, E);
            std::vector<uint8_t> h_q4(q4_bytes);
            df2q4::repack_q4_from_q6_rows(h_sub.data(), h_sub.size(), ov.rb, Vh, /*planar=*/(ov.kind == K_Q6_KP),
                                          nullptr, Vs, Vh, E, h_q4.data(), h_q4.size(), df2q4::Q4Rule::LS_MSE);
            hsub_q4 = d.alloc_aligned<uint8_t>(df2q4::ALIGN_W, q4_bytes);
            d.q.memcpy(hsub_q4, h_q4.data(), q4_bytes).wait_and_throw();
            hsub_q4_bytes = verified_bytes(hsub_q4, q4_bytes, "hsub_q4");

            std::fprintf(stderr,
                         "[dflash2] head over %d tokens (%d cols; list %s, %zu from prompt): "
                         "%.1f MB dspreg_q4 (saved %.1f MB vs %.1f MB Q6)\n",
                         Vs, Vh, (vf && std::strcmp(vf, "1") != 0) ? vf : "built-in", head_nx,
                         static_cast<double>(q4_bytes) / 1e6,
                         static_cast<double>(hsub_bytes - q4_bytes) / 1e6,
                         static_cast<double>(hsub_bytes) / 1e6);
        } else {
            hsub = d.alloc_aligned<uint8_t>(16, hsub_bytes);
            (void)verified_bytes(hsub, hsub_bytes, "hsub");
            gather_to_dev(hsub);
            hsub_t = *ov.t;
            hsub_t.name = "output.weight.df2_subset";
            hsub_t.ne = {ov.t->ne[0], static_cast<int64_t>(Vh), 1, 1};
            hsub_t.bytes = static_cast<uint64_t>(Vh) * static_cast<uint64_t>(ov.rb);
            hv = WView{&hsub_t, hsub, ov.rb, ov.kind};

            std::fprintf(stderr, "[dflash2] head over %d tokens (%d cols; list %s, %zu from prompt): %.0f MB output rows\n",
                         Vs, Vh, (vf && std::strcmp(vf, "1") != 0) ? vf : "built-in", head_nx,
                         static_cast<double>(Vh) * static_cast<double>(ov.rb) / 1e6);
        }
    }

    // Win #61C-1: Commit deferred check-step injection strictly for the accepted prefix.
    void clear_pending_inject() noexcept {
        if (pending_inj.active) {
            pending_inj = {};
            has_injected = false;
        }
    }

    void on_engine_accept(int n_acc) {
        if (!pending_inj.active) return;
        const PendingInj pi = pending_inj;
        if (n_acc < 1 || n_acc > pi.orig_n) {
            throw std::runtime_error("dflash2: accept count out of pending range");
        }
        try {
            inject_accepted(pi.pos0, pi.orig_n, n_acc);
            pending_inj = {};
        } catch (...) {
            pending_inj = {};
            has_injected = false;
            throw;
        }
    }

    void on_accept(int a) {
        if (!pending_inj.active) return;
        const PendingInj pi = pending_inj;
        if (a < 0 || a >= pi.orig_n) {
            throw std::runtime_error("dflash2: on_accept count out of pending range");
        }
        on_engine_accept(a + 1);
    }

    void reset() {
        pending_inj = {};
        const size_t nbytes = sizeof(sycl::half) * static_cast<size_t>(RING) * static_cast<size_t>(kd);
        for (int l = 0; l < NL; ++l) {
            d.q.memset(Kc[l], 0, nbytes);
            d.q.memset(Vc[l], 0, nbytes);
        }
        d.q.wait_and_throw();
        has_injected = false;
        probs.clear();
    }

    void mm_reg(int l, int m, const sycl::half *xh, size_t x_elems, float *yout, size_t y_elems, const char *label) {
        const int ks = x8_ks[l][m];
        if (x_is_q4[l][m]) {
            df2q4::GemmPlanInput gi{};
            gi.N = x8_N[l][m];
            gi.K = x8_K[l][m];
            gi.KS = ks;
            gi.W = X8[l][m];
            gi.w_bytes = x8_bytes[l][m];
            gi.X = reinterpret_cast<const uint16_t *>(xh);
            gi.x_elems = x_elems;
            gi.Y_f32 = yout;
            gi.y_elems = y_elems;
            const df2q4::GemmPlan plan = df2q4::GemmPlan::make(gi);
            if (ks == 2) e.pr(label, df2q4::launch_gemm_ks<2, false>(d.q, plan));
            else e.pr(label, df2q4::launch_gemm_ks<8, false>(d.q, plan));
            return;
        }
        const dspreg::Plan plan = dspreg::Plan::make(
            dspreg::make_plan_input(x8_N[l][m], x8_K[l][m], ks, X8[l][m], x8_bytes[l][m], xh, x_elems, yout, y_elems));
        if (ks == 2) e.pr(label, dspreg::launch_ks<2>(d.q, plan));
        else e.pr(label, dspreg::launch_ks<8>(d.q, plan));
    }

    // Shared builder for Win #60C-2 / #62C-3 side-1 conv + residual spec.
    bool build_conv1_resid_spec(int l, int m, const sycl::half *xh, size_t x_elems, const W &base_w,
                                float *x_res, size_t x_res_elems, w60c::Conv1ResidSpec &sp) const {
        if (!df2_conv1_fuse_on || e.dump.on() ||
            B != 8 || E != w60c::NORM_E_CANON || x8_N[l][m] != E || x8_ks[l][m] != 8 ||
            CONV_K != 2 || (x8_K[l][m] % 256) != 0)
            return false;
        sp = {};
        sp.N = x8_N[l][m];
        sp.K = x8_K[l][m];
        sp.conv_K = CONV_K;
        sp.conv_G = CONV_G;
        sp.side = 1;
        sp.W = X8[l][m];
        sp.w_bytes = x8_bytes[l][m];
        sp.X = reinterpret_cast<const uint16_t *>(xh);
        sp.x_elems = x_elems;
        sp.conv_dyn = conv_dyn;
        sp.conv_dyn_elems = conv_dyn_elems;
        sp.conv_base = f32(base_w);
        sp.conv_base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
        sp.x_res = x_res;
        sp.x_res_elems = x_res_elems;
        return true;
    }

    // Win #60C-2: Fused df2_o/df2_down + side-1 conv + residual (canonical B=8, N=E=2304, KS=8, CONV_K=2).
    bool try_mm_conv1_resid(int l, int m, const sycl::half *xh, size_t x_elems, const W &base_w,
                            float *x_res, size_t x_res_elems, const char *label) {
        w60c::Conv1ResidSpec sp{};
        if (!build_conv1_resid_spec(l, m, xh, x_elems, base_w, x_res, x_res_elems, sp))
            return false;
        if (x_is_q4[l][m]) {
            std::optional<w60c::DspQ4Conv1ResidPlan> plan;
            try { plan.emplace(w60c::DspQ4Conv1ResidPlan::make(sp)); }
            catch (const std::invalid_argument &) { return false; }
            const size_t global_wi = static_cast<size_t>(plan->ntiles()) * static_cast<size_t>(df2q4::WG_ITEMS);
            e.pr(label, d.q.submit([&](sycl::handler &hd) {
                sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, hd);
                hd.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
                    w60c::DspQ4Conv1ResidK<2>{plan->W(), plan->X(), plan->conv_dyn(), plan->conv_base(), plan->x_res(),
                                              plan->N(), plan->K(), plan->KB(), plan->kbs(),
                                              plan->conv_K(), plan->conv_G(), plan->n_groups(), red});
            }));
            return true;
        }
        std::optional<w60c::DspQ8Conv1ResidPlan> plan;
        try { plan.emplace(w60c::DspQ8Conv1ResidPlan::make(sp)); }
        catch (const std::invalid_argument &) { return false; }
        const size_t global_wi = static_cast<size_t>(plan->ntiles()) * static_cast<size_t>(dspreg::WG_ITEMS);
        e.pr(label, d.q.submit([&](sycl::handler &hd) {
            sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, hd);
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(dspreg::WG_ITEMS)),
                w60c::DspQ8Conv1ResidK<2>{plan->W(), plan->X(), plan->conv_dyn(), plan->conv_base(), plan->x_res(),
                                          plan->N(), plan->K(), plan->KB(), plan->kbs(),
                                          plan->conv_K(), plan->conv_G(), plan->n_groups(), red});
        }));
        return true;
    }

    void norm_both(const float *xin, const W &wn, float *of32, sycl::half *oh16) {
        const float *w_ = f32(wn);
        const int E_ = E;
        const float ep = eps;
        if (df2_norm_reg_on && E_ == w60c::NORM_E_CANON && B >= 1 && B <= 16 && w_ != nullptr) {
            const size_t be = static_cast<size_t>(B) * static_cast<size_t>(E_);
            std::optional<w60c::NormBothRegPlan> nplan;
            try {
                w60c::NormBothRegSpec sp{};
                sp.x = xin; sp.x_elems = be;
                sp.wn = w_; sp.wn_elems = static_cast<size_t>(E_);
                sp.out_f32 = of32; sp.out_f32_elems = be;
                sp.out_h16 = oh16; sp.out_h16_elems = be;
                sp.B = B; sp.E = E_; sp.eps = ep;
                nplan.emplace(w60c::NormBothRegPlan::make(sp));
            } catch (const std::invalid_argument &) {
                nplan.reset();
            }
            if (nplan.has_value()) {
                e.pr("df2_norm", w60c::launch_norm_both_reg(d.q, *nplan));
                return;
            }
        }
        e.pr("df2_norm", d.q.submit([&](sycl::handler &hd) {
            sycl::local_accessor<float, 1> slm(df2_detail::NormBothK::WG / SG, hd);
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(B) * df2_detail::NormBothK::WG),
                                  sycl::range<1>(df2_detail::NormBothK::WG)),
                df2_detail::NormBothK{xin, w_, of32, oh16, E_, ep, slm});
        }));
    }

    void add_inplace(float *a, const float *b, size_t n) {
        const size_t nwg = (n + df2_detail::AddInplaceK::WG - 1u) / df2_detail::AddInplaceK::WG;
        e.pr("df2_add", d.q.submit([&](sycl::handler &hd) {
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::AddInplaceK::WG),
                                  sycl::range<1>(df2_detail::AddInplaceK::WG)),
                df2_detail::AddInplaceK{a, b, n});
        }));
    }

    void silu_mul_h16(const float *gt_, const float *up_, sycl::half *gh_, size_t n) {
        const size_t nwg = (n + df2_detail::SiluMulH16K::WG - 1u) / df2_detail::SiluMulH16K::WG;
        e.pr("df2_silu", d.q.submit([&](sycl::handler &hd) {
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::SiluMulH16K::WG),
                                  sycl::range<1>(df2_detail::SiluMulH16K::WG)),
                df2_detail::SiluMulH16K{gt_, up_, gh_, n});
        }));
    }

    void run_conv(const float *hidden, size_t hidden_elems, const W &base_w, int side,
                  float *out, size_t out_elems, sycl::half *out_h16_sycl, size_t out_h16_elems, const char *label) {
        dflash2::ConvPlanInput ci{};
        ci.block_size = B;
        ci.hidden_size = E;
        ci.kernel_size = CONV_K;
        ci.group_size = CONV_G;
        ci.side = side;
        ci.hidden = hidden;
        ci.hidden_elems = hidden_elems;
        ci.dynamic = conv_dyn;
        ci.dynamic_elems = conv_dyn_elems;
        ci.base = f32(base_w);
        ci.base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
        ci.out = out;
        ci.out_elems = out_elems;
        ci.out_h16 = out_h16_sycl ? reinterpret_cast<uint16_t *>(out_h16_sycl) : nullptr;
        ci.out_h16_elems = out_h16_sycl ? out_h16_elems : 0;
        const dflash2::ConvPlan plan = dflash2::ConvPlan::make(ci);
        e.pr(label, dflash2::launch_conv(d.q, plan));
    }

    // Win #57B: Side-0 FP16-only conv (eliminates dead FP32 hh2 store, 0-ULP identical to run_conv side=0).
    void run_conv_side0_h16(const float *hidden, size_t hidden_elems, const W &base_w,
                            sycl::half *out_h16_sycl, size_t out_h16_elems, const char *label) {
        df2cf::ConvSide0H16Input ci{};
        ci.block_size = B;
        ci.hidden_size = E;
        ci.kernel_size = CONV_K;
        ci.group_size = CONV_G;
        ci.side = 0;
        ci.hidden = hidden;
        ci.hidden_elems = hidden_elems;
        ci.dynamic = conv_dyn;
        ci.dynamic_elems = conv_dyn_elems;
        ci.base = f32(base_w);
        ci.base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
        ci.out_h16 = out_h16_sycl ? reinterpret_cast<uint16_t *>(out_h16_sycl) : nullptr;
        ci.out_h16_elems = out_h16_sycl ? out_h16_elems : 0;
        const df2cf::ConvSide0H16Plan plan = df2cf::ConvSide0H16Plan::make(ci);
        e.pr(label, df2cf::launch_conv_side0_h16(d.q, plan));
    }

    // Win #57B: Side-1 conv + residual epilogue (fuses AddInplaceK into x, 0-ULP identical to run_conv + add_inplace).
    void run_conv_side1_add(const float *hidden, size_t hidden_elems, const W &base_w,
                            float *x_res, size_t x_res_elems, const char *label) {
        df2cf::ConvSide1AddInput ci{};
        ci.block_size = B;
        ci.hidden_size = E;
        ci.kernel_size = CONV_K;
        ci.group_size = CONV_G;
        ci.side = 1;
        ci.hidden = hidden;
        ci.hidden_elems = hidden_elems;
        ci.dynamic = conv_dyn;
        ci.dynamic_elems = conv_dyn_elems;
        ci.base = f32(base_w);
        ci.base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
        ci.x_res = x_res;
        ci.x_res_elems = x_res_elems;
        const df2cf::ConvSide1AddPlan plan = df2cf::ConvSide1AddPlan::make(ci);
        e.pr(label, df2cf::launch_conv_side1_add(d.q, plan));
    }

    // Win #57C eligibility predicate mirroring Engine::mm (engine.hpp:4026-4080) so INK_DF2_INJ_BATCH=1 vs 0 is 0-ULP.
    bool mm_would_use_df2inj(const W &wt, int nc, size_t &w_cap_out) const {
        if (!e.df2_inj_gemv_on || !wt.t || !wt.p) return false;
        if (Engine::is_xe(wt.kind)) return false;
        if (wt.t->type != G_Q8_0 || wt.kind != K_Q8_0P) return false;
        const int cols = static_cast<int>(wt.t->ne[0]);
        const int rows = static_cast<int>(wt.t->rows());
        if (cols != E || rows != kd || cols <= 0 || (cols % 32) != 0 || rows <= 0) return false;
        if (nc < df2ib::M_BATCH_MIN || nc > df2ib::M_BATCH_MAX) return false;
        DTune dt{};
        if (e.dense_tiles(wt, nc, dt)) return false;
        if (e.mm_multi > 0 && nc <= 8 && rows >= e.mm_multi_minrows && multi_ok(wt.view())) return false;
        const size_t w_cap = wt.w_bytes ? wt.w_bytes : e.owned_rem_of(wt.p);
        if (w_cap == 0) return false;
        w_cap_out = w_cap;
        return true;
    }

    // Shared builder for FC df2inj::Spec (used by both can_defer_inject and inject_accepted).
    df2inj::Spec make_fc_df2inj_spec(int nc) const noexcept {
        df2inj::Spec sp{};
        const int fc_cols = static_cast<int>(fc.t->ne[0]);
        const int fc_rows = static_cast<int>(fc.t->rows());
        sp.W = fc.p;
        sp.rb = fc.rb;
        sp.w_bytes = fc.w_bytes ? fc.w_bytes : e.owned_rem_of(fc.p);
        sp.rows = fc_rows;
        sp.cols = fc_cols;
        sp.M = nc;
        sp.sgw = 0;
        sp.x = fcat;
        sp.ldx = fc_cols;
        sp.x_cap = e.owned_rem_of(fcat) / sizeof(float);
        sp.y = inp_g;
        sp.ldy = fc_rows;
        sp.y_cap = e.owned_rem_of(inp_g) / sizeof(float);
        return sp;
    }

    // Shared builder for 5-layer KV5 specs (uses live sycl::half * rings directly, zero uint16_t* aliasing).
    bool build_kv_batch5_specs(int pos0, int c0, int nc, int dispatch_nc,
                               df2ib::KvBatch5Spec &ks, df2ib::CtxKvBatch5Spec &cs) const {
        if (!df2_inj_batch_on || !e.df2_inj_gemv_on || !kc5 || !vc5) return false;
        if (NL != df2ib::NL || HKV != df2ib::HKV_DEF || HD != df2ib::HD_DEF) return false;
        if (dispatch_nc < df2ib::M_BATCH_MIN || dispatch_nc > df2ib::M_BATCH_MAX) return false;
        if (nc < df2inj::M_MIN || nc > dispatch_nc) return false;

        const size_t x_need = static_cast<size_t>(nc) * static_cast<size_t>(E);
        const size_t y_need = static_cast<size_t>(nc) * static_cast<size_t>(kd);
        const size_t x_cap = e.owned_rem_of(inp_g) / sizeof(float);
        const size_t kc_cap = e.owned_rem_of(kc) / sizeof(float);
        const size_t vc_cap = e.owned_rem_of(vc) / sizeof(float);
        if (x_cap < x_need || kc_cap < y_need || vc_cap < y_need) return false;

        ks = {};
        cs = {};
        size_t rb0 = 0;
        size_t min_w_cap = std::numeric_limits<size_t>::max();
        for (int l = 0; l < NL; ++l) {
            size_t wk_cap = 0, wv_cap = 0;
            if (!mm_would_use_df2inj(L[l].wk, dispatch_nc, wk_cap) || !mm_would_use_df2inj(L[l].wv, dispatch_nc, wv_cap)) {
                return false;
            }
            if (kmask[l] != RING - 1) return false;
            if (l == 0) rb0 = L[l].wk.rb;
            if (L[l].wk.rb != rb0 || L[l].wv.rb != rb0) return false;
            min_w_cap = std::min(min_w_cap, std::min(wk_cap, wv_cap));

            const size_t lu = static_cast<size_t>(l);
            ks.wk[lu] = L[l].wk.p;
            ks.wv[lu] = L[l].wv.p;
            cs.kn[lu] = f32(L[l].k_norm);
            cs.k_ring_h[lu] = Kc[l];
            cs.v_ring_h[lu] = Vc[l];
        }
        size_t w_need = 0;
        if (!dflash2::detail::mul_ok(static_cast<size_t>(kd), rb0, w_need) || min_w_cap < w_need) return false;

        ks.rb = rb0;
        ks.w_bytes = w_need;
        ks.rows = kd;
        ks.cols = E;
        ks.M = nc;
        ks.x = inp_g;
        ks.ldx = E;
        ks.x_cap = x_cap;
        ks.kc5 = kc5;
        ks.kc5_cap = kc5_elems;
        ks.vc5 = vc5;
        ks.vc5_cap = vc5_elems;
        ks.ldy = kd;
        ks.layer_stride_y = y_need;
        ks.sgw = 0;

        cs.kc5 = kc5;
        cs.kc5_cap = kc5_elems;
        cs.vc5 = vc5;
        cs.vc5_cap = vc5_elems;
        cs.ldy = kd;
        cs.layer_stride_y = y_need;
        cs.kn_cap = static_cast<size_t>(HD);
        cs.ring_elems = ring_elems_v;
        cs.M = nc;
        cs.p0 = pos0 + c0;
        cs.ring_size = RING;
        cs.hkv = HKV;
        cs.hd = HD;
        cs.theta = theta;
        cs.eps = eps;
        return true;
    }

    // Win #57C + #61C-1: Full 5-layer batched inject K/V GEMV + batched CtxKv (15 -> 2 launches, 0-ULP vs incumbent).
    // When orig_nc > 0 (Win #61C-1), selects R2Il4 family by orig_nc in [4, 8] and runs exact R2Il4<nc> for nc in [1, orig_nc].
    bool try_inject_kv_batch5(int pos0, int c0, int nc, int orig_nc = 0) {
        const int dispatch_nc = (orig_nc > 0) ? orig_nc : nc;
        df2ib::KvBatch5Spec ks{};
        df2ib::CtxKvBatch5Spec cs{};
        if (!build_kv_batch5_specs(pos0, c0, nc, dispatch_nc, ks, cs)) return false;

        std::optional<df2ib::KvBatch5Plan> kvp;
        std::optional<df2ib::CtxKvBatch5Plan> ckp;
        try {
            kvp.emplace(df2ib::KvBatch5Plan::make_m18(ks));
            ckp.emplace(df2ib::CtxKvBatch5Plan::make(cs));
        } catch (const std::invalid_argument &) {
            return false;
        }
        e.pr("df2_inj_kv5", df2ib::launch_kv_batch5_m18(d.q, *kvp));
        e.pr("df2_ctx_kv5", df2ib::launch_ctx_kv_batch5_half(d.q, *ckp));
        return true;
    }

    // Win #61C-1: Validate FULL FC df2inj::Plan + 5-layer KvBatch5Plan + CtxKvBatch5Plan at orig_n BEFORE admitting deferral.
    // If any plan rejects (row-stride, extent, alignment, overlap), returns false and falls back immediately to eager inject().
    bool can_defer_inject(int pos0, int orig_n) const {
        if (!df2_inj_accepted_on || !e.keep_states || e.dump.on()) return false;
        if (!df2_inj_batch_on || !e.df2_inj_gemv_on || !kc5 || !vc5 || !e.feat) return false;
        if (orig_n < df2ib::M_BATCH_MIN || orig_n > df2ib::M_BATCH_MAX || orig_n > inj || orig_n > T) return false;
        if (pos0 < 0 || pos0 > cap - orig_n || pos0 > INT_MAX - orig_n) return false;
        if (NL != df2ib::NL || HKV != df2ib::HKV_DEF || HD != df2ib::HD_DEF) return false;
        // 1. Verify fc selects df2inj::Q8PR2Il4K at orig_n AND passes full df2inj::Plan::make validation.
        if (!fc.t || !fc.p || Engine::is_xe(fc.kind) || fc.kind != K_Q8_0P) return false;
        const int fc_cols = static_cast<int>(fc.t->ne[0]);
        const int fc_rows = static_cast<int>(fc.t->rows());
        if (fc_cols <= 0 || (fc_cols % 32) != 0 || fc_rows <= 0) return false;
        DTune dt{};
        if (e.dense_tiles(fc, orig_n, dt)) return false;
        if (e.mm_multi > 0 && orig_n <= 8 && fc_rows >= e.mm_multi_minrows && multi_ok(fc.view())) return false;
        // 2. Build 5-layer KV5 specs and validate ALL three real plans at orig_n.
        df2ib::KvBatch5Spec ks{};
        df2ib::CtxKvBatch5Spec cs{};
        if (!build_kv_batch5_specs(pos0, 0, orig_n, orig_n, ks, cs)) return false;
        try {
            (void)df2inj::Plan::make(make_fc_df2inj_spec(orig_n), df2inj::Arm::R2_IL4_G128);
            (void)df2ib::KvBatch5Plan::make_m18(ks);
            (void)df2ib::CtxKvBatch5Plan::make(cs);
        } catch (const std::invalid_argument &) {
            return false;
        }
        return true;
    }

    void on_engine_step(int pos0, int n) {
        // Fail-closed: if a prior check() left an unaccepted pending injection, invalidate ring snapshot eligibility.
        if (pending_inj.active) {
            pending_inj = {};
            has_injected = false;
        }
        if (can_defer_inject(pos0, n)) {
            pending_inj = PendingInj{true, pos0, n};
            return;
        }
        inject(pos0, n);
    }

    // Win #62C-2 (INK_DF2_INJ_COALESCED=1): Coalesced xlane + SubgroupBlockReadINTEL Q8_0P 5-kernel injection chain
    // (df2_fcat -> w:fc -> df2_enc_norm -> df2_inj_kv5 -> df2_ctx_kv5) for nc in [1, 8]. Reuses fcat & yl (0 B extra VRAM)
    // and pre-validates ALL 5 plans BEFORE submitting any kernel.
    bool try_inject_coalesced_5(int pos0, int c0, int nc, int orig_nc = 0) {
        if (!df2_inj_coalesced_on || !df2_inj_batch_on || !e.df2_inj_gemv_on ||
            !kc5 || !vc5 || !fcat || !inp_g || !yl || !e.feat)
            return false;
        if (NL != df2ib::NL || HKV != df2ib::HKV_DEF || HD != df2ib::HD_DEF) return false;
        if (nc < df2inj::M_MIN || nc > df2ib::M_BATCH_MAX || nc > B || nc > inj) return false;
        const int dispatch_nc = (orig_nc > 0) ? orig_nc : nc;
        if (dispatch_nc < df2inj::M_MIN || dispatch_nc > df2ib::M_BATCH_MAX || nc > dispatch_nc) return false;
        if (!fc.t || !fc.p || Engine::is_xe(fc.kind) || fc.kind != K_Q8_0P || fc.t->type != G_Q8_0) return false;
        const int fc_cols = static_cast<int>(fc.t->ne[0]);
        const int fc_rows = static_cast<int>(fc.t->rows());
        if (fc_cols != 4 * E || fc_rows != E || fc_cols <= 0 || (fc_cols % 32) != 0) return false;
        DTune dt{};
        if (e.dense_tiles(fc, dispatch_nc, dt)) return false;
        if (e.mm_multi > 0 && dispatch_nc <= 8 && fc_rows >= e.mm_multi_minrows && multi_ok(fc.view())) return false;

        const size_t y_need = static_cast<size_t>(nc) * static_cast<size_t>(kd);
        df2ib::KvBatch5Spec ks{};
        df2ib::CtxKvBatch5Spec cs{};
        size_t rb0 = 0;
        size_t min_w_cap = std::numeric_limits<size_t>::max();
        for (int l = 0; l < NL; ++l) {
            const W *ws[2] = {&L[l].wk, &L[l].wv};
            for (int k = 0; k < 2; ++k) {
                const W &wt = *ws[k];
                if (!wt.t || !wt.p || Engine::is_xe(wt.kind) || wt.kind != K_Q8_0P || wt.t->type != G_Q8_0) return false;
                if (static_cast<int>(wt.t->ne[0]) != E || static_cast<int>(wt.t->rows()) != kd) return false;
                DTune dt_kv{};
                if (e.dense_tiles(wt, dispatch_nc, dt_kv)) return false;
                if (e.mm_multi > 0 && dispatch_nc <= 8 && kd >= e.mm_multi_minrows && multi_ok(wt.view())) return false;
                const size_t w_cap = wt.w_bytes ? wt.w_bytes : e.owned_rem_of(wt.p);
                if (w_cap == 0) return false;
                min_w_cap = std::min(min_w_cap, w_cap);
            }
            if (kmask[l] != RING - 1) return false;
            if (l == 0) rb0 = L[l].wk.rb;
            if (L[l].wk.rb != rb0 || L[l].wv.rb != rb0) return false;
            const size_t lu = static_cast<size_t>(l);
            ks.wk[lu] = L[l].wk.p;
            ks.wv[lu] = L[l].wv.p;
            cs.kn[lu] = f32(L[l].k_norm);
            cs.k_ring_h[lu] = Kc[l];
            cs.v_ring_h[lu] = Vc[l];
        }
        size_t w_need = 0;
        if (!dflash2::detail::mul_ok(static_cast<size_t>(kd), rb0, w_need) || min_w_cap < w_need) return false;

        const size_t feat_cap = e.owned_rem_of(e.feat) / sizeof(float);
        const size_t fcat_cap = e.owned_rem_of(fcat) / sizeof(float);
        const size_t inp_g_cap = e.owned_rem_of(inp_g) / sizeof(float);

        df2injc::ConcatFeatXlaneSpec cat_sp{};
        cat_sp.feat = e.feat; cat_sp.feat_elems = feat_cap;
        cat_sp.out = fcat; cat_sp.out_elems = fcat_cap;
        cat_sp.T = T; cat_sp.E = E; cat_sp.c0 = c0; cat_sp.nc = nc;

        df2inj::Spec fc_sp = make_fc_df2inj_spec(nc);
        fc_sp.ldx = 0; // auto xlane_floats(4 * E)

        const float *ow = f32(enc_onorm);
        df2injc::RmsNormXlaneSpec norm_sp{};
        norm_sp.x = inp_g; norm_sp.x_elems = inp_g_cap;
        norm_sp.w = ow; norm_sp.w_elems = ow ? static_cast<size_t>(E) : 0u;
        norm_sp.yl = yl; norm_sp.yl_elems = yl_elems;
        norm_sp.y = nullptr; norm_sp.y_elems = 0u;
        norm_sp.E = E; norm_sp.nrows = nc; norm_sp.ldx = E; norm_sp.ldy = 0; norm_sp.eps = eps;

        ks.rb = rb0; ks.w_bytes = w_need;
        ks.rows = kd; ks.cols = E; ks.M = nc;
        ks.x = yl; ks.ldx = 0; ks.x_cap = yl_elems;
        ks.kc5 = kc5; ks.kc5_cap = kc5_elems;
        ks.vc5 = vc5; ks.vc5_cap = vc5_elems;
        ks.ldy = kd; ks.layer_stride_y = y_need; ks.sgw = 0;

        cs.kc5 = kc5; cs.kc5_cap = kc5_elems;
        cs.vc5 = vc5; cs.vc5_cap = vc5_elems;
        cs.ldy = kd; cs.layer_stride_y = y_need;
        cs.kn_cap = static_cast<size_t>(HD);
        cs.ring_elems = ring_elems_v;
        cs.M = nc; cs.p0 = pos0 + c0; cs.ring_size = RING;
        cs.hkv = HKV; cs.hd = HD; cs.theta = theta; cs.eps = eps;

        std::optional<df2injc::ConcatFeatXlanePlan> cat_p;
        std::optional<df2injc::CoalescedFcPlan> fc_p;
        std::optional<df2injc::RmsNormXlanePlan> norm_p;
        std::optional<df2injc::CoalescedKvBatch5Plan> kv_p;
        std::optional<df2ib::CtxKvBatch5Plan> ck_p;
        try {
            cat_p.emplace(df2injc::ConcatFeatXlanePlan::make(cat_sp));
            fc_p.emplace(df2injc::CoalescedFcPlan::make(fc_sp));
            norm_p.emplace(df2injc::RmsNormXlanePlan::make(norm_sp));
            kv_p.emplace(df2injc::CoalescedKvBatch5Plan::make(ks));
            ck_p.emplace(df2ib::CtxKvBatch5Plan::make(cs));
        } catch (const std::invalid_argument &) {
            return false;
        }
        e.pr("df2_fcat", df2injc::launch_concat_feat_xlane(d.q, *cat_p));
        e.pr(e.wlabel(fc), df2injc::launch_fc_coalesced(d.q, *fc_p));
        e.pr("df2_enc_norm", df2injc::launch_rms_norm_xlane(d.q, *norm_p));
        e.pr("df2_inj_kv5", df2injc::launch_kv_batch5_coalesced(d.q, *kv_p));
        e.pr("df2_ctx_kv5", df2ib::launch_ctx_kv_batch5_half(d.q, *ck_p));
        return true;
    }

    void inject_accepted(int pos0, int orig_n, int n_acc) {
        if (pos0 < 0 || n_acc < 1 || n_acc > orig_n || orig_n > T || pos0 > cap - n_acc || pos0 > INT_MAX - n_acc || !e.feat) {
            throw std::runtime_error("dflash2: invalid inject_accepted arguments");
        }
        if (try_inject_coalesced_5(pos0, 0, n_acc, orig_n)) {
            has_injected = true;
            return;
        }
        // Validate exact pre-admitted R2Il4 FC & KV5 plans BEFORE submitting any work (100% kernel-family preservation).
        const df2inj::Plan fc_plan = df2inj::Plan::make(make_fc_df2inj_spec(n_acc), df2inj::Arm::R2_IL4_G128);
        df2ib::KvBatch5Spec ks{};
        df2ib::CtxKvBatch5Spec cs{};
        if (!build_kv_batch5_specs(pos0, 0, n_acc, orig_n, ks, cs)) {
            throw std::runtime_error("dflash2: deferred kv_batch5 specs rejected");
        }
        const df2ib::KvBatch5Plan kvp = df2ib::KvBatch5Plan::make_m18(ks);
        const df2ib::CtxKvBatch5Plan ckp = df2ib::CtxKvBatch5Plan::make(cs);

        const size_t total = static_cast<size_t>(n_acc) * static_cast<size_t>(4) * static_cast<size_t>(E);
        const size_t nwg = (total + df2_detail::ConcatFeatK::WG - 1u) / df2_detail::ConcatFeatK::WG;
        e.pr("df2_fcat", d.q.submit([&](sycl::handler &hd) {
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::ConcatFeatK::WG),
                                  sycl::range<1>(df2_detail::ConcatFeatK::WG)),
                df2_detail::ConcatFeatK{e.feat, fcat, T, E, 0, n_acc});
        }));
        e.pr(e.wlabel(fc), df2inj::launch_r2_il4_m18(d.q, fc_plan));
        e.pr("df2_enc_norm", ops::rms_norm(d.q, inp_g, inp_g, f32(enc_onorm), E, n_acc, eps));
        e.pr("df2_inj_kv5", df2ib::launch_kv_batch5_m18(d.q, kvp));
        e.pr("df2_ctx_kv5", df2ib::launch_ctx_kv_batch5_half(d.q, ckp));
        has_injected = true;
    }

    void launch_attn_comb(int nch, bool try_packed_ah, bool &ah_packed_out) {
        ah_packed_out = false;
        if (try_packed_ah) {
            std::optional<df2pc::AttnCombPackedPlan> acp;
            try {
                df2pc::AttnCombPackedSpec sp{};
                sp.HQ = HQ; sp.HKV = HKV; sp.HD = HD; sp.B = B; sp.nch = nch;
                sp.pO = pO; sp.pO_elems = pO_elems;
                sp.pM = pM; sp.pM_elems = pM_elems;
                sp.pL = pL; sp.pL_elems = pL_elems;
                sp.ah_half = ah; sp.ah_elems = ah_elems;
                acp.emplace(df2pc::AttnCombPackedPlan::make(sp));
            } catch (const std::invalid_argument &) {
                acp.reset();
            }
            if (acp.has_value()) {
                e.pr("df2_attn_comb", df2pc::launch_attn_comb_emit_packed_half(d.q, *acp));
                ah_packed_out = true;
                return;
            }
        }
        e.pr("df2_attn_comb", d.q.submit([&](sycl::handler &hd) {
            hd.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(HKV) * NR * HD), sycl::range<1>(HD)),
                df2_detail::AttnCombK<HQ, HKV, HD, B>{pO, pM, pL, ah, nch});
        }));
    }

    void attend_split2(int l, int P0, bool try_packed_ah, bool &ah_packed_out) {
        ah_packed_out = false;
        // Standard SWA cutoff: earliest cached key admitted for slot 0 (query_pos = P0) is max(0, P0 - WIN + 1).
        // Per-slot cutoffs for slots 1..7 (kp <= P0 + slot - WIN) are masked inside AttnSpanK / AttnSpanFastK.
        const int lo = std::max(0, P0 - WIN + 1);
        const int nctx = P0 - lo;
        const int nk = nctx + B;

        // Win #38 adaptive attention policy (Card 0 Tier-1 Gate #14 verified):
        //   nk <= 128        -> AttnSpanFastK<CH=32, RH=8> (1.65x faster at nk=64)
        //   128 < nk <= 320  -> AttnSpanFastK<CH=64, RH=8> (1.20-1.33x faster at nk=256)
        //   320 < nk <= 768  -> AttnSpanK<3/1> (RH=16, V-staged)
        //   nk > 768         -> AttnSpanK<2/0> (RH=16, un-staged, +89..142 us/round vs VAR=3)
        if (df2_fast_on && !attn_var_explicit && nk <= 320) {
            const int fast_ch = (nk <= 128) ? 32 : 64;
            df2fast::AttnFastPlanInput ai{};
            ai.P0 = P0;
            ai.win = WIN;
            ai.km = kmask[l];
            ai.ch = fast_ch;
            ai.rh = 8;
            ai.nch_cap = NCH;
            ai.use_fma = df2fast::DEFAULT_USE_FMA;
            ai.q = q;
            ai.q_elems = q_elems;
            ai.k = k;
            ai.k_elems = k_elems;
            ai.v = v;
            ai.v_elems = v_elems;
            ai.K = reinterpret_cast<const uint16_t *>(Kc[l]);
            ai.K_elems = ring_elems_v;
            ai.Vv = reinterpret_cast<const uint16_t *>(Vc[l]);
            ai.Vv_elems = ring_elems_v;
            ai.pO = pO;
            ai.pO_elems = pO_elems;
            ai.pM = pM;
            ai.pM_elems = pM_elems;
            ai.pL = pL;
            ai.pL_elems = pL_elems;
            // Win #61C-3 (INK_DF2_ATTN_SHORT1C=1): single-chunk short attention strictly when nk<=320 && plan.span()==CH.
            int fast_nch = 0;
            bool short1c_done = false;
            if (df2_attn_short1c_on) {
                std::optional<df2a1c::AttnShort1cPlan> s1c_plan;
                try {
                    s1c_plan.emplace(df2a1c::AttnShort1cPlan::make(ai, /*require_ah=*/false));
                } catch (const std::invalid_argument &) {
                    s1c_plan.reset();
                }
                if (s1c_plan.has_value() && s1c_plan->span() == s1c_plan->ch()) {
                    e.pr("df2_attn", df2a1c::launch_attn_short1c(d.q, *s1c_plan));
                    fast_nch = s1c_plan->nch();
                    short1c_done = true;
                }
            }
            if (!short1c_done) {
                const df2fast::AttnFastPlan plan = df2fast::AttnFastPlan::make(ai, /*require_ah=*/false);
                e.pr("df2_attn",
                     fast_ch == 32 ? df2fast::launch_attn_span_fast_cfg<32, 8, df2fast::DEFAULT_USE_FMA>(d.q, plan)
                                   : df2fast::launch_attn_span_fast_cfg<64, 8, df2fast::DEFAULT_USE_FMA>(d.q, plan));
                fast_nch = plan.nch();
            }
            launch_attn_comb(fast_nch, try_packed_ah, ah_packed_out);
            return;
        }
        // Win #41 coalesced XMX FP16-DPAS long-context attention (nk > 320; RH=32 halves KV reads, 16/16 wins):
        if (df2_attn_xmx_on && !attn_var_explicit && nk > 320) {
            df2ax::AttnXmxPlanInput ai{};
            ai.P0 = P0;
            ai.win = WIN;
            ai.km = kmask[l];
            ai.ch = 32;
            ai.nch_cap = NCH;
            ai.use_fma = df2ax::DEFAULT_USE_FMA;
            ai.q = q;
            ai.q_elems = q_elems;
            ai.k = k;
            ai.k_elems = k_elems;
            ai.v = v;
            ai.v_elems = v_elems;
            ai.K = reinterpret_cast<const uint16_t *>(Kc[l]);
            ai.K_elems = ring_elems_v;
            ai.Vv = reinterpret_cast<const uint16_t *>(Vc[l]);
            ai.Vv_elems = ring_elems_v;
            ai.pO = pO;
            ai.pO_elems = pO_elems;
            ai.pM = pM;
            ai.pM_elems = pM_elems;
            ai.pL = pL;
            ai.pL_elems = pL_elems;
            const df2ax::AttnXmxPlan plan = df2ax::AttnXmxPlan::make(ai);
            e.pr("df2_attn", df2ax::launch_attn_span_xmx_cfg<32, df2ax::DEFAULT_USE_FMA>(d.q, plan));
            const int xmx_nch = plan.nch();
            launch_attn_comb(xmx_nch, try_packed_ah, ah_packed_out);
            return;
        }

        const int span = CH * std::max(1, (nk + CH * NCH - 1) / (CH * NCH));
        const int nch = (nk + span - 1) / span;
        if (nch < 1 || nch > NCH) {
            throw std::runtime_error("dflash2: attention span count out of range");
        }
        auto go = [&](auto fn) {
            return fn(d.q, q, k, v, Kc[l], Vc[l], P0, WIN, lo, nctx, kmask[l], kd, span, nch, pO, pM, pL);
        };
        const int eff_var = (df2_fast_on && !attn_var_explicit)
                                ? ((nk <= 768) ? (df2fast::DEFAULT_USE_FMA ? 3 : 1)
                                               : (df2fast::DEFAULT_USE_FMA ? 2 : 0))
                                : attn_var;
#ifdef INK_NO_FMA
        e.pr("df2_attn",
             (eff_var & 1) ? go(dflash2_attn_span<1, HQ, HKV, HD, B>)
                           : go(dflash2_attn_span<0, HQ, HKV, HD, B>));
#else
        e.pr("df2_attn",
             eff_var == 3 ? go(dflash2_attn_span<3, HQ, HKV, HD, B>)
             : eff_var == 2 ? go(dflash2_attn_span<2, HQ, HKV, HD, B>)
             : eff_var == 1 ? go(dflash2_attn_span<1, HQ, HKV, HD, B>)
                            : go(dflash2_attn_span<0, HQ, HKV, HD, B>));
#endif
        launch_attn_comb(nch, try_packed_ah, ah_packed_out);
    }

    // Called automatically after every Engine::step via e.on_drafter_step(pos0, ntok).
    void inject(int pos0, int n) {
        if (n == 0) return;
        if (pos0 < 0 || n < 0 || n > T || pos0 > cap - n || pos0 > INT_MAX - n || !e.feat) {
            throw std::runtime_error("dflash2: invalid inject(pos0, n) arguments");
        }
        // If a single step exceeds the 4096-slot ring, only the last RING tokens survive in the ring.
        const int c_start = (n > RING) ? (n - RING) : 0;
        for (int c0 = c_start; c0 < n;) {
            const int nc = std::min(inj, n - c0);
            if (nc <= df2ib::M_BATCH_MAX && try_inject_coalesced_5(pos0, c0, nc, 0)) {
                c0 += nc;
                continue;
            }
            const size_t total = static_cast<size_t>(nc) * static_cast<size_t>(4) * static_cast<size_t>(E);
            const size_t nwg = (total + df2_detail::ConcatFeatK::WG - 1u) / df2_detail::ConcatFeatK::WG;
            e.pr("df2_fcat", d.q.submit([&](sycl::handler &hd) {
                hd.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::ConcatFeatK::WG),
                                      sycl::range<1>(df2_detail::ConcatFeatK::WG)),
                    df2_detail::ConcatFeatK{e.feat, fcat, T, E, c0, nc});
            }));
            e.mm(fc, fcat, inp_g, nc);
            e.pr("df2_enc_norm", ops::rms_norm(d.q, inp_g, inp_g, f32(enc_onorm), E, nc, eps));
            if (!try_inject_kv_batch5(pos0, c0, nc)) {
                for (int l = 0; l < NL; ++l) {
                    e.mm(L[l].wk, inp_g, kc, nc);
                    e.mm(L[l].wv, inp_g, vc, nc);
                    const float *kn = f32(L[l].k_norm);
                    e.pr("df2_ctx_kv", d.q.submit([&](sycl::handler &hd) {
                        sycl::local_accessor<float, 1> slm(HD / SG + HD, hd);
                        hd.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nc) * HKV * HD), sycl::range<1>(HD)),
                            df2_detail::CtxKvK<HKV, HD>{kc, vc, kn, Kc[l], Vc[l], pos0 + c0, kmask[l], kd, theta, eps, slm});
                    }));
                }
            }
            c0 += nc;
        }
        has_injected = true;
    }

    // Draft up to n (1..7) speculative tokens for positions P0+1..P0+n given anchor token t0 at P0.
    // Returns draft tokens and populates this->probs[0..draft.size()-1].
    std::vector<int32_t> draft(int P0, const int32_t *t0, int n, int32_t t0h = -1) {
        if (pending_inj.active) throw std::runtime_error("dflash2: pending deferred injection not committed before draft");
        if (n < 1 || n > B - 1) throw std::runtime_error("dflash2: draft n must be in 1..7");
        if (P0 < 0 || P0 > cap - B || P0 > INT_MAX - B)
            throw std::runtime_error("dflash2: context full or invalid P0");
        if (P0 > 0 && !has_injected) throw std::runtime_error("dflash2: no context injected");

        // Resolve and validate ONE single anchor token ID used for BOTH embedding and selector scoring.
        int32_t anchor_id = t0h;
        if (anchor_id < 0) {
            if (!t0) throw std::runtime_error("dflash2: both t0 and t0h are missing");
            check_usm(t0, "t0");
            if (!dflash2::detail::aligned_ok(t0, alignof(int32_t)) || d.owned_rem(t0) < sizeof(int32_t)) {
                throw std::runtime_error("dflash2: t0 pointer misaligned or undersized");
            }
            d.q.memcpy(&anchor_id, t0, sizeof(int32_t)).wait_and_throw();
            d.check_async();
        }
        if (anchor_id < 0 || anchor_id >= V) {
            throw std::runtime_error("dflash2: anchor token out of valid vocab range");
        }

        const HParams &h = e.m.hp;

        // 1. Slot 0: RMSNorm(E_tgt[anchor_id], h.eps) * tok_norm; slots 1..7: cached mask_vec.
        // Always stage the single validated anchor_id in anchor_dev when tok_embd is on device (never index raw t0).
        if (e.m.tok_embd.p) {
            d.q.memcpy(anchor_dev, &anchor_id, sizeof(int32_t)).wait_and_throw();
            e.pr("df2_embd", ops::get_rows(d.q, *e.m.tok_embd.t, e.m.tok_embd.p, anchor_dev, x, 1));
        } else {
            e.embed(&anchor_id, 1, x);
        }
        e.pr("df2_embd", ops::rms_norm(d.q, x, x, e.f32(e.m.tok_norm), E, 1, h.eps));
        {
            const size_t total = static_cast<size_t>(B - 1) * static_cast<size_t>(E);
            const size_t nwg = (total + df2_detail::MaskFillK::WG - 1u) / df2_detail::MaskFillK::WG;
            e.pr("df2_mask", d.q.submit([&](sycl::handler &hd) {
                hd.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(nwg * df2_detail::MaskFillK::WG),
                                      sycl::range<1>(df2_detail::MaskFillK::WG)),
                    df2_detail::MaskFillK{x, mask_vec, B, E});
            }));
        }

        // 2. Single parallel B=8 pass through all 5 SWA-2048 layers with pre/post grouped dynamic depthwise conv.
        for (int l = 0; l < NL; ++l) {
            const DL &a = L[l];

            // Pre-attention norm -> dynamic conv proj -> conv(side=0, fused FP16) -> Q/K/V.
            norm_both(x, a.attn_norm, hh, xh16);
            mm_reg(l, 0, xh16, xh16_elems, conv_dyn, conv_dyn_elems, "df2_attn_cproj");
            // Win #61C-2 (INK_DF2_PACKED_SIDE0=1): validate packed QKV consumer BEFORE selecting ConvSide0PackedTileK.
            bool attn_ps0_done = false;
            if (df2_packed_side0_on && df2_conv_fuse_on && df2_qkv_fuse_on && df2_fast_on &&
                !x_is_q4[l][1] && !x_is_q4[l][2] && !x_is_q4[l][3] &&
                x8_ks[l][1] == df2qkv::KS_FIXED && x8_ks[l][2] == df2qkv::KS_FIXED && x8_ks[l][3] == df2qkv::KS_FIXED &&
                x8_K[l][1] == x8_K[l][2] && x8_K[l][1] == x8_K[l][3] &&
                X8[l][1] && X8[l][2] && X8[l][3]) {
                std::optional<df2ps0::ConvSide0PackedPlan> cplan;
                std::optional<df2ps0::QkvPackedPlan> qplan;
                try {
                    df2ps0::ConvSide0PackedInput ci{};
                    ci.block_size = B; ci.hidden_size = E; ci.kernel_size = CONV_K; ci.group_size = CONV_G; ci.side = 0;
                    ci.hidden = hh; ci.hidden_elems = hh_elems;
                    ci.dynamic = conv_dyn; ci.dynamic_elems = conv_dyn_elems;
                    ci.base = f32(a.attn_conv_base); ci.base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
                    ci.out_half = xh16; ci.out_h16_elems = xh16_elems;
                    cplan.emplace(df2ps0::ConvSide0PackedPlan::make(ci));
                    qplan.emplace(df2ps0::QkvPackedPlan::make(df2qkv::make_qkv_spec(
                        x8_N[l][1], x8_N[l][2], x8_N[l][3], x8_K[l][1],
                        X8[l][1], x8_bytes[l][1], X8[l][2], x8_bytes[l][2], X8[l][3], x8_bytes[l][3],
                        xh16, xh16_elems, q, q_elems, k, k_elems, v, v_elems)));
                } catch (const std::invalid_argument &) {
                    cplan.reset();
                    qplan.reset();
                }
                if (cplan.has_value() && qplan.has_value()) {
                    e.pr("df2_attn_conv0", df2ps0::launch_conv_side0_packed_tile_half(d.q, *cplan));
                    e.pr("df2_qkv", df2ps0::launch_qkv_packed(d.q, *qplan));
                    attn_ps0_done = true;
                }
            }
            if (!attn_ps0_done) {
                if (df2_conv_fuse_on) {
                    run_conv_side0_h16(hh, hh_elems, a.attn_conv_base, xh16, xh16_elems, "df2_attn_conv0");
                } else {
                    run_conv(hh, hh_elems, a.attn_conv_base, /*side=*/0, hh2, hh2_elems, xh16, xh16_elems, "df2_attn_conv0");
                }

                std::optional<df2qkv::QkvPlan> qkvp;
                if (df2_qkv_fuse_on && df2_fast_on &&
                    !x_is_q4[l][1] && !x_is_q4[l][2] && !x_is_q4[l][3] &&
                    x8_ks[l][1] == df2qkv::KS_FIXED && x8_ks[l][2] == df2qkv::KS_FIXED && x8_ks[l][3] == df2qkv::KS_FIXED &&
                    x8_K[l][1] == x8_K[l][2] && x8_K[l][1] == x8_K[l][3] &&
                    X8[l][1] && X8[l][2] && X8[l][3]) {
                    try {
                        qkvp.emplace(df2qkv::QkvPlan::make(df2qkv::make_qkv_spec(
                            x8_N[l][1], x8_N[l][2], x8_N[l][3], x8_K[l][1],
                            X8[l][1], x8_bytes[l][1], X8[l][2], x8_bytes[l][2], X8[l][3], x8_bytes[l][3],
                            xh16, xh16_elems, q, q_elems, k, k_elems, v, v_elems)));
                    } catch (const std::invalid_argument &) {
                        qkvp.reset();
                    }
                }
                if (qkvp.has_value()) {
                    e.pr("df2_qkv", df2qkv::launch(d.q, *qkvp));
                } else {
                    mm_reg(l, 1, xh16, xh16_elems, q, q_elems, "df2_q");
                    mm_reg(l, 2, xh16, xh16_elems, k, k_elems, "df2_k");
                    mm_reg(l, 3, xh16, xh16_elems, v, v_elems, "df2_v");
                }
            }

            // Per-head Q/K RMSNorm + NeoX RoPE at P0 + slot.
            {
                const float *qn = f32(a.q_norm);
                const float *kn = f32(a.k_norm);
                e.pr("df2_qk", d.q.submit([&](sycl::handler &hd) {
                    sycl::local_accessor<float, 1> slm(HD / SG + HD, hd);
                    hd.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(B) * (HQ + HKV) * HD), sycl::range<1>(HD)),
                        df2_detail::QkNormRopeK<HQ, HKV, HD>{q, k, qn, kn, P0, theta, eps, slm});
                }));
            }

            // Non-causal SWA-2048 attention -> wo -> conv(side=1) + residual.
            // Win #62C-3 (INK_DF2_PACKED_CHAIN=1): pre-validate packed 1-bar df2_o_conv1 BEFORE emitting packed ah.
            std::optional<w60c::DspQ8Conv1ResidPlan> o_c1_q8;
            std::optional<w60c::DspQ4Conv1ResidPlan> o_c1_q4;
            if (df2_packed_chain_on && (reinterpret_cast<uintptr_t>(ah) % df2ps0::ALIGN_PACKED_H16) == 0u) {
                w60c::Conv1ResidSpec osp{};
                if (build_conv1_resid_spec(l, 4, ah, ah_elems, a.attn_conv_base, x, x_elems, osp)) {
                    try {
                        if (x_is_q4[l][4]) o_c1_q4.emplace(w60c::DspQ4Conv1ResidPlan::make(osp));
                        else o_c1_q8.emplace(w60c::DspQ8Conv1ResidPlan::make(osp));
                    } catch (const std::invalid_argument &) {
                        o_c1_q8.reset();
                        o_c1_q4.reset();
                    }
                }
            }
            bool ah_packed = false;
            attend_split2(l, P0, o_c1_q8.has_value() || o_c1_q4.has_value(), ah_packed);
            if (ah_packed) {
                if (o_c1_q4.has_value())
                    e.pr("df2_o_conv1", df2pc::launch_dsp_q4_conv1_resid_packed_1bar(d.q, *o_c1_q4));
                else
                    e.pr("df2_o_conv1", df2pc::launch_dsp_q8_conv1_resid_packed_1bar(d.q, *o_c1_q8));
            } else if (!try_mm_conv1_resid(l, 4, ah, ah_elems, a.attn_conv_base, x, x_elems, "df2_o_conv1")) {
                mm_reg(l, 4, ah, ah_elems, ao, ao_elems, "df2_o");
                if (df2_conv_fuse_on) {
                    run_conv_side1_add(ao, ao_elems, a.attn_conv_base, x, x_elems, "df2_attn_conv1");
                } else {
                    run_conv(ao, ao_elems, a.attn_conv_base, /*side=*/1, hh2, hh2_elems, nullptr, 0, "df2_attn_conv1");
                    add_inplace(x, hh2, static_cast<size_t>(B) * static_cast<size_t>(E));
                }
            }

            // Pre-FFN norm -> dynamic conv proj -> conv(side=0, fused FP16) -> SwiGLU -> conv(side=1) + residual.
            norm_both(x, a.ffn_norm, hh, xh16);
            mm_reg(l, 5, xh16, xh16_elems, conv_dyn, conv_dyn_elems, "df2_ffn_cproj");
            // Win #61C-2 + #62C-3: validate packed Q4 GateUpSilu (and optional packed 1-bar df2_down_conv1) BEFORE emitting packed xh16/gh.
            bool ffn_ps0_done = false;
            bool ffn_down_done = false;
            if (df2_packed_side0_on && df2_conv_fuse_on && df2_fast_on && x_is_q4[l][6] && x_is_q4[l][7]) {
                std::optional<df2ps0::ConvSide0PackedPlan> cplan;
                std::optional<df2ps0::GateUpSiluPackedPlan> gplan;
                std::optional<w60c::DspQ4Conv1ResidPlan> dn_c1_q4;
                std::optional<w60c::DspQ8Conv1ResidPlan> dn_c1_q8;
                try {
                    df2ps0::ConvSide0PackedInput ci{};
                    ci.block_size = B; ci.hidden_size = E; ci.kernel_size = CONV_K; ci.group_size = CONV_G; ci.side = 0;
                    ci.hidden = hh; ci.hidden_elems = hh_elems;
                    ci.dynamic = conv_dyn; ci.dynamic_elems = conv_dyn_elems;
                    ci.base = f32(a.ffn_conv_base); ci.base_elems = static_cast<size_t>(2) * CONV_K * static_cast<size_t>(E);
                    ci.out_half = xh16; ci.out_h16_elems = xh16_elems;
                    cplan.emplace(df2ps0::ConvSide0PackedPlan::make(ci));

                    df2q4::GateUpSiluPlanInput gusi{};
                    gusi.N = F; gusi.K = E;
                    gusi.W_gate = X8[l][6]; gusi.w_gate_bytes = x8_bytes[l][6];
                    gusi.W_up = X8[l][7]; gusi.w_up_bytes = x8_bytes[l][7];
                    gusi.X = reinterpret_cast<const uint16_t *>(xh16); gusi.x_elems = xh16_elems;
                    gusi.GH = reinterpret_cast<uint16_t *>(gh); gusi.gh_elems = gh_elems;
                    gplan.emplace(df2ps0::GateUpSiluPackedPlan::make(gusi));
                } catch (const std::invalid_argument &) {
                    cplan.reset();
                    gplan.reset();
                }
                if (cplan.has_value() && gplan.has_value() && df2_packed_chain_on &&
                    (reinterpret_cast<uintptr_t>(gh) % df2ps0::ALIGN_PACKED_H16) == 0u) {
                    w60c::Conv1ResidSpec dsp{};
                    if (build_conv1_resid_spec(l, 8, gh, gh_elems, a.ffn_conv_base, x, x_elems, dsp)) {
                        try {
                            if (x_is_q4[l][8]) dn_c1_q4.emplace(w60c::DspQ4Conv1ResidPlan::make(dsp));
                            else dn_c1_q8.emplace(w60c::DspQ8Conv1ResidPlan::make(dsp));
                        } catch (const std::invalid_argument &) {
                            dn_c1_q4.reset();
                            dn_c1_q8.reset();
                        }
                    }
                }
                if (cplan.has_value() && gplan.has_value()) {
                    e.pr("df2_ffn_conv0", df2ps0::launch_conv_side0_packed_tile_half(d.q, *cplan));
                    if (dn_c1_q4.has_value() || dn_c1_q8.has_value()) {
                        e.pr("df2_ffn_gus", df2pc::launch_gate_up_silu_emit_packed(d.q, *gplan));
                        if (dn_c1_q4.has_value())
                            e.pr("df2_down_conv1", df2pc::launch_dsp_q4_conv1_resid_packed_1bar(d.q, *dn_c1_q4));
                        else
                            e.pr("df2_down_conv1", df2pc::launch_dsp_q8_conv1_resid_packed_1bar(d.q, *dn_c1_q8));
                        ffn_down_done = true;
                    } else {
                        e.pr("df2_ffn_gus", df2ps0::launch_gate_up_silu_packed(d.q, *gplan));
                    }
                    ffn_ps0_done = true;
                }
            }
            if (!ffn_ps0_done) {
                if (df2_conv_fuse_on) {
                    run_conv_side0_h16(hh, hh_elems, a.ffn_conv_base, xh16, xh16_elems, "df2_ffn_conv0");
                } else {
                    run_conv(hh, hh_elems, a.ffn_conv_base, /*side=*/0, hh2, hh2_elems, xh16, xh16_elems, "df2_ffn_conv0");
                }

                if (df2_fast_on && x_is_q4[l][6] && x_is_q4[l][7]) {
                    df2q4::GateUpSiluPlanInput gusi{};
                    gusi.N = F;
                    gusi.K = E;
                    gusi.W_gate = X8[l][6];
                    gusi.w_gate_bytes = x8_bytes[l][6];
                    gusi.W_up = X8[l][7];
                    gusi.w_up_bytes = x8_bytes[l][7];
                    gusi.X = reinterpret_cast<const uint16_t *>(xh16);
                    gusi.x_elems = xh16_elems;
                    gusi.GH = reinterpret_cast<uint16_t *>(gh);
                    gusi.gh_elems = gh_elems;
                    e.pr("df2_ffn_gus", df2q4::launch_gate_up_silu(d.q, df2q4::GateUpSiluPlan::make(gusi)));
                } else if (df2_fast_on) {
                    df2fast::GateUpSiluPlanInput gusi{};
                    gusi.N = F;
                    gusi.K = E;
                    gusi.W_gate = X8[l][6];
                    gusi.w_gate_bytes = x8_bytes[l][6];
                    gusi.W_up = X8[l][7];
                    gusi.w_up_bytes = x8_bytes[l][7];
                    gusi.X = reinterpret_cast<const uint16_t *>(xh16);
                    gusi.x_elems = xh16_elems;
                    gusi.GH = reinterpret_cast<uint16_t *>(gh);
                    gusi.gh_elems = gh_elems;
                    e.pr("df2_ffn_gus", df2fast::launch_gate_up_silu(d.q, df2fast::GateUpSiluPlan::make(gusi)));
                } else {
                    mm_reg(l, 6, xh16, xh16_elems, gt, gt_elems, "df2_gate");
                    mm_reg(l, 7, xh16, xh16_elems, upb, upb_elems, "df2_up");
                    silu_mul_h16(gt, upb, gh, static_cast<size_t>(B) * static_cast<size_t>(F));
                }
            }
            if (!ffn_down_done && !try_mm_conv1_resid(l, 8, gh, gh_elems, a.ffn_conv_base, x, x_elems, "df2_down_conv1")) {
                mm_reg(l, 8, gh, gh_elems, ao, ao_elems, "df2_down");
                if (df2_conv_fuse_on) {
                    run_conv_side1_add(ao, ao_elems, a.ffn_conv_base, x, x_elems, "df2_ffn_conv1");
                } else {
                    run_conv(ao, ao_elems, a.ffn_conv_base, /*side=*/1, hh2, hh2_elems, nullptr, 0, "df2_ffn_conv1");
                    add_inplace(x, hh2, static_cast<size_t>(B) * static_cast<size_t>(E));
                }
            }
        }

        // 3. Final RMSNorm -> contiguous y ([B][E]) and (when Q6 LM head is active) lane-order yl.
        // Win #60C-3 + #62C-3: fuse final norm + padded xh16 emit; switch xh16 to packed ONLY when BOTH
        // df2_lm_head and df2_sel_gate pre-validate to consume packed xh16.
        bool lm_cast_ready = false;
        bool lm_xh16_packed = false;
        std::optional<df2q4::GemmPlan> lm_q4_packed_plan;
        std::optional<df2fast::SelGateFastPlan> sg_packed_plan;
        if (df2_norm_reg_on && hsub_q4 != nullptr && B == 8 && E == w60c::NORM_E_CANON && n >= 1 && n <= B - 1) {
            std::optional<w60c::FinalNormCast16Plan> fn_plan;
            try {
                const float *ow = f32(onorm);
                w60c::FinalNormCast16Spec sp{};
                sp.x = x; sp.x_elems = x_elems;
                sp.wn = ow; sp.wn_elems = ow ? static_cast<size_t>(E) : 0u;
                sp.y = y; sp.y_elems = y_elems;
                sp.xh16 = xh16; sp.xh16_elems = xh16_elems;
                sp.B = B; sp.E = E; sp.n_draft = n; sp.eps = eps;
                fn_plan.emplace(w60c::FinalNormCast16Plan::make(sp));
            } catch (const std::invalid_argument &) {
                fn_plan.reset();
            }
            if (fn_plan.has_value()) {
                if (df2_packed_chain_on && df2_fast_on && sel_hidden_q8 &&
                    (reinterpret_cast<uintptr_t>(xh16) % df2ps0::ALIGN_PACKED_H16) == 0u) {
                    try {
                        df2q4::GemmPlanInput lmi{};
                        lmi.N = Vh; lmi.K = E; lmi.KS = 8;
                        lmi.out_slots = n; lmi.slot0 = 0; lmi.n_rows_out = Vs; lmi.ldy = Vh;
                        lmi.out_f16 = false;
                        lmi.W = hsub_q4; lmi.w_bytes = hsub_q4_bytes;
                        lmi.X = reinterpret_cast<const uint16_t *>(xh16); lmi.x_elems = xh16_elems;
                        lmi.Y_f32 = base; lmi.y_elems = base_elems;
                        lm_q4_packed_plan.emplace(df2q4::GemmPlan::make(lmi));

                        df2fast::SelGateFastPlanInput sgi{};
                        sgi.n_draft = n; sgi.E = E; sgi.R = R; sgi.KS = 8;
                        sgi.preconverted_h16 = true;
                        sgi.W_repacked = sel_hidden_rp; sgi.w_bytes = sel_hidden_rp_bytes;
                        sgi.y_f32 = nullptr; sgi.y_f32_elems = 0;
                        sgi.yh16 = reinterpret_cast<uint16_t *>(xh16); sgi.yh16_elems = xh16_elems;
                        sgi.gate_out = sel_gate; sgi.gate_out_elems = sel_gate_elems;
                        sg_packed_plan.emplace(df2fast::SelGateFastPlan::make(sgi));
                        if (sg_packed_plan->dspreg_plan().KS() != 8) {
                            lm_q4_packed_plan.reset();
                            sg_packed_plan.reset();
                        }
                    } catch (const std::invalid_argument &) {
                        lm_q4_packed_plan.reset();
                        sg_packed_plan.reset();
                    }
                }
                if (lm_q4_packed_plan.has_value() && sg_packed_plan.has_value()) {
                    e.pr("df2_norm_cast16", df2pc::launch_final_norm_cast16_emit_packed(d.q, *fn_plan));
                    lm_cast_ready = true;
                    lm_xh16_packed = true;
                } else {
                    e.pr("df2_norm_cast16", w60c::launch_final_norm_cast16(d.q, *fn_plan));
                    lm_cast_ready = true;
                }
            }
        }
        if (!lm_cast_ready) {
            e.pr("df2_norm", ops::rms_norm(d.q, x, y, f32(onorm), E, B, eps, -1, -1, hsub_q4 ? nullptr : yl));
        }

        // 4. Batched unary LM head over draft slots 1..n ONLY (UN-SOFTCAPPED: SoftcapMode::AfterCorrection!).
        if (hsub_q4 != nullptr) {
            if (lm_xh16_packed) {
                e.pr("df2_lm_head", df2pc::launch_q4_lm_head_packed(d.q, *lm_q4_packed_plan));
            } else {
                if (!lm_cast_ready) {
                    // Win #41: cast y[1..n] -> xh16[0..n-1] (zero-padded to 8 slots), shared by BOTH df2_lm_head and df2_sel_gate!
                    const size_t active = static_cast<size_t>(n) * static_cast<size_t>(E);
                    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(E);
                    const size_t nwg = (total + df2fast::CastPadF32ToH16K::WG - 1u) / df2fast::CastPadF32ToH16K::WG;
                    e.pr("df2_lm_cast", d.q.submit([&](sycl::handler &hd) {
                        hd.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(nwg * df2fast::CastPadF32ToH16K::WG),
                                              sycl::range<1>(df2fast::CastPadF32ToH16K::WG)),
                            df2fast::CastPadF32ToH16K{y + static_cast<size_t>(E), xh16, active, total});
                    }));
                    lm_cast_ready = true;
                }

                df2q4::GemmPlanInput lmi{};
                lmi.N = Vh;
                lmi.K = E;
                lmi.KS = 8;
                lmi.out_slots = n;
                lmi.slot0 = 0;
                lmi.n_rows_out = Vs;
                lmi.ldy = Vh;
                lmi.out_f16 = false;
                lmi.W = hsub_q4;
                lmi.w_bytes = hsub_q4_bytes;
                lmi.X = reinterpret_cast<const uint16_t *>(xh16);
                lmi.x_elems = xh16_elems;
                lmi.Y_f32 = base;
                lmi.y_elems = base_elems;
                e.pr("df2_lm_head", df2q4::launch_gemm_ks<8, false>(d.q, df2q4::GemmPlan::make(lmi)));
            }
        } else if (multi_ok(hv)) {
            const int lx = static_cast<int>(xlane_floats(E));
            if (n == 1) {
                e.pr("df2_lm_head", gemv_v(d.q, hv, yl + static_cast<size_t>(lx), lx, base, Vh, 1, Tune{1, 1}, true));
            } else {
                MultiJobs mj;
                const bool big = df2_fast_on && n > 4;
                const int r_sg = (big && (Vh % 2 == 0)) ? 2 : 1;
                multi_add(mj, hv, yl + static_cast<size_t>(lx), base, r_sg, lx, Vh);
                e.pr("df2_lm_head", gemv_multi_m(d.q, mj, n, true, 1, big));
            }
        } else {
            const W hw{hv.t, hv.p, hv.rb, hv.kind};
            e.mm(hw, y + static_cast<size_t>(E), base, n);
        }

        // 5. Selector pipeline: topk16 -> selector_gate -> selector_score (AfterCorrection, cap=30.0).
        {
            dflash2::TopKPlanInput ti{};
            ti.n_rows = n;
            ti.Vs = Vs;
            ti.ld = Vh;
            ti.logits = base;
            ti.logits_elems = base_elems;
            ti.hmap = hmap;
            ti.hmap_elems = hmap ? hmap_elems : 0;
            ti.cand_ids = cand_ids;
            ti.cand_ids_elems = cand_ids_elems;
            ti.unary = unary;
            ti.unary_elems = unary_elems;
            ti.scratch_val = topk_sv;
            ti.scratch_val_elems = topk_sv_elems;
            ti.scratch_id = topk_si;
            ti.scratch_id_elems = topk_si_elems;
            const dflash2::TopKPlan topk_plan = dflash2::TopKPlan::make(ti, /*require_scratch=*/true);
            e.pr("df2_topk16", dflash2::launch_topk16(d.q, topk_plan));
        }
        if (lm_xh16_packed) {
            e.pr("df2_sel_gate", df2pc::launch_dsp_ffn_reg_packed<8>(d.q, sg_packed_plan->dspreg_plan()));
        } else if (df2_fast_on && sel_hidden_q8) {
            df2fast::SelGateFastPlanInput sgi{};
            sgi.n_draft = n;
            sgi.E = E;
            sgi.R = R;
            sgi.KS = 8;
            sgi.preconverted_h16 = lm_cast_ready;
            sgi.W_repacked = sel_hidden_rp;
            sgi.w_bytes = sel_hidden_rp_bytes;
            sgi.y_f32 = lm_cast_ready ? nullptr : (y + static_cast<size_t>(E));
            sgi.y_f32_elems = lm_cast_ready ? 0 : (y_elems - static_cast<size_t>(E));
            sgi.yh16 = reinterpret_cast<uint16_t *>(xh16);
            sgi.yh16_elems = xh16_elems;
            sgi.gate_out = sel_gate;
            sgi.gate_out_elems = sel_gate_elems;
            sycl::event cast_ev;
            sycl::event gate_ev = df2fast::launch_sel_gate_fast(
                d.q, df2fast::SelGateFastPlan::make(sgi), lm_cast_ready ? nullptr : &cast_ev);
            if (!lm_cast_ready) e.pr("df2_sel_cast", cast_ev);
            e.pr("df2_sel_gate", gate_ev);
        } else {
            dflash2::GatePlanInput gi{};
            gi.n_draft = n;
            gi.hidden_size = E;
            gi.rank = R;
            gi.weight_is_q8 = sel_hidden_q8;
            gi.W = sel_hidden_p;
            gi.w_bytes = sel_hidden_bytes;
            gi.y = y + static_cast<size_t>(E);
            gi.y_elems = y_elems - static_cast<size_t>(E);
            gi.gate = sel_gate;
            gi.gate_elems = sel_gate_elems;
            const dflash2::GatePlan gate_plan = dflash2::GatePlan::make(gi);
            e.pr("df2_sel_gate", dflash2::launch_selector_gate(d.q, gate_plan));
        }
        {
            dflash2::ScorePlanInput si{};
            si.n_draft = n;
            si.rank = R;
            si.vocab_cb = sel_vocab;
            si.anchor_id = anchor_id;
            si.codebook_is_q8 = sel_cb_q8;
            si.softcap = softcap_val;
            si.softcap_mode = softcap_mode;
            si.gate = sel_gate;
            si.gate_elems = sel_gate_elems;
            si.cand_ids = cand_ids;
            si.cand_ids_elems = cand_ids_elems;
            si.unary = unary;
            si.unary_elems = unary_elems;
            si.prev_cb = sel_prev_p;
            si.prev_cb_bytes = sel_prev_bytes;
            si.next_cb = sel_next_p;
            si.next_cb_bytes = sel_next_bytes;
            si.scores = sel_scores;
            si.scores_elems = sel_scores_elems;
            const dflash2::ScorePlan score_plan = dflash2::ScorePlan::make(si);
            e.pr("df2_sel_score",
                 df2_packed_chain_on ? df2pc::launch_sel_score_fast(d.q, score_plan)
                                     : dflash2::launch_selector_score(d.q, score_plan));
        }

        // 6. Exception-safe tiny D2H copy (<= 448 B cand_ids + <= 7,168 B scores = 7.6 KB total) + CPU lattice walk.
        int32_t h_cand[dflash2::MAX_DRAFT * TOP_K];
        float h_scores[dflash2::MAX_DRAFT * TOP_K * TOP_K];
        const size_t cand_n = static_cast<size_t>(n) * TOP_K;
        const size_t score_n = static_cast<size_t>(n) * TOP_K * TOP_K;
        {
            sycl::event ev_cand = d.q.memcpy(h_cand, cand_ids, sizeof(int32_t) * cand_n);
            struct EventFenceGuard {
                sycl::event *ev = nullptr;
                ~EventFenceGuard() {
                    if (ev) {
                        try { ev->wait(); } catch (...) {}
                    }
                }
            } cand_guard{&ev_cand};
            sycl::event ev_scores = d.q.memcpy(h_scores, sel_scores, sizeof(float) * score_n);
            ev_scores.wait_and_throw();
            ev_cand.wait_and_throw();
            cand_guard.ev = nullptr;
            d.check_async();
        }

        const dflash2::WalkParams wp{n, /*n_min=*/0, p_min, /*temp=*/1.0f, /*vocab_limit=*/V};
        const dflash2::WalkResult wr = dflash2::walk_lattice(h_cand, cand_n, h_scores, score_n, wp);
        probs.assign(wr.probs, wr.probs + wr.n_out);
        return std::vector<int32_t>(wr.draft, wr.draft + wr.n_out);
    }
};
#endif // !INK_WIDE_MULTI

// Auto-dispatches DFlash2 vs DSpark from the GGUF header (matches llama.cpp dflash.cpp:40-45).
// Under INK_WIDE_MULTI, DFlash2 kernels are compiled out completely (zero extra kernels in ink_run_multi).
struct AnyDrafter {
    std::unique_ptr<Drafter> dspark;
#ifndef INK_WIDE_MULTI
    std::unique_ptr<DFlash2Drafter> dflash2;
#endif

    AnyDrafter(Engine &e, const std::string &path, const std::vector<int32_t> *extra = nullptr) {
        if (is_dflash2_file(path)) {
#ifndef INK_WIDE_MULTI
            dflash2 = std::make_unique<DFlash2Drafter>(e, path, extra);
#else
            throw std::runtime_error("dflash2: DFlash2 drafter is not compiled in INK_WIDE_MULTI builds; use ink_run");
#endif
        } else {
            dspark = std::make_unique<Drafter>(e, path, extra);
        }
    }

    const char *kind_name() const noexcept {
#ifndef INK_WIDE_MULTI
        return dflash2 ? "DFlash2" : "DSpark";
#else
        return "DSpark";
#endif
    }
    bool is_dflash2() const noexcept {
#ifndef INK_WIDE_MULTI
        return dflash2 != nullptr;
#else
        return false;
#endif
    }
    uint64_t cache_tag() const noexcept { return is_dflash2() ? 2u : 1u; }

    std::vector<int32_t> draft(int P0, const int32_t *t0, int n, int32_t t0h = -1) {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->draft(P0, t0, n, t0h);
#endif
        return dspark->draft(P0, t0, n, t0h);
    }
    void on_accept(int a) {
#ifndef INK_WIDE_MULTI
        if (dflash2) { dflash2->on_accept(a); return; }
#endif
        dspark->r_last = a;
    }
    void clear_pending_inject() noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) dflash2->clear_pending_inject();
#endif
    }
    void reset() {
#ifndef INK_WIDE_MULTI
        if (dflash2) { dflash2->reset(); return; }
#endif
        dspark->r_last = -1;
    }

    // Shared speculation metadata accessed by ink_run.cpp
    KeepTable default_keep(bool legacy = false) const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return legacy ? DFlash2Drafter::QK_LEGACY : DFlash2Drafter::QK;
#else
        (void)legacy;
#endif
        return Drafter::QK;
    }
    KeepTable &keep_ref() noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->keep;
#endif
        return dspark->keep;
    }
    const std::vector<float> &probs() const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->probs;
#endif
        return dspark->probs;
    }
    float &stop_thr_ref() noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->stop_thr;
#endif
        return dspark->stop_thr;
    }
    float &stop_hi_ref() noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->stop_hi;
#endif
        return dspark->stop_hi;
    }

    // Cache / snapshot accessors (DSpark: NL=3 + rrows; DFlash2: NL=5, no rrows)
    int nl() const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return DFlash2Drafter::NL;
#endif
        return Drafter::NL;
    }
    int kd() const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->kd;
#endif
        return dspark->kd;
    }
    int E() const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->E;
#endif
        return dspark->E;
    }
    int kmask(int l) const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->kmask[l];
#endif
        return dspark->kmask[l];
    }
    int64_t min_cache_cnt(int l, int64_t n) const noexcept {
        if (n <= 0) return 0;
#ifndef INK_WIDE_MULTI
        if (dflash2) return std::min<int64_t>(n, DFlash2Drafter::WIN);
#endif
        if (!dspark->full_l[l]) return std::min<int64_t>(n, Drafter::WIN);
        if (dspark->win_full > 0) {
            const int64_t lo = std::max<int64_t>(0, n - dspark->win_full) / 128 * 128;
            return n - lo;
        }
        return n;
    }
    sycl::half *Kc(int l) const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->Kc[l];
#endif
        return dspark->Kc[l];
    }
    sycl::half *Vc(int l) const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->Vc[l];
#endif
        return dspark->Vc[l];
    }
    bool has_rrows() const noexcept { return dspark != nullptr; }
    bool ready_to_save() const noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) return dflash2->has_injected && !dflash2->pending_inj.active;
#endif
        return dspark->r_last >= 0;
    }
    const float *rrows_live() const noexcept {
        return (dspark && dspark->r_last >= 0)
                   ? (dspark->rrows + static_cast<size_t>(dspark->r_last) * static_cast<size_t>(dspark->E))
                   : nullptr;
    }
    float *rrows_base() const noexcept { return dspark ? dspark->rrows : nullptr; }
    void mark_restored(bool has_ctx = true) noexcept {
#ifndef INK_WIDE_MULTI
        if (dflash2) {
            dflash2->clear_pending_inject();
            dflash2->has_injected = has_ctx;
            dflash2->probs.clear();
            return;
        }
#endif
        dspark->r_last = has_ctx ? 0 : -1;
    }
};

} // namespace ink
