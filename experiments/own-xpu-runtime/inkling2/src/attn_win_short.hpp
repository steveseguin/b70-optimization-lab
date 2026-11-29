// attn_win_short.hpp: experimental short-row geometry for fused windowed decode attention. Not included by engine.hpp.
// WG = 512 accepts every row of at most 512 keys and WG = 256 every row of at most 256 keys, including a caller's
// larger configured window. The three heads, CS channel splits and every floating-point operation of attn_win_fused
// are unchanged. Only dead score subgroups, their -INFINITY maxima, unused PV block slots and unused channel scratch
// are removed. Softmax still has 128 lane-strided accumulators per head, the same xor tree and eight ordered partials.
#pragma once
#include "fused.hpp"

namespace ink::fz {

// mr_nk_max is the host-computed maximum row length for mr (rows of different sequences). It is required only when
// win > WG: unlike an ordinary step, whose last position proves the bound on the host, mr itself is device memory.
template <int WG, int CS = 2>
inline sycl::event attn_win_fused_short(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab,
                                        const sycl::half *Vt, int vld, const float *sink, const float *gate, int pos0,
                                        int ntok, int nh, int nkvh, int hd, int ext, int win, float scale, int km,
                                        float *out, int dbg = 0, const SeqRow *mr = nullptr, bool skip = true,
                                        PeOut pe = {}, int mr_nk_max = 0) {
    static_assert(WG == 512 || WG == 256, "attn_win_fused_short: 512- or 256-thread geometry");
    static_assert(CS == 1 || CS == 2, "attn_win_fused_short: one or two channel splits");
    constexpr int G = 3, GH = 3, AW = ops::ATT_WG, HD = 128;
    constexpr int NB = WG / PVB + 1, NS = WG / SG, CH = HD / CS;
    static_assert(AW == 128 && SG == 16 && WG % PVB == 0 && CH % SG == 0 && (NB - 1) * CH <= WG,
                  "attn_win_fused_short: work-group shape");
    using HV16 = sycl::vec<sycl::half, 16>;
    if (hd != HD || nh != nkvh * G || ntok < 1 || win <= 0 || win > 1024 || vld % 16)
        throw std::runtime_error("attn_win_fused_short: unsupported shape");
    if (!mr) {
        if (pos0 < 0) throw std::runtime_error("attn_win_fused_short: negative pos0");
        const std::int64_t p = (std::int64_t)pos0 + (std::int64_t)(ntok - 1);
        const std::int64_t lo = std::max<std::int64_t>(0, p - (std::int64_t)win + 1);
        if (p - lo + 1 > WG) throw std::runtime_error("attn_win_fused_short: row exceeds short geometry");
    } else if (win > WG && (mr_nk_max < 1 || mr_nk_max > WG))
        throw std::runtime_error("attn_win_fused_short: mr_nk_max does not prove every row fits");
    if (dbg != 0) throw std::runtime_error("attn_win_fused_short: diagnostic dbg modes unsupported");
    if (pe.pe && (mr || pe.t0 != 0 || pe.m != ntok || !pe_shape_ok(pe, ntok, nh * HD)))
        throw std::runtime_error("attn_win_fused_short: PE parts shape");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(GH * HD, h), S(GH * WG, h), part(GH * NB * CH, h), red(GH * NS, h),
            st(2 * GH, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nkvh * CS * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS;
            const int t = grp / nkvh, kvh = grp % nkvh;
            const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
            const int l = sgi * SG + lane;
            const int p = mr ? mr[t].pos : pos0 + t, lo = sycl::max(0, p - win + 1), nk = p - lo + 1;
            const sycl::half *Kb = mr ? mr[t].Kc : K, *Vb = mr ? mr[t].Vc : Vt;
            const size_t row0 = (size_t)t * nh + kvh * G;
            for (int i = l; i < GH * HD; i += WG) qs[i] = Q[row0 * HD + i];
            sycl::group_barrier(it.get_group());
            if (!(dbg & 2)) { // thread l is still key lo + l; live lanes have incumbent indices and subgroup order
                const int j = lo + l;
                const bool in = l < nk;
                float sc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
                if (!skip || sycl::any_of_group(sg, in)) {
                    const sycl::half *kr = Kb + (size_t)((in ? j : p) & km) * nkvh * HD + kvh * HD;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const HV16 kk = *(const HV16 *)(kr + d0);
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = (float)kk[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                }
                const int dist = p - j;
#pragma unroll
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * scale;
                    if (in && dist < ext) v = v + tab[(row0 + g) * ext + dist];
                    v = in ? v : -INFINITY;
                    S[g * WG + l] = v;
                    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) red[g * NS + sgi] = m;
                }
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) {
                // Omitted incumbent entries are all -INFINITY: nk >= 1 and each omitted score subgroup is past nk.
                // fmax(x, -INFINITY) is exactly x, including either sign of zero; no finite maximum changes.
                float mx = -INFINITY;
                for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
                st[l] = sycl::fmax(mx, sink[row0 + l]);
            }
            sycl::group_barrier(it.get_group());
            // At WG = 256 the first 128 threads run a second head after the first pass. Every pass still consists of
            // whole 16-lane subgroups; a = w % AW and the xor reduction order are exactly the incumbent's.
            for (int w = l; w < GH * AW; w += WG) {
                const int g = w / AW, a = w % AW;
                const float mx = st[g];
                float acc = 0.0f;
                for (int i = a; i < nk; i += AW) {
                    const float e = sycl::exp(S[g * WG + i] - mx);
                    S[g * WG + i] = e;
                    acc += e;
                }
                acc = sg_sum(sg, acc);
                if (lane == 0) red[g * NS + a / SG] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) {
                float tt = 0.0f;
                for (int i = 0; i < AW / SG; ++i) tt += red[l * NS + i];
                st[GH + l] = 1.0f / (tt + sycl::exp(sink[row0 + l] - st[l]));
            }
            sycl::group_barrier(it.get_group());
            const int nb = p / PVB - lo / PVB + 1;
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
            // lc is the channel inside this CS work-group. Packing part by lc removes channels owned by the other
            // split, but does not change a key index, a product, an accumulator or the ascending block fold.
            auto block = [&](int bi, int lc) {
                const int c = cs * CH + lc;
                const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
                const sycl::half *vr = Vb + (size_t)(kvh * HD + c) * vld;
                float acc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
                if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                    for (int j0 = 0; j0 < PVB; j0 += SG) {
                        const HV16 vv = *(const HV16 *)(vr + ((kb + j0) & km));
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + kb + j0 + lane - lo] * iv[g];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float vf = (float)vv[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    }
                } else if (ja <= jb) {
                    for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                        const int g0 = kb + j0;
                        if (g0 >= ja && g0 + SG - 1 <= jb) {
                            const HV16 vv = *(const HV16 *)(vr + (g0 & km));
                            float pv[GH];
#pragma unroll
                            for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + g0 + lane - lo] * iv[g];
#pragma unroll
                            for (int u = 0; u < SG; ++u) {
                                const float vf = (float)vv[u];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                            }
                        } else {
                            for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                                const float vf = (float)vr[j & km];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], (S[g * WG + j - lo] * iv[g]), vf);
                            }
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
            };
            if (!(dbg & 1) && l < sycl::min(nb, NB - 1) * CH) {
                const int bi = l / CH, lc = l % CH;
                block(bi, lc);
                if (nb == NB && bi == 0) block(NB - 1, lc);
            }
            sycl::group_barrier(it.get_group());
            for (int w = l; w < GH * CH; w += WG) {
                const int g = w / CH, lc = w % CH, c = cs * CH + lc;
                float acc = 0.0f;
                for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + lc];
                const size_t i = (row0 + g) * HD + c;
                const float v = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
                out[i] = v;
                if (pe.pe) pe_store(pe, t, (int)(i - (size_t)t * nh * HD), v);
            }
        });
    });
}

} // namespace ink::fz
