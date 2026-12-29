#pragma once
// Wave-25W Track A: XMX (FP16 DPAS) wide attention on the Q8 KV caches of xe2_swa_relpe_q8.hpp, 3 query heads per KV
// head (Inkling-2-Mini Wide). Same caches, same arguments, same results up to rounding (not 0-ULP): non-lossless mode only.
//
// K (positions x channels) and Vt (channels x positions) are row-major INT8, so 64 x 16 tiles come from LSC 2D block loads
// and enter the DPAS as exact FP16 rows. The other operand (Q for the scores, P * V scale for P.V) is split into two FP16
// planes, value = hi + lo, in separate output columns of the same DPAS: FP32-like accuracy at no extra DPAS cost.
// The relative-position bias rows are split the same way.
//
// WinXmxK:  Ring9 windowed attention; one work-group per (row, KV head); a thread owns 64 cache positions for the scores,
//           softmax and P.V. (The same tiles for the full layers' block parts measured 0-6 % slower than WideFlashPartQ8K,
//           which already shares K / V across the three query heads and runs at DRAM speed: not kept.)
// PrepK4:   WidePrepQ8K for 4 taps as one-thread work-groups with structured gathers / scatters.
#include "xe2_swa_relpe_q8.hpp"

#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>

namespace b70::swa_relpe_q8::xmxd {
namespace es = sycl::ext::intel::esimd;
using hf = sycl::half;
inline constexpr int GQ = 3, BP = 64, RELW = 16;
inline constexpr float P_SCALE = 32768.0f;  // |V| <= sqrt(128) after its RMS norm, so P * V_sc * 2^15 < 2^12
inline constexpr uint32_t SLM_B = HD / 2 * 64;  // Q in VNNI order: [64 channel pairs][16 columns][2]

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// x = hi + lo in FP16
template <int N>
ESIMD_INLINE void split_hf(es::simd<float, N> x, es::simd<hf, N> &hi, es::simd<hf, N> &lo) SYCL_ESIMD_FUNCTION {
    hi = es::simd<hf, N>(x);
    lo = es::simd<hf, N>(x - es::simd<float, N>(hi));
}

// VNNI rows [k0, k0 + 4) of the Q operand; columns 0..2 hi, 4..6 lo
ESIMD_INLINE void q_rows(const float *q, int k0) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 128> b = hf(0.0f);
    auto bd = b.template bit_cast_view<uint32_t>();
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        es::simd<hf, 8> hi, lo;
        split_hf<8>(es::block_load<float, 8>(q + g * HD + k0 * 2, es::properties{es::alignment<4>}), hi, lo);
        bd.template select<4, 16>(g) = hi.template bit_cast_view<uint32_t>();
        bd.template select<4, 16>(4 + g) = lo.template bit_cast_view<uint32_t>();
    }
    es::slm_block_store<float, 64>(k0 * 64, b.template bit_cast_view<float>().read());
}

// scores of the 64 positions [kb, kb + 64) of one KV head for its three query heads, s[g * 64 + i]; positions outside
// [lo, p] get -inf. cb = cache position of kb.
ESIMD_INLINE void score64(const int8_t *K, const float *Ks, int vld, int kd, int nkvh, int kvh, int cb, int kb, int lo, int p,
                          float scale, int ext, const float *rb, const float *rc, es::simd<float, GQ * BP> &s) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 128> rbm = hf(0.0f);  // Rc operand: 8 pairs x 16 columns
    es::simd<hf, 256> rv = hf(0.0f);
    {
        auto rd = rv.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            es::simd<hf, 16> hi, lo2;
            split_hf<16>(es::block_load<float, 16>(rc + g * RELW, es::properties{es::alignment<4>}), hi, lo2);
            rd.template select<8, 16>(g) = hi.template bit_cast_view<uint32_t>();
            rd.template select<8, 16>(4 + g) = lo2.template bit_cast_view<uint32_t>();
        }
    }
#pragma unroll 1
    for (int r0 = 0; r0 < BP; r0 += 16) {
        es::simd<float, 256> acc = 0.0f;
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            es::simd<int8_t, 1024> k = es::load_2d<int8_t, 64, 16>(K, kd - 1, vld - 1, kd - 1, kvh * HD + half * 64, cb + r0);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                es::simd<hf, 256> bq;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    es::simd<float, 64> f = es::slm_block_load<float, 64>((half * 4 + d) * 512 + j * 256);
                    bq.template select<128, 1>(j * 128) = f.template bit_cast_view<hf>();
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    es::simd<hf, 128> a;
#pragma unroll
                    for (int r = 0; r < 8; ++r) a.template select<16, 1>(r * 16) = k.template select<16, 1>((t * 8 + r) * 64 + d * 16);
                    acc.template select<128, 1>(t * 128) =
                        es::xmx::dpas<8, 8, float>(es::simd<float, 128>(acc.template select<128, 1>(t * 128)), bq, a);
                }
            }
        }
        // K scale of each position, then the bias
        const es::simd<uint32_t, 16> idx(0u, 1u);
        const es::simd<uint32_t, 16> off = (es::simd<uint32_t, 16>(uint32_t(cb + r0)) + idx) * uint32_t(nkvh * 4) + uint32_t(kvh * 4);
        const es::simd<float, 16> ks = es::gather<float, 16>(Ks, off) * scale;
        const int dmax = p - (kb + r0);  // distance of the first position; the later ones are nearer
        es::simd<float, 256> bias = 0.0f;
        if (dmax >= 0 && dmax - 15 < ext) {
            es::simd<float, 256> rows;  // rows[i] = rel_bias[dmax - i]
            if (dmax >= 15 && dmax < ext) {
                es::simd<float, 256> up;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    up.template select<64, 1>(j * 64) = es::block_load<float, 64>(rb + (dmax - 15 + j * 4) * RELW);
#pragma unroll
                for (int i = 0; i < 16; ++i) rows.template select<16, 1>(i * 16) = up.template select<16, 1>((15 - i) * 16);
            } else {
#pragma unroll 1
                for (int i = 0; i < 16; ++i) {
                    const int dist = dmax - i;
                    es::simd<float, 16> row = 0.0f;
                    if (dist >= 0 && dist < ext) row = es::block_load<float, 16>(rb + dist * RELW);
                    rows.template select<16, 1>(i * 16) = row;
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                es::simd<hf, 128> hi, lo2;
                split_hf<128>(rows.template select<128, 1>(t * 128), hi, lo2);
                es::simd<float, 128> b = es::xmx::dpas<8, 8, float, float, hf, hf>(es::simd<float, 128>(0.0f), rv, hi);
                bias.template select<128, 1>(t * 128) = es::xmx::dpas<8, 8, float>(b, rv, lo2);
            }
        }
        es::simd<float, 64> v;  // [position][4]
#pragma unroll
        for (int r = 0; r < 16; ++r)
            v.template select<4, 1>(r * 4) = (acc.template select<4, 1>(r * 16) + acc.template select<4, 1>(r * 16 + 4)) * ks[r] +
                                             (bias.template select<4, 1>(r * 16) + bias.template select<4, 1>(r * 16 + 4));
        const es::simd<int32_t, 16> pos = es::simd<int32_t, 16>(0, 1) + (kb + r0);
        const es::simd_mask<16> dead = (pos < lo) | (pos > p);
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            es::simd<float, 16> x = v.template select<16, 4>(g);
            x.merge(-INFINITY, dead);
            s.template select<16, 1>(g * BP + r0) = x;
        }
    }
}

// P.V of 64 positions: pv [g * 64 + i] = P * V scale * 2^15; put(channel chunk, [16 channels][4]) receives the sums
template <class Put>
ESIMD_INLINE void value64(const int8_t *V, int vld, int kd, int kvh, int cb, es::simd<float, GQ * BP> &pv, Put put) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 1024> b = hf(0.0f);  // 32 pairs x 16 columns
    auto bd = b.template bit_cast_view<uint32_t>();
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        es::simd<hf, 64> hi, lo;
        split_hf<64>(pv.template select<64, 1>(g * BP), hi, lo);
        bd.template select<32, 16>(g) = hi.template bit_cast_view<uint32_t>();
        bd.template select<32, 16>(4 + g) = lo.template bit_cast_view<uint32_t>();
    }
#pragma unroll 1
    for (int c0 = 0; c0 < HD; c0 += 16) {
        es::simd<int8_t, 1024> v = es::load_2d<int8_t, 64, 16>(V, vld - 1, kd - 1, vld - 1, cb, kvh * HD + c0);
        es::simd<float, 256> acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                es::simd<hf, 128> a;
#pragma unroll
                for (int r = 0; r < 8; ++r) a.template select<16, 1>(r * 16) = v.template select<16, 1>((t * 8 + r) * 64 + d * 16);
                acc.template select<128, 1>(t * 128) = es::xmx::dpas<8, 8, float>(
                    es::simd<float, 128>(acc.template select<128, 1>(t * 128)), es::simd<hf, 256>(b.template select<256, 1>(d * 256)), a);
            }
        es::simd<float, 64> o;
#pragma unroll
        for (int r = 0; r < 16; ++r) o.template select<4, 1>(r * 4) = acc.template select<4, 1>(r * 16) + acc.template select<4, 1>(r * 16 + 4);
        put(c0, o);
    }
}

ESIMD_INLINE es::simd<float, 4> max3(es::simd<float, GQ * BP> &s) SYCL_ESIMD_FUNCTION {
    es::simd<float, 4> m = -INFINITY;
#pragma unroll
    for (int g = 0; g < GQ; ++g) m[g] = es::hmax<float, float, BP>(es::simd<float, BP>(s.template select<BP, 1>(g * BP)));
    return m;
}

struct WinXmxK : Props {
    static constexpr int NTMAX = 17;
    static constexpr uint32_t MX = SLM_B, SU = MX + 20 * 16, AC = SU + 20 * 16 + 64 * 6, SLM = AC + NTMAX * HD * 16;
    WideAttnQ8Args a;
    int kd, qld, sld;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const auto &h = a.h;
        const int tid = (int)it.get_local_id(0), nt = (int)it.get_local_range(0), grp = (int)it.get_group(0);
        const int t = grp / h.nkvh, kvh = grp % h.nkvh, vld = a.kv.vld;
        const es::simd<int32_t, 4> rw = es::block_load<int32_t, 4>(reinterpret_cast<const int32_t *>(h.rows + t), es::properties{es::alignment<4>});
        const int slot = rw[0], p = rw[1], lo = p >= h.win ? p - h.win + 1 : 0;
        const size_t row = (size_t)t * h.nh + kvh * GQ, so = (size_t)slot * a.kv.slot_elems, ss = (size_t)slot * a.kv.slot_scales;
        const float *q = h.Q + (size_t)t * qld + kvh * GQ * HD;
        const int kb = (lo / BP + tid) * BP, cb = ring9_slot(kb);
        const bool live = kb <= p;
        for (int k = tid * 4; k < HD / 2; k += nt * 4) q_rows(q, k);
        if (tid == 0) {
            es::slm_block_store<float, 16>(MX + 64 * 4, es::simd<float, 16>(-INFINITY));
            es::slm_block_store<float, 16>(SU + 64 * 4, es::simd<float, 16>(0.0f));
        }
        es::barrier();
        es::simd<float, GQ * BP> s = -INFINITY;
        if (live) score64(a.kv.K_q8 + so, a.kv.K_sc + ss, vld, kd, h.nkvh, kvh, cb, kb, lo, p, h.scale, h.ext, h.rel_bias, h.Rc + row * RELW, s);
        es::slm_block_store<float, 4>(MX + tid * 16, max3(s));
        es::barrier();
        es::simd<float, 4> sink = es::block_load<float, 4>(h.sink + (size_t)t * sld + kvh * GQ - (kvh ? 1 : 0), es::properties{es::alignment<4>});
        es::simd<float, 4> mx = sink;
        if (kvh) mx.template select<3, 1>(0) = es::simd<float, 3>(sink.template select<3, 1>(1));
        const es::simd<float, 4> snk = mx;
        for (int i = 0; i < nt; ++i) mx = es::max(mx, es::slm_block_load<float, 4>(MX + i * 16));
        es::simd<float, 4> sum = 0.0f;
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            es::simd<float, BP> e = es::exp(es::simd<float, BP>(s.template select<BP, 1>(g * BP)) - (float)mx[g]);
            s.template select<BP, 1>(g * BP) = e;
            sum[g] = es::reduce<float>(e, std::plus<>());
        }
        es::slm_block_store<float, 4>(SU + tid * 16, sum);
        es::barrier();
        es::simd<float, 4> den = es::exp(snk - mx);
        for (int i = 0; i < nt; ++i) den += es::slm_block_load<float, 4>(SU + i * 16);
        if (live) {
            const es::simd<float, 4> iv = P_SCALE / den;
            const es::simd<float, BP> vs = es::block_load<float, BP>(a.kv.V_sc + ss + kvh * vld + cb);
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const es::simd<float, BP> e = s.template select<BP, 1>(g * BP);
                es::simd<float, BP> x = e * vs * (float)iv[g];
                x.merge(0.0f, e == 0.0f);  // positions outside the window may hold any V scale, NaN included
                s.template select<BP, 1>(g * BP) = x;
            }
            value64(a.kv.Vt_q8 + so, vld, kd, kvh, cb, s, [&](int c0, es::simd<float, 64> o) SYCL_ESIMD_FUNCTION {
                es::slm_block_store<float, 64>(AC + tid * HD * 16 + c0 * 16, o);
            });
        }
        es::barrier();
        const int nl = p / BP - lo / BP + 1;
        for (int c0 = tid * 16; c0 < HD; c0 += nt * 16) {
            es::simd<float, 64> acc = 0.0f;
            for (int i = 0; i < nl; ++i) acc += es::slm_block_load<float, 64>(AC + i * HD * 16 + c0 * 16);
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const size_t i = (row + g) * HD + c0;
                const es::simd<float, 16> gate = es::block_load<float, 16>(h.gate + i, es::properties{es::alignment<4>});
                const es::simd<float, 16> x = es::simd<float, 16>(acc.template select<16, 4>(g)) * (1.0f / P_SCALE) / (1.0f + es::exp(-gate));
                es::block_store<float, 16>(h.out + i, x, es::properties{es::alignment<4>});
            }
        }
    }
};

// Threads [0, nq): Q row (clip, optional tau) and its bias row; then nk K rows and nk V rows (convolution, state shift,
// clip / RMS norm, Q8 store by the rule of xe2_swa_relpe_q8.hpp).
struct PrepK4 : Props {
    static constexpr int NS = 3, N = 32;
    WidePrepQ8Args a;
    int nq, nk, qld, kvld, rld, kd;
    ESIMD_INLINE static float clip(float tot, float thr) SYCL_ESIMD_FUNCTION {
        const es::simd<float, 1> n = es::sqrt(es::simd<float, 1>(tot)) + 1e-6f;
        const es::simd<float, 1> f = es::max(es::min(es::simd<float, 1>(thr / n), 1.0f), 0.0f);
        return f[0];
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr es::properties al{es::alignment<4>};
        const auto &p = a.p;
        const int id = (int)it.get_global_id(0);
        if (id < nq) {
            const int t = id / p.nh, h = id % p.nh;
            const float tf = p.full ? p.tau[p.rows[t].pos] : 1.0f;
            float *qr = p.Q + (size_t)t * qld + (size_t)h * HD;
            es::simd<float, HD> v;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                v.template select<64, 1>(i * 64) = es::block_load<float, 64>(qr + i * 64, al) * es::block_load<float, 64>(p.q_clip + (size_t)h * HD + i * 64, al);
            es::simd<float, HD> sq = v * v;
            v *= clip(es::reduce<float>(sq, std::plus<>()), p.qk_clip) * tf;
#pragma unroll
            for (int i = 0; i < 2; ++i) es::block_store<float, 64>(qr + i * 64, v.template select<64, 1>(i * 64), al);
            es::simd<float, 16> r = es::block_load<float, 16>(p.R + (size_t)t * rld + (size_t)h * 16, al) *
                                    es::block_load<float, 16>(p.rel_clip + (size_t)h * 16, al);
            es::simd<float, 16> r2 = r * r;
            r *= clip(es::reduce<float>(r2, std::plus<>()), p.rel_clip_thr) * tf;
            es::block_store<float, 16>(p.Rc + ((size_t)t * p.nh + h) * 16, r, al);
            return;
        }
        const bool isv = id - nq >= nk;
        const int g = id - nq - (isv ? nk : 0), t = g / p.nkvh, h = g % p.nkvh;
        const es::simd<int32_t, 4> rw = es::block_load<int32_t, 4>(reinterpret_cast<const int32_t *>(p.rows + t), al);
        const int slot = rw[0], pos = rw[1], par = rw[2], cb = h * HD, soff = (isv ? kd : 0) + cb;
        const float *xr = (isv ? p.Vr : p.Kr) + (size_t)t * kvld + cb, *wc = (isv ? p.v_conv : p.k_conv) + (size_t)cb * 4;
        const float *si = p.st + ((size_t)par * p.slots + slot) * p.st_slot + p.st_app + (size_t)soff * NS;
        float *so = p.st + ((size_t)(par ^ 1) * p.slots + slot) * p.st_slot + p.st_app + (size_t)soff * NS;
        es::simd<float, 4> dt = 0.0f;
        if (p.full) dt = es::block_load<float, 4>((isv ? p.dynV : p.dynK) + (size_t)t * p.nkvh * 4 + (size_t)h * 4, al);
        const es::simd<uint32_t, N> lane(0u, 1u);
        es::simd<float, HD> v;
#pragma unroll
        for (int c = 0; c < HD; c += N) {
            const es::simd<uint32_t, N> o3 = (lane + uint32_t(c)) * 12u, o4 = (lane + uint32_t(c)) * 16u;
            es::simd<float, N * 4> w;
            w.template select<N * 3, 1>(0) = es::gather<float, N * 3, 3>(si, o3);
            w.template select<N, 1>(N * 3) = es::block_load<float, N>(xr + c, al);
            const es::simd<float, N * 4> cw = es::gather<float, N * 4, 4>(wc, o4);
            es::scatter<float, N * 3, 3>(so, o3, es::simd<float, N * 3>(w.template select<N * 3, 1>(N)));
            es::simd<float, N * 4> wcw = w * cw;
            es::simd<float, N> s = wcw.template select<N, 1>(0);
#pragma unroll
            for (int i = 1; i < 4; ++i) s += wcw.template select<N, 1>(i * N);
            if (p.full)
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) s += w.template select<N, 1>((3 - lag) * N) * (float)dt[lag];
            v.template select<N, 1>(c) = (w.template select<N, 1>(N * 3) + s) * p.kv_scale;
        }
        es::simd<float, HD> sq = v * v;
        const float tot = es::reduce<float>(sq, std::plus<>());
        float f;
        if (isv) { const es::simd<float, 1> n = es::sqrt(es::simd<float, 1>(tot / HD + p.eps)); f = 1.0f / (float)n[0]; }
        else f = clip(tot, p.qk_clip);
        v *= f;
        const float am = es::hmax<float, float, HD>(es::abs(v));
        const bool nz = am > Q8_TINY;
        const float scale = nz ? am * (1.0f / 127.0f) : 0.0f, inv = nz ? 127.0f / am : 0.0f;
        es::simd<float, HD> qf = es::rnde<float, HD>(es::simd<float, HD>(es::min(es::max(es::simd<float, HD>(v * inv), -127.0f), 127.0f)));
        es::simd<int8_t, HD> qi = es::simd<int32_t, HD>(qf);
        const int cp = a.kv.ring9 ? ring9_slot(pos) : pos;
        const size_t e0 = (size_t)slot * a.kv.slot_elems, s0 = (size_t)slot * a.kv.slot_scales;
        if (isv) {
            int8_t *vd = a.kv.Vt_q8 + e0 + (size_t)cb * a.kv.vld + cp;
#pragma unroll
            for (int c = 0; c < HD; c += N)
                es::scatter<int8_t, N>(vd, (lane + uint32_t(c)) * uint32_t(a.kv.vld), es::simd<int8_t, N>(qi.template select<N, 1>(c)));
            es::block_store<float, 1>(a.kv.V_sc + s0 + (size_t)h * a.kv.vld + cp, es::simd<float, 1>(scale), al);
        } else {
            es::block_store<int8_t, HD>(a.kv.K_q8 + e0 + (size_t)cp * kd + cb, qi, es::properties{es::alignment<16>});
            es::block_store<float, 1>(a.kv.K_sc + s0 + (size_t)cp * p.nkvh + h, es::simd<float, 1>(scale), al);
        }
    }
};
} // namespace b70::swa_relpe_q8::xmxd
#endif

namespace b70::swa_relpe_q8 {
// Drop-in forms of launch_wide_prep_q8 and launch_wide_attn_window_q8<3>. Shapes outside the measured range keep those
// kernels: prep takes the fast path for full layers at 9..32 rows (windowed layers measured flat), the window for 4..32
// rows whose deepest row has a full 1,024-key window on a Ring9 cache.
inline void launch_wide_prep_q8_fast(sycl::queue &q, const WidePrepQ8Args &qa) {
#ifndef B70_XE_LPG
    const auto &a = qa.p;
    if (a.full && a.nrows >= 9 && a.nrows <= 32 && a.nh == 24 && a.nkvh == 8 && a.nr == 16 && a.ktaps == 4 && a.slots >= 1) {
        const char *who = "launch_wide_prep_q8_fast";
        detail::need(q.is_in_order(), who, "needs an in-order queue");
        detail::need(a.Q && a.q_clip && a.Kr && a.Vr && a.k_conv && a.v_conv && a.R && a.Rc && a.rel_clip && a.rows && a.st, who, "null tensor");
        detail::need(!a.full || (a.tau && a.dynK && a.dynV), who, "full layers need tau and dynamic taps");
        detail::check_cache_q8(qa.kv, a.nkvh, who);
        const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, kvld = a.kv_ld > 0 ? a.kv_ld : kd, rld = a.r_ld > 0 ? a.r_ld : a.nh * a.nr;
        detail::need(qld >= a.nh * HD && kvld >= kd && rld >= a.nh * a.nr, who, "row strides");
        detail::need(a.st_app <= a.st_slot && (size_t)6 * kd <= a.st_slot - a.st_app, who, "states");
        const int nq = a.nrows * a.nh, nk = a.nrows * a.nkvh;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(nq + 2 * nk), 1), xmxd::PrepK4{{}, qa, nq, nk, qld, kvld, rld, kd}));
        return;
    }
#endif
    launch_wide_prep_q8(q, qa);
}
inline void launch_wide_attn_window_q8_fast(sycl::queue &q, const WideAttnQ8Args &qa, int max_pos) {
#ifndef B70_XE_LPG
    const auto &a = qa.h;
    if (a.nrows >= 4 && a.nrows <= 32 && a.nh == 24 && a.nkvh == 8 && a.nr == 16 && a.win == 1024 && a.ext == 1024 && qa.kv.ring9 && max_pos >= a.win - 1 &&
        detail::aligned_to(qa.kv.K_q8, 64) && detail::aligned_to(qa.kv.Vt_q8, 64) && qa.kv.slot_elems % 64 == 0) {
        const char *who = "launch_wide_attn_window_q8_fast";
        detail::need(q.is_in_order(), who, "needs an in-order queue");
        detail::check_wide_attn_q8(qa, 3, max_pos, who);
        const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
        constexpr size_t nt = xmxd::WinXmxK::NTMAX;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(a.nrows) * a.nkvh * nt, nt), xmxd::WinXmxK{{}, qa, kd, qld, sld}));
        return;
    }
#endif
    launch_wide_attn_window_q8<3>(q, qa, max_pos);
}
} // namespace b70::swa_relpe_q8
