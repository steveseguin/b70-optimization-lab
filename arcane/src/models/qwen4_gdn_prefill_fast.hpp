#pragma once
// Wave-26R: single-launch chunkwise WY Gated DeltaNet prefill on Xe2 XMX DPAS, S = 128, BT = 32.
//
// Same contract as GdnXmxChunkPrepKernel + GdnXmxSeqKernel (xe2_gdn_xmx.hpp): per v-head h_v, state S[j = V dim][d = K dim]
// stored ssm_state[(h_v * 128 + j) * 128 + d], updated in place (or written to dst), and
//   S <- exp(g_m) S ; delta = beta_m (v_m - S k_m) ; S <- S + delta k_m^T ; out_m = q_scale S q_m,
// with q_scale = 1 / sqrt(128).
//
// Design (BMG-G31 / 128 KiB SLM):
// - One work-group per v-head (kBlocks = 32 XMX threads x 4 rows = 128 v-dims, + 16 tile builders + 8 chunk prep threads = 56 threads).
// - Zero global scratch (rk.d_gdn_norm is untouched) and 30 launches/step instead of 60.
// - Chunk size BT = 32 (4x fewer sequential barriers than BT = 16), using two 16x16 blocks solved via block-triangular
//   inverse (N0, M10, N1) and (P0, P10, P1).
// - Precision: single-pass FP16 XMX DPAS operands (no hi/lo split) for Gram K K^T / Q K^T (from FP16-rounded K^T/Q^T),
//   U/W/O projections, and state update, with FP32 state, FP32 accumulation, and FP32 decay products, gate/beta scaling,
//   and triangular inversion. Approximate (relative L2 ~4.2e-4 vs FP32 sequential GDN reference on normal inputs);
//   strictly disabled in Lossless and verify modes.
// - Runtime toggle: B70_QWEN4_GDN_FAST (default 1; =0 restores exact GdnXmxChunkPrepKernel + GdnXmxSeqKernel).
//   Explicit B70_GDN_XMX_PREC overrides this path in qwen4_graph.hpp.
// - Wave-26Z: Q, K, V and out may be FP16 (T = half). At 2048 rows the FP32 ones are 100 MB per launch, whose bare copy
//   already takes 3/4 of the kernel's time. Q and K were rounded to FP16 here anyway, so only V and out lose bits.
//   The state and all accumulators stay FP32. See qwen4_gdn_step_fast.hpp for the producer and the readers.
#include "device.hpp"
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#ifndef B70_XE_LPG
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::qwen4_gdn_fast {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using hf = sycl::half;
using f16v = es::simd<float, 16>;

template <class T>                 // float, or half (Wave-26Z)
struct ArgsT {
    const T* Q = nullptr;          // [M][H_k][128]
    const T* K = nullptr;          // [M][H_k][128]
    const T* V = nullptr;          // [M][H_v][128]
    const float* g = nullptr;      // [M][H_v] (decay gate <= 0)
    const float* beta = nullptr;   // [M][H_v]
    const float* state = nullptr;  // [H_v][128 v][128 k]
    float* dst = nullptr;          // same shape, may alias state
    T* out = nullptr;              // [M][H_v][128]
    int M = 0;
    int H_k = 0;
    int H_v = 0;
    int hv_off = 0;
    int hf_v_per_k = 0;
};
using Args = ArgsT<float>;

// FP32 -> FP16. Finite values beyond the FP16 range become +-65504; Inf and NaN stay what they are.
template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<hf, N> to_half(es::simd<float, N> v) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu, top = (u & 0x80000000u) | 0x477fe000u;
    u.merge(top, (a > 0x477fe000u) & (a < 0x7f800000u));
    const es::simd<float, N> c = u.template bit_cast_view<float>();
    return es::simd<hf, N>(c);
}

inline bool enabled() {
    static const bool on = [] {
        const char* s = std::getenv("B70_QWEN4_GDN_FAST");
        if (!s || !*s) return true;
        auto eq_ci = [](const char* a, const char* b) {
            for (; *a && *b; ++a, ++b) {
                if (std::tolower(static_cast<unsigned char>(*a)) != static_cast<unsigned char>(*b)) return false;
            }
            return *a == *b;
        };
        return !eq_ci(s, "0") && !eq_ci(s, "false") && !eq_ci(s, "off") && !eq_ci(s, "no");
    }();
    return on;
}

// exp(x) for x <= 0 (Cephes polynomial, <= 2 ulp), zero below FLT_MIN.
SYCL_ESIMD_FUNCTION inline es::simd<float, 32> exp32(es::simd<float, 32> x) {
    x = es::max(x, es::simd<float, 32>(-104.f));
    const es::simd<float, 32> n = es::rnde<float>(x * 1.44269504088896341f);
    es::simd<float, 32> r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    es::simd<float, 32> p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const es::simd<float, 32> y = p * (r * r) + r + 1.f;
    const es::simd<int, 32> ni = es::convert<int>(n);
    es::simd<int, 32> bits = (ni + 127) << 23;
    es::simd<float, 32> res = y * bits.bit_cast_view<float>();
    res.merge(es::simd<float, 32>(0.f), ni < -126);
    return res;
}

// `#pragma unroll` leaves part of a triangular loop as a real loop with indirect register access. This never does.
template <int I, int N, class F>
SYCL_ESIMD_FUNCTION inline __attribute__((always_inline)) void each(const F& f) {
    if constexpr (I < N) { f(std::integral_constant<int, I>{}); each<I + 1, N>(f); }
}

template <int kBlocks = 32, class Io = float>   // 4-row state blocks per work-group: 32 = whole 128-row head
struct Kernel {
    static constexpr bool kHalf = std::is_same_v<Io, hf>;
    static_assert(kBlocks == 32, "kOut/flush assume one work-group owns the full 128-row head");
    static constexpr int kChunk = 32;
    static constexpr int kBuild = 16, kPrep = 8, kLead = 3, kPf = 1, kPfV = 1;
    static constexpr int kThreads = kBlocks + kBuild + kPrep;
    static constexpr int kGroups = 32 / kBlocks;      // 1 per head
    // SLM layout (121,856 B <= 128 KiB):
    //   K^T and Q^T tiles (VNNI over k) [k / 16][t / 16], 4 slots: built in interval c - 3, last read in c.
    //   2 slots each: K tiles (VNNI over t), prep record, and finished output rows [t][128].
    static constexpr uint32_t kTile = 512;
    static constexpr uint32_t kKT = 0, kQT = 16 * kTile, kBuildSlot = 32 * kTile;
    static constexpr uint32_t kKD = 4 * kBuildSlot;
    static constexpr uint32_t kRec = kKD + 16 * kTile;
    static constexpr uint32_t kN0 = kRec, kM10 = kRec + 512, kN1 = kRec + 1024, kP0 = kRec + 1536, kP10 = kRec + 2048, kP1 = kRec + 2560;
    static constexpr uint32_t kGam = kRec + 3072, kBeta = kGam + 128, kKde = kGam + 256;
    static constexpr uint32_t kSlot = kGam + 512 - kKD;
    static constexpr uint32_t kOut = kKD + 2 * kSlot, kOutSlot = 32 * 512;
    static constexpr uint32_t kSlm = kOut + 2 * kOutSlot;
    static constexpr float kScale = 0.08838834764831845f;   // 1 / sqrt(128)
    static_assert(kSlm == 121856u && kSlm <= 128u * 1024u);
    static constexpr auto kC = esx::cache_hint::cached;
    static constexpr auto kU = esx::cache_hint::uncached;

    ArgsT<Io> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    struct Surf { const Io* p; unsigned h, pitch; };
    static constexpr unsigned kW = 128u * 4u - 1u, kWio = 128u * sizeof(Io) - 1u;   // of the state, and of Q, K, V, out

    // [8 k][16 t] of a [t][k] surface; rows past the end read as zero.
    static SYCL_ESIMD_FUNCTION inline es::simd<float, 128> load_t(const Surf& s, int k, int t) {
        es::simd<uint32_t, 128> u = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
            reinterpret_cast<const uint32_t*>(s.p), kWio, s.h, s.pitch, k, t);
        return u.bit_cast_view<float>().read();
    }
    static SYCL_ESIMD_FUNCTION inline es::simd<float, 128> load_v(const Surf& s, int row, int c) {
        if constexpr (kHalf) {   // two columns per dword
            es::simd<uint32_t, 64> u = esx::lsc_load_2d<uint32_t, 2, 32, 1, true, false>(
                reinterpret_cast<const uint32_t*>(s.p), kWio, s.h, s.pitch, row / 2, c * kChunk);
            auto x = u.template bit_cast_view<hf>();
            es::simd<float, 128> v;
            each<0, 4>([&](auto J) SYCL_ESIMD_FUNCTION {
                v.template select<32, 1>(J * 32) = es::simd<float, 32>(x.template select<32, 2>((J >> 1) * 64 + (J & 1)));
            });
            return v;
        } else {
            es::simd<uint32_t, 128> u = esx::lsc_load_2d<uint32_t, 4, 32, 1, true, false>(
                reinterpret_cast<const uint32_t*>(s.p), kWio, s.h, s.pitch, row, c * kChunk);
            return u.bit_cast_view<float>().read();
        }
    }
    // rows (2i, 2i + 1) -> VNNI pairs.
    template <int R>
    static SYCL_ESIMD_FUNCTION inline es::simd<hf, R * 16> vnni(es::simd<float, R * 16> v) {
        es::simd<hf, R * 16> o;
        #pragma unroll
        for (int i = 0; i < R / 2; ++i) {
            o.template select<16, 2>(i * 32) = es::simd<hf, 16>(v.template select<16, 1>(i * 32));
            o.template select<16, 2>(i * 32 + 1) = es::simd<hf, 16>(v.template select<16, 1>(i * 32 + 16));
        }
        return o;
    }
    template <int R>
    static SYCL_ESIMD_FUNCTION inline es::simd<float, R * 16> dpas(es::simd<float, R * 16> c, es::simd<hf, 256> b, es::simd<hf, R * 16> x) {
        return es::xmx::dpas<8, R, float, float, hf, hf>(c, b, x);
    }
    static SYCL_ESIMD_FUNCTION inline es::simd<hf, 256> tile(uint32_t at) { return es::slm_block_load<hf, 256>(at); }
    // [t][i] FP32 -> tile of its transpose [i pairs][t][2].
    static SYCL_ESIMD_FUNCTION inline void store_t(uint32_t at, es::simd<float, 256>& m) {
        es::simd<hf, 256> h = m;
        es::simd<uint32_t, 128> w = h.bit_cast_view<uint32_t>().read();
        each<0, 3>([&](auto) SYCL_ESIMD_FUNCTION {   // three inverse shuffles: [16][8] -> [8][16]
            es::simd<uint32_t, 128> x;
            each<0, 4>([&](auto I) SYCL_ESIMD_FUNCTION {
                x.template select<16, 1>(I * 16) = w.template select<16, 2>(I * 32);
                x.template select<16, 1>(I * 16 + 64) = w.template select<16, 2>(I * 32 + 1);
            });
            w = x;
        });
        es::slm_block_store<uint32_t, 128>(at, w);
    }

    static SYCL_ESIMD_FUNCTION inline uint32_t tiles(int c) { return uint32_t(c & 3) * kBuildSlot; }
    SYCL_ESIMD_FUNCTION void build(int b, int c, const Surf& Ks, const Surf& Qs) const {
        const int k = (b >> 1) * 16, t = c * kChunk + (b & 1) * 16;
        const uint32_t at = tiles(c) + uint32_t(b) * kTile;
        if constexpr (kHalf) {   // the transposed dwords of FP16 rows are the tile
            const auto load = [&](const Surf& s) SYCL_ESIMD_FUNCTION {
                return es::simd<uint32_t, 128>(esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(s.p), kWio, s.h, s.pitch, k / 2, t));
            };
            const es::simd<uint32_t, 128> kt = load(Ks), qt = load(Qs);
            es::slm_block_store<uint32_t, 128>(at + kKT, kt);
            es::slm_block_store<uint32_t, 128>(at + kQT, qt);
            return;
        }
        es::simd<float, 128> k0 = load_t(Ks, k, t), k1 = load_t(Ks, k + 8, t), q0 = load_t(Qs, k, t), q1 = load_t(Qs, k + 8, t);
        es::slm_block_store<hf, 128>(at + kKT, vnni<8>(k0));
        es::slm_block_store<hf, 128>(at + kKT + 256, vnni<8>(k1));
        es::slm_block_store<hf, 128>(at + kQT, vnni<8>(q0));
        es::slm_block_store<hf, 128>(at + kQT + 256, vnni<8>(q1));
    }
    // [k pairs][16 t][2] tile -> plain [16 t][16 k].
    static SYCL_ESIMD_FUNCTION inline es::simd<hf, 256> plain(uint32_t at) {
        es::simd<uint32_t, 128> w = es::slm_block_load<uint32_t, 128>(at);
        each<0, 3>([&](auto) SYCL_ESIMD_FUNCTION {   // three perfect shuffles: [8][16] -> [16][8]
            es::simd<uint32_t, 128> x;
            each<0, 4>([&](auto I) SYCL_ESIMD_FUNCTION {
                x.template select<16, 2>(I * 32) = w.template select<16, 1>(I * 16);
                x.template select<16, 2>(I * 32 + 1) = w.template select<16, 1>(I * 16 + 64);
            });
            w = x;
        });
        return w.template bit_cast_view<hf>().read();
    }
    static SYCL_ESIMD_FUNCTION inline void retile(int b, int c) {
        es::simd<hf, 256> h = plain(tiles(c) + kKT + uint32_t(b) * kTile), o;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o.template select<16, 2>(i * 32) = h.template select<16, 1>(i * 32);
            o.template select<16, 2>(i * 32 + 1) = h.template select<16, 1>(i * 32 + 16);
        }
        es::slm_block_store<hf, 256>(uint32_t(c & 1) * kSlot + kKD + uint32_t(b) * kTile, o);
    }

    // Lower blocks of X K^T, X = K or Q. kOff: block [16..31][0..15] in g0; else [0..15][0..15] and [16..31][16..31].
    template <bool kSolve, bool kOff>
    static SYCL_ESIMD_FUNCTION inline void gram(int c, es::simd<float, 256>& g0, es::simd<float, 256>& g1) {
        g0 = 0.f; g1 = 0.f;
        const uint32_t s = tiles(c), x = s + (kSolve ? kKT : kQT);
        #pragma unroll 4
        for (int k = 0; k < 8; ++k) {
            const uint32_t at = s + uint32_t(k) * 1024u, xt = x + uint32_t(k) * 1024u;
            const es::simd<hf, 256> b0 = tile(at);
            es::simd<hf, 256> x1 = plain(xt + kTile);
            if constexpr (kOff) {
                each<0, 2>([&](auto R) SYCL_ESIMD_FUNCTION {
                    constexpr int r = R * 128;
                    g0.template select<128, 1>(r) = dpas<8>(g0.template select<128, 1>(r), b0, x1.template select<128, 1>(r));
                });
            } else {
                es::simd<hf, 256> x0 = plain(xt);
                const es::simd<hf, 256> b1 = tile(at + kTile);
                each<0, 2>([&](auto R) SYCL_ESIMD_FUNCTION {
                    constexpr int r = R * 128;
                    g0.template select<128, 1>(r) = dpas<8>(g0.template select<128, 1>(r), b0, x0.template select<128, 1>(r));
                    g1.template select<128, 1>(r) = dpas<8>(g1.template select<128, 1>(r), b1, x1.template select<128, 1>(r));
                });
            }
        }
    }
    SYCL_ESIMD_FUNCTION es::simd<float, 32> column(const float* p, int c, int h) const {
        const es::simd<int, 32> t = es::simd<int, 32>(0, 1) + c * kChunk;
        const es::simd_mask<32> in = t < a.M;
        const es::simd<uint32_t, 32> off = (es::simd<uint32_t, 32>(t) * uint32_t(a.H_v) + uint32_t(h)) * 4u;
        es::simd<float, 32> v = es::gather<float, 32>(p, off, in);
        v.merge(es::simd<float, 32>(0.f), !in);
        return v;
    }
    SYCL_ESIMD_FUNCTION void flush(int b, int c, int h, const Surf& Vs) const {
        if constexpr (kHalf) {   // 8 rows x 32 columns: whole cache lines
            const int k = (b >> 2) * 32, t = (b & 3) * 8;
            es::simd<hf, 256> v;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                v.template select<32, 1>(i * 32) = to_half<32>(es::slm_block_load<float, 32>(
                    kOut + uint32_t(c & 1) * kOutSlot + uint32_t(t + i) * 512u + uint32_t(k) * 4u));
            esx::lsc_store_2d<hf, 32, 8>(a.out + size_t(h) * 128, kWio, Vs.h, Vs.pitch, k, c * kChunk + t, v);
            return;
        } else {
        const int k = (b >> 1) * 16, t = (b & 1) * 16;
        #pragma unroll
        for (int r = 0; r < 16; r += 8) {
            es::simd<float, 128> v;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                v.template select<16, 1>(i * 16) = es::slm_block_load<float, 16>(
                    kOut + uint32_t(c & 1) * kOutSlot + uint32_t(t + r + i) * 512u + uint32_t(k) * 4u);
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(h) * 128, kWio, Vs.h, Vs.pitch, k, c * kChunk + t + r, v);
        }
        }
    }
    SYCL_ESIMD_FUNCTION void warm(int c, int h) const {
        const es::simd<uint32_t, 32> t = es::simd<uint32_t, 32>(0, 1) + uint32_t(c * kChunk);
        const es::simd_mask<32> in = t < uint32_t(a.M);
        const es::simd<uint32_t, 32> off = (t * uint32_t(a.H_v) + uint32_t(h)) * 4u;
        esx::lsc_prefetch<float, 1, esx::lsc_data_size::default_size, kC, kC>(a.g, off, in);
        esx::lsc_prefetch<float, 1, esx::lsc_data_size::default_size, kC, kC>(a.beta, off, in);
    }
    // Multiply those blocks by exp(g_(i+1) + .. + g_t), as running products (never a difference of sums).
    // d0, d1 end as the factors of the chunk's last token.
    template <bool kDiag, bool kOff>
    static SYCL_ESIMD_FUNCTION inline void decay(es::simd<float, 32>& e, es::simd<float, 256>& g0, es::simd<float, 256>& g1, f16v& d0, f16v& d1) {
        d0 = 0.f; d1 = 0.f;
        each<0, 16>([&](auto T) SYCL_ESIMD_FUNCTION {
            constexpr int t = T;
            d0 *= float(e[t]);
            if constexpr (kDiag) d0[t] = 1.f;
            if constexpr (!kOff) g0.template select<16, 1>(t * 16) *= d0;
            if constexpr (!kDiag) d0[t] = 1.f;
        });
        each<0, 16>([&](auto T) SYCL_ESIMD_FUNCTION {
            constexpr int t = T;
            d0 *= float(e[16 + t]); d1 *= float(e[16 + t]);
            if constexpr (kDiag) d1[t] = 1.f;
            if constexpr (kOff) g0.template select<16, 1>(t * 16) *= d0;
            else g1.template select<16, 1>(t * 16) *= d1;
            if constexpr (!kDiag) d1[t] = 1.f;
        });
    }
    // (I + M)^-1 - I of two strictly lower M, in place (row 0 is zero). Interleaved, two accumulators each.
    static SYCL_ESIMD_FUNCTION inline void invert(es::simd<float, 256>& m, es::simd<float, 256>& n) {
        each<1, 16>([&](auto T) SYCL_ESIMD_FUNCTION {
            constexpr int t = T;
            f16v w = -m.template select<16, 1>(t * 16), v = -n.template select<16, 1>(t * 16);
            f16v r = w, u = v, r2 = 0.f, u2 = 0.f;
            each<1, t>([&](auto I) SYCL_ESIMD_FUNCTION {
                constexpr int i = I;
                const f16v mi = m.template select<16, 1>(i * 16), ni = n.template select<16, 1>(i * 16);
                if constexpr (i & 1) { r = esx::fma(mi, f16v(float(w[i])), r); u = esx::fma(ni, f16v(float(v[i])), u); }
                else { r2 = esx::fma(mi, f16v(float(w[i])), r2); u2 = esx::fma(ni, f16v(float(v[i])), u2); }
            });
            m.template select<16, 1>(t * 16) = r + r2;
            n.template select<16, 1>(t * 16) = u + u2;
        });
    }

    // Prep of chunk c: Gram blocks in interval c - 2 (kept in registers), decays and solve in c - 1.
    // Roles: {K K^T, Q K^T} x {diagonal blocks, off-diagonal block}; two threads per role alternate chunks.
    template <bool kSolve, bool kOff>
    SYCL_ESIMD_FUNCTION void prep(int c, bool start, int h, es::simd<float, 256>& g0,
                                 es::simd<float, 256>& g1, es::simd<float, 128>& gates) const {
        if (start) {
            warm(c + 4, h);
            gates.template select<32, 1>(0) = column(a.g, c, h);
            if constexpr (kSolve) gates.template select<32, 1>(32) = column(a.beta, c, h);
            gram<kSolve, kOff>(c, g0, g1);
        } else {
            es::simd<float, 32> e = gates.template select<32, 1>(0), bt;
            if constexpr (kSolve) bt = gates.template select<32, 1>(32);
            f16v d0, d1;
            e = exp32(e);
            decay<!kSolve, kOff>(e, g0, g1, d0, d1);
            const uint32_t s = uint32_t(c & 1) * kSlot;
            if constexpr (kSolve) {
                each<0, 16>([&](auto T) SYCL_ESIMD_FUNCTION {
                    constexpr int t = T;
                    if constexpr (kOff) g0.template select<16, 1>(t * 16) *= -float(bt[16 + t]);
                    else { g0.template select<16, 1>(t * 16) *= float(bt[t]); g1.template select<16, 1>(t * 16) *= float(bt[16 + t]); }
                });
                if constexpr (kOff) {
                    es::simd<float, 32> kde, gam = e;
                    kde.template select<16, 1>(0) = d0; kde.template select<16, 1>(16) = d1;
                    each<0, 5>([&](auto P) SYCL_ESIMD_FUNCTION {     // prefix products
                        es::simd<float, 64> x = 1.f;
                        x.template select<32, 1>(32) = gam;
                        gam *= x.template select<32, 1>(32 - (1 << P));
                    });
                    es::slm_block_store<float, 32>(s + kGam, gam);
                    es::slm_block_store<float, 32>(s + kBeta, bt);
                    es::slm_block_store<float, 32>(s + kKde, kde);
                } else {
                    invert(g0, g1);
                }
            }
            if constexpr (kOff) store_t(s + (kSolve ? kM10 : kP10), g0);
            else { store_t(s + (kSolve ? kN0 : kP0), g0); store_t(s + (kSolve ? kN1 : kP1), g1); }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int tid = int(it.get_local_id(0)), wg = int(it.get_group(0));
        const int h = wg;
        const int hk = (a.hf_v_per_k > 0 ? (a.hv_off + h) / a.hf_v_per_k : a.hv_off + h) % a.H_k;
        const Surf Ks{a.K + size_t(hk) * 128, unsigned(a.M) - 1u, unsigned(a.H_k) * (kWio + 1u) - 1u};
        const Surf Qs{a.Q + size_t(hk) * 128, unsigned(a.M) - 1u, unsigned(a.H_k) * (kWio + 1u) - 1u};
        const Surf Vs{a.V + size_t(h) * 128, unsigned(a.M) - 1u, unsigned(a.H_v) * (kWio + 1u) - 1u};
        const int nc = (a.M + kChunk - 1) / kChunk;
        const int row = tid * 4, b = tid - kBlocks;
        // Mutually exclusive roles share the loop-carried registers: state/V or Gram blocks/gates.
        es::simd<float, 256> st[2];
        es::simd<float, 128> v;
        if (tid < kBlocks) {
            const float* sin = a.state + size_t(h) * 16384;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                st[k / 4].template select<64, 1>((k % 4) * 64) = esx::lsc_load_2d<float, 16, 4>(sin, kW, 127u, kW, k * 16, row);
        } else if (tid < kBlocks + kBuild) {
            #pragma unroll 1
            for (int c = 0; c < kPf && c < nc; ++c) { fetch<kU>(b, c, Ks); fetch<kU>(b, c, Qs); }
        } else {
            warm(tid & 1, h); warm((tid & 1) + 2, h);
        }

        // All threads advance together, including idle prep lanes during fill and drain.
        #pragma unroll 1
        for (int n = -kLead; n < nc; ++n) {
            if (tid >= kBlocks + kBuild) {
                // One lane starts chunk n+2 as its partner finishes chunk n+1.
                const bool start = ((n + 2) & 1) == (tid & 1);
                const int c = n + (start ? 2 : 1);
                if (c >= 0 && c < nc) {
                    const int role = (tid - kBlocks - kBuild) >> 1;
                    if (role == 0) prep<true, false>(c, start, h, st[0], st[1], v);
                    else if (role == 1) prep<true, true>(c, start, h, st[0], st[1], v);
                    else if (role == 2) prep<false, false>(c, start, h, st[0], st[1], v);
                    else prep<false, true>(c, start, h, st[0], st[1], v);
                }
            } else if (tid >= kBlocks) {
                const int kq = n + kLead + kPf, pfv = n + 2 + kPfV, near = n + kLead + 1;
                if (kq < nc) { fetch<kU>(b, kq, Ks); fetch<kU>(b, kq, Qs); }
                if (pfv >= 0 && pfv < nc) fetch<kU>(b, pfv, Vs);
                if (near < nc) { fetch<kC>(b, near, Ks); fetch<kC>(b, near, Qs); }
                if (n + 2 >= 0 && n + 2 < nc) fetch<kC>(b, n + 2, Vs);
                if (n + 1 >= 0 && n + 1 < nc) retile(b, n + 1);
                if (n + kLead < nc) build(b, n + kLead, Ks, Qs);
                if (n >= 1) flush(b, n - 1, h, Vs);
            } else if (n >= 0) {
                const int c = n;
                if (c == 0) v = load_v(Vs, row, 0);
                const uint32_t s = uint32_t(c & 1) * kSlot;
                es::simd<float, 32> gam = es::slm_block_load<float, 32>(s + kGam);
                es::simd<float, 32> bt = es::slm_block_load<float, 32>(s + kBeta);
                es::simd<float, 64> y0 = 0.f, y1 = 0.f, o0 = 0.f, o1 = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const es::simd<hf, 64> x = es::simd<float, 64>(st[k / 4].template select<64, 1>((k % 4) * 64));
                    const uint32_t at = tiles(c) + uint32_t(k) * 1024u;
                    y0 = dpas<4>(y0, tile(at + kKT), x);
                    y1 = dpas<4>(y1, tile(at + kKT + kTile), x);
                    o0 = dpas<4>(o0, tile(at + kQT), x);
                    o1 = dpas<4>(o1, tile(at + kQT + kTile), x);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    y0.template select<16, 1>(j * 16) =
                        (v.template select<16, 1>(j * 32) - y0.template select<16, 1>(j * 16) * gam.template select<16, 1>(0)) * bt.template select<16, 1>(0);
                    y1.template select<16, 1>(j * 16) =
                        (v.template select<16, 1>(j * 32 + 16) - y1.template select<16, 1>(j * 16) * gam.template select<16, 1>(16)) * bt.template select<16, 1>(16);
                    o0.template select<16, 1>(j * 16) *= gam.template select<16, 1>(0);
                    o1.template select<16, 1>(j * 16) *= gam.template select<16, 1>(16);
                }
                y0 = dpas<4>(y0, tile(s + kN0), y0);
                const es::simd<hf, 64> x0 = y0;
                y1 = dpas<4>(y1, tile(s + kM10), x0);
                y1 = dpas<4>(y1, tile(s + kN1), y1);
                const es::simd<hf, 64> x1 = y1;
                o0 = dpas<4>(o0, tile(s + kP0), x0);
                o1 = dpas<4>(o1, tile(s + kP10), x0);
                o1 = dpas<4>(o1, tile(s + kP1), x1);
                // [4 dims][16 t] is the lane order of a 4-element scatter.
                const es::simd<uint32_t, 16> off(kOut + uint32_t(c & 1) * kOutSlot + uint32_t(row) * 4u, 512u);
                esx::lsc_slm_scatter<float, 4>(off, es::simd<float, 64>(o0 * kScale));
                esx::lsc_slm_scatter<float, 4>(off + 8192u, es::simd<float, 64>(o1 * kScale));
                if (c + 1 < nc) v = load_v(Vs, row, c + 1);
                es::simd<float, 32> kde = es::slm_block_load<float, 32>(s + kKde);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    y0.template select<16, 1>(j * 16) *= kde.template select<16, 1>(0);
                    y1.template select<16, 1>(j * 16) *= kde.template select<16, 1>(16);
                }
                const float gl = gam[31];
                const es::simd<hf, 64> z0 = y0, z1 = y1;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    es::simd<float, 64> t = st[k / 4].template select<64, 1>((k % 4) * 64) * gl;
                    t = dpas<4>(t, tile(s + uint32_t(k) * 1024u + kKD), z0);
                    t = dpas<4>(t, tile(s + uint32_t(k) * 1024u + kKD + kTile), z1);
                    st[k / 4].template select<64, 1>((k % 4) * 64) = t;
                }
            }
            es::barrier();
        }
        if (tid < kBlocks) {
            float* sout = a.dst + size_t(h) * 16384;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                esx::lsc_store_2d<float, 16, 4>(sout, kW, 127u, kW, k * 16, row, st[k / 4].template select<64, 1>((k % 4) * 64).read());
        } else if (tid < kBlocks + kBuild) {
            flush(b, nc - 1, h, Vs);
        }
    }
    // 16 threads: 128 dims in 8 columns of 64 B, two 16-row halves.
    template <esx::cache_hint L1>
    static SYCL_ESIMD_FUNCTION inline void fetch(int b, int c, const Surf& s) {
        if constexpr (kHalf)
            esx::lsc_prefetch_2d<uint32_t, 16, 8, 1, L1, kC>(reinterpret_cast<const uint32_t*>(s.p), kWio, s.h, s.pitch, (b >> 2) * 16, c * kChunk + (b & 3) * 8);
        else
            esx::lsc_prefetch_2d<float, 16, 16, 1, L1, kC>(s.p, kWio, s.h, s.pitch, (b >> 1) * 16, c * kChunk + (b & 1) * 16);
    }
};

template <class T>
inline bool applicable(const sycl::queue& q, const ArgsT<T>& a) {
    const auto aligned = [](const void* p, uintptr_t n) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
    };
    return q.is_in_order() &&
           a.M >= 32 && a.M <= 4096 &&
           a.H_k > 0 && a.H_k <= 32768 &&
           a.H_v > 0 && a.H_v <= 32768 &&
           a.hv_off >= 0 && a.hf_v_per_k >= 0 &&
           static_cast<int64_t>(a.hv_off) + static_cast<int64_t>(a.H_v) <= std::numeric_limits<int>::max() &&
           aligned(a.Q, 64) && aligned(a.K, 64) && aligned(a.V, 64) &&
           aligned(a.state, 64) && aligned(a.dst, 64) && aligned(a.out, 64) &&
           aligned(a.g, 4) && aligned(a.beta, 4) &&
           q.get_device().get_info<sycl::info::device::local_mem_size>() >= Kernel<32>::kSlm;
}

template <class T>
inline sycl::event submit(sycl::queue& q, const ArgsT<T>& a) {
    using K = Kernel<32, T>;
    return q.parallel_for(sycl::nd_range<1>(size_t(a.H_v) * K::kGroups * K::kThreads, K::kThreads), K{a});
}

// Returns false when the launch does not qualify; caller falls back to GdnXmxChunkPrepKernel + GdnXmxSeqKernel.
inline bool try_launch(sycl::queue& q, const Args& a) {
    if (!enabled() || !applicable(q, a)) return false;
    prof_emit(submit(q, a));
    return true;
}

}  // namespace b70::qwen4_gdn_fast
#else
namespace b70::qwen4_gdn_fast {
struct Args {
    const float* Q = nullptr;
    const float* K = nullptr;
    const float* V = nullptr;
    const float* g = nullptr;
    const float* beta = nullptr;
    const float* state = nullptr;
    float* dst = nullptr;
    float* out = nullptr;
    int M = 0, H_k = 0, H_v = 0, hv_off = 0, hf_v_per_k = 0;
};
inline bool try_launch(sycl::queue&, const Args&) { return false; }
}  // namespace b70::qwen4_gdn_fast
#endif
