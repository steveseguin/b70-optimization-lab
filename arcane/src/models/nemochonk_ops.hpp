#pragma once
// nemochonk_ops.hpp — NemoChonk-Nano-95B-A7B operators (Wave-NC1, clean room): one set of FP32 definitions, a plain C++
// reference (namespace ref) and the SYCL kernels that reproduce it bit for bit.
//
// Pure on purpose: no xe2_gemv.hpp, no gguf.hpp and no environment reads, so tests/test_nemochonk_ops_gpu.cpp builds
// only these kernels. -DB70_SHARED_HOST_ONLY drops every SYCL dependency.
//
// How CPU == GPU stays exact:
//   - exp / tanh / log1p are the polynomials below on both sides, never libm or the device library (each within a few
//     ULP of libm; tests/test_nemochonk_ops_cpu.cpp measures it);
//   - every reduction has a written order. "Laned" sums split n elements over 64 lanes (i % 64), add ascending inside
//     a lane and then add the lanes in ascending order: one work-item is one lane, the lanes meet in SLM;
//   - build with -ffp-contract=off (scripts/build.sh does).
// Kernels: SIMD16, GRF 128, group barriers, SLM and one subgroup sum (IndexerProjKernel). No subgroup shuffle or broadcast, which suppresses IGC's spill
// retry for every other kernel of the device image (playbook/hardware/intel-bmg-g31.md).

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::nemochonk {

inline constexpr int kLanes = 64;          // work-group size and lane count of every laned reduction
inline constexpr int kSimd = 16;           // sub-group size of every kernel
inline constexpr int kEmbd = 3072;
inline constexpr int kStreams = 3;
inline constexpr int kHeads = 16;
inline constexpr int kHeadDim = 256;
inline constexpr int kGdpHeads = 24;
inline constexpr int kGdpKey = 128;
inline constexpr int kGdpValue = 64;
inline constexpr int kGdpSteps = 3;
inline constexpr int kConvKernel = 4;
inline constexpr int kGdpQ = kGdpHeads * kGdpKey;                        // 3072
inline constexpr int kGdpK = kGdpSteps * kGdpHeads * kGdpKey;            // 9216
inline constexpr int kGdpV = kGdpSteps * kGdpHeads * kGdpValue;          // 4608
inline constexpr int kGdpChannels = kGdpQ + kGdpK + kGdpV;               // 16896
inline constexpr int kGdpInner = kGdpHeads * kGdpValue;                  // 1536
inline constexpr int kGdpStateElems = kGdpHeads * kGdpKey * kGdpValue;   // 196608 per layer
inline constexpr int kDsaHeads = 4;
inline constexpr int kDsaDim = 128;
inline constexpr int kDsaTopK = 2048;
inline constexpr int kExperts = 512;
inline constexpr int kExpertsUsed = 10;
inline constexpr int kLatent = 768;
inline constexpr int kExpertFF = 4096;
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kLnEps = 1e-6f;
inline constexpr float kL2Eps = 1e-6f;
inline constexpr float kRoutedScale = 3.16f;
inline constexpr float kAttnScale = 1.0f / 16.0f;                        // 1 / sqrt(256)
inline constexpr float kDsaScale = 0.044194173824159216f;                // 1 / sqrt(512)
inline constexpr float kGdpQScale = 0.08838834764831845f;                // 1 / sqrt(128)

inline constexpr size_t kMxfp4Block = 17;                                // E8M0 byte + 16 code bytes
inline constexpr size_t kUpRowBytes = size_t(kLatent / 32) * kMxfp4Block;
inline constexpr size_t kDownRowBytes = size_t(kExpertFF / 32) * kMxfp4Block;
inline constexpr size_t kUpBytes = size_t(kExpertFF) * kUpRowBytes;      // one expert's ffn_up_exps slice
inline constexpr size_t kDownBytes = size_t(kLatent) * kDownRowBytes;    // one expert's ffn_down_exps slice
inline constexpr size_t kExpertBytes = kUpBytes + kDownBytes;

// ---- Scalar definitions shared by the reference and the kernels ----------------------------------------------------

inline float nc_sqrt(float x) {
#ifndef B70_SHARED_HOST_ONLY
    return sycl::sqrt(x);   // correctly rounded with -foffload-fp32-prec-sqrt
#else
    return std::sqrt(x);
#endif
}

inline float pow2i(int n) { return std::bit_cast<float>(uint32_t(n + 127) << 23); }   // n in [-126, 127]

inline float nc_exp(float x) {
    if (!(x < 88.72283f)) return x != x ? x : std::bit_cast<float>(0x7F800000u);
    if (x < -103.97208f) return 0.0f;
    const float t = x * 1.44269504088896341f;
    const int n = static_cast<int>(t < 0.0f ? t - 0.5f : t + 0.5f);
    const float fn = static_cast<float>(n);
    const float r = (x - fn * 0.693359375f) - fn * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3333457e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const float y = (p * (r * r) + r) + 1.0f;
    const int a = n / 2;   // two factors: 2^n itself leaves the normal range at both ends
    return (y * pow2i(a)) * pow2i(n - a);
}

inline float nc_tanh(float x) {
    const float a = x < 0.0f ? -x : x;
    if (a < 0.625f) {
        const float z = x * x;
        float p = -5.70498872745e-3f;
        p = p * z + 2.06390887954e-2f;
        p = p * z + -5.37397155531e-2f;
        p = p * z + 1.33314422036e-1f;
        p = p * z + -3.33332819422e-1f;
        return (p * z) * x + x;
    }
    const float y = a > 9.1f ? 1.0f : 1.0f - 2.0f / (nc_exp(a + a) + 1.0f);
    return x < 0.0f ? -y : y;
}

// log(1 + u) for u in [0, 1].
inline float nc_log1p01(float u) {
    const float w = 1.0f + u;
    if (w == 1.0f) return u;
    const bool hi = w > 1.41421356f;
    const float f = (hi ? 0.5f * w : w) - 1.0f;
    const float z = f * f;
    float p = 7.0376836292e-2f;
    p = p * f + -1.1514610310e-1f;
    p = p * f + 1.1676998740e-1f;
    p = p * f + -1.2420140846e-1f;
    p = p * f + 1.4249322787e-1f;
    p = p * f + -1.6668057665e-1f;
    p = p * f + 2.0000714765e-1f;
    p = p * f + -2.4999993993e-1f;
    p = p * f + 3.3333331174e-1f;
    float y = (p * f) * z;
    if (hi) y = y + -2.12194440e-4f;
    y = y - 0.5f * z;
    float l = f + y;
    if (hi) l = l + 0.693359375f;
    return l * (u / (w - 1.0f));   // undoes the rounding of 1 + u
}

inline float nc_sigmoid(float x) { return 1.0f / (1.0f + nc_exp(-x)); }
inline float nc_silu(float x) { return x * nc_sigmoid(x); }
inline float nc_softplus(float x) { return x > 0.0f ? x + nc_log1p01(nc_exp(-x)) : nc_log1p01(nc_exp(x)); }

inline float clamped_relu2(float x) {
    const float t = x > 0.0f ? 16.0f * nc_tanh(x * (1.0f / 16.0f)) : 0.0f;
    return t * t;
}

// kvalues_mxfp4 {0,1,2,3,4,6,8,12} and negatives; code 8 is +0. Scale: ggml_e8m0_to_fp32_half, where e = 0 and 1 are the
// two subnormal powers and 0xFF is not special.
inline float mxfp4_code(uint32_t code) {
    const int mag = static_cast<int>((0xC8643210u >> (4u * (code & 7u))) & 15u);
    return static_cast<float>((code & 8u) ? -mag : mag);
}
inline float e8m0_half(uint8_t e) {
    return std::bit_cast<float>(e < 2 ? (0x00200000u << e) : ((uint32_t(e) - 1u) << 23));
}
inline float mxfp4_value(const uint8_t* blk, int i) {
    const uint32_t b = blk[1 + (i & 15)];
    return mxfp4_code(i < 16 ? (b & 15u) : (b >> 4)) * e8m0_half(blk[0]);
}

// One output row: inside a block the low- and high-nibble halves add separately (the codes are small integers, so the
// products round exactly as value * x does), then the block sum is scaled and added. Byte loads: blocks are 17 bytes.
inline float mxfp4_row_dot(const uint8_t* row, const float* x, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + size_t(b) * kMxfp4Block;
        const float* xb = x + size_t(b) * 32u;
        float lo = 0.0f, hi = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t c = blk[1 + j];
            lo += mxfp4_code(c & 15u) * xb[j];
            hi += mxfp4_code(c >> 4) * xb[16 + j];
        }
        total += (lo + hi) * e8m0_half(blk[0]);
    }
    return total;
}

// FP16 KV: round to nearest even, overflow to infinity.
inline uint16_t f32_to_f16(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
    if (a >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (a < 0x33000001u) return static_cast<uint16_t>(sign);
    uint32_t mant, shift;
    if (a < 0x38800000u) {   // subnormal half
        shift = 126u - (a >> 23);
        mant = (a & 0x7FFFFFu) | 0x800000u;
    } else {
        shift = 13u;
        mant = a - 0x38000000u;
    }
    const uint32_t q = mant >> shift, rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1u);
    return static_cast<uint16_t>(sign | (q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u)));
}
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (m << 13));
    if (e) return std::bit_cast<float>(sign | ((e + 112u) << 23) | (m << 13));
    const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
    return sign ? -v : v;
}

// Unsigned order == float order, both zeros equal (DSA scores).
inline uint32_t score_key(float s) {
    const uint32_t u = s == 0.0f ? 0u : std::bit_cast<uint32_t>(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline bool nc_finite(float x) { return (std::bit_cast<uint32_t>(x) & 0x7F800000u) != 0x7F800000u; }

// Router order: higher score first, then the lower expert id. A strict order for finite scores only.
inline bool routes_before(float sa, int a, float sb, int b) { return sa > sb || (sa == sb && a < b); }

// ---- Reference -----------------------------------------------------------------------------------------------------

namespace ref {

template <class F> float laned_sum(int n, F f) {
    float total = 0.0f;
    for (int l = 0; l < kLanes; ++l) {
        float acc = 0.0f;
        for (int i = l; i < n; i += kLanes) acc += f(i);
        total += acc;
    }
    return total;
}

inline void rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    const float sum = laned_sum(n, [&](int i) { return x[i] * x[i]; });
    const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = (x[i] * scale) * w[i];
}

inline void layer_norm(const float* x, const float* w, const float* b, float* out, int n, float eps) {
    const float mean = laned_sum(n, [&](int i) { return x[i]; }) / static_cast<float>(n);
    const float var = laned_sum(n, [&](int i) { const float d = x[i] - mean; return d * d; }) / static_cast<float>(n);
    const float scale = 1.0f / nc_sqrt(var + eps);
    for (int i = 0; i < n; ++i) out[i] = ((x[i] - mean) * scale) * w[i] + b[i];
}

// streams [M][3][D]
inline void hc_init(const float* embd, float* streams, int M, int D) {
    for (int m = 0; m < M; ++m)
        for (int s = 0; s < kStreams; ++s)
            std::copy_n(embd + size_t(m) * D, D, streams + (size_t(m) * kStreams + s) * D);
}

inline void hc_read_norm(const float* streams, const float* w, const float* rms_w, float* out, int M, int D, float eps) {
    std::vector<float> v(static_cast<size_t>(D));
    for (int m = 0; m < M; ++m) {
        const float* s = streams + size_t(m) * kStreams * D;
        for (int d = 0; d < D; ++d) v[d] = w[0] * s[d] + w[1] * s[D + d] + w[2] * s[2 * D + d];
        rms_norm(v.data(), rms_w, out + size_t(m) * D, D, eps);
    }
}

// S_new[so] = sum_si mix[so * 3 + si] * S[si] + write_w[so] * u
inline void hc_write(float* streams, const float* mix, const float* write_w, const float* u, int M, int D) {
    for (int m = 0; m < M; ++m)
        for (int d = 0; d < D; ++d) {
            float* s = streams + size_t(m) * kStreams * D + d;
            const float a = s[0], b = s[D], c = s[2 * D], x = u[size_t(m) * D + d];
            for (int so = 0; so < kStreams; ++so)
                s[size_t(so) * D] = ((mix[so * 3] * a + mix[so * 3 + 1] * b) + mix[so * 3 + 2] * c) + write_w[so] * x;
        }
}

// Causal depthwise conv over [state(3 rows, oldest first) | raw(M rows)], silu, then the state keeps the last 3 rows.
inline void gdp_conv(const float* raw, float* state, const float* conv_w, float* mixed, int M, int C) {
    auto row = [&](int t, int c) { return t < kConvKernel - 1 ? state[size_t(t) * C + c]
                                                             : raw[size_t(t - (kConvKernel - 1)) * C + c]; };
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < kConvKernel; ++j) acc += row(m + j, c) * conv_w[size_t(c) * kConvKernel + j];
            mixed[size_t(m) * C + c] = nc_silu(acc);
        }
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < kConvKernel - 1; ++t) state[size_t(t) * C + c] = row(M + t, c);
}

// The 24 query and 72 key vectors of 128 are contiguous at the front of a mixed row.
inline void gdp_l2_norm(float* mixed, int M) {
    for (int m = 0; m < M; ++m)
        for (int v = 0; v < kGdpHeads * (1 + kGdpSteps); ++v) {
            float* x = mixed + size_t(m) * kGdpChannels + size_t(v) * kGdpKey;
            const float norm = nc_sqrt(laned_sum(kGdpKey, [&](int i) { return x[i] * x[i]; }));
            const float scale = 1.0f / (norm > kL2Eps ? norm : kL2Eps);
            for (int i = 0; i < kGdpKey; ++i) x[i] = x[i] * scale;
        }
}

// S [24][128][64]; decay before step 0, read after the step 2 update.
inline void gdp_recurrence(const float* mixed, const float* beta_raw, const float* alpha_raw, const float* dt_b,
                           const float* a, float* S, float* out, int M) {
    for (int hh = 0; hh < kGdpHeads; ++hh)
        for (int j = 0; j < kGdpValue; ++j) {
            float* s = S + size_t(hh) * kGdpKey * kGdpValue + j;
            for (int m = 0; m < M; ++m) {
                const float* mx = mixed + size_t(m) * kGdpChannels;
                const float* qh = mx + size_t(hh) * kGdpKey;
                const float decay = nc_exp(nc_softplus(alpha_raw[size_t(m) * kGdpHeads + hh] + dt_b[hh]) * a[hh]);
                for (int step = 0; step < kGdpSteps; ++step) {
                    const int sh = step * kGdpHeads + hh;
                    const float* k = mx + kGdpQ + size_t(sh) * kGdpKey;
                    const float v = mx[size_t(kGdpQ + kGdpK) + size_t(sh) * kGdpValue + j];
                    float kv = 0.0f;
                    for (int i = 0; i < kGdpKey; ++i) {
                        if (step == 0) s[size_t(i) * kGdpValue] *= decay;
                        kv += s[size_t(i) * kGdpValue] * k[i];
                    }
                    const float delta = (v - kv) * nc_sigmoid(beta_raw[size_t(m) * kGdpHeads * kGdpSteps + sh]);
                    float o = 0.0f;
                    for (int i = 0; i < kGdpKey; ++i) {
                        s[size_t(i) * kGdpValue] += k[i] * delta;
                        o += s[size_t(i) * kGdpValue] * (qh[i] * kGdpQScale);
                    }
                    if (step == kGdpSteps - 1) out[size_t(m) * kGdpInner + size_t(hh) * kGdpValue + j] = o;
                }
            }
        }
}

// out = RMSNorm_per_head(out * silu(gate)) * norm_w
inline void gdp_gate_norm(float* out, const float* gate, const float* norm_w, int M) {
    for (int m = 0; m < M; ++m)
        for (int hh = 0; hh < kGdpHeads; ++hh) {
            const size_t o = size_t(m) * kGdpInner + size_t(hh) * kGdpValue;
            for (int j = 0; j < kGdpValue; ++j) out[o + j] = out[o + j] * nc_silu(gate[o + j]);
            rms_norm(out + o, norm_w + size_t(hh) * kGdpValue, out + o, kGdpValue, kRmsEps);
        }
}

inline void append_f16(const float* x, uint16_t* cache, int pos, int M, int n) {
    for (size_t i = 0; i < size_t(M) * n; ++i) cache[size_t(pos) * n + i] = f32_to_f16(x[i]);
}

// y [M][4] = proj [4][3072] @ x: 16 lanes (k % 16), joined by halving: l + (l + 8), then + 4, + 2, + 1.
inline void indexer_proj(const float* w, const float* x, float* y, int M) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < kDsaHeads; ++n) {
            float acc[kSimd] = {};
            for (int k = 0; k < kEmbd; ++k) acc[k % kSimd] += w[size_t(n) * kEmbd + k] * x[size_t(m) * kEmbd + k];
            for (int half = kSimd / 2; half > 0; half /= 2)
                for (int l = 0; l < half; ++l) acc[l] += acc[l + half];
            y[size_t(m) * kDsaHeads + n] = acc[0];
        }
}

// score[t] for 0 <= t < n (one query row)
inline void dsa_scores(const float* iq, const float* iw, const uint16_t* ik, float* score, int n) {
    for (int t = 0; t < n; ++t) {
        float total = 0.0f;
        for (int h = 0; h < kDsaHeads; ++h) {
            float acc[4] = {};
            for (int i = 0; i < kDsaDim; ++i)
                acc[i & 3] += iq[size_t(h) * kDsaDim + i] * f16_to_f32(ik[size_t(t) * kDsaDim + i]);
            const float dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            total += (iw[h] * kDsaScale) * (dot > 0.0f ? dot : 0.0f);
        }
        score[t] = total;
    }
}

// The k best positions (ties: lower t), returned in ascending t.
inline void dsa_topk(const float* score, int n, int k, int32_t* idx) {
    std::vector<int32_t> ids(static_cast<size_t>(n));
    for (int t = 0; t < n; ++t) ids[t] = t;
    std::stable_sort(ids.begin(), ids.end(),
                     [&](int32_t a, int32_t b) { return score_key(score[a]) > score_key(score[b]); });
    ids.resize(static_cast<size_t>(k));
    std::sort(ids.begin(), ids.end());
    std::copy(ids.begin(), ids.end(), idx);
}

// MQA-16 without position encoding. Row m sees positions 0..pos+m, or its idx row [kDsaTopK] once that is more than
// kDsaTopK positions. K and V are single-head caches [ctx][256].
inline void mqa(const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx, float* out, int pos, int M) {
    std::vector<float> s(static_cast<size_t>(kDsaTopK));
    for (int m = 0; m < M; ++m) {
        const bool sparse = pos + m + 1 > kDsaTopK;
        const int n = sparse ? kDsaTopK : pos + m + 1;
        auto key = [&](int t) { return size_t(sparse ? idx[size_t(m) * kDsaTopK + t] : t); };
        for (int h = 0; h < kHeads; ++h) {
            const float* q = Q + (size_t(m) * kHeads + h) * kHeadDim;
            float mx = -FLT_MAX;
            for (int t = 0; t < n; ++t) {
                float acc[4] = {};
                for (int i = 0; i < kHeadDim; ++i) acc[i & 3] += q[i] * f16_to_f32(K[key(t) * kHeadDim + i]);
                s[t] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * kAttnScale;
                mx = s[t] > mx ? s[t] : mx;
            }
            for (int t = 0; t < n; ++t) s[t] = nc_exp(s[t] - mx);
            const float inv = 1.0f / laned_sum(n, [&](int t) { return s[t]; });
            for (int i = 0; i < kHeadDim; ++i) {
                float acc = 0.0f;
                for (int t = 0; t < n; ++t) acc += (s[t] * inv) * f16_to_f32(V[key(t) * kHeadDim + i]);
                out[(size_t(m) * kHeads + h) * kHeadDim + i] = acc;
            }
        }
    }
}

// Selection by sigmoid + bias, weights from the unbiased sigmoids: p / sum(p) * scale. A row with any non-finite sigmoid
// or selection score has no ranking: ids = -1, weights = 0.
inline void route(const float* logits, const float* bias, int32_t* ids, float* wts, int M) {
    for (int m = 0; m < M; ++m) {
        std::vector<float> p(kExperts), sel(kExperts);
        bool bad = false;
        for (int e = 0; e < kExperts; ++e) {
            p[e] = nc_sigmoid(logits[size_t(m) * kExperts + e]);
            sel[e] = p[e] + bias[e];
            bad = bad || !nc_finite(p[e]) || !nc_finite(sel[e]);
        }
        if (bad) {
            std::fill_n(ids + size_t(m) * kExpertsUsed, kExpertsUsed, -1);
            std::fill_n(wts + size_t(m) * kExpertsUsed, kExpertsUsed, 0.0f);
            continue;
        }
        std::vector<int32_t> order(kExperts);
        for (int e = 0; e < kExperts; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return routes_before(sel[a], a, sel[b], b); });
        float sum = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) sum += p[order[r]];
        sum = sum > 1e-12f ? sum : 1e-12f;
        for (int r = 0; r < kExpertsUsed; ++r) {
            ids[size_t(m) * kExpertsUsed + r] = order[r];
            wts[size_t(m) * kExpertsUsed + r] = (p[order[r]] / sum) * kRoutedScale;
        }
    }
}

// One expert on one row: down @ clamped_relu2(up @ x)
inline void expert(const uint8_t* up, const uint8_t* down, const float* x, float* y) {
    std::vector<float> h(kExpertFF);
    for (int i = 0; i < kExpertFF; ++i) h[i] = clamped_relu2(mxfp4_row_dot(up + size_t(i) * kUpRowBytes, x, kLatent / 32));
    for (int i = 0; i < kLatent; ++i) y[i] = mxfp4_row_dot(down + size_t(i) * kDownRowBytes, h.data(), kExpertFF / 32);
}

// y [M * 10][768] in router rank order
inline void expert_sum(const float* y, const float* wts, float* out, int M) {
    for (int m = 0; m < M; ++m)
        for (int i = 0; i < kLatent; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < kExpertsUsed; ++r) {
                const size_t j = size_t(m) * kExpertsUsed + r;
                acc += wts[j] * y[j * kLatent + i];
            }
            out[size_t(m) * kLatent + i] = acc;
        }
}

} // namespace ref

// One routed (row, expert) pair: input row, expert slot in the staging buffer, output row (m * 10 + rank).
struct ExpertJob {
    int32_t row = 0, slot = 0, out = 0;
};

#ifndef B70_SHARED_HOST_ONLY
// ---- Kernels -------------------------------------------------------------------------------------------------------

struct KernelBase {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<kSimd>};
    }
};
using LocalF = sycl::local_accessor<float, 1>;
using LocalU = sycl::local_accessor<uint32_t, 1>;

// Every work-item publishes its lane and returns the ascending sum over the lanes. slm: kLanes floats of its own.
inline float join_lanes(const sycl::nd_item<2>& it, const LocalF& slm, int base, float mine) {
    slm[base + static_cast<int>(it.get_local_id(1))] = mine;
    sycl::group_barrier(it.get_group());
    float total = 0.0f;
    for (int l = 0; l < kLanes; ++l) total += slm[base + l];
    return total;
}

inline sycl::nd_range<2> lanes_range(size_t rows, size_t cols = kLanes) {
    return {{rows, (cols + kLanes - 1) / kLanes * kLanes}, {1, size_t(kLanes)}};
}

struct HcInitKernel : KernelBase {
    const float* embd; float* streams; int D;
    HcInitKernel(const float* e, float* s, int d) : embd(e), streams(s), D(d) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), d = it.get_global_id(1);
        if (d >= size_t(D)) return;
        const float v = embd[m * D + d];
        float* s = streams + m * kStreams * D + d;
        s[0] = v; s[D] = v; s[2 * D] = v;
    }
};

struct HcReadNormKernel : KernelBase {
    const float *streams, *w, *rms_w; float* out; int D; float eps; LocalF slm;
    HcReadNormKernel(const float* s, const float* w_, const float* r, float* o, int d, float e, LocalF l)
        : streams(s), w(w_), rms_w(r), out(o), D(d), eps(e), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        const float* s = streams + m * kStreams * D;
        float* o = out + m * D;
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        float acc = 0.0f;
        for (int d = lane; d < D; d += kLanes) {
            const float v = w0 * s[d] + w1 * s[D + d] + w2 * s[2 * D + d];
            o[d] = v;
            acc += v * v;
        }
        const float sum = join_lanes(it, slm, 0, acc);
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(D) + eps);
        for (int d = lane; d < D; d += kLanes) o[d] = (o[d] * scale) * rms_w[d];
    }
};

struct HcWriteKernel : KernelBase {
    float* streams; const float *mix, *write_w, *u; int D;
    HcWriteKernel(float* s, const float* mx, const float* w, const float* u_, int d)
        : streams(s), mix(mx), write_w(w), u(u_), D(d) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), d = it.get_global_id(1);
        if (d >= size_t(D)) return;
        float* s = streams + m * kStreams * D + d;
        const float a = s[0], b = s[D], c = s[2 * D], x = u[m * D + d];
        for (int so = 0; so < kStreams; ++so)
            s[size_t(so) * D] = ((mix[so * 3] * a + mix[so * 3 + 1] * b) + mix[so * 3 + 2] * c) + write_w[so] * x;
    }
};

struct RmsNormKernel : KernelBase {
    const float *x, *w; float* out; int n; float eps; LocalF slm;
    RmsNormKernel(const float* x_, const float* w_, float* o, int n_, float e, LocalF l)
        : x(x_), w(w_), out(o), n(n_), eps(e), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t base = it.get_global_id(0) * size_t(n);
        const int lane = static_cast<int>(it.get_local_id(1));
        float acc = 0.0f;
        for (int i = lane; i < n; i += kLanes) acc += x[base + i] * x[base + i];
        const float sum = join_lanes(it, slm, 0, acc);
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(n) + eps);
        for (int i = lane; i < n; i += kLanes) out[base + i] = (x[base + i] * scale) * w[i];
    }
};

struct LayerNormKernel : KernelBase {
    const float *x, *w, *b; float* out; int n; float eps; LocalF slm;
    LayerNormKernel(const float* x_, const float* w_, const float* b_, float* o, int n_, float e, LocalF l)
        : x(x_), w(w_), b(b_), out(o), n(n_), eps(e), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t base = it.get_global_id(0) * size_t(n);
        const int lane = static_cast<int>(it.get_local_id(1));
        float acc = 0.0f;
        for (int i = lane; i < n; i += kLanes) acc += x[base + i];
        const float mean = join_lanes(it, slm, 0, acc) / static_cast<float>(n);
        acc = 0.0f;
        for (int i = lane; i < n; i += kLanes) {
            const float d = x[base + i] - mean;
            acc += d * d;
        }
        const float var = join_lanes(it, slm, kLanes, acc) / static_cast<float>(n);
        const float scale = 1.0f / nc_sqrt(var + eps);
        for (int i = lane; i < n; i += kLanes) out[base + i] = ((x[base + i] - mean) * scale) * w[i] + b[i];
    }
};

struct Relu2Kernel : KernelBase {
    float* x; size_t n;
    Relu2Kernel(float* x_, size_t n_) : x(x_), n(n_) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) x[i] = clamped_relu2(x[i]);
    }
};

struct AddKernel : KernelBase {
    const float *a, *b; float* out; size_t n;
    AddKernel(const float* a_, const float* b_, float* o, size_t n_) : a(a_), b(b_), out(o), n(n_) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) out[i] = a[i] + b[i];
    }
};

// out[m][0..n) of a matrix with a wider row pitch = x[m][0..n)
struct PlaceColumnsKernel : KernelBase {
    const float* x; float* out; int n, pitch;
    PlaceColumnsKernel(const float* x_, float* o, int n_, int p) : x(x_), out(o), n(n_), pitch(p) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), i = it.get_global_id(1);
        if (i < size_t(n)) out[m * pitch + i] = x[m * n + i];
    }
};

struct GdpConvKernel : KernelBase {
    const float *raw, *state, *conv_w; float* mixed; int C;
    GdpConvKernel(const float* r, const float* s, const float* w, float* m, int c)
        : raw(r), state(s), conv_w(w), mixed(m), C(c) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), c = it.get_global_id(1);
        if (c >= size_t(C)) return;
        float acc = 0.0f;
        for (size_t j = 0; j < size_t(kConvKernel); ++j) {
            const size_t t = m + j;
            const float x = t < size_t(kConvKernel - 1) ? state[t * C + c] : raw[(t - (kConvKernel - 1)) * C + c];
            acc += x * conv_w[c * kConvKernel + j];
        }
        mixed[m * C + c] = nc_silu(acc);
    }
};

// Ascending t in one work-item: state row t only reads row M + t, which is not yet overwritten.
struct GdpConvStateKernel : KernelBase {
    const float* raw; float* state; int C, M;
    GdpConvStateKernel(const float* r, float* s, int c, int m) : raw(r), state(s), C(c), M(m) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t c = it.get_global_id(0);
        if (c >= size_t(C)) return;
        for (int t = 0; t < kConvKernel - 1; ++t) {
            const int src = M + t;
            state[size_t(t) * C + c] = src < kConvKernel - 1 ? state[size_t(src) * C + c]
                                                             : raw[size_t(src - (kConvKernel - 1)) * C + c];
        }
    }
};

struct GdpL2NormKernel : KernelBase {
    float* mixed; LocalF slm;
    GdpL2NormKernel(float* m, LocalF l) : mixed(m), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        constexpr size_t vectors = size_t(kGdpHeads) * (1 + kGdpSteps);
        const size_t g = it.get_global_id(0);
        float* x = mixed + (g / vectors) * kGdpChannels + (g % vectors) * kGdpKey;
        const int lane = static_cast<int>(it.get_local_id(1));
        float acc = 0.0f;
        for (int i = lane; i < kGdpKey; i += kLanes) acc += x[i] * x[i];
        const float norm = nc_sqrt(join_lanes(it, slm, 0, acc));
        const float scale = 1.0f / (norm > kL2Eps ? norm : kL2Eps);
        for (int i = lane; i < kGdpKey; i += kLanes) x[i] = x[i] * scale;
    }
};

// One work-group per head, one work-item per state column j. A column never reads another column, so no barrier.
struct GdpRecurrenceKernel : KernelBase {
    const float *mixed, *beta_raw, *alpha_raw, *dt_b, *a; float *S, *out; int M;
    GdpRecurrenceKernel(const float* mx, const float* b, const float* al, const float* dt, const float* a_, float* s,
                        float* o, int m)
        : mixed(mx), beta_raw(b), alpha_raw(al), dt_b(dt), a(a_), S(s), out(o), M(m) {}
    void operator()(sycl::nd_item<2> it) const {
        const int hh = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(1));
        float* s = S + size_t(hh) * kGdpKey * kGdpValue + j;
        for (int m = 0; m < M; ++m) {
            const float* mx = mixed + size_t(m) * kGdpChannels;
            const float* qh = mx + size_t(hh) * kGdpKey;
            const float decay = nc_exp(nc_softplus(alpha_raw[size_t(m) * kGdpHeads + hh] + dt_b[hh]) * a[hh]);
            for (int step = 0; step < kGdpSteps; ++step) {
                const int sh = step * kGdpHeads + hh;
                const float* k = mx + kGdpQ + size_t(sh) * kGdpKey;
                const float v = mx[size_t(kGdpQ + kGdpK) + size_t(sh) * kGdpValue + j];
                float kv = 0.0f;
                if (step == 0) {
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = s[size_t(i) * kGdpValue] * decay;
                        s[size_t(i) * kGdpValue] = d;
                        kv += d * k[i];
                    }
                } else {
                    for (int i = 0; i < kGdpKey; ++i) kv += s[size_t(i) * kGdpValue] * k[i];
                }
                const float delta = (v - kv) * nc_sigmoid(beta_raw[size_t(m) * kGdpHeads * kGdpSteps + sh]);
                if (step < kGdpSteps - 1) {
                    for (int i = 0; i < kGdpKey; ++i) s[size_t(i) * kGdpValue] += k[i] * delta;
                } else {
                    float o = 0.0f;
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = s[size_t(i) * kGdpValue] + k[i] * delta;
                        s[size_t(i) * kGdpValue] = d;
                        o += d * (qh[i] * kGdpQScale);
                    }
                    out[size_t(m) * kGdpInner + size_t(hh) * kGdpValue + j] = o;
                }
            }
        }
    }
};

struct GdpGateNormKernel : KernelBase {
    float* out; const float *gate, *norm_w; LocalF slm;
    GdpGateNormKernel(float* o, const float* g, const float* w, LocalF l) : out(o), gate(g), norm_w(w), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t g = it.get_global_id(0), j = it.get_local_id(1), o = g * kGdpValue + j;
        const float v = out[o] * nc_silu(gate[o]);
        const float sum = join_lanes(it, slm, 0, 0.0f + v * v);
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(kGdpValue) + kRmsEps);
        out[o] = (v * scale) * norm_w[(g % kGdpHeads) * kGdpValue + j];
    }
};

struct AppendF16Kernel : KernelBase {
    const float* x; uint16_t* dst; size_t n;
    AppendF16Kernel(const float* x_, uint16_t* d, size_t n_) : x(x_), dst(d), n(n_) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) dst[i] = f32_to_f16(x[i]);
    }
};

// p must be aligned like Vec: every row length here is a multiple of 4 elements.
template <class Vec, class T> inline Vec load_vec(const T* p) {
    Vec v;
    std::memcpy(&v, __builtin_assume_aligned(p, alignof(Vec)), sizeof v);
    return v;
}
inline void store_float4(float* p, const sycl::float4& v) {
    std::memcpy(__builtin_assume_aligned(p, alignof(sycl::float4)), &v, sizeof v);
}
inline sycl::float4 load_float4(const float* p) { return load_vec<sycl::float4>(p); }
inline sycl::float4 load_half4(const uint16_t* p) { return load_vec<sycl::vec<sycl::half, 4>>(p).convert<float>(); }
inline float sum4(const sycl::float4& a) { return (a.x() + a.y()) + (a.z() + a.w()); }

// One sub-group per output. The sub-group sum halves the lanes as ref::indexer_proj does; tests/test_nemochonk_ops_gpu.cpp
// holds the compiler to that order. FP32 with subnormals kept.
struct IndexerProjKernel : KernelBase {
    const float *w, *x; float* y;
    IndexerProjKernel(const float* w_, const float* x_, float* y_) : w(w_), x(x_), y(y_) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t g = it.get_global_id(0), lane = it.get_local_id(1);
        const float* wr = w + (g % kDsaHeads) * kEmbd;
        const float* xr = x + (g / kDsaHeads) * kEmbd;
        float acc = 0.0f;
        for (size_t k = lane; k < size_t(kEmbd); k += kSimd) acc += wr[k] * xr[k];
        const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<>());
        if (lane == 0) y[g] = sum;
    }
};

// score [rows][stride]: query row m scores positions 0..pos+m.
struct DsaScoreKernel : KernelBase {
    const float *iq, *iw; const uint16_t* ik; float* score; size_t stride; int pos;
    DsaScoreKernel(const float* q, const float* w, const uint16_t* k, float* s, size_t st, int p)
        : iq(q), iw(w), ik(k), score(s), stride(st), pos(p) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), t = it.get_global_id(1);
        if (t > size_t(pos) + m) return;
        const float* q = iq + m * kDsaHeads * kDsaDim;
        float total = 0.0f;
        for (int h = 0; h < kDsaHeads; ++h) {
            sycl::float4 acc(0.0f);
            for (int i = 0; i < kDsaDim; i += 4)
                acc += load_float4(q + h * kDsaDim + i) * load_half4(ik + t * kDsaDim + size_t(i));
            const float dot = sum4(acc);
            total += (iw[m * kDsaHeads + h] * kDsaScale) * (dot > 0.0f ? dot : 0.0f);
        }
        score[m * stride + t] = total;
    }
};

// Exact top-k of one row per work-group: four 8-bit histogram passes find the k-th largest key and how many of its ties
// (lowest t first) belong, then contiguous slices emit the chosen positions in ascending t.
struct DsaTopKKernel : KernelBase {
    static constexpr int kWg = 256;
    const float* score; int32_t* idx; size_t stride; int pos, k; LocalU slm;   // slm: 4 * 256 bins + 2 * 256 counts
    DsaTopKKernel(const float* s, int32_t* i, size_t st, int p, int k_, LocalU l)
        : score(s), idx(i), stride(st), pos(p), k(k_), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        const size_t n = size_t(pos) + m + 1;
        if (n <= size_t(k)) return;   // this row runs dense attention
        const float* s = score + m * stride;
        const size_t span = (n + size_t(kWg) - 1) / size_t(kWg);
        const int t0 = static_cast<int>(sycl::min(size_t(lane) * span, n));
        const int t1 = static_cast<int>(sycl::min(size_t(t0) + span, n));
        for (int p = 0; p < 4; ++p) slm[p * 256 + lane] = 0;
        sycl::group_barrier(it.get_group());
        uint32_t prefix = 0, need = static_cast<uint32_t>(k);
        for (int p = 0; p < 4; ++p) {
            const uint32_t shift = 24u - 8u * uint32_t(p);
            for (int t = t0; t < t1; ++t) {
                const uint32_t key = score_key(s[t]);
                if (p > 0 && (key >> (shift + 8u)) != prefix) continue;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    bin(slm[p * 256 + static_cast<int>((key >> shift) & 255u)]);
                bin.fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());
            uint32_t digit = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = slm[p * 256 + b];
                if (c >= need) { digit = uint32_t(b); break; }
                need -= c;
            }
            prefix = (prefix << 8) | digit;
        }
        uint32_t gt = 0, eq = 0;
        for (int t = t0; t < t1; ++t) {
            const uint32_t key = score_key(s[t]);
            gt += key > prefix ? 1u : 0u;
            eq += key == prefix ? 1u : 0u;
        }
        slm[1024 + lane] = gt;
        slm[1280 + lane] = eq;
        sycl::group_barrier(it.get_group());
        uint32_t gt_before = 0, eq_before = 0;
        for (int l = 0; l < lane; ++l) {
            gt_before += slm[1024 + l];
            eq_before += slm[1280 + l];
        }
        int32_t* o = idx + m * size_t(k);
        uint32_t at = gt_before + sycl::min(eq_before, need);
        for (int t = t0; t < t1; ++t) {
            const uint32_t key = score_key(s[t]);
            if (key > prefix || (key == prefix && eq_before++ < need)) o[at++] = t;
        }
    }
};

struct MqaKernel : KernelBase {
    const float* Q; const uint16_t *K, *V; const int32_t* idx; float* out; int pos;
    LocalF s, lanes;   // kDsaTopK scores; 2 * kLanes
    MqaKernel(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* i, float* o, int p, LocalF s_, LocalF l)
        : Q(q), K(k), V(v), idx(i), out(o), pos(p), s(s_), lanes(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t g = it.get_global_id(0), m = g / kHeads;
        const int lane = static_cast<int>(it.get_local_id(1));
        const int seq = pos + static_cast<int>(m) + 1;
        const bool sparse = seq > kDsaTopK;
        const int n = sparse ? kDsaTopK : seq;
        const int32_t* ids = idx + m * kDsaTopK;
        const float* q = Q + g * kHeadDim;
        float mx = -FLT_MAX;
        for (int t = lane; t < n; t += kLanes) {
            const uint16_t* key = K + size_t(sparse ? ids[t] : t) * kHeadDim;
            sycl::float4 acc(0.0f);
            for (int i = 0; i < kHeadDim; i += 4) acc += load_float4(q + i) * load_half4(key + i);
            const float v = sum4(acc) * kAttnScale;
            s[t] = v;
            mx = v > mx ? v : mx;
        }
        lanes[lane] = mx;
        sycl::group_barrier(it.get_group());
        for (int l = 0; l < kLanes; ++l) mx = lanes[l] > mx ? lanes[l] : mx;
        float acc = 0.0f;
        for (int t = lane; t < n; t += kLanes) {
            const float e = nc_exp(s[t] - mx);
            s[t] = e;
            acc += e;
        }
        const float inv = 1.0f / join_lanes(it, lanes, kLanes, acc);
        sycl::float4 o(0.0f);
        for (int t = 0; t < n; ++t)
            o += (s[t] * inv) * load_half4(V + size_t(sparse ? ids[t] : t) * kHeadDim + size_t(lane) * 4);
        store_float4(out + g * kHeadDim + size_t(lane) * 4, o);
    }
};

// Every work-item ranks its eight experts against all 512: rank < 10 is the slot in the routed list. Non-finite scores have
// no unique ranks, so the work-group agrees on them first and then writes ids = -1, weights = 0.
struct RouteKernel : KernelBase {
    const float *logits, *bias; int32_t* ids; float* wts; LocalF slm;
    // slm: 512 selection scores + 512 sigmoids + 10 routed sigmoids + 64 per-lane bad flags
    static constexpr int kBad = 2 * kExperts + kExpertsUsed, kSlm = kBad + kLanes;
    RouteKernel(const float* l, const float* b, int32_t* i, float* w, LocalF s)
        : logits(l), bias(b), ids(i), wts(w), slm(s) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        bool bad = false;
        for (int e = lane; e < kExperts; e += kLanes) {
            const float p = nc_sigmoid(logits[m * kExperts + e]), sel = p + bias[e];
            bad = bad || !nc_finite(p) || !nc_finite(sel);
            slm[e] = sel;
            slm[kExperts + e] = p;
        }
        slm[kBad + lane] = bad ? 1.0f : 0.0f;
        sycl::group_barrier(it.get_group());
        for (int l = 0; l < kLanes; ++l) bad = bad || slm[kBad + l] != 0.0f;
        if (bad) {   // the same answer in every work-item
            if (lane < kExpertsUsed) {
                ids[m * kExpertsUsed + lane] = -1;
                wts[m * kExpertsUsed + lane] = 0.0f;
            }
            return;
        }
        for (int e = lane; e < kExperts; e += kLanes) {
            const float mine = slm[e];
            int rank = 0;
            for (int o = 0; o < kExperts; ++o) rank += routes_before(slm[o], o, mine, e) ? 1 : 0;
            if (rank < kExpertsUsed) {
                slm[2 * kExperts + rank] = slm[kExperts + e];
                ids[m * kExpertsUsed + rank] = e;
            }
        }
        sycl::group_barrier(it.get_group());
        if (lane >= kExpertsUsed) return;
        float sum = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) sum += slm[2 * kExperts + r];
        sum = sum > 1e-12f ? sum : 1e-12f;
        wts[m * kExpertsUsed + lane] = (slm[2 * kExperts + lane] / sum) * kRoutedScale;
    }
};

// h [jobs][4096] = clamped_relu2(up[slot] @ x[row])
struct ExpertUpKernel : KernelBase {
    const uint8_t* stage; const ExpertJob* jobs; const float* x; float* h;
    ExpertUpKernel(const uint8_t* s, const ExpertJob* j, const float* x_, float* h_) : stage(s), jobs(j), x(x_), h(h_) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t j = it.get_global_id(0), i = it.get_global_id(1);
        const uint8_t* row = stage + size_t(jobs[j].slot) * kExpertBytes + i * kUpRowBytes;
        h[j * kExpertFF + i] = clamped_relu2(mxfp4_row_dot(row, x + size_t(jobs[j].row) * kLatent, kLatent / 32));
    }
};

// y [out][768] = down[slot] @ h
struct ExpertDownKernel : KernelBase {
    const uint8_t* stage; const ExpertJob* jobs; const float* h; float* y;
    ExpertDownKernel(const uint8_t* s, const ExpertJob* j, const float* h_, float* y_) : stage(s), jobs(j), h(h_), y(y_) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t j = it.get_global_id(0), i = it.get_global_id(1);
        const uint8_t* row = stage + size_t(jobs[j].slot) * kExpertBytes + kUpBytes + i * kDownRowBytes;
        y[size_t(jobs[j].out) * kLatent + i] = mxfp4_row_dot(row, h + j * kExpertFF, kExpertFF / 32);
    }
};

// Rank order, whatever batches the experts were staged in.
struct ExpertSumKernel : KernelBase {
    const float *y, *wts; float* out;
    ExpertSumKernel(const float* y_, const float* w, float* o) : y(y_), wts(w), out(o) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), i = it.get_global_id(1);
        float acc = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) {
            const size_t j = m * kExpertsUsed + r;
            acc += wts[j] * y[j * kLatent + i];
        }
        out[m * kLatent + i] = acc;
    }
};

// ---- Launchers (in-order queue) ------------------------------------------------------------------------------------

template <class Make> inline void submit_slm(sycl::queue& q, sycl::nd_range<2> range, size_t floats, Make make) {
    q.submit([&](sycl::handler& h) { h.parallel_for(range, make(LocalF(floats, h))); });
}
inline sycl::nd_range<1> flat_range(size_t n) {
    return {(n + kLanes - 1) / kLanes * kLanes, size_t(kLanes)};
}

inline void launch_hc_init(sycl::queue& q, const float* embd, float* streams, int M, int D) {
    q.parallel_for(lanes_range(M, D), HcInitKernel(embd, streams, D));
}
inline void launch_hc_read_norm(sycl::queue& q, const float* streams, const float* w, const float* rms_w, float* out,
                                int M, int D, float eps) {
    submit_slm(q, lanes_range(M), kLanes, [&](LocalF l) { return HcReadNormKernel(streams, w, rms_w, out, D, eps, l); });
}
inline void launch_hc_write(sycl::queue& q, float* streams, const float* mix, const float* write_w, const float* u, int M,
                            int D) {
    q.parallel_for(lanes_range(M, D), HcWriteKernel(streams, mix, write_w, u, D));
}
inline void launch_rms_norm(sycl::queue& q, const float* x, const float* w, float* out, int M, int n, float eps) {
    submit_slm(q, lanes_range(M), kLanes, [&](LocalF l) { return RmsNormKernel(x, w, out, n, eps, l); });
}
inline void launch_layer_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* out, int M, int n,
                              float eps) {
    submit_slm(q, lanes_range(M), 2 * kLanes, [&](LocalF l) { return LayerNormKernel(x, w, b, out, n, eps, l); });
}
inline void launch_relu2(sycl::queue& q, float* x, size_t n) { q.parallel_for(flat_range(n), Relu2Kernel(x, n)); }
inline void launch_add(sycl::queue& q, const float* a, const float* b, float* out, size_t n) {
    q.parallel_for(flat_range(n), AddKernel(a, b, out, n));
}
inline void launch_place_columns(sycl::queue& q, const float* x, float* out, int M, int n, int pitch) {
    q.parallel_for(lanes_range(M, n), PlaceColumnsKernel(x, out, n, pitch));
}
// Conv + silu into mixed, state rollover, then L2 norm of the query and key vectors.
inline void launch_gdp_prepare(sycl::queue& q, const float* raw, float* state, const float* conv_w, float* mixed, int M) {
    q.parallel_for(lanes_range(M, kGdpChannels), GdpConvKernel(raw, state, conv_w, mixed, kGdpChannels));
    q.parallel_for(flat_range(kGdpChannels), GdpConvStateKernel(raw, state, kGdpChannels, M));
    submit_slm(q, lanes_range(size_t(M) * kGdpHeads * (1 + kGdpSteps)), kLanes,
               [&](LocalF l) { return GdpL2NormKernel(mixed, l); });
}
inline void launch_gdp_recurrence(sycl::queue& q, const float* mixed, const float* beta_raw, const float* alpha_raw,
                                  const float* dt_b, const float* a, float* S, float* out, int M) {
    q.parallel_for(lanes_range(kGdpHeads), GdpRecurrenceKernel(mixed, beta_raw, alpha_raw, dt_b, a, S, out, M));
}
inline void launch_gdp_gate_norm(sycl::queue& q, float* out, const float* gate, const float* norm_w, int M) {
    submit_slm(q, lanes_range(size_t(M) * kGdpHeads), kLanes,
               [&](LocalF l) { return GdpGateNormKernel(out, gate, norm_w, l); });
}
inline void launch_append_f16(sycl::queue& q, const float* x, uint16_t* cache, int pos, int M, int n) {
    const size_t count = size_t(M) * n;
    q.parallel_for(flat_range(count), AppendF16Kernel(x, cache + size_t(pos) * n, count));
}
inline void launch_indexer_proj(sycl::queue& q, const float* w, const float* x, float* y, int M) {
    q.parallel_for(sycl::nd_range<2>({size_t(M) * kDsaHeads, size_t(kSimd)}, {1, size_t(kSimd)}), IndexerProjKernel(w, x, y));
}
// idx rows are written only for query rows that see more than kDsaTopK positions.
inline void launch_dsa_select(sycl::queue& q, const float* iq, const float* iw, const uint16_t* ik, float* score,
                              int32_t* idx, size_t stride, int pos, int M) {
    q.parallel_for(lanes_range(M, size_t(pos) + M), DsaScoreKernel(iq, iw, ik, score, stride, pos));
    q.submit([&](sycl::handler& h) {
        LocalU slm(6 * 256, h);
        h.parallel_for(sycl::nd_range<2>({size_t(M), size_t(DsaTopKKernel::kWg)}, {1, size_t(DsaTopKKernel::kWg)}),
                       DsaTopKKernel(score, idx, stride, pos, kDsaTopK, slm));
    });
}
inline void launch_mqa(sycl::queue& q, const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx,
                       float* out, int pos, int M) {
    q.submit([&](sycl::handler& h) {
        LocalF s(kDsaTopK, h), lanes(2 * kLanes, h);
        h.parallel_for(lanes_range(size_t(M) * kHeads), MqaKernel(Q, K, V, idx, out, pos, s, lanes));
    });
}
inline void launch_route(sycl::queue& q, const float* logits, const float* bias, int32_t* ids, float* wts, int M) {
    submit_slm(q, lanes_range(M), RouteKernel::kSlm,
               [&](LocalF l) { return RouteKernel(logits, bias, ids, wts, l); });
}
inline void launch_experts(sycl::queue& q, const uint8_t* stage, const ExpertJob* jobs, int n_jobs, const float* x,
                           float* h, float* y) {
    q.parallel_for(lanes_range(n_jobs, kExpertFF), ExpertUpKernel(stage, jobs, x, h));
    q.parallel_for(lanes_range(n_jobs, kLatent), ExpertDownKernel(stage, jobs, h, y));
}
inline void launch_expert_sum(sycl::queue& q, const float* y, const float* wts, float* out, int M) {
    q.parallel_for(lanes_range(M, kLatent), ExpertSumKernel(y, wts, out));
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::nemochonk
