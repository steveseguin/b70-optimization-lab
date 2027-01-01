#pragma once
// nemochonk_ops.hpp — NemoChonk-Nano-95B-A7B operators (Wave-NC1, clean room): one set of FP32 definitions, a plain C++
// reference (namespace ref) and the SYCL kernels that reproduce it bit for bit.
//
// Pure on purpose: no xe2_gemv.hpp, no gguf.hpp and no environment reads, so tests/test_nemochonk_ops_gpu.cpp builds
// only these kernels (include path: arcane/include, for the xetile16 layout). -DB70_SHARED_HOST_ONLY drops every SYCL
// dependency.
//
// How CPU == GPU stays exact:
//   - exp / tanh / log1p are the polynomials below on both sides, never libm or the device library (each within a few
//     ULP of libm; tests/test_nemochonk_ops_cpu.cpp measures it);
//   - every reduction has a written order. "Laned" sums split n elements over 64 lanes (i % 64), add ascending inside
//     a lane and then add the lanes in ascending order: one work-item is one lane, the lanes meet in SLM;
//   - build with -ffp-contract=off (scripts/build.sh does).
// Kernels: SIMD16, GRF 128, group barriers, SLM and striped sub-group block reads. No sub-group shuffle, broadcast or
// reduction: a shuffle or broadcast suppresses IGC's spill retry for every other kernel of the device image
// (playbook/hardware/intel-bmg-g31.md), and SYCL leaves the order of a reduction open.
//
// Translation-unit kernel-count split (neither macro defined == full unmodified header):
//   - B70_NEMOCHONK_CORE_ONLY: non-MoE core + raw MoE kernels/launchers only (no xetile16 kernels/launchers).
//   - B70_NEMOCHONK_XETILE16_ONLY: constants, ExpertJob/ExpertGroup/ExpertSlru, the host side of the expert copies
//     (OneJobThread, lookahead), scalar mxfp4/clamped_relu2, raw
//     ExpertUp/ExpertDown + launch_experts, and the xetile16 kernels/launchers only (no non-MoE core kernels).

#if defined(B70_NEMOCHONK_CORE_ONLY) && defined(B70_NEMOCHONK_XETILE16_ONLY)
#error "B70_NEMOCHONK_CORE_ONLY and B70_NEMOCHONK_XETILE16_ONLY are mutually exclusive"
#endif

#include "kernels/registry/xetile16_v0.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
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
inline constexpr size_t kUpDwords = kUpBytes / 4;
inline constexpr size_t kDownDwords = kDownBytes / 4;
inline constexpr size_t kExpertDwords = kExpertBytes / 4;
inline constexpr int kMoeLayers = 28;

// xetile16 layout of the expert matrices: 16-row x 256-column tiles, dword d of row r at tile[d * 16 + r].
namespace xt = kernels::registry::xetile16_v0;
inline constexpr size_t kTileDwords = xt::tile_dw(xt::kGgmlMxfp4);
inline constexpr size_t kTileRowBytes = xt::block_bytes_per_256(xt::kGgmlMxfp4);
static_assert(xt::kGgmlMxfp4 == 39 && xt::tile_dw(39) == 544 && kTileRowBytes == 8 * kMxfp4Block);
static_assert(xt::valid_shape(39, kExpertFF, kLatent) && xt::valid_shape(39, kLatent, kExpertFF));
static_assert(xt::valid_shape(39, 4096, 768) && xt::valid_shape(39, 768, 4096));
static_assert(kUpDwords == 417792 && kDownDwords == 417792 && kExpertDwords == 835584);
static_assert(kUpBytes % 4096 == 0 && kDownBytes % 4096 == 0);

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
// The same value from a nibble in bits 28..31 with one multiplication: the three magnitude bits are the top of a float's
// significand and the bottom of its exponent, so {0,1,2,3,4,6,8,12} * 2^-127 is a bit field. Code 8 gives -0, which a sum
// that starts at +0 cannot tell from +0. Needs FP32 subnormals.
inline float mxfp4_code_top(uint32_t top) {
    return std::bit_cast<float>((top & 0x80000000u) | ((top >> 6) & 0x01C00000u)) * 0x1p127f;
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
    const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
    for (int m = 0; m < M; ++m) {
        const float* s = streams + size_t(m) * kStreams * D;
        for (int d = 0; d < D; ++d) v[d] = w[0] * s[d] + w[1] * s[pitch + d] + w[2] * s[pitch2 + d];
        rms_norm(v.data(), rms_w, out + size_t(m) * D, D, eps);
    }
}

// S_new[so] = sum_si mix[so * 3 + si] * S[si] + write_w[so] * u
inline void hc_write(float* streams, const float* mix, const float* write_w, const float* u, int M, int D) {
    const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
    for (int m = 0; m < M; ++m)
        for (int d = 0; d < D; ++d) {
            float* s = streams + size_t(m) * kStreams * D + d;
            const float a = s[0], b = s[pitch], c = s[pitch2], x = u[size_t(m) * D + d];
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

// Up to 8 contiguous ExpertJobs that share `slot`.
struct ExpertGroup {
    int slot;
    int job_start;
    int count;
};
inline constexpr int kGroupMax = 8;

// Runs a group of any size in steps of MT rows or fewer: run(constant step, first job, jobs in the step).
template <int MT, class Run> __attribute__((always_inline)) inline void for_group(const ExpertGroup& g, Run run) {
    for (int done = 0; done < g.count;) {
        const int left = g.count - done;
        auto step = [&](auto n) __attribute__((always_inline)) {
            run(n, g.job_start + done, left < int(n) ? left : int(n));
            done += n;
        };
        if constexpr (MT >= 8) if (left > 4) { step(std::integral_constant<int, 8>{}); continue; }
        if constexpr (MT >= 4) if (left > 2) { step(std::integral_constant<int, 4>{}); continue; }
        if constexpr (MT >= 2) if (left > 1) { step(std::integral_constant<int, 2>{}); continue; }
        step(std::integral_constant<int, 1>{});
    }
}

// Which expert lives in which slot of the card cache: a segmented LRU (at most 1/2 of the slots protected, the rest on
// probation; half-sized probation prevents multi-turn prefill thrashing while retaining scan resistance) in fixed arrays. A new expert starts on probation; its first hit protects it, so one long prompt cannot wash
// out the experts that keep coming back. Slots touched since begin_chunk() are pinned and never evicted.
class ExpertSlru {
public:
    static constexpr uint16_t kNone = 0xFFFF;
    static constexpr int kMaxSlots = kMoeLayers * kExperts;
    static_assert(kMaxSlots < kNone);
    struct Stats { uint64_t hits = 0, misses = 0, evictions = 0, overflow = 0; };

    explicit ExpertSlru(int slots = 0)
        : n_(std::clamp(slots, 0, kMaxSlots)), protected_max_(n_ / 2), slot_of_(kMaxSlots, kNone),
          node_(static_cast<size_t>(n_)) {}

    int slots() const { return n_; }
    int resident() const { return used_; }
    int protected_count() const { return list_[1].size; }
    const Stats& stats() const { return stats_; }

    // One layer of one chunk. Everything it finds or inserts stays until the next call.
    void begin_chunk() {
        if (++epoch_ != 0) return;
        for (Node& x : node_) x.pin = 0;
        epoch_ = 1;
    }
    // The slot of a resident expert, or -1, and nothing else: no hit or miss is counted, no slot is pinned or moved.
    int peek(int layer, int expert) const noexcept {
        if (layer < 0 || layer >= kMoeLayers || expert < 0 || expert >= kExperts) return -1;
        const uint16_t s = slot_of_[key(layer, expert)];
        return s == kNone ? -1 : int(s);
    }
    // The slot of a resident expert, or -1.
    int find(int layer, int expert) {
        const uint16_t s = slot_of_[key(layer, expert)];
        if (s == kNone) {
            ++stats_.misses;
            return -1;
        }
        ++stats_.hits;
        node_[s].pin = epoch_;
        unlink(s);
        push_front(s, 1);
        while (list_[1].size > protected_max_) {   // the coldest protected slot gets a second chance on probation
            const uint16_t cold = list_[1].tail;
            unlink(cold);
            push_front(cold, 0);
        }
        return s;
    }
    // A slot for an expert find() did not have, or -1 when every slot is pinned. The caller fills it.
    int insert(int layer, int expert) {
        uint16_t s = kNone;
        if (used_ < n_) {
            s = static_cast<uint16_t>(used_++);
        } else {
            for (int l = 0; l < 2 && s == kNone; ++l)
                for (s = list_[l].tail; s != kNone && node_[s].pin == epoch_;) s = node_[s].prev;
            if (s == kNone) {
                ++stats_.overflow;
                return -1;
            }
            unlink(s);
            slot_of_[node_[s].key] = kNone;
            ++stats_.evictions;
        }
        node_[s].key = static_cast<uint16_t>(key(layer, expert));
        node_[s].pin = epoch_;
        slot_of_[node_[s].key] = s;
        push_front(s, 0);
        return s;
    }
    void clear() {
        std::fill(slot_of_.begin(), slot_of_.end(), kNone);
        std::fill(node_.begin(), node_.end(), Node{});
        list_[0] = list_[1] = List{};
        used_ = 0;
        epoch_ = 1;
    }

private:
    friend struct ExpertSlruProbe;   // tests/test_nemochonk_ops_cpu.cpp checks the lists
    struct Node { uint32_t pin = 0; uint16_t prev = kNone, next = kNone, key = 0, seg = 0; };
    struct List { uint16_t head = kNone, tail = kNone; int size = 0; };

    static size_t key(int layer, int expert) noexcept { return size_t(layer) * kExperts + size_t(expert); }
    void unlink(uint16_t s) {
        const Node& x = node_[s];
        List& l = list_[x.seg];
        (x.prev == kNone ? l.head : node_[x.prev].next) = x.next;
        (x.next == kNone ? l.tail : node_[x.next].prev) = x.prev;
        --l.size;
    }
    void push_front(uint16_t s, uint16_t seg) {
        List& l = list_[seg];
        Node& x = node_[s];
        x.seg = seg;
        x.prev = kNone;
        x.next = l.head;
        (l.head == kNone ? l.tail : node_[l.head].prev) = s;
        l.head = s;
        ++l.size;
    }

    int n_ = 0, protected_max_ = 0, used_ = 0;
    uint32_t epoch_ = 1;   // 0 marks a slot that was never pinned
    std::vector<uint16_t> slot_of_;   // [28][512]
    std::vector<Node> node_;
    List list_[2];   // probation, protected
    Stats stats_;
};

// ---- Expert copies, host side --------------------------------------------------------------------------------------

// One thread that runs jobs in the order they were posted, at most kCapacity of them waiting or running. A job may announce that its first
// part is done; the poster can wait for that or for the end. One thread posts and waits. It owns nothing a job touches until it has waited.
// A job that throws takes the jobs behind it along: they are dropped, and the next wait throws the error.
class OneJobThread {
public:
    static constexpr uint64_t kCapacity = 4;

    OneJobThread() : thread_([this] { work(); }) {}
    ~OneJobThread() {   // runs the posted jobs to their end first
        {
            const std::lock_guard lock(mu_);
            stop_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }
    OneJobThread(const OneJobThread&) = delete;
    OneJobThread& operator=(const OneJobThread&) = delete;

    // The number of the job, counted from 1. Never blocks: a full queue is an error of the caller.
    uint64_t post(std::function<void()> job) {
        {
            const std::lock_guard lock(mu_);
            if (posted_ - ended_.load() >= kCapacity) throw std::logic_error("NemoChonk: the copy thread has too many jobs");
            jobs_.push_back(std::move(job));
            ++posted_;
        }
        wake_.notify_one();
        return posted_;
    }
    void announce() {   // from inside a job, for that job alone
        {
            const std::lock_guard lock(mu_);
            announced_.store(running_, std::memory_order_release);
        }
        done_.notify_one();
    }
    // For the job posted last: an announcement of a job before it does not count. Also returns when that job has ended; throws what it, or
    // one before it, threw.
    void wait_announced() {
        wait(/*announced=*/true);
        if (ended_.load(std::memory_order_acquire) >= posted_) raise();
    }
    void finish() {   // every job posted
        wait(/*announced=*/false);
        raise();
    }
    std::exception_ptr settle() noexcept {   // after an error, or when nothing may be running: takes the jobs' own error
        wait(/*announced=*/false);
        return std::exchange(error_, nullptr);
    }

private:
    bool reached(bool announced) const noexcept {
        return ended_.load(std::memory_order_acquire) >= posted_ || (announced && announced_.load(std::memory_order_acquire) >= posted_);
    }
    void wait(bool announced) noexcept {
        for (int i = 0; i < 2000; ++i) {   // some tens of microseconds: shorter than a wake-up
            if (reached(announced)) return;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        std::unique_lock lock(mu_);
        done_.wait(lock, [&] { return reached(announced); });
    }
    void raise() {   // every job has ended, so error_ is the poster's
        if (const std::exception_ptr e = std::exchange(error_, nullptr)) std::rethrow_exception(e);
    }
    void work() {
        std::unique_lock lock(mu_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            std::function<void()> job = std::move(jobs_.front());
            jobs_.pop_front();
            running_ = ended_.load() + 1;
            const bool dropped = error_ != nullptr;
            lock.unlock();
            std::exception_ptr failed;
            try {
                if (!dropped) job();
            } catch (...) {
                failed = std::current_exception();
            }
            job = nullptr;   // what it holds goes before anyone hears of its end
            lock.lock();
            if (failed) error_ = failed;
            ended_.store(running_, std::memory_order_release);
            done_.notify_one();
        }
    }
    std::mutex mu_;
    std::condition_variable wake_, done_;
    std::deque<std::function<void()>> jobs_;
    std::exception_ptr error_;   // the poster reads it only once every job has ended
    uint64_t posted_ = 0;        // written by the poster alone
    uint64_t running_ = 0;       // the worker's
    std::atomic<uint64_t> announced_{0}, ended_{0};   // number of the last job that did
    bool stop_ = false;
    std::thread thread_;   // last: it uses everything above
};

// Waits for the jobs of the thread, if there is one, when a scope is left. Only an error leaves any, and that error is the one that counts.
// disarm() before a job that is meant to outlive the scope.
struct SettleOnUnwind {
    OneJobThread* thread;
    explicit SettleOnUnwind(OneJobThread* t) : thread(t) {}
    ~SettleOnUnwind() { if (thread) (void)thread->settle(); }
    void disarm() noexcept { thread = nullptr; }
    SettleOnUnwind(const SettleOnUnwind&) = delete;
    SettleOnUnwind& operator=(const SettleOnUnwind&) = delete;
};

// B70_NEMOCHONK_LOOKAHEAD. The router of the next MoE block, run on the streams as they are before this block's feed-forward part has
// written them, guesses the experts that block will miss. The guess only decides what is copied early: ids, weights, cache slots and their
// order all come from the real router. For steps of up to kLaRows rows.
inline constexpr int kLaRows = 4, kLaMax = 16;

// What the host reads of a guess, and all the card keeps for one. Rows [M] of each.
struct LaRead {
    float logits[size_t(kLaRows) * kExperts];
    int32_t ids[size_t(kLaRows) * kExpertsUsed];   // -1 for a row without a ranking
};
struct LaScratch {
    alignas(64) float shortcut[size_t(kLaRows) * kEmbd];
    alignas(64) LaRead read;
    alignas(64) float wts[size_t(kLaRows) * kExpertsUsed];
};
static_assert(sizeof(LaRead) == 8352 && std::is_trivially_copyable_v<LaRead>);
static_assert(offsetof(LaScratch, read) % 64 == 0 && offsetof(LaRead, ids) % 64 == 0 && offsetof(LaScratch, wts) % 64 == 0 &&
              sizeof(LaScratch) % 64 == 0);
// It lies in the conv input of the GDP mixer, [64][kGdpChannels] floats, behind the rows a step of kLaRows can touch. Two of them take
// turns: the next guess may be computed before the h2d thread has read the last one.
inline constexpr size_t kLaBase = size_t(kLaRows) * kGdpChannels;   // floats
inline constexpr size_t kLaEnd = kLaBase + 2 * sizeof(LaScratch) / sizeof(float);
static_assert(kLaBase * sizeof(float) % 64 == 0);

// Up to `cap` guessed experts that are not in the cache, by their best logit in any row that routes to them, the smaller id first among
// equals. Rows without a ranking and logits that are not finite do not count: a guess is never an error. Returns how many `out` got.
inline int rank_lookahead(const LaRead& r, int M, int cap, const ExpertSlru& cache, int layer, std::array<int, kLaMax>& out) {
    std::array<float, kExperts> best;
    std::array<bool, kExperts> seen{};
    std::array<int, size_t(kLaRows) * kExpertsUsed> cold;
    int n = 0;
    for (int m = 0; m < std::min(M, kLaRows); ++m)
        for (int i = 0; i < kExpertsUsed; ++i) {
            const int e = r.ids[m * kExpertsUsed + i];
            if (e < 0 || e >= kExperts || cache.peek(layer, e) >= 0) continue;
            const float v = r.logits[m * kExperts + e];
            if (!nc_finite(v)) continue;
            if (!std::exchange(seen[size_t(e)], true)) cold[size_t(n++)] = e, best[size_t(e)] = v;
            else best[size_t(e)] = std::max(best[size_t(e)], v);
        }
    std::sort(cold.begin(), cold.begin() + n, [&](int a, int b) { return routes_before(best[size_t(a)], a, best[size_t(b)], b); });
    const int take = std::clamp(std::min(cap, n), 0, kLaMax);
    std::copy_n(cold.begin(), take, out.begin());
    return take;
}

// The experts a guess has copied: experts[i] is the i-th of staging half `half`. Belongs to the h2d thread while it has a job.
struct LookaheadState {
    bool valid = false;
    int moe_index = -1;
    size_t half = 0;
    int n_la = 0;
    std::array<int, kLaMax> experts{};
    bool covers(int layer) const noexcept { return valid && moe_index == layer; }
    int find(int expert) const noexcept {   // its place in the half, or -1
        for (int i = 0; i < n_la; ++i)
            if (experts[size_t(i)] == expert) return i;
        return -1;
    }
    void clear() noexcept { *this = LookaheadState{}; }
};

// One expert of a MoE step, its slot, and where its jobs and groups start.
struct ExpertUse { int expert = 0, slot = 0, job0 = 0, group0 = 0; };

// The missing experts of a step in the order they are run: la_hits that a guess has copied, then the others with a slot (`cached` in all),
// then `overflow` without one, which run from staging in rounds of half_slots.
struct MissPlan {
    int la_hits = 0, cached = 0, overflow = 0;
    std::array<int, kLaMax> la_src{};   // [la_hits] ascending: the place of each in the half of the guess
};
// The slots are assigned in the order of `missing`, whatever the guess was, so the cache goes through the same states with and without one.
// A guessed expert that gets no slot is copied again like any other.
inline MissPlan place_missing(ExpertSlru& cache, int layer, const int* missing, int n, int half_slots, const LookaheadState& la,
                              ExpertUse* out) {
    MissPlan p;
    std::array<int, kExperts> slot;
    std::array<int, kLaMax> guessed;   // by place in the half: index into missing
    guessed.fill(-1);
    for (int i = 0; i < n; ++i) {   // once insert() fails it fails for the rest of the step
        slot[size_t(i)] = cache.insert(layer, missing[i]);
        if (slot[size_t(i)] < 0) continue;
        ++p.cached;
        if (!la.covers(layer)) continue;
        if (const int src = la.find(missing[i]); src >= 0) guessed[size_t(src)] = i;
    }
    for (int src = 0; src < kLaMax; ++src) {
        const int i = guessed[size_t(src)];
        if (i < 0) continue;
        out[p.la_hits] = {missing[i], slot[size_t(i)], 0, 0};
        p.la_src[size_t(p.la_hits++)] = src;
        slot[size_t(i)] = -2;   // placed
    }
    int at = p.la_hits;
    for (int i = 0; i < n; ++i) {
        if (slot[size_t(i)] >= 0) out[at++] = {missing[i], slot[size_t(i)], 0, 0};
        else if (slot[size_t(i)] == -1) out[p.cached + p.overflow] = {missing[i], p.overflow % half_slots, 0, 0}, ++p.overflow;
    }
    return p;
}

// Pure host validation helpers (also compiled under -DB70_SHARED_HOST_ONLY for standalone CPU tests).
inline bool hc_ranges_overlap(const void* a, size_t asz, const void* b, size_t bsz) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa <= pb ? (pb - pa) < asz : (pa - pb) < bsz;
}
// snap / snap_stride: rollback copies of the state after tokens 0 .. M - 2. snap_stride counts floats and must cover
// one layer's state; anything less throws, and so does a stride whose M - 1 slots overflow size_t in bytes.
inline bool gdp_snap_stride_ok(size_t snap_stride, size_t layer_floats, int M) {
    if (M <= 1) return true;
    return snap_stride >= layer_floats && snap_stride <= std::numeric_limits<size_t>::max() / sizeof(float) / size_t(M - 1);
}
inline void validate_gdp_rec_gate_norm_args(const float* mixed, const float* beta_raw, const float* alpha_raw,
                                            const float* dt_b, const float* a, const float* S, const float* gate,
                                            const float* norm_w, const float* out, int M, const float* snap,
                                            size_t snap_stride) {
    if (M < 1) throw std::invalid_argument("launch_gdp_rec_gate_norm: M must be positive");
    if (!mixed || !beta_raw || !alpha_raw || !dt_b || !a || !S || !gate || !norm_w || !out)
        throw std::invalid_argument("launch_gdp_rec_gate_norm: null pointer argument");
    if (snap && M > 1 && !gdp_snap_stride_ok(snap_stride, size_t(kGdpStateElems), M))
        throw std::invalid_argument("launch_gdp_rec_gate_norm: snap_stride " + std::to_string(snap_stride) +
                                    " is invalid for one layer's state or overflows M-1 steps in bytes");
    // Option B (variants 2/3) writes pre-gate last_o into out before stage 2 reads gate/norm_w in place.
    const size_t osz = size_t(M) * size_t(kGdpInner) * sizeof(float);
    if (hc_ranges_overlap(out, osz, gate, osz) || hc_ranges_overlap(out, osz, norm_w, size_t(kGdpInner) * sizeof(float)))
        throw std::invalid_argument("launch_gdp_rec_gate_norm: out overlaps gate or norm_w");
    // Every variant writes out while the recurrence may still read its inputs, the state or write the snapshots.
    const size_t rows = size_t(M), heads = size_t(kGdpHeads), layer = size_t(kGdpStateElems) * sizeof(float);
    if (hc_ranges_overlap(out, osz, mixed, rows * size_t(kGdpChannels) * sizeof(float))
        || hc_ranges_overlap(out, osz, beta_raw, rows * heads * size_t(kGdpSteps) * sizeof(float))
        || hc_ranges_overlap(out, osz, alpha_raw, rows * heads * sizeof(float))
        || hc_ranges_overlap(out, osz, dt_b, heads * sizeof(float)) || hc_ranges_overlap(out, osz, a, heads * sizeof(float))
        || hc_ranges_overlap(out, osz, S, layer))
        throw std::invalid_argument("launch_gdp_rec_gate_norm: out overlaps mixed, beta_raw, alpha_raw, dt_b, a or S");
    // Slot by slot using integer addresses (avoid forming out-of-object pointers on synthetic max-stride tests).
    if (snap && M > 1) {
        const size_t last = size_t(M - 2) * snap_stride * sizeof(float);
        const uintptr_t base = reinterpret_cast<uintptr_t>(snap);
        constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
        if (last > kMaxAddr - base || layer - 1 > kMaxAddr - base - last)
            throw std::invalid_argument("launch_gdp_rec_gate_norm: snapshot address overflow");
        const uintptr_t out_lo = reinterpret_cast<uintptr_t>(out);
        for (int m = 0; m < M - 1; ++m) {
            const uintptr_t slot_lo = base + size_t(m) * snap_stride * sizeof(float);
            const bool overlap = out_lo <= slot_lo ? (slot_lo - out_lo) < osz : (out_lo - slot_lo) < layer;
            if (overlap)
                throw std::invalid_argument("launch_gdp_rec_gate_norm: out overlaps snap");
        }
    }
}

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

template <int N, class F> [[clang::always_inline]] inline void unroll(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

#ifndef B70_NEMOCHONK_XETILE16_ONLY
struct HcInitKernel : KernelBase {
    const float* embd; float* streams; int D;
    HcInitKernel(const float* e, float* s, int d) : embd(e), streams(s), D(d) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0), d = it.get_global_id(1);
        if (d >= size_t(D)) return;
        const float v = embd[m * D + d];
        float* s = streams + m * kStreams * D + d;
        s[0] = v; s[size_t(D)] = v; s[size_t(2) * size_t(D)] = v;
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
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        float* o = out + m * D;
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        float acc = 0.0f;
        for (int d = lane; d < D; d += kLanes) {
            const float v = w0 * s[d] + w1 * s[pitch + d] + w2 * s[pitch2 + d];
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
        const float a = s[0], b = s[D], c = s[size_t(2) * size_t(D)], x = u[m * D + d];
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
// snap (optional): the state after token m, for every m < M - 1, at snap + m * snap_stride (floats).
struct GdpConvStateKernel : KernelBase {
    const float* raw; float* state; int C, M; float* snap; size_t snap_stride;
    GdpConvStateKernel(const float* r, float* s, int c, int m, float* sn = nullptr, size_t stride = 0)
        : raw(r), state(s), C(c), M(m), snap(sn), snap_stride(stride) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t c = it.get_global_id(0);
        if (c >= size_t(C)) return;
        if (snap) {   // before the update below: these rows still read the old state
            for (int m = 0; m < M - 1; ++m)
                for (int t = 0; t < kConvKernel - 1; ++t) {
                    const int src = m + 1 + t;
                    snap[size_t(m) * snap_stride + size_t(t) * C + c] =
                        src < kConvKernel - 1 ? state[size_t(src) * C + c] : raw[size_t(src - (kConvKernel - 1)) * C + c];
                }
        }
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
// snap (optional): S after token m, for every m < M - 1, at snap + m * snap_stride (floats). S ends after token M - 1.
struct GdpRecurrenceKernel : KernelBase {
    const float *mixed, *beta_raw, *alpha_raw, *dt_b, *a; float *S, *out; int M; float* snap; size_t snap_stride;
    GdpRecurrenceKernel(const float* mx, const float* b, const float* al, const float* dt, const float* a_, float* s,
                        float* o, int m, float* sn = nullptr, size_t stride = 0)
        : mixed(mx), beta_raw(b), alpha_raw(al), dt_b(dt), a(a_), S(s), out(o), M(m), snap(sn), snap_stride(stride) {}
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
            if (snap && m < M - 1) {   // a pure copy: the arithmetic above is the same with and without it
                float* keep = snap + size_t(m) * snap_stride + size_t(hh) * kGdpKey * kGdpValue + j;
                for (int i = 0; i < kGdpKey; ++i) keep[size_t(i) * kGdpValue] = s[size_t(i) * kGdpValue];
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

// Wave-NC5 fused GDP conv + conv_state + L2 norm. One work-group per 128-channel block (0..95 are the L2-normalized
// query/key vectors, 96..131 are the untouched-by-L2 V channels). State is read from global memory for every conv and
// snapshot read and written back only after the m loop, so no work-group can overwrite another's old state.
struct GdpConvStateL2Kernel : KernelBase {
    const float *raw, *conv_w; float *state, *mixed; int M; float* snap; size_t snap_stride; LocalF slm;
    GdpConvStateL2Kernel(const float* r, float* s, const float* w, float* m, int mrows, float* sn, size_t stride, LocalF l)
        : raw(r), conv_w(w), state(s), mixed(m), M(mrows), snap(sn), snap_stride(stride), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t blk = it.get_global_id(0), lane = it.get_local_id(1);
        const size_t ca = blk * kGdpKey + lane, cb = ca + kLanes;
        const size_t l2_blocks = size_t(kGdpHeads) * (1 + kGdpSteps);
        for (int m = 0; m < M; ++m) {
            const size_t mrow = size_t(m) * size_t(kGdpChannels);
            float acc_a = 0.0f, acc_b = 0.0f;
            for (size_t j = 0; j < size_t(kConvKernel); ++j) {
                const int t = m + static_cast<int>(j);
                const float xa = t < kConvKernel - 1 ? state[size_t(t) * kGdpChannels + ca]
                                                     : raw[size_t(t - (kConvKernel - 1)) * kGdpChannels + ca];
                const float xb = t < kConvKernel - 1 ? state[size_t(t) * kGdpChannels + cb]
                                                     : raw[size_t(t - (kConvKernel - 1)) * kGdpChannels + cb];
                acc_a += xa * conv_w[ca * kConvKernel + j];
                acc_b += xb * conv_w[cb * kConvKernel + j];
            }
            mixed[mrow + ca] = nc_silu(acc_a);
            mixed[mrow + cb] = nc_silu(acc_b);
            if (snap && m < M - 1) {
                for (int t = 0; t < kConvKernel - 1; ++t) {
                    const int src = m + 1 + t;
                    const float sa = src < kConvKernel - 1 ? state[size_t(src) * kGdpChannels + ca]
                                                           : raw[size_t(src - (kConvKernel - 1)) * kGdpChannels + ca];
                    const float sb = src < kConvKernel - 1 ? state[size_t(src) * kGdpChannels + cb]
                                                           : raw[size_t(src - (kConvKernel - 1)) * kGdpChannels + cb];
                    float* dst = snap + size_t(m) * snap_stride + size_t(t) * kGdpChannels;
                    dst[ca] = sa;
                    dst[cb] = sb;
                }
            }
            if (blk < l2_blocks) {
                sycl::group_barrier(it.get_group());   // all 128 mixed values of this vector are written
                float* x = mixed + mrow + blk * kGdpKey;
                const int l = static_cast<int>(lane);
                float acc = 0.0f;
                for (int i = l; i < kGdpKey; i += kLanes) acc += x[i] * x[i];
                const float norm = nc_sqrt(join_lanes(it, slm, 0, acc));
                const float scale = 1.0f / (norm > kL2Eps ? norm : kL2Eps);
                for (int i = l; i < kGdpKey; i += kLanes) x[i] = x[i] * scale;
                sycl::group_barrier(it.get_group());   // protect slm before the next m's join_lanes
            }
        }
        // Ascending t per channel: row t only reads row M + t, which is not yet overwritten.
        for (int t = 0; t < kConvKernel - 1; ++t) {
            const int src = M + t;
            const float sa = src < kConvKernel - 1 ? state[size_t(src) * kGdpChannels + ca]
                                                   : raw[size_t(src - (kConvKernel - 1)) * kGdpChannels + ca];
            const float sb = src < kConvKernel - 1 ? state[size_t(src) * kGdpChannels + cb]
                                                   : raw[size_t(src - (kConvKernel - 1)) * kGdpChannels + cb];
            state[size_t(t) * kGdpChannels + ca] = sa;
            state[size_t(t) * kGdpChannels + cb] = sb;
        }
    }
};

// Wave-NC5 fused GDP recurrence + gate RMSNorm. 24 WGs x 64 lanes (one WG per head, lane j owns state column j of the
// 32 KiB SLM state tile). Column j is private to lane j; the only cross-lane exchange is gate norm's join_lanes.
struct GdpRecGateNormKernel : KernelBase {
    const float *mixed, *beta_raw, *alpha_raw, *dt_b, *a, *gate, *norm_w; float *S, *out; int M;
    float* snap; size_t snap_stride; LocalF tile, red;
    GdpRecGateNormKernel(const float* mx, const float* b, const float* al, const float* dt, const float* a_, float* s,
                         const float* g, const float* nw, float* o, int m, float* sn, size_t stride, LocalF t, LocalF r)
        : mixed(mx), beta_raw(b), alpha_raw(al), dt_b(dt), a(a_), gate(g), norm_w(nw), S(s), out(o), M(m), snap(sn),
          snap_stride(stride), tile(t), red(r) {}
    void operator()(sycl::nd_item<2> it) const {
        const int hh = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(1));
        const size_t sj = size_t(hh) * kGdpKey * kGdpValue + size_t(j);
        for (int i = 0; i < kGdpKey; ++i) tile[size_t(i) * kGdpValue + j] = S[sj + size_t(i) * kGdpValue];
        for (int m = 0; m < M; ++m) {
            const float* mx = mixed + size_t(m) * kGdpChannels;
            const float* qh = mx + size_t(hh) * kGdpKey;
            const float decay = nc_exp(nc_softplus(alpha_raw[size_t(m) * kGdpHeads + hh] + dt_b[hh]) * a[hh]);
            float last_o = 0.0f;
            for (int step = 0; step < kGdpSteps; ++step) {
                const int sh = step * kGdpHeads + hh;
                const float* k = mx + kGdpQ + size_t(sh) * kGdpKey;
                const float v = mx[size_t(kGdpQ + kGdpK) + size_t(sh) * kGdpValue + j];
                float kv = 0.0f;
                if (step == 0) {
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * kGdpValue + j] * decay;
                        tile[size_t(i) * kGdpValue + j] = d;
                        kv += d * k[i];
                    }
                } else {
                    for (int i = 0; i < kGdpKey; ++i) kv += tile[size_t(i) * kGdpValue + j] * k[i];
                }
                const float delta = (v - kv) * nc_sigmoid(beta_raw[size_t(m) * kGdpHeads * kGdpSteps + sh]);
                if (step < kGdpSteps - 1) {
                    for (int i = 0; i < kGdpKey; ++i) tile[size_t(i) * kGdpValue + j] += k[i] * delta;
                } else {
                    float o = 0.0f;
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * kGdpValue + j] + k[i] * delta;
                        tile[size_t(i) * kGdpValue + j] = d;
                        o += d * (qh[i] * kGdpQScale);
                    }
                    last_o = o;
                }
            }
            if (snap && m < M - 1) {   // pure copy of this lane's own SLM column; no cross-lane access to tile
                float* keep = snap + size_t(m) * snap_stride + size_t(hh) * kGdpKey * kGdpValue + size_t(j);
                for (int i = 0; i < kGdpKey; ++i) keep[size_t(i) * kGdpValue] = tile[size_t(i) * kGdpValue + j];
            }
            // Exact GdpGateNormKernel on row (m * kGdpHeads + hh) of [M][kGdpInner].
            const size_t o_idx = size_t(m) * kGdpInner + size_t(hh) * kGdpValue + size_t(j);
            const float v = last_o * nc_silu(gate[o_idx]);
            const float sum = join_lanes(it, red, 0, 0.0f + v * v);
            const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(kGdpValue) + kRmsEps);
            out[o_idx] = (v * scale) * norm_w[size_t(hh) * kGdpValue + j];
            sycl::group_barrier(it.get_group());   // protect red before the next m's join_lanes
        }
        for (int i = 0; i < kGdpKey; ++i) S[sj + size_t(i) * kGdpValue] = tile[size_t(i) * kGdpValue + j];
    }
};

// Wave-NC7 GDP V2 Option A: same 24 WGs x 64 lanes geometry and private lane-j SLM state column, but stages the three
// k vectors and qh*qscale for token m into SLM once per work-group (instead of global k[i]/qh[i] loads on every i), and
// unrolls the 128-iteration i loops by 4 so independent multiplies and SLM loads overlap. Arithmetic order is verbatim:
// ascending i=0..127 kv/o sums, exact decay/delta/tile update expressions and exact GdpGateNormKernel join_lanes(64).
struct GdpRecGateNormV2Kernel : KernelBase {
    static constexpr int kQBase = kGdpSteps * kGdpKey;          // 384 floats of k in aux[0..383]
    static constexpr int kRedBase = kQBase + kGdpKey;           // 512 floats (+ 128 qh*qscale -> 576 total aux floats)
    const float *mixed, *beta_raw, *alpha_raw, *dt_b, *a, *gate, *norm_w; float *S, *out; int M;
    float* snap; size_t snap_stride; LocalF tile, aux;
    GdpRecGateNormV2Kernel(const float* mx, const float* b, const float* al, const float* dt, const float* a_,
                           float* s, const float* g, const float* nw, float* o, int m, float* sn, size_t stride,
                           LocalF t, LocalF ax)
        : mixed(mx), beta_raw(b), alpha_raw(al), dt_b(dt), a(a_), gate(g), norm_w(nw), S(s), out(o), M(m), snap(sn),
          snap_stride(stride), tile(t), aux(ax) {}
    void operator()(sycl::nd_item<2> it) const {
        const int hh = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(1));
        const int lane = static_cast<int>(it.get_local_id(1));
        const size_t sj = size_t(hh) * kGdpKey * kGdpValue + size_t(j);
        for (int i = 0; i < kGdpKey; ++i) tile[size_t(i) * kGdpValue + j] = S[sj + size_t(i) * kGdpValue];
        for (int m = 0; m < M; ++m) {
            const float* mx = mixed + size_t(m) * kGdpChannels;
            const float* qh = mx + size_t(hh) * kGdpKey;
            // Cooperative coalesced stage of qh*qscale and k[step][i] into SLM (shared read-only during the m body).
            for (int i = lane; i < kGdpKey; i += kLanes) aux[kQBase + i] = qh[i] * kGdpQScale;
            #pragma unroll
            for (int st = 0; st < kGdpSteps; ++st)
                for (int i = lane; i < kGdpKey; i += kLanes)
                    aux[st * kGdpKey + i] = mx[kGdpQ + size_t(st * kGdpHeads + hh) * kGdpKey + i];
            sycl::group_barrier(it.get_group());

            const float decay = nc_exp(nc_softplus(alpha_raw[size_t(m) * kGdpHeads + hh] + dt_b[hh]) * a[hh]);
            float last_o = 0.0f;
            #pragma unroll
            for (int step = 0; step < kGdpSteps; ++step) {
                const int base = step * kGdpKey;
                const float v = mx[size_t(kGdpQ + kGdpK) + size_t(step * kGdpHeads + hh) * kGdpValue + j];
                const float beta = nc_sigmoid(beta_raw[size_t(m) * kGdpHeads * kGdpSteps
                                                      + size_t(step) * kGdpHeads + hh]);
                float kv = 0.0f;
                if (step == 0) {
                    #pragma unroll 4
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * kGdpValue + j] * decay;
                        tile[size_t(i) * kGdpValue + j] = d;
                        kv += d * aux[base + i];
                    }
                } else {
                    #pragma unroll 4
                    for (int i = 0; i < kGdpKey; ++i) kv += tile[size_t(i) * kGdpValue + j] * aux[base + i];
                }
                const float delta = (v - kv) * beta;
                if (step < kGdpSteps - 1) {
                    #pragma unroll 4
                    for (int i = 0; i < kGdpKey; ++i)
                        tile[size_t(i) * kGdpValue + j] += aux[base + i] * delta;
                } else {
                    float o = 0.0f;
                    #pragma unroll 4
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * kGdpValue + j] + aux[base + i] * delta;
                        tile[size_t(i) * kGdpValue + j] = d;
                        o += d * aux[kQBase + i];
                    }
                    last_o = o;
                }
            }
            if (snap && m < M - 1) {
                float* keep = snap + size_t(m) * snap_stride + size_t(hh) * kGdpKey * kGdpValue + size_t(j);
                for (int i = 0; i < kGdpKey; ++i) keep[size_t(i) * kGdpValue] = tile[size_t(i) * kGdpValue + j];
            }
            const size_t o_idx = size_t(m) * kGdpInner + size_t(hh) * kGdpValue + size_t(j);
            const float vg = last_o * nc_silu(gate[o_idx]);
            const float sum = join_lanes(it, aux, kRedBase, 0.0f + vg * vg);
            const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(kGdpValue) + kRmsEps);
            out[o_idx] = (vg * scale) * norm_w[size_t(hh) * kGdpValue + j];
            sycl::group_barrier(it.get_group());   // protect aux (ks/qh/red) before the next m's staging
        }
        for (int i = 0; i < kGdpKey; ++i) S[sj + size_t(i) * kGdpValue] = tile[size_t(i) * kGdpValue + j];
    }
};

// Wave-NC7 GDP V2 Option B stage 1: recurrence only (no cross-lane reduction), split by state column groups so all 32
// Xe cores fill uniformly: ColLanes=16 -> 24*4 = 96 WGs (3 WGs/core, 10 KiB SLM/WG), ColLanes=32 -> 24*2 = 48 WGs
// (18 KiB SLM/WG). Column j is independent of every other column in recurrence and snapshot, so splitting columns
// across work-groups is bitwise exact. Writes raw pre-gate `last_o` to out; stage 2 is launch_gdp_gate_norm (64 lanes,
// verbatim GdpGateNormKernel join_lanes) in-place on out on the same in-order queue.
template <int ColLanes>
struct GdpRecV2Kernel : KernelBase {
    static_assert(ColLanes == 16 || ColLanes == 32);
    static constexpr int kColGroups = kGdpValue / ColLanes;
    static constexpr int kAuxFloats = kGdpSteps * kGdpKey + kGdpKey;   // 512 floats
    const float *mixed, *beta_raw, *alpha_raw, *dt_b, *a; float *S, *out; int M;
    float* snap; size_t snap_stride; LocalF tile, aux;
    GdpRecV2Kernel(const float* mx, const float* b, const float* al, const float* dt, const float* a_, float* s,
                   float* o, int m, float* sn, size_t stride, LocalF t, LocalF ax)
        : mixed(mx), beta_raw(b), alpha_raw(al), dt_b(dt), a(a_), S(s), out(o), M(m), snap(sn), snap_stride(stride),
          tile(t), aux(ax) {}
    void operator()(sycl::nd_item<2> it) const {
        const int gid = static_cast<int>(it.get_group(0));
        const int hh = gid / kColGroups, cg = gid % kColGroups;
        const int lane = static_cast<int>(it.get_local_id(1));
        const int j = cg * ColLanes + lane;
        const size_t sj = size_t(hh) * kGdpKey * kGdpValue + size_t(j);
        for (int i = 0; i < kGdpKey; ++i) tile[size_t(i) * ColLanes + lane] = S[sj + size_t(i) * kGdpValue];
        for (int m = 0; m < M; ++m) {
            const float* mx = mixed + size_t(m) * kGdpChannels;
            const float* qh = mx + size_t(hh) * kGdpKey;
            for (int i = lane; i < kGdpKey; i += ColLanes) aux[kGdpSteps * kGdpKey + i] = qh[i] * kGdpQScale;
            #pragma unroll
            for (int st = 0; st < kGdpSteps; ++st)
                for (int i = lane; i < kGdpKey; i += ColLanes)
                    aux[st * kGdpKey + i] = mx[kGdpQ + size_t(st * kGdpHeads + hh) * kGdpKey + i];
            sycl::group_barrier(it.get_group());

            const float decay = nc_exp(nc_softplus(alpha_raw[size_t(m) * kGdpHeads + hh] + dt_b[hh]) * a[hh]);
            float last_o = 0.0f;
            #pragma unroll
            for (int step = 0; step < kGdpSteps; ++step) {
                const int base = step * kGdpKey;
                const float v = mx[size_t(kGdpQ + kGdpK) + size_t(step * kGdpHeads + hh) * kGdpValue + j];
                const float beta = nc_sigmoid(beta_raw[size_t(m) * kGdpHeads * kGdpSteps
                                                      + size_t(step) * kGdpHeads + hh]);
                float kv = 0.0f;
                if (step == 0) {
                    #pragma unroll 8
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * ColLanes + lane] * decay;
                        tile[size_t(i) * ColLanes + lane] = d;
                        kv += d * aux[base + i];
                    }
                } else {
                    #pragma unroll 8
                    for (int i = 0; i < kGdpKey; ++i) kv += tile[size_t(i) * ColLanes + lane] * aux[base + i];
                }
                const float delta = (v - kv) * beta;
                if (step < kGdpSteps - 1) {
                    #pragma unroll 8
                    for (int i = 0; i < kGdpKey; ++i)
                        tile[size_t(i) * ColLanes + lane] += aux[base + i] * delta;
                } else {
                    float o = 0.0f;
                    #pragma unroll 8
                    for (int i = 0; i < kGdpKey; ++i) {
                        const float d = tile[size_t(i) * ColLanes + lane] + aux[base + i] * delta;
                        tile[size_t(i) * ColLanes + lane] = d;
                        o += d * aux[kGdpSteps * kGdpKey + i];
                    }
                    last_o = o;
                }
            }
            if (snap && m < M - 1) {
                float* keep = snap + size_t(m) * snap_stride + size_t(hh) * kGdpKey * kGdpValue + size_t(j);
                for (int i = 0; i < kGdpKey; ++i) keep[size_t(i) * kGdpValue] = tile[size_t(i) * ColLanes + lane];
            }
            out[size_t(m) * kGdpInner + size_t(hh) * kGdpValue + j] = last_o;
            sycl::group_barrier(it.get_group());   // all lanes done reading aux before next m overwrites it
        }
        for (int i = 0; i < kGdpKey; ++i) S[sj + size_t(i) * kGdpValue] = tile[size_t(i) * ColLanes + lane];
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

// One sub-group per output. The lanes meet in SLM and lane 0 adds them in the halving order of ref::indexer_proj, so the
// order does not depend on the compiler. FP32 with subnormals kept.
struct IndexerProjKernel : KernelBase {
    const float *w, *x; float* y; LocalF slm;   // slm: kSimd floats
    IndexerProjKernel(const float* w_, const float* x_, float* y_, LocalF l) : w(w_), x(x_), y(y_), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t g = it.get_global_id(0), lane = it.get_local_id(1);
        const float* wr = w + (g % kDsaHeads) * kEmbd;
        const float* xr = x + (g / kDsaHeads) * kEmbd;
        float acc = 0.0f;
        for (size_t k = lane; k < size_t(kEmbd); k += kSimd) acc += wr[k] * xr[k];
        slm[lane] = acc;
        sycl::group_barrier(it.get_group());
        if (lane != 0) return;
        auto by8 = [&](int l) { return slm[l] + slm[l + 8]; };
        auto by4 = [&](int l) { return by8(l) + by8(l + 4); };
        auto by2 = [&](int l) { return by4(l) + by4(l + 2); };
        y[g] = by2(0) + by2(1);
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

// Wave-NC10: MqaKernel for H heads a work-group, with its bits: the same sums in the same order. What differs is who computes them:
//   - a key row is read once for H heads, and a value row once for H heads. The value rows are read kAhead at a time before they are
//     added, still in ascending t: one load at a time was most of MqaKernel's time;
//   - 256 lanes, one a position (scores) or one a column (values). The 64 lanes of the softmax are lanes 64 h .. 64 h + 63;
//   - the lanes of the softmax meet in slots 0 .. 63 of their head's scores, whose own values wait in registers. So the scores are all
//     the SLM there is: 16 KiB for two heads, 32 KiB for four;
//   - the row comes from the group, not from the global id: the compiler has to see that `sparse` is the same for all lanes, or it puts
//     a branch between any two loads.
template <int H> struct MqaV2Kernel : KernelBase {
    static_assert(H == 1 || H == 2 || H == 4);
    static constexpr int kWg = kHeadDim, kAhead = 16;
    static_assert(H * kLanes <= kWg && kHeadDim % 16 == 0 && kHeads % H == 0 && size_t(H) * kDsaTopK * sizeof(float) <= 32768);
    const float* Q; const uint16_t *K, *V; const int32_t* idx; float* out; int pos, cap;
    LocalF s;   // [H][cap]
    MqaV2Kernel(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* i, float* o, int p, int c, LocalF s_)
        : Q(q), K(k), V(v), idx(i), out(o), pos(p), cap(c), s(s_) {}
    // Scores a head needs room for: the longest row of the launch, and the kLanes slots.
    static int slots(int pos, int M) { return (std::clamp(pos + M, kLanes, kDsaTopK) + 15) / 16 * 16; }

    void operator()(sycl::nd_item<2> it) const {
        const size_t g = it.get_group(0), m = g / size_t(kHeads / H);
        const int seq = pos + static_cast<int>(m) + 1;
        if (seq > kDsaTopK) run<true>(it, g, idx + m * kDsaTopK, kDsaTopK);
        else run<false>(it, g, nullptr, seq);
    }

private:
    template <bool SPARSE> [[clang::always_inline]] void run(const sycl::nd_item<2>& it, size_t g, const int32_t* ids, int n) const {
        const int lane = static_cast<int>(it.get_local_id(1));
        const float* q = Q + g * H * kHeadDim;
        for (int t = lane; t < n; t += kWg) score(q, K + size_t(SPARSE ? ids[t] : t) * kHeadDim, t);
        sycl::group_barrier(it.get_group());
        softmax(it, lane, n);
        values<SPARSE>(it, ids, n, out + g * H * kHeadDim + lane);
    }

    [[clang::always_inline]] void score(const float* q, const uint16_t* key, int t) const {
        float acc[H][4];
        unroll<H>([&](auto h) { unroll<4>([&](auto c) { acc[h][c] = 0.0f; }); });
        for (int i = 0; i < kHeadDim; i += 16) {
            sycl::vec<sycl::half, 16> k;
            sycl::vec<float, 16> qh[H];
            std::memcpy(&k, __builtin_assume_aligned(key + i, 32), sizeof k);
            unroll<H>([&](auto h) { std::memcpy(&qh[h], __builtin_assume_aligned(q + int(h) * kHeadDim + i, 16), sizeof qh[h]); });
            unroll<16>([&](auto j) {
                const float kj = static_cast<float>(k[int(j)]);
                unroll<H>([&](auto h) { acc[h][int(j) & 3] += qh[h][int(j)] * kj; });
            });
        }
        unroll<H>([&](auto h) { s[int(h) * cap + t] = ((acc[h][0] + acc[h][1]) + (acc[h][2] + acc[h][3])) * kAttnScale; });
    }

    // Scores to weights s[t] * inv. Lane l of a head owns positions l, l + 64, ...; first is its score at l while slot l is in use.
    [[clang::always_inline]] void softmax(const sycl::nd_item<2>& it, int lane, int n) const {
        const auto group = it.get_group();
        const bool active = lane < H * kLanes;
        const int base = lane / kLanes * cap, l = lane % kLanes;
        float first = 0.0f, mx = -FLT_MAX, acc = 0.0f, inv = 0.0f;
        if (active) {
            if (l < n) first = s[base + l];
            for (int t = l; t < n; t += kLanes) { const float v = s[base + t]; mx = v > mx ? v : mx; }
        }
        sycl::group_barrier(group);   // every score of the head is read before slot l changes
        if (active) s[base + l] = mx;
        sycl::group_barrier(group);
        if (active)
            for (int i = 0; i < kLanes; ++i) { const float v = s[base + i]; mx = v > mx ? v : mx; }
        sycl::group_barrier(group);
        if (active) {
            if (l < n) {
                first = nc_exp(first - mx);
                acc += first;
            }
            for (int t = l + kLanes; t < n; t += kLanes) {
                const float e = nc_exp(s[base + t] - mx);
                s[base + t] = e;
                acc += e;
            }
            s[base + l] = acc;
        }
        sycl::group_barrier(group);
        if (active) {
            float total = 0.0f;
            for (int i = 0; i < kLanes; ++i) total += s[base + i];
            inv = 1.0f / total;
        }
        sycl::group_barrier(group);
        if (active) {
            s[base + l] = first * inv;
            for (int t = l + kLanes; t < n; t += kLanes) s[base + t] = s[base + t] * inv;
        }
        sycl::group_barrier(group);
    }

    // o: this lane's column of the first head's output row.
    template <bool SPARSE> [[clang::always_inline]] void values(const sycl::nd_item<2>& it, const int32_t* ids, int n, float* o) const {
        namespace sx = sycl::ext::oneapi::experimental;
        constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group, sx::alignment<4>};
        const auto sg = it.get_sub_group();
        const uint16_t* column = V + size_t(sg.get_group_linear_id()) * kSimd;
        const auto load = [&](size_t row) {
            sycl::half v;
            sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                                   reinterpret_cast<const sycl::half*>(column + row * kHeadDim)).get_decorated(), v, striped);
            return v;
        };
        float acc[H];
        unroll<H>([&](auto h) { acc[h] = 0.0f; });
        int t = 0;
        for (; t + kAhead <= n; t += kAhead) {
            sycl::half v[kAhead];
            sycl::vec<float, kAhead> w[H];
            if constexpr (SPARSE) {
                sycl::vec<int32_t, kAhead> id;
                std::memcpy(&id, __builtin_assume_aligned(ids + t, 4), sizeof id);
                unroll<kAhead>([&](auto u) { v[u] = load(size_t(id[int(u)])); });
            } else {
                unroll<kAhead>([&](auto u) { v[u] = load(size_t(t) + size_t(int(u))); });
            }
            unroll<H>([&](auto h) { std::memcpy(&w[h], __builtin_assume_aligned(&s[int(h) * cap + t], 16), sizeof w[h]); });
            unroll<kAhead>([&](auto u) {
                const float vu = static_cast<float>(v[u]);
                unroll<H>([&](auto h) { acc[h] += w[h][int(u)] * vu; });
            });
        }
        for (; t < n; ++t) {
            const float vt = static_cast<float>(load(size_t(SPARSE ? ids[t] : t)));
            unroll<H>([&](auto h) { acc[h] += s[int(h) * cap + t] * vt; });
        }
        unroll<H>([&](auto h) { o[int(h) * kHeadDim] = acc[h]; });
    }
};

// Wave-NC6 Lever 2B: one pass over streams computing two weighted sums and their RMS norms in verbatim join_lanes order.
struct HcRead2NormKernel : KernelBase {
    const float *streams, *w1, *norm1, *w2, *norm2; float *out1, *out2; int D; float eps; LocalF slm;
    HcRead2NormKernel(const float* s, const float* a, const float* n1, const float* b, const float* n2,
                      float* o1, float* o2, int d, float e, LocalF l)
        : streams(s), w1(a), norm1(n1), w2(b), norm2(n2), out1(o1), out2(o2), D(d), eps(e), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        const float* s = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        float* o1 = out1 + m * D;
        float* o2 = out2 + m * D;
        const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
        const float w20 = w2[0], w21 = w2[1], w22 = w2[2];
        float acc1 = 0.0f, acc2 = 0.0f;
        for (int d = lane; d < D; d += kLanes) {
            const float s0 = s[d], s1 = s[pitch + d], s2 = s[pitch2 + d];
            const float v1 = w10 * s0 + w11 * s1 + w12 * s2;
            const float v2 = w20 * s0 + w21 * s1 + w22 * s2;
            o1[d] = v1;
            o2[d] = v2;
            acc1 += v1 * v1;
            acc2 += v2 * v2;
        }
        const float sum1 = join_lanes(it, slm, 0, acc1);
        const float sum2 = join_lanes(it, slm, kLanes, acc2);
        const float scale1 = 1.0f / nc_sqrt(sum1 / static_cast<float>(D) + eps);
        const float scale2 = 1.0f / nc_sqrt(sum2 / static_cast<float>(D) + eps);
        for (int d = lane; d < D; d += kLanes) {
            o1[d] = (o1[d] * scale1) * norm1[d];
            o2[d] = (o2[d] * scale2) * norm2[d];
        }
    }
};

// Wave-NC6 Lever 2B: hc_write followed by ffn hc_read_norm. Column d of the write depends only on column d of the old
// streams and u, and column d of the read depends only on column d of the just-written streams, so each lane keeps the
// three updated stream values in registers and reads/writes only its own columns. Exact u == out aliasing is race-free
// (same row pitch E; each lane reads its u[d] before writing o[d]), but u overlapping streams is NOT safe (stream row
// pitch 3*E != u row pitch E for M >= 2) and is rejected by the launcher. FP32 order matches HcWrite + HcReadNorm.
struct HcWriteReadNormKernel : KernelBase {
    float* streams; const float *mix, *write_w, *u, *read_w, *ffn_norm; float* out; int D; float eps; LocalF slm;
    HcWriteReadNormKernel(float* s, const float* mx, const float* ww, const float* u_, const float* rw,
                          const float* fn, float* o, int d, float e, LocalF l)
        : streams(s), mix(mx), write_w(ww), u(u_), read_w(rw), ffn_norm(fn), out(o), D(d), eps(e), slm(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        float* s_base = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        const float* u_row = u + m * D;
        float* o = out + m * D;
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];
        float acc = 0.0f;
        for (int d = lane; d < D; d += kLanes) {
            float* s = s_base + d;
            const float a = s[0], b = s[pitch], c = s[pitch2], x = u_row[d];
            const float s0 = ((m0 * a + m1 * b) + m2 * c) + w0 * x;
            const float s1 = ((m3 * a + m4 * b) + m5 * c) + w1 * x;
            const float s2 = ((m6 * a + m7 * b) + m8 * c) + w2 * x;
            s[0] = s0;
            s[pitch] = s1;
            s[pitch2] = s2;
            const float v = r0 * s0 + r1 * s1 + r2 * s2;
            o[d] = v;
            acc += v * v;
        }
        const float sum = join_lanes(it, slm, 0, acc);
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(D) + eps);
        for (int d = lane; d < D; d += kLanes) o[d] = (o[d] * scale) * ffn_norm[d];
    }
};

// Wave-NC7 HC V2: exact 0-ULP hyperconnection variants. join_lanes sums 64 lane partials where lane l owns columns
// d = l, l+64, ... in ascending order, so a single-pass exact row norm must keep 64 lanes and that exact lane->column
// mapping (wider per-thread float4 would permute lane ownership and change rounding). Instead, V2 stages the unscaled
// v values in conflict-free SLM (saving the global o store + reload round-trip of V1) and unrolls by 4 to batch loads.
// Elementwise hc_write has no cross-lane sum and gets a 16-byte vectorized float4 kernel (guarded by D%4 and alignment).
struct HcWriteV2Kernel : KernelBase {
    float* streams; const float *mix, *write_w, *u; int D; size_t n4;
    HcWriteV2Kernel(float* s, const float* mx, const float* w, const float* u_, int d, size_t items4)
        : streams(s), mix(mx), write_w(w), u(u_), D(d), n4(items4) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= n4) return;
        const int g = static_cast<int>(idx % size_t(D / 4));
        const size_t m = idx / size_t(D / 4);
        float* s = streams + m * kStreams * D + size_t(g) * 4;
        const float* ur = u + m * D + size_t(g) * 4;
        const size_t pitch2 = size_t(2) * size_t(D);
        const sycl::float4 a = load_float4(s), b = load_float4(s + D), c = load_float4(s + pitch2), x = load_float4(ur);
        const sycl::float4 m0(mix[0]), m1(mix[1]), m2(mix[2]), m3(mix[3]), m4(mix[4]), m5(mix[5]);
        const sycl::float4 m6(mix[6]), m7(mix[7]), m8(mix[8]);
        const sycl::float4 w0(write_w[0]), w1(write_w[1]), w2(write_w[2]);
        store_float4(s, ((m0 * a + m1 * b) + m2 * c) + w0 * x);
        store_float4(s + D, ((m3 * a + m4 * b) + m5 * c) + w1 * x);
        store_float4(s + pitch2, ((m6 * a + m7 * b) + m8 * c) + w2 * x);
    }
};

struct HcReadNormV2Kernel : KernelBase {
    const float *streams, *w, *rms_w; float* out; int D; float eps; LocalF vslm, red;
    HcReadNormV2Kernel(const float* s, const float* w_, const float* r, float* o, int d, float e, LocalF v, LocalF l)
        : streams(s), w(w_), rms_w(r), out(o), D(d), eps(e), vslm(v), red(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        const float* s = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            const float v = w0 * s[d] + w1 * s[pitch + d] + w2 * s[pitch2 + d];
            vslm[d] = v;
            acc += v * v;
        }
        const float sum = join_lanes(it, red, 0, acc);   // barrier inside also publishes all vslm writes
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(D) + eps);
        float* o = out + m * D;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) o[d] = (vslm[d] * scale) * rms_w[d];
    }
};

struct HcRead2NormV2Kernel : KernelBase {
    const float *streams, *w1, *norm1, *w2, *norm2; float *out1, *out2; int D; float eps;
    LocalF v1s, v2s, red;
    HcRead2NormV2Kernel(const float* s, const float* a, const float* n1, const float* b, const float* n2,
                        float* o1, float* o2, int d, float e, LocalF s1, LocalF s2, LocalF l)
        : streams(s), w1(a), norm1(n1), w2(b), norm2(n2), out1(o1), out2(o2), D(d), eps(e),
          v1s(s1), v2s(s2), red(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        const float* s = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
        const float w20 = w2[0], w21 = w2[1], w22 = w2[2];
        float acc1 = 0.0f, acc2 = 0.0f;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            const float s0 = s[d], s1 = s[pitch + d], s2 = s[pitch2 + d];
            const float v1 = w10 * s0 + w11 * s1 + w12 * s2;
            const float v2 = w20 * s0 + w21 * s1 + w22 * s2;
            v1s[d] = v1;
            v2s[d] = v2;
            acc1 += v1 * v1;
            acc2 += v2 * v2;
        }
        const float sum1 = join_lanes(it, red, 0, acc1);
        const float sum2 = join_lanes(it, red, kLanes, acc2);
        const float scale1 = 1.0f / nc_sqrt(sum1 / static_cast<float>(D) + eps);
        const float scale2 = 1.0f / nc_sqrt(sum2 / static_cast<float>(D) + eps);
        float* o1 = out1 + m * D;
        float* o2 = out2 + m * D;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            o1[d] = (v1s[d] * scale1) * norm1[d];
            o2[d] = (v2s[d] * scale2) * norm2[d];
        }
    }
};

struct HcWriteReadNormV2Kernel : KernelBase {
    float* streams; const float *mix, *write_w, *u, *read_w, *ffn_norm; float* out; int D; float eps;
    LocalF vslm, red;
    HcWriteReadNormV2Kernel(float* s, const float* mx, const float* ww, const float* u_, const float* rw,
                            const float* fn, float* o, int d, float e, LocalF v, LocalF l)
        : streams(s), mix(mx), write_w(ww), u(u_), read_w(rw), ffn_norm(fn), out(o), D(d), eps(e),
          vslm(v), red(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        float* s_base = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        const float* u_row = u + m * D;
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            float* s = s_base + d;
            const float a = s[0], b = s[pitch], c = s[pitch2], x = u_row[d];
            const float s0 = ((m0 * a + m1 * b) + m2 * c) + w0 * x;
            const float s1 = ((m3 * a + m4 * b) + m5 * c) + w1 * x;
            const float s2 = ((m6 * a + m7 * b) + m8 * c) + w2 * x;
            s[0] = s0;
            s[pitch] = s1;
            s[pitch2] = s2;
            const float v = r0 * s0 + r1 * s1 + r2 * s2;
            vslm[d] = v;
            acc += v * v;
        }
        // join_lanes barrier also guarantees every u_row[d] read above completed before pass 2 writes out (u == out safe).
        const float sum = join_lanes(it, red, 0, acc);
        const float scale = 1.0f / nc_sqrt(sum / static_cast<float>(D) + eps);
        float* o = out + m * D;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) o[d] = (vslm[d] * scale) * ffn_norm[d];
    }
};

// Fused hc_write (end-of-layer L.ffn) + next layer's hc_read2_norm in ONE launch. Lane d computes and stores the new
// stream values s0,s1,s2 once (also kept in registers/SLM, never reloaded from global), then forms both read vectors
// from those exact s0,s1,s2 values with verbatim HcRead2NormKernel expressions and join_lanes bases 0 and kLanes.
// Exact u == out1 and/or u == out2 aliasing is safe (all u reads precede the join_lanes barriers; out1/out2 written only
// in pass 2). streams must not overlap u or outputs; out1 and out2 must not overlap each other.
struct HcWriteRead2NormV2Kernel : KernelBase {
    float* streams; const float *mix, *write_w, *u, *w1, *norm1, *w2, *norm2; float *out1, *out2;
    int D; float eps; LocalF v1s, v2s, red;
    HcWriteRead2NormV2Kernel(float* s, const float* mx, const float* ww, const float* u_, const float* a,
                             const float* n1, const float* b, const float* n2, float* o1, float* o2, int d, float e,
                             LocalF s1, LocalF s2, LocalF l)
        : streams(s), mix(mx), write_w(ww), u(u_), w1(a), norm1(n1), w2(b), norm2(n2), out1(o1), out2(o2), D(d),
          eps(e), v1s(s1), v2s(s2), red(l) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int lane = static_cast<int>(it.get_local_id(1));
        float* s_base = streams + m * kStreams * D;
        const size_t pitch = size_t(D), pitch2 = size_t(2) * size_t(D);
        const float* u_row = u + m * D;
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float ww0 = write_w[0], ww1 = write_w[1], ww2 = write_w[2];
        const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
        const float w20 = w2[0], w21 = w2[1], w22 = w2[2];
        float acc1 = 0.0f, acc2 = 0.0f;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            float* s = s_base + d;
            const float a = s[0], b = s[pitch], c = s[pitch2], x = u_row[d];
            const float s0 = ((m0 * a + m1 * b) + m2 * c) + ww0 * x;
            const float s1 = ((m3 * a + m4 * b) + m5 * c) + ww1 * x;
            const float s2 = ((m6 * a + m7 * b) + m8 * c) + ww2 * x;
            s[0] = s0;
            s[pitch] = s1;
            s[pitch2] = s2;
            const float v1 = w10 * s0 + w11 * s1 + w12 * s2;
            const float v2 = w20 * s0 + w21 * s1 + w22 * s2;
            v1s[d] = v1;
            v2s[d] = v2;
            acc1 += v1 * v1;
            acc2 += v2 * v2;
        }
        const float sum1 = join_lanes(it, red, 0, acc1);
        const float sum2 = join_lanes(it, red, kLanes, acc2);
        const float scale1 = 1.0f / nc_sqrt(sum1 / static_cast<float>(D) + eps);
        const float scale2 = 1.0f / nc_sqrt(sum2 / static_cast<float>(D) + eps);
        float* o1 = out1 + m * D;
        float* o2 = out2 + m * D;
        #pragma unroll 4
        for (int d = lane; d < D; d += kLanes) {
            o1[d] = (v1s[d] * scale1) * norm1[d];
            o2[d] = (v2s[d] * scale2) * norm2[d];
        }
    }
};

// Every work-item ranks its eight experts against all 512: rank < 10 is the slot in the routed list. Non-finite scores have
// no unique ranks, so the work-group agrees on them first and then writes ids = -1, weights = 0.
// groups (optional) [M][10]: the same routes as one-job groups of the xetile16 expert kernels, job m * 10 + rank. For weights
// that hold expert e in slot e + 1 behind a zeroed slot 0, which takes the rows without a ranking.
struct RouteKernel : KernelBase {
    const float *logits, *bias; int32_t* ids; float* wts; LocalF slm; ExpertGroup* groups;
    // slm: 512 selection scores + 512 sigmoids + 10 routed sigmoids + 64 per-lane bad flags
    static constexpr int kBad = 2 * kExperts + kExpertsUsed, kSlm = kBad + kLanes;
    RouteKernel(const float* l, const float* b, int32_t* i, float* w, LocalF s, ExpertGroup* g = nullptr)
        : logits(l), bias(b), ids(i), wts(w), slm(s), groups(g) {}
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
                const size_t at = m * kExpertsUsed + lane;
                ids[at] = -1;
                wts[at] = 0.0f;
                if (groups) groups[at] = ExpertGroup{.slot = 0, .job_start = int32_t(at), .count = 1};
            }
            return;
        }
        for (int e = lane; e < kExperts; e += kLanes) {
            const float mine = slm[e];
            int rank = 0;
            for (int o = 0; o < kExperts; ++o) rank += routes_before(slm[o], o, mine, e) ? 1 : 0;
            if (rank < kExpertsUsed) {
                slm[2 * kExperts + rank] = slm[kExperts + e];
                const size_t at = m * kExpertsUsed + rank;
                ids[at] = e;
                if (groups) groups[at] = ExpertGroup{.slot = e + 1, .job_start = int32_t(at), .count = 1};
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

// Wave-NC6 Lever 2C: exact 0-ULP top-10 router. Each lane owns the 8 experts e = lane, lane+64, ..., lane+448 and its
// current best in two registers; 10 rounds find the exact global routes_before maximum over the 64 lane bests via
// ping-pong SLM max-reduction trees (no shuffles/broadcasts, no local arrays, 7 barriers/round, <=7 merges/lane/round).
struct FastRouteKernel : KernelBase {
    const float *logits, *bias; int32_t* ids; float* wts; LocalF slm; ExpertGroup* groups;
    // slm: 512 sel + 512 p + two ping-pong (64 values + 64 ids) trees + 10 top p + 1 winner slot + 64 bad flags
    static constexpr int kBestV = 2 * kExperts, kBestI = kBestV + 2 * kLanes, kTopP = kBestI + 2 * kLanes;
    static constexpr int kBadF = kTopP + kExpertsUsed + 1, kSlm = kBadF + kLanes;
    FastRouteKernel(const float* l, const float* b, int32_t* i, float* w, LocalF s, ExpertGroup* g = nullptr)
        : logits(l), bias(b), ids(i), wts(w), slm(s), groups(g) {}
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
        slm[kBadF + lane] = bad ? 1.0f : 0.0f;
        sycl::group_barrier(it.get_group());
        for (int l = 0; l < kLanes; ++l) bad = bad || slm[kBadF + l] != 0.0f;
        if (bad) {
            if (lane < kExpertsUsed) {
                const size_t at = m * kExpertsUsed + lane;
                ids[at] = -1;
                wts[at] = 0.0f;
                if (groups) groups[at] = ExpertGroup{.slot = 0, .job_start = int32_t(at), .count = 1};
            }
            return;
        }
        int best_e = lane;
        float best_v = slm[lane];
        for (int e = lane + kLanes; e < kExperts; e += kLanes) {
            const float v = slm[e];
            if (routes_before(v, e, best_v, best_e)) { best_v = v; best_e = e; }
        }
        // Ping-pong 64-entry SLM reduction trees: kBestV (val[64] + id[64]) and kBestI (val[64] + id[64]).
        for (int r = 0; r < kExpertsUsed; ++r) {
            slm[kBestV + lane] = best_v;
            slm[kBestV + kLanes + lane] = static_cast<float>(best_e);
            sycl::group_barrier(it.get_group());
            int src = kBestV, dst = kBestI;
            for (int step = 32; step >= 2; step >>= 1) {
                if (lane < step) {
                    const int o = lane + step;
                    float mv = slm[src + lane], pv = slm[src + o];
                    int me = static_cast<int>(slm[src + kLanes + lane]), pe = static_cast<int>(slm[src + kLanes + o]);
                    if (routes_before(pv, pe, mv, me)) { mv = pv; me = pe; }
                    slm[dst + lane] = mv;
                    slm[dst + kLanes + lane] = static_cast<float>(me);
                }
                std::swap(src, dst);
                sycl::group_barrier(it.get_group());
            }
            // src now holds the top-2 candidates at entries 0 and 1.
            if (lane == 0) {
                const float mv = slm[src], pv = slm[src + 1];
                const int me = static_cast<int>(slm[src + kLanes]), pe = static_cast<int>(slm[src + kLanes + 1]);
                const int win = routes_before(pv, pe, mv, me) ? pe : me;
                slm[kTopP + kExpertsUsed] = static_cast<float>(win);   // dedicated winner slot (kBadF - 1)
            }
            sycl::group_barrier(it.get_group());
            const int ge = static_cast<int>(slm[kTopP + kExpertsUsed]);
            const float gp = slm[kExperts + ge];
            if (lane == r) {
                const size_t at = m * kExpertsUsed + r;
                ids[at] = ge;
                slm[kTopP + r] = gp;
                if (groups) groups[at] = ExpertGroup{.slot = ge + 1, .job_start = int32_t(at), .count = 1};
            }
            if (lane == (ge & (kLanes - 1))) {
                slm[ge] = std::bit_cast<float>(0xFF800000u);
                int nb_e = lane;
                float nb_v = slm[lane];
                for (int e = lane + kLanes; e < kExperts; e += kLanes) {
                    const float v = slm[e];
                    if (routes_before(v, e, nb_v, nb_e)) { nb_v = v; nb_e = e; }
                }
                best_v = nb_v;
                best_e = nb_e;
            }
        }
        sycl::group_barrier(it.get_group());
        if (lane >= kExpertsUsed) return;
        float sum = 0.0f;
        for (int r = 0; r < kExpertsUsed; ++r) sum += slm[kTopP + r];
        sum = sum > 1e-12f ? sum : 1e-12f;
        wts[m * kExpertsUsed + lane] = (slm[kTopP + lane] / sum) * kRoutedScale;
    }
};

#endif // B70_NEMOCHONK_XETILE16_ONLY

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

#ifndef B70_NEMOCHONK_CORE_ONLY
// ---- xetile16 experts ----------------------------------------------------------------------------------------------

// One lane (row `lane` of the band) of one tile, as xetile16_v0::pack_cpu(39, ...) orders it.
[[clang::always_inline]] inline void pack_tile_row(const uint8_t* raw, uint32_t* dst, size_t tiles_per_band, size_t tile,
                                                   size_t lane) {
    const size_t row = tile / tiles_per_band * kSimd + lane, col = tile % tiles_per_band;
    const uint8_t* src = raw + (row * tiles_per_band + col) * kTileRowBytes;
    uint32_t* out = dst + tile * kTileDwords + lane;
    for (size_t d = 0; d < kTileRowBytes / 4; ++d) {
        uint32_t v;
        std::memcpy(&v, __builtin_assume_aligned(src + d * 4, 4), sizeof v);
        out[d * kSimd] = v;
    }
}

// Raw rows [N][K / 32 * 17 bytes] into tiles: one sub-group per tile.
struct PackXeTile16Mxfp4Kernel : KernelBase {
    const uint8_t* raw; uint32_t* dst; size_t tiles_per_band;
    PackXeTile16Mxfp4Kernel(const uint8_t* r, uint32_t* d, size_t t) : raw(r), dst(d), tiles_per_band(t) {}
    void operator()(sycl::nd_item<1> it) const {
        pack_tile_row(raw, dst, tiles_per_band, it.get_global_id(0) / kSimd, it.get_global_id(0) % kSimd);
    }
};

// Expert i of the staging buffer ([up | down] in file layout) into cache slot slots[i], for a whole batch.
inline constexpr size_t kMatrixTiles = kUpDwords / kTileDwords;
static_assert(kMatrixTiles == 768 && kDownDwords / kTileDwords == kMatrixTiles);
struct PackExpertsXeTile16Kernel : KernelBase {
    const uint8_t* stage; uint32_t* packed; const int32_t* slots;
    PackExpertsXeTile16Kernel(const uint8_t* s, uint32_t* p, const int32_t* sl) : stage(s), packed(p), slots(sl) {}
    void operator()(sycl::nd_item<2> it) const {
        const size_t i = it.get_global_id(0), tile = it.get_global_id(1) / kSimd, lane = it.get_global_id(1) % kSimd;
        const bool up = tile < kMatrixTiles;
        pack_tile_row(stage + i * kExpertBytes + (up ? 0 : kUpBytes),
                      packed + size_t(slots[i]) * kExpertDwords + (up ? 0 : kUpDwords),
                      size_t(up ? kLatent : kExpertFF) / xt::kTileCols, up ? tile : tile - kMatrixTiles, lane);
    }
};

// 17 consecutive tile dwords of this lane's row, i.e. four 17-byte blocks (half a tile): block reads, 64 bytes per dword.
struct TileWords { uint32_t w[17]; };
[[clang::always_inline]] inline TileWords load_tile_words(const sycl::sub_group& sg, const uint32_t* p) {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group};
    auto at = [&](const uint32_t* q) {
        return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(q);
    };
    sycl::vec<uint32_t, 8> a, b;
    uint32_t c = 0;
    sx::group_load(sg, at(p), a, striped);
    sx::group_load(sg, at(p + 8 * kSimd), b, striped);
    sx::group_load(sg, at(p + 16 * kSimd), c, striped);
    TileWords t;
    unroll<8>([&](auto i) { t.w[i] = a[i]; t.w[i + 8] = b[i]; });
    t.w[16] = c;
    return t;
}
// 16 activations at an address every lane shares.
[[clang::always_inline]] inline sycl::vec<float, 16> load_x16(const float* p) {
    sycl::vec<float, 16> v;
    std::memcpy(&v, __builtin_assume_aligned(p, alignof(float)), sizeof v);
    return v;
}

// total[t] = mxfp4_row_dot(row, x[t]): each lane owns one row of a 16-row band, for MT activation rows at once. Every index
// is a compile-time constant but the tile, and each (row, t) sum runs in the order of the scalar definition.
template <int MT>
[[clang::always_inline]] inline void xetile16_row_dots(const sycl::sub_group& sg, const uint32_t* band, int n_tiles,
                                                       const float* const (&x)[MT], float (&total)[MT]) {
    unroll<MT>([&](auto t) { total[t] = 0.0f; });
    for (int half = 0; half < 2 * n_tiles; ++half) {
        const TileWords tw = load_tile_words(sg, band + size_t(half) * (kTileDwords / 2));
        unroll<4>([&](auto b) {
            constexpr int first = int(b) * int(kMxfp4Block);   // the block's scale byte, then its 16 code bytes
            const size_t col = (size_t(half) * 4 + size_t(b)) * 32;
            sycl::vec<float, 16> xl[MT], xh[MT];
            float lo[MT], hi[MT];
            unroll<MT>([&](auto t) {
                xl[t] = load_x16(x[t] + col);
                xh[t] = load_x16(x[t] + col + 16);
                lo[t] = hi[t] = 0.0f;
            });
            unroll<16>([&](auto j) {
                constexpr int at = first + 1 + int(j), bit = 8 * (at & 3);
                const uint32_t word = tw.w[at >> 2];
                const float cl = mxfp4_code_top(word << (28 - bit)), ch = mxfp4_code_top(word << (24 - bit));
                unroll<MT>([&](auto t) {
                    lo[t] += cl * xl[t][j];
                    hi[t] += ch * xh[t][j];
                });
            });
            const float scale = e8m0_half(static_cast<uint8_t>(tw.w[first >> 2] >> (8 * (first & 3))));
            unroll<MT>([&](auto t) { total[t] += (lo[t] + hi[t]) * scale; });
        });
    }
}

// h [jobs][4096] = clamped_relu2(up[slot] @ x[row]). One group per row of the range, one sub-group per 16 output rows.
template <int MT> struct ExpertUpXeTile16Kernel : KernelBase {
    static_assert(MT == 1 || MT == 2 || MT == 4 || MT == 8);
    const uint32_t* packed; const ExpertJob* jobs; const ExpertGroup* groups; const float* x; float* h;
    ExpertUpXeTile16Kernel(const uint32_t* p, const ExpertJob* j, const ExpertGroup* g, const float* x_, float* h_)
        : packed(p), jobs(j), groups(g), x(x_), h(h_) {}
    void operator()(sycl::nd_item<2> it) const {
        constexpr int tiles = kLatent / xt::kTileCols;
        const auto sg = it.get_sub_group();
        const ExpertGroup g = groups[it.get_group(0)];
        const size_t band = it.get_group(1) * (kLanes / kSimd) + sg.get_group_linear_id(), row = band * kSimd + sg.get_local_linear_id();
        const uint32_t* w = packed + ptrdiff_t(g.slot) * ptrdiff_t(kExpertDwords) + band * (tiles * kTileDwords);
        for_group<MT>(g, [&](auto n, int j0, int used) __attribute__((always_inline)) {
            const float* xr[n];
            float total[n];
            unroll<n>([&](auto t) { xr[t] = x + size_t(jobs[j0 + (int(t) < used ? int(t) : used - 1)].row) * kLatent; });
            xetile16_row_dots<n>(sg, w, tiles, xr, total);
            unroll<n>([&](auto t) { if (int(t) < used) h[size_t(j0 + int(t)) * kExpertFF + row] = clamped_relu2(total[t]); });
        });
    }
};

// y [out][768] = down[slot] @ h
template <int MT, int SGWG = 4> struct ExpertDownXeTile16Kernel : KernelBase {
    static_assert(MT == 1 || MT == 2 || MT == 4 || MT == 8);
    static_assert(SGWG == 1 || SGWG == 2 || SGWG == 4);
    const uint32_t* packed; const ExpertJob* jobs; const ExpertGroup* groups; const float* h; float* y;
    ExpertDownXeTile16Kernel(const uint32_t* p, const ExpertJob* j, const ExpertGroup* g, const float* h_, float* y_)
        : packed(p), jobs(j), groups(g), h(h_), y(y_) {}
    void operator()(sycl::nd_item<2> it) const {
        constexpr int tiles = kExpertFF / xt::kTileCols;
        const auto sg = it.get_sub_group();
        const ExpertGroup g = groups[it.get_group(0)];
        const size_t band = it.get_group(1) * SGWG + sg.get_group_linear_id(), row = band * kSimd + sg.get_local_linear_id();
        const uint32_t* w = packed + ptrdiff_t(g.slot) * ptrdiff_t(kExpertDwords) + kUpDwords + band * (tiles * kTileDwords);
        for_group<MT>(g, [&](auto n, int j0, int used) __attribute__((always_inline)) {
            const float* xr[n];
            float total[n];
            unroll<n>([&](auto t) { xr[t] = h + size_t(j0 + (int(t) < used ? int(t) : used - 1)) * kExpertFF; });
            xetile16_row_dots<n>(sg, w, tiles, xr, total);
            unroll<n>([&](auto t) { if (int(t) < used) y[size_t(jobs[j0 + int(t)].out) * kLatent + row] = total[t]; });
        });
    }
};

#endif // B70_NEMOCHONK_CORE_ONLY

#ifndef B70_NEMOCHONK_XETILE16_ONLY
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
#endif // B70_NEMOCHONK_XETILE16_ONLY

// ---- Launchers (in-order queue) ------------------------------------------------------------------------------------
// One launch each, returning its event, except the three marked "all launches of".

template <class Make> inline sycl::event submit_slm(sycl::queue& q, sycl::nd_range<2> range, size_t floats, Make make) {
    return q.submit([&](sycl::handler& h) { h.parallel_for(range, make(LocalF(floats, h))); });
}

inline sycl::nd_range<1> flat_range(size_t n) {
    return {(n + kLanes - 1) / kLanes * kLanes, size_t(kLanes)};
}

#ifndef B70_NEMOCHONK_XETILE16_ONLY
inline sycl::event launch_hc_init(sycl::queue& q, const float* embd, float* streams, int M, int D) {
    return q.parallel_for(lanes_range(M, D), HcInitKernel(embd, streams, D));
}
inline sycl::event launch_hc_read_norm(sycl::queue& q, const float* streams, const float* w, const float* rms_w, float* out,
                                       int M, int D, float eps, bool hc_v2 = false) {
    if (hc_v2) {
        if (M < 1 || D < 1) throw std::invalid_argument("launch_hc_read_norm: M and D must be positive");
        if (!streams || !w || !rms_w || !out)
            throw std::invalid_argument("launch_hc_read_norm: null pointer argument");
        const size_t osz = size_t(M) * size_t(D) * sizeof(float), ssz = size_t(M) * kStreams * size_t(D) * sizeof(float);
        if (hc_ranges_overlap(out, osz, streams, ssz) || hc_ranges_overlap(out, osz, w, kStreams * sizeof(float))
            || hc_ranges_overlap(out, osz, rms_w, size_t(D) * sizeof(float)))
            throw std::invalid_argument("launch_hc_read_norm: out overlaps streams or weights");
        if (D <= 16384)
            return q.submit([&](sycl::handler& h) {
                LocalF vslm(size_t(D), h), red(size_t(kLanes), h);
                h.parallel_for(lanes_range(M), HcReadNormV2Kernel(streams, w, rms_w, out, D, eps, vslm, red));
            });
    }
    return submit_slm(q, lanes_range(M), kLanes, [&](LocalF l) { return HcReadNormKernel(streams, w, rms_w, out, D, eps, l); });
}
inline sycl::event launch_hc_write(sycl::queue& q, float* streams, const float* mix, const float* write_w, const float* u,
                                   int M, int D, bool hc_v2 = false) {
    if (hc_v2) {
        if (M < 1 || D < 1) throw std::invalid_argument("launch_hc_write: M and D must be positive");
        if (!streams || !mix || !write_w || !u) throw std::invalid_argument("launch_hc_write: null pointer argument");
        const size_t ssz = size_t(M) * kStreams * size_t(D) * sizeof(float);
        if (hc_ranges_overlap(streams, ssz, mix, 9 * sizeof(float)) || hc_ranges_overlap(streams, ssz, write_w, 3 * sizeof(float))
            || hc_ranges_overlap(streams, ssz, u, size_t(M) * size_t(D) * sizeof(float)))
            throw std::invalid_argument("launch_hc_write: streams overlaps mix/write_w/u");
        if (D % 4 == 0 && (reinterpret_cast<uintptr_t>(streams) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(u) % 16 == 0)) {
            const size_t n4 = size_t(M) * size_t(D / 4);
            const size_t gsz = (n4 + size_t(kLanes) - 1) / size_t(kLanes) * size_t(kLanes);
            return q.parallel_for(sycl::nd_range<1>(gsz, size_t(kLanes)),
                                  HcWriteV2Kernel(streams, mix, write_w, u, D, n4));
        }
    }
    return q.parallel_for(lanes_range(M, D), HcWriteKernel(streams, mix, write_w, u, D));
}
inline sycl::event launch_hc_read2_norm(sycl::queue& q, const float* streams, const float* w1, const float* norm1,
                                        float* out1, const float* w2, const float* norm2, float* out2, int M, int E,
                                        float eps, bool hc_v2 = false) {
    if (M < 1 || E < 1) throw std::invalid_argument("launch_hc_read2_norm: M and E must be positive");
    if (!streams || !w1 || !norm1 || !out1 || !w2 || !norm2 || !out2)
        throw std::invalid_argument("launch_hc_read2_norm: null pointer argument");
    const size_t osz = size_t(M) * size_t(E) * sizeof(float);
    const size_t ssz = size_t(M) * size_t(kStreams) * size_t(E) * sizeof(float);
    const size_t wsz = size_t(kStreams) * sizeof(float), nsz = size_t(E) * sizeof(float);
    auto out_hits_input = [&](const float* o) {
        return hc_ranges_overlap(o, osz, streams, ssz) || hc_ranges_overlap(o, osz, w1, wsz)
            || hc_ranges_overlap(o, osz, norm1, nsz) || hc_ranges_overlap(o, osz, w2, wsz)
            || hc_ranges_overlap(o, osz, norm2, nsz);
    };
    if (out_hits_input(out1) || out_hits_input(out2) || hc_ranges_overlap(out1, osz, out2, osz))
        throw std::invalid_argument("launch_hc_read2_norm: out1/out2 overlap streams or inputs or each other");
    if (hc_v2 && E <= 8192) {
        return q.submit([&](sycl::handler& h) {
            LocalF v1s(size_t(E), h), v2s(size_t(E), h), red(size_t(2 * kLanes), h);
            h.parallel_for(lanes_range(M),
                           HcRead2NormV2Kernel(streams, w1, norm1, w2, norm2, out1, out2, E, eps, v1s, v2s, red));
        });
    }
    return submit_slm(q, lanes_range(M), 2 * kLanes, [&](LocalF l) {
        return HcRead2NormKernel(streams, w1, norm1, w2, norm2, out1, out2, E, eps, l);
    });
}
inline sycl::event launch_hc_write_read_norm(sycl::queue& q, float* streams, const float* mix, const float* write_w,
                                             const float* u, const float* read_w, const float* ffn_norm, float* out,
                                             int M, int E, float eps, bool hc_v2 = false) {
    if (M < 1 || E < 1) throw std::invalid_argument("launch_hc_write_read_norm: M and E must be positive");
    if (!streams || !mix || !write_w || !u || !read_w || !ffn_norm || !out)
        throw std::invalid_argument("launch_hc_write_read_norm: null pointer argument");
    const size_t osz = size_t(M) * size_t(E) * sizeof(float), ssz = size_t(M) * size_t(kStreams) * size_t(E) * sizeof(float);
    const size_t wsz = size_t(kStreams) * sizeof(float), msz = 9 * sizeof(float), nsz = size_t(E) * sizeof(float);
    if (hc_ranges_overlap(streams, ssz, mix, msz) || hc_ranges_overlap(streams, ssz, write_w, wsz)
        || hc_ranges_overlap(streams, ssz, u, osz) || hc_ranges_overlap(streams, ssz, read_w, wsz)
        || hc_ranges_overlap(streams, ssz, ffn_norm, nsz) || hc_ranges_overlap(streams, ssz, out, osz))
        throw std::invalid_argument("launch_hc_write_read_norm: streams overlaps another buffer (pitch E vs 3*E or conflicting writes)");
    if ((u != out && hc_ranges_overlap(u, osz, out, osz))
        || hc_ranges_overlap(out, osz, mix, msz) || hc_ranges_overlap(out, osz, write_w, wsz)
        || hc_ranges_overlap(out, osz, read_w, wsz) || hc_ranges_overlap(out, osz, ffn_norm, nsz))
        throw std::invalid_argument("launch_hc_write_read_norm: out partially overlaps u or overlaps mix/write_w/read_w/ffn_norm");
    if (hc_v2 && E <= 8192) {
        return q.submit([&](sycl::handler& h) {
            LocalF vslm(size_t(E), h), red(size_t(kLanes), h);
            h.parallel_for(lanes_range(M),
                           HcWriteReadNormV2Kernel(streams, mix, write_w, u, read_w, ffn_norm, out, E, eps, vslm, red));
        });
    }
    return submit_slm(q, lanes_range(M), kLanes, [&](LocalF l) {
        return HcWriteReadNormKernel(streams, mix, write_w, u, read_w, ffn_norm, out, E, eps, l);
    });
}
// Fused hc_write + hc_read2_norm (one launch). hc_v2=true (default) runs HcWriteRead2NormV2Kernel; hc_v2=false runs the
// unfused hc_write + hc_read2_norm pair linked by an explicit event dependency (returns the last event, ordered on any
// queue). Exact u == out1 and/or u == out2 is allowed; partial u/output overlap and any streams/input/output1/output2
// conflict throws invalid_argument.
inline sycl::event launch_hc_write_read2_norm(sycl::queue& q, float* streams, const float* mix, const float* write_w,
                                              const float* u, const float* w1, const float* norm1, float* out1,
                                              const float* w2, const float* norm2, float* out2, int M, int E,
                                              float eps, bool hc_v2 = true) {
    if (M < 1 || E < 1) throw std::invalid_argument("launch_hc_write_read2_norm: M and E must be positive");
    if (!streams || !mix || !write_w || !u || !w1 || !norm1 || !out1 || !w2 || !norm2 || !out2)
        throw std::invalid_argument("launch_hc_write_read2_norm: null pointer argument");
    const size_t osz = size_t(M) * size_t(E) * sizeof(float);
    const size_t ssz = size_t(M) * size_t(kStreams) * size_t(E) * sizeof(float);
    const size_t wsz = size_t(kStreams) * sizeof(float), msz = 9 * sizeof(float), nsz = size_t(E) * sizeof(float);
    if (hc_ranges_overlap(streams, ssz, mix, msz) || hc_ranges_overlap(streams, ssz, write_w, wsz)
        || hc_ranges_overlap(streams, ssz, u, osz) || hc_ranges_overlap(streams, ssz, w1, wsz)
        || hc_ranges_overlap(streams, ssz, norm1, nsz) || hc_ranges_overlap(streams, ssz, w2, wsz)
        || hc_ranges_overlap(streams, ssz, norm2, nsz) || hc_ranges_overlap(streams, ssz, out1, osz)
        || hc_ranges_overlap(streams, ssz, out2, osz))
        throw std::invalid_argument("launch_hc_write_read2_norm: streams overlaps another buffer");
    if (hc_ranges_overlap(out1, osz, out2, osz)
        || (u != out1 && hc_ranges_overlap(u, osz, out1, osz))
        || (u != out2 && hc_ranges_overlap(u, osz, out2, osz)))
        throw std::invalid_argument("launch_hc_write_read2_norm: out1/out2 overlap each other or partially overlap u");
    auto out_hits_input = [&](const float* o) {
        return hc_ranges_overlap(o, osz, mix, msz) || hc_ranges_overlap(o, osz, write_w, wsz)
            || hc_ranges_overlap(o, osz, w1, wsz) || hc_ranges_overlap(o, osz, norm1, nsz)
            || hc_ranges_overlap(o, osz, w2, wsz) || hc_ranges_overlap(o, osz, norm2, nsz);
    };
    if (out_hits_input(out1) || out_hits_input(out2))
        throw std::invalid_argument("launch_hc_write_read2_norm: out1/out2 overlaps weights or norms");
    if (!hc_v2 || E > 8192) {
        sycl::event ev_w = launch_hc_write(q, streams, mix, write_w, u, M, E, false);
        return q.submit([&](sycl::handler& h) {
            h.depends_on(ev_w);
            LocalF l(size_t(2 * kLanes), h);
            h.parallel_for(lanes_range(M), HcRead2NormKernel(streams, w1, norm1, w2, norm2, out1, out2, E, eps, l));
        });
    }
    return q.submit([&](sycl::handler& h) {
        LocalF v1s(size_t(E), h), v2s(size_t(E), h), red(size_t(2 * kLanes), h);
        h.parallel_for(lanes_range(M), HcWriteRead2NormV2Kernel(streams, mix, write_w, u, w1, norm1, w2, norm2,
                                                                out1, out2, E, eps, v1s, v2s, red));
    });
}
inline sycl::event launch_rms_norm(sycl::queue& q, const float* x, const float* w, float* out, int M, int n, float eps) {
    return submit_slm(q, lanes_range(M), kLanes, [&](LocalF l) { return RmsNormKernel(x, w, out, n, eps, l); });
}
inline sycl::event launch_layer_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* out, int M,
                                     int n, float eps) {
    return submit_slm(q, lanes_range(M), 2 * kLanes, [&](LocalF l) { return LayerNormKernel(x, w, b, out, n, eps, l); });
}
inline sycl::event launch_relu2(sycl::queue& q, float* x, size_t n) { return q.parallel_for(flat_range(n), Relu2Kernel(x, n)); }
inline sycl::event launch_add(sycl::queue& q, const float* a, const float* b, float* out, size_t n) {
    return q.parallel_for(flat_range(n), AddKernel(a, b, out, n));
}
inline sycl::event launch_place_columns(sycl::queue& q, const float* x, float* out, int M, int n, int pitch) {
    return q.parallel_for(lanes_range(M, n), PlaceColumnsKernel(x, out, n, pitch));
}
inline sycl::event launch_gdp_conv(sycl::queue& q, const float* raw, const float* state, const float* conv_w, float* mixed,
                                   int M) {
    return q.parallel_for(lanes_range(M, kGdpChannels), GdpConvKernel(raw, state, conv_w, mixed, kGdpChannels));
}
// snap / snap_stride here and in launch_gdp_recurrence: rollback copies of the state after tokens 0 .. M - 2 (see the
// kernels). gdp_snap_stride_ok() is hoisted above for standalone host tests.
inline sycl::event launch_gdp_conv_state(sycl::queue& q, const float* raw, float* state, int M, float* snap = nullptr,
                                         size_t snap_stride = 0) {
    if (snap && M > 1 && !gdp_snap_stride_ok(snap_stride, size_t(kConvKernel - 1) * size_t(kGdpChannels), M))
        throw std::invalid_argument("launch_gdp_conv_state: snap_stride " + std::to_string(snap_stride) +
                                    " is invalid for one layer's state or overflows M-1 steps in bytes");
    return q.parallel_for(flat_range(kGdpChannels), GdpConvStateKernel(raw, state, kGdpChannels, M, snap, snap_stride));
}
inline sycl::event launch_gdp_l2_norm(sycl::queue& q, float* mixed, int M) {
    return submit_slm(q, lanes_range(size_t(M) * kGdpHeads * (1 + kGdpSteps)), kLanes,
                      [&](LocalF l) { return GdpL2NormKernel(mixed, l); });
}
// All launches of: conv + silu into mixed, state rollover, then the L2 norm of the query and key vectors.
inline void launch_gdp_prepare(sycl::queue& q, const float* raw, float* state, const float* conv_w, float* mixed, int M,
                               float* snap = nullptr, size_t snap_stride = 0) {
    launch_gdp_conv(q, raw, state, conv_w, mixed, M);
    launch_gdp_conv_state(q, raw, state, M, snap, snap_stride);
    launch_gdp_l2_norm(q, mixed, M);
}
inline sycl::event launch_gdp_recurrence(sycl::queue& q, const float* mixed, const float* beta_raw, const float* alpha_raw,
                                         const float* dt_b, const float* a, float* S, float* out, int M,
                                         float* snap = nullptr, size_t snap_stride = 0) {
    if (snap && M > 1 && !gdp_snap_stride_ok(snap_stride, size_t(kGdpStateElems), M))
        throw std::invalid_argument("launch_gdp_recurrence: snap_stride " + std::to_string(snap_stride) +
                                    " is invalid for one layer's state or overflows M-1 steps in bytes");
    return q.parallel_for(lanes_range(kGdpHeads),
                          GdpRecurrenceKernel(mixed, beta_raw, alpha_raw, dt_b, a, S, out, M, snap, snap_stride));
}
inline sycl::event launch_gdp_gate_norm(sycl::queue& q, float* out, const float* gate, const float* norm_w, int M) {
    return submit_slm(q, lanes_range(size_t(M) * kGdpHeads), kLanes,
                      [&](LocalF l) { return GdpGateNormKernel(out, gate, norm_w, l); });
}
// 0-ULP fusions of the GDP prepare chain (conv + conv_state + l2_norm) and recurrence + gate_norm.
inline sycl::event launch_gdp_conv_state_l2(sycl::queue& q, const float* raw, float* state, const float* conv_w,
                                            float* mixed, int M, float* snap = nullptr, size_t snap_stride = 0) {
    if (snap && M > 1 && !gdp_snap_stride_ok(snap_stride, size_t(kConvKernel - 1) * size_t(kGdpChannels), M))
        throw std::invalid_argument("launch_gdp_conv_state_l2: snap_stride " + std::to_string(snap_stride) +
                                    " is invalid for one layer's state or overflows M-1 steps in bytes");
    return submit_slm(q, lanes_range(size_t(kGdpChannels / kGdpKey)), kLanes, [&](LocalF l) {
        return GdpConvStateL2Kernel(raw, state, conv_w, mixed, M, snap, snap_stride, l);
    });
}
inline sycl::event launch_gdp_rec_gate_norm_impl(sycl::queue& q, const float* mixed, const float* beta_raw,
                                                 const float* alpha_raw, const float* dt_b, const float* a, float* S,
                                                 const float* gate, const float* norm_w, float* out, int M,
                                                 float* snap, size_t snap_stride, bool gdp_v2, int gdp_v2_variant,
                                                 sycl::event* rec_ev_out = nullptr) {
    validate_gdp_rec_gate_norm_args(mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, out, M, snap, snap_stride);
    if (gdp_v2_variant < 0 || gdp_v2_variant > 3 || (gdp_v2 && gdp_v2_variant == 0))
        throw std::invalid_argument("launch_gdp_rec_gate_norm: gdp_v2_variant must be 1 (Option A 24x64), 2 (Option B "
                                    "96x16) or 3 (Option B 48x32)" + std::string(gdp_v2 ? "" : " (or 0 when gdp_v2=false)"));
    if (!gdp_v2 || gdp_v2_variant == 0) {
        return q.submit([&](sycl::handler& h) {
            LocalF tile(size_t(kGdpKey) * size_t(kGdpValue), h), red(kLanes, h);
            h.parallel_for(lanes_range(kGdpHeads),
                           GdpRecGateNormKernel(mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, out, M,
                                                snap, snap_stride, tile, red));
        });
    }
    if (gdp_v2_variant == 1) {
        // Option A: single launch, 24 WGs x 64 lanes, SLM-cached k/qh + unroll-4 + inline verbatim gate norm.
        return q.submit([&](sycl::handler& h) {
            LocalF tile(size_t(kGdpKey) * size_t(kGdpValue), h),
                aux(size_t(GdpRecGateNormV2Kernel::kRedBase + kLanes), h);
            h.parallel_for(lanes_range(kGdpHeads),
                           GdpRecGateNormV2Kernel(mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, out, M,
                                                  snap, snap_stride, tile, aux));
        });
    }
    // Option B: recurrence on all 32 Xe cores (variant 2: 96 WGs x 16 lanes; variant 3: 48 WGs x 32 lanes) writing raw
    // pre-gate outputs into out, followed by exact 64-lane GdpGateNormKernel in-place on out (explicit event dependency
    // so ordering holds on any queue, not only in-order queues). Returns the gate-norm event.
    sycl::event rec_ev;
    if (gdp_v2_variant == 2) {
        rec_ev = q.submit([&](sycl::handler& h) {
            LocalF tile(size_t(kGdpKey) * 16, h), aux(size_t(GdpRecV2Kernel<16>::kAuxFloats), h);
            h.parallel_for(sycl::nd_range<2>({size_t(kGdpHeads) * 4, size_t(16)}, {1, size_t(16)}),
                           GdpRecV2Kernel<16>(mixed, beta_raw, alpha_raw, dt_b, a, S, out, M, snap, snap_stride,
                                              tile, aux));
        });
    } else {
        rec_ev = q.submit([&](sycl::handler& h) {
            LocalF tile(size_t(kGdpKey) * 32, h), aux(size_t(GdpRecV2Kernel<32>::kAuxFloats), h);
            h.parallel_for(sycl::nd_range<2>({size_t(kGdpHeads) * 2, size_t(32)}, {1, size_t(32)}),
                           GdpRecV2Kernel<32>(mixed, beta_raw, alpha_raw, dt_b, a, S, out, M, snap, snap_stride,
                                              tile, aux));
        });
    }
    if (rec_ev_out) *rec_ev_out = rec_ev;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(rec_ev);
        LocalF l(kLanes, h);
        h.parallel_for(lanes_range(size_t(M) * kGdpHeads), GdpGateNormKernel(out, gate, norm_w, l));
    });
}
// Backward-compatible entry point: default gdp_v2=false runs the exact Wave-NC5 kernel. With gdp_v2=true,
// gdp_v2_variant selects 1 (Option A 24x64 single launch), 2 (Option B 96x16 + gate norm) or 3 (Option B 48x32 + gate norm,
// measured fastest on Card 0 cold-DRAM 32L ABBA: 1.0986x at M=4 and 1.0267x at M=1 vs NC5).
// rec_ev_out (optional, for profiling): the recurrence event of variants 2 and 3, which launch twice. The single-launch
// variants leave it alone.
inline sycl::event launch_gdp_rec_gate_norm(sycl::queue& q, const float* mixed, const float* beta_raw,
                                            const float* alpha_raw, const float* dt_b, const float* a, float* S,
                                            const float* gate, const float* norm_w, float* out, int M,
                                            float* snap = nullptr, size_t snap_stride = 0, bool gdp_v2 = false,
                                            int gdp_v2_variant = 3, sycl::event* rec_ev_out = nullptr) {
    return launch_gdp_rec_gate_norm_impl(q, mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, out, M, snap,
                                         snap_stride, gdp_v2, gdp_v2 ? gdp_v2_variant : 0, rec_ev_out);
}
// Env-free named entry point for A/B sweeps: variant in {1, 2, 3} always runs the corresponding GDP V2 recipe.
inline sycl::event launch_gdp_rec_gate_norm_v2(sycl::queue& q, const float* mixed, const float* beta_raw,
                                               const float* alpha_raw, const float* dt_b, const float* a, float* S,
                                               const float* gate, const float* norm_w, float* out, int M,
                                               float* snap = nullptr, size_t snap_stride = 0, int variant = 3) {
    return launch_gdp_rec_gate_norm_impl(q, mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, out, M, snap,
                                         snap_stride, true, variant);
}
inline sycl::event launch_append_f16(sycl::queue& q, const float* x, uint16_t* cache, int pos, int M, int n) {
    const size_t count = size_t(M) * n;
    return q.parallel_for(flat_range(count), AppendF16Kernel(x, cache + size_t(pos) * n, count));
}
inline sycl::event launch_indexer_proj(sycl::queue& q, const float* w, const float* x, float* y, int M) {
    return submit_slm(q, {{size_t(M) * kDsaHeads, size_t(kSimd)}, {1, size_t(kSimd)}}, kSimd,
                      [&](LocalF l) { return IndexerProjKernel(w, x, y, l); });
}
inline sycl::event launch_dsa_score(sycl::queue& q, const float* iq, const float* iw, const uint16_t* ik, float* score,
                                    size_t stride, int pos, int M) {
    return q.parallel_for(lanes_range(M, size_t(pos) + M), DsaScoreKernel(iq, iw, ik, score, stride, pos));
}
// idx rows are written only for query rows that see more than kDsaTopK positions.
inline sycl::event launch_dsa_topk(sycl::queue& q, const float* score, int32_t* idx, size_t stride, int pos, int M) {
    return q.submit([&](sycl::handler& h) {
        LocalU slm(6 * 256, h);
        h.parallel_for(sycl::nd_range<2>({size_t(M), size_t(DsaTopKKernel::kWg)}, {1, size_t(DsaTopKKernel::kWg)}),
                       DsaTopKKernel(score, idx, stride, pos, kDsaTopK, slm));
    });
}
// All launches of the DSA selection.
inline void launch_dsa_select(sycl::queue& q, const float* iq, const float* iw, const uint16_t* ik, float* score,
                              int32_t* idx, size_t stride, int pos, int M) {
    launch_dsa_score(q, iq, iw, ik, score, stride, pos, M);
    launch_dsa_topk(q, score, idx, stride, pos, M);
}
template <int H>
inline sycl::event launch_mqa_v2(sycl::queue& q, const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx,
                                 float* out, int pos, int M) {
    using Kernel = MqaV2Kernel<H>;
    if (M < 1 || pos < 0 || pos > std::numeric_limits<int>::max() - M)
        throw std::invalid_argument("launch_mqa_v2: M must be positive and pos + M an int, pos not negative");
    const bool sparse = pos + M > kDsaTopK;   // some row reads idx
    if (!Q || !K || !V || !out || (sparse && !idx)) throw std::invalid_argument("launch_mqa_v2: null pointer argument");
    const auto off = [](const void* p, uintptr_t align) { return reinterpret_cast<uintptr_t>(p) % align != 0; };
    if (off(Q, 16) || off(K, 32) || off(V, 4) || off(out, 4) || (sparse && off(idx, 4)))
        throw std::invalid_argument("launch_mqa_v2: Q must be aligned to 16 bytes, K to 32, and V, idx and out to 4");
    const size_t rows = size_t(M) * kHeads * kHeadDim * sizeof(float), kv = size_t(pos + M) * kHeadDim * sizeof(uint16_t);
    if (hc_ranges_overlap(out, rows, Q, rows) || hc_ranges_overlap(out, rows, K, kv) || hc_ranges_overlap(out, rows, V, kv) ||
        (sparse && hc_ranges_overlap(out, rows, idx, size_t(M) * kDsaTopK * sizeof(int32_t))))
        throw std::invalid_argument("launch_mqa_v2: out overlaps an input");
    const int cap = Kernel::slots(pos, M);
    return q.submit([&](sycl::handler& h) {
        LocalF s(size_t(H) * size_t(cap), h);
        h.parallel_for(sycl::nd_range<2>({size_t(M) * (kHeads / H), size_t(Kernel::kWg)}, {1, size_t(Kernel::kWg)}),
                       Kernel(Q, K, V, idx, out, pos, cap, s));
    });
}
// mqa_v2: MqaV2Kernel, the same bits. Few rows leave most of the card idle, so they take the smaller groups; many rows fill it.
inline sycl::event launch_mqa(sycl::queue& q, const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx,
                              float* out, int pos, int M, bool mqa_v2 = false) {
    if (mqa_v2) return M <= 8 ? launch_mqa_v2<2>(q, Q, K, V, idx, out, pos, M) : launch_mqa_v2<4>(q, Q, K, V, idx, out, pos, M);
    return q.submit([&](sycl::handler& h) {
        LocalF s(kDsaTopK, h), lanes(2 * kLanes, h);
        h.parallel_for(lanes_range(size_t(M) * kHeads), MqaKernel(Q, K, V, idx, out, pos, s, lanes));
    });
}
inline sycl::event launch_route(sycl::queue& q, const float* logits, const float* bias, int32_t* ids, float* wts, int M,
                                ExpertGroup* groups = nullptr, bool fast_route = false) {
    if (fast_route) {
        return submit_slm(q, lanes_range(M), FastRouteKernel::kSlm,
                          [&](LocalF l) { return FastRouteKernel(logits, bias, ids, wts, l, groups); });
    }
    return submit_slm(q, lanes_range(M), RouteKernel::kSlm,
                      [&](LocalF l) { return RouteKernel(logits, bias, ids, wts, l, groups); });
}
#endif // B70_NEMOCHONK_XETILE16_ONLY

inline sycl::event launch_expert_up(sycl::queue& q, const uint8_t* stage, const ExpertJob* jobs, int n_jobs, const float* x,
                                    float* h) {
    return q.parallel_for(lanes_range(n_jobs, kExpertFF), ExpertUpKernel(stage, jobs, x, h));
}
inline sycl::event launch_expert_down(sycl::queue& q, const uint8_t* stage, const ExpertJob* jobs, int n_jobs,
                                      const float* h, float* y) {
    return q.parallel_for(lanes_range(n_jobs, kLatent), ExpertDownKernel(stage, jobs, h, y));
}
// All launches of the experts in their file layout.
inline void launch_experts(sycl::queue& q, const uint8_t* stage, const ExpertJob* jobs, int n_jobs, const float* x,
                           float* h, float* y) {
    launch_expert_up(q, stage, jobs, n_jobs, x, h);
    launch_expert_down(q, stage, jobs, n_jobs, h, y);
}

#ifndef B70_NEMOCHONK_XETILE16_ONLY
inline sycl::event launch_expert_sum(sycl::queue& q, const float* y, const float* wts, float* out, int M) {
    return q.parallel_for(lanes_range(M, kLatent), ExpertSumKernel(y, wts, out));
}
#endif // B70_NEMOCHONK_XETILE16_ONLY

#ifndef B70_NEMOCHONK_CORE_ONLY
// raw_src [N][K / 32 * 17] and dst_tiles hold the same number of bytes and must not overlap. Both on 4-byte boundaries.
inline sycl::event launch_pack_xetile16_mxfp4(sycl::queue& q, const uint8_t* raw_src, uint32_t* dst_tiles, int N, int K) {
    const uintptr_t src = reinterpret_cast<uintptr_t>(raw_src), dst = reinterpret_cast<uintptr_t>(dst_tiles);
    if (!raw_src || !dst_tiles || !xt::valid_shape(xt::kGgmlMxfp4, N, K) || src % 4 != 0 || dst % 4 != 0)
        throw std::invalid_argument("launch_pack_xetile16_mxfp4: unsupported shape or pointer (N=" + std::to_string(N) +
                                    " K=" + std::to_string(K) + ")");
    if ((src < dst ? dst - src : src - dst) < size_t(N) * size_t(K / xt::kTileCols) * kTileRowBytes)
        throw std::invalid_argument("launch_pack_xetile16_mxfp4: source and destination overlap");
    const size_t per_band = size_t(K / xt::kTileCols), items = size_t(N) * per_band;
    return q.parallel_for(sycl::nd_range<1>(items, items % kLanes ? kSimd : kLanes),
                          PackXeTile16Mxfp4Kernel(raw_src, dst_tiles, per_band));
}

// A batch of experts from the staging buffer into their cache slots. slots [n]: device memory.
inline sycl::event launch_pack_experts_xetile16(sycl::queue& q, const uint8_t* stage, uint32_t* packed_base,
                                                const int32_t* slots, int n) {
    return q.parallel_for(lanes_range(size_t(n), 2 * kMatrixTiles * kSimd), PackExpertsXeTile16Kernel(stage, packed_base, slots));
}

// The experts in xetile16 slots of kExpertDwords ([up | down], each packed by itself). jobs and groups are device memory;
// h is indexed by the job's position in `jobs`. Any group size runs; M (rows of the chunk) bounds the usual size, because a
// row uses an expert once, and so selects the kernel.
template <template <int> class Kernel, class... Args>
inline sycl::event launch_expert_xetile16(sycl::queue& q, int n_groups, int rows, int M, int hidden, int ff, Args... args) {
    if (hidden != kLatent || ff != kExpertFF || n_groups < 0 || M < 1)
        throw std::invalid_argument("launch_expert_xetile16: unsupported shape (hidden=" + std::to_string(hidden) + " ff=" +
                                    std::to_string(ff) + " groups=" + std::to_string(n_groups) + " M=" + std::to_string(M) + ")");
    if (n_groups == 0) return {};
    const auto range = lanes_range(size_t(n_groups), size_t(rows));
    if (M == 1) return q.parallel_for(range, Kernel<1>(args...));
    if (M == 2) return q.parallel_for(range, Kernel<2>(args...));
    if (M <= 4) return q.parallel_for(range, Kernel<4>(args...));
    return q.parallel_for(range, Kernel<8>(args...));
}
inline sycl::event launch_expert_up_xetile16(sycl::queue& q, const uint32_t* packed_base, const ExpertJob* jobs,
                                             const ExpertGroup* groups, int n_groups, const float* x, float* h, int hidden,
                                             int ff, int M) {
    return launch_expert_xetile16<ExpertUpXeTile16Kernel>(q, n_groups, kExpertFF, M, hidden, ff, packed_base, jobs, groups, x, h);
}
// SG/WG override for cold/warm sweeps: sg_override in {0,1,2,4} (0 = automatic). retile=false keeps the original
// 4 SG/WG (64 rows/WG); retile=true uses kExpertDownRetileSg (the measured fastest SG/WG variant).
inline constexpr int kExpertDownRetileSg = 2;

template <int SGWG>
inline sycl::event launch_expert_down_xetile16_sg_impl(sycl::queue& q, const uint32_t* packed_base,
                                                       const ExpertJob* jobs, const ExpertGroup* groups, int n_groups,
                                                       const float* h, float* y, int M) {
    const auto range = sycl::nd_range<2>({size_t(n_groups), size_t(kLatent)}, {1, size_t(SGWG * kSimd)});
    if (M == 1) return q.parallel_for(range, ExpertDownXeTile16Kernel<1, SGWG>(packed_base, jobs, groups, h, y));
    if (M == 2) return q.parallel_for(range, ExpertDownXeTile16Kernel<2, SGWG>(packed_base, jobs, groups, h, y));
    if (M <= 4) return q.parallel_for(range, ExpertDownXeTile16Kernel<4, SGWG>(packed_base, jobs, groups, h, y));
    return q.parallel_for(range, ExpertDownXeTile16Kernel<8, SGWG>(packed_base, jobs, groups, h, y));
}
inline sycl::event launch_expert_down_xetile16_for_sg(sycl::queue& q, const uint32_t* packed_base,
                                                      const ExpertJob* jobs, const ExpertGroup* groups, int n_groups,
                                                      const float* h, float* y, int ff, int hidden, int M,
                                                      int sg_per_wg) {
    if (hidden != kLatent || ff != kExpertFF || n_groups < 0 || M < 1)
        throw std::invalid_argument("launch_expert_down_xetile16: unsupported shape (hidden=" + std::to_string(hidden) +
                                    " ff=" + std::to_string(ff) + " groups=" + std::to_string(n_groups) + " M=" +
                                    std::to_string(M) + ")");
    if (n_groups == 0) return {};
    if (sg_per_wg == 1) return launch_expert_down_xetile16_sg_impl<1>(q, packed_base, jobs, groups, n_groups, h, y, M);
    if (sg_per_wg == 2) return launch_expert_down_xetile16_sg_impl<2>(q, packed_base, jobs, groups, n_groups, h, y, M);
    if (sg_per_wg == 4) return launch_expert_down_xetile16_sg_impl<4>(q, packed_base, jobs, groups, n_groups, h, y, M);
    throw std::invalid_argument("launch_expert_down_xetile16: sg_per_wg must be 1, 2 or 4");
}
inline sycl::event launch_expert_down_xetile16(sycl::queue& q, const uint32_t* packed_base, const ExpertJob* jobs,
                                               const ExpertGroup* groups, int n_groups, const float* h, float* y, int ff,
                                               int hidden, int M, bool retile = false, int sg_override = 0) {
    if (sg_override != 0 && sg_override != 1 && sg_override != 2 && sg_override != 4)
        throw std::invalid_argument("launch_expert_down_xetile16: sg_override must be 0, 1, 2 or 4");
    const int sg = sg_override != 0 ? sg_override : (retile ? kExpertDownRetileSg : 4);
    return launch_expert_down_xetile16_for_sg(q, packed_base, jobs, groups, n_groups, h, y, ff, hidden, M, sg);
}
#endif // B70_NEMOCHONK_CORE_ONLY
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::nemochonk
