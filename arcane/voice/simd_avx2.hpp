#pragma once
// arcane/voice/simd_avx2.hpp
// Clean-room CPU SIMD kernels for Arcane Voice.
// Zero third-party dependencies (C++20 + STL + optional <immintrin.h>).
// Runtime CPUID dispatch to AVX2+FMA+F16C on x86_64 (never AVX-512), with exact
// scalar fallbacks. Compile-time opt-out: -DARCANE_VOICE_NO_AVX2=1.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(ARCANE_VOICE_NO_AVX2)
#define ARCANE_VOICE_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
// cl emits explicit intrinsics without /arch:AVX2. Keep them out of the
// baseline entry points, including when the linker runs code generation.
#define ARCANE_VOICE_TARGET_AVX2 __declspec(noinline)
// Internal AVX2 helpers called strictly from inside ARCANE_VOICE_TARGET_AVX2 entry points.
#define ARCANE_VOICE_INLINE_AVX2 __forceinline
#else
#define ARCANE_VOICE_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#define ARCANE_VOICE_INLINE_AVX2 __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#endif
#else
#define ARCANE_VOICE_SIMD_X86 0
#define ARCANE_VOICE_TARGET_AVX2
#define ARCANE_VOICE_INLINE_AVX2 inline
#endif

namespace arcane::voice::simd {

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 <-> binary32 scalar bit conversions (round-to-nearest-even)
// ---------------------------------------------------------------------------
inline float f16_bits_to_f32_scalar(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            uint32_t fexp = static_cast<uint32_t>(e + 127);
            out = sign | (fexp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
        if (mant != 0) out |= 0x00400000u; // quiet NaN
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_bits_scalar(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                 // inf
    }
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e > 30) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x00800000u;
        int32_t shift = 14 - e;
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            e += 1;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e) << 10) | static_cast<uint16_t>(half_mant));
}

// ---------------------------------------------------------------------------
// Scalar reference implementations (exact fallbacks & parity reference)
// ---------------------------------------------------------------------------
namespace scalar_ref {

inline void f16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = f16_bits_to_f32_scalar(src[i]);
}

inline void f32_to_f16(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_bits_scalar(src[i]);
}

inline float dot_f32(const float* a, const float* b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline float dot_f32_f16(const float* a, const uint16_t* b_h, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) acc += a[i] * f16_bits_to_f32_scalar(b_h[i]);
    return acc;
}

inline void gemv_f32(const float* w, const float* x, float* y, size_t rows, size_t cols, bool accum = false) {
    for (size_t r = 0; r < rows; ++r) {
        float v = dot_f32(w + r * cols, x, cols);
        if (accum) y[r] += v; else y[r] = v;
    }
}

inline void gemv_f32_f16(const uint16_t* w, const float* x, float* y, size_t rows, size_t cols, bool accum = false) {
    for (size_t r = 0; r < rows; ++r) {
        float v = dot_f32_f16(x, w + r * cols, cols);
        if (accum) y[r] += v; else y[r] = v;
    }
}

// Input [in_channels, in_len], weight [out_channels, in_channels/groups, kernel_size],
// output [out_channels, out_len].
inline size_t conv1d_out_len(size_t in_len, size_t kernel_size, size_t stride, size_t dilation, size_t pad) {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (stride == 0 || kernel_size == 0) throw std::invalid_argument("conv1d: stride and kernel_size must be > 0");
    if (kernel_size - 1 > (kMax - 1) / (dilation == 0 ? 1 : dilation)) {
        throw std::overflow_error("conv1d: effective kernel size overflows size_t");
    }
    const size_t effective_k = dilation * (kernel_size - 1) + 1;
    if (pad > kMax / 2 || in_len > kMax - 2 * pad) {
        throw std::overflow_error("conv1d: padded input length overflows size_t");
    }
    size_t padded_in = in_len + 2 * pad;
    if (effective_k > padded_in) throw std::invalid_argument("conv1d: kernel larger than padded input");
    return (padded_in - effective_k) / stride + 1;
}

inline void conv1d_f32(const float* in, size_t in_channels, size_t in_len,
                       const float* weight, size_t out_channels, size_t kernel_size,
                       float* out, size_t stride = 1, size_t dilation = 1,
                       size_t pad = 0, size_t groups = 1, const float* bias = nullptr) {
    if (groups == 0 || in_channels % groups != 0 || out_channels % groups != 0) {
        throw std::invalid_argument("conv1d: groups must divide in_channels and out_channels");
    }
    const size_t out_len = conv1d_out_len(in_len, kernel_size, stride, dilation, pad);
    const size_t in_cpg = in_channels / groups;
    const size_t out_cpg = out_channels / groups;
    for (size_t oc = 0; oc < out_channels; ++oc) {
        const size_t g = oc / out_cpg;
        float* out_row = out + oc * out_len;
        for (size_t t = 0; t < out_len; ++t) out_row[t] = bias ? bias[oc] : 0.0f;
        for (size_t icl = 0; icl < in_cpg; ++icl) {
            const size_t ic = g * in_cpg + icl;
            const float* in_row = in + ic * in_len;
            const float* w_row = weight + (oc * in_cpg + icl) * kernel_size;
            for (size_t k = 0; k < kernel_size; ++k) {
                const float wv = w_row[k];
                const size_t k_off = k * dilation;
                for (size_t t = 0; t < out_len; ++t) {
                    const size_t in_pos = t * stride + k_off;
                    if (in_pos >= pad && in_pos - pad < in_len) {
                        out_row[t] += wv * in_row[in_pos - pad];
                    }
                }
            }
        }
    }
}

inline void layernorm_f32(const float* x, float* y, size_t rows, size_t cols,
                          const float* weight, const float* bias, float eps = 1e-5f) {
    if (cols == 0) throw std::invalid_argument("layernorm: cols must be > 0");
    if (!(eps > 0.0f)) throw std::invalid_argument("layernorm: eps must be > 0");
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* yr = y + r * cols;
        double sum = 0.0;
        for (size_t c = 0; c < cols; ++c) sum += static_cast<double>(xr[c]);
        const double mean = sum / static_cast<double>(cols);
        double var_sum = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            const double d = static_cast<double>(xr[c]) - mean;
            var_sum += d * d;
        }
        const double var = var_sum / static_cast<double>(cols);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (size_t c = 0; c < cols; ++c) {
            double v = (static_cast<double>(xr[c]) - mean) * inv_std;
            if (weight) v *= static_cast<double>(weight[c]);
            if (bias) v += static_cast<double>(bias[c]);
            yr[c] = static_cast<float>(v);
        }
    }
}

inline void groupnorm_f32(const float* x, float* y, size_t N, size_t C, size_t L,
                          size_t num_groups, const float* weight, const float* bias,
                          float eps = 1e-5f) {
    if (num_groups == 0 || C == 0 || C % num_groups != 0) {
        throw std::invalid_argument("groupnorm: num_groups must divide non-zero C");
    }
    if (!(eps > 0.0f)) throw std::invalid_argument("groupnorm: eps must be > 0");
    if (L == 0 || C / num_groups > std::numeric_limits<size_t>::max() / L ||
        C > std::numeric_limits<size_t>::max() / L) {
        throw std::invalid_argument("groupnorm: group_elems must be > 0 and non-overflowing");
    }
    const size_t group_c = C / num_groups;
    const size_t group_elems = group_c * L;
    const size_t plane = C * L;
    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t base = n * plane + g * group_elems;
            const float* xb = x + base;
            float* yb = y + base;
            double sum = 0.0;
            for (size_t i = 0; i < group_elems; ++i) sum += static_cast<double>(xb[i]);
            const double mean = sum / static_cast<double>(group_elems);
            double var_sum = 0.0;
            for (size_t i = 0; i < group_elems; ++i) {
                const double d = static_cast<double>(xb[i]) - mean;
                var_sum += d * d;
            }
            const double var = var_sum / static_cast<double>(group_elems);
            const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
            for (size_t c = 0; c < group_c; ++c) {
                const size_t ch = g * group_c + c;
                for (size_t t = 0; t < L; ++t) {
                    double v = (static_cast<double>(xb[c * L + t]) - mean) * inv_std;
                    if (weight) v *= static_cast<double>(weight[ch]);
                    if (bias) v += static_cast<double>(bias[ch]);
                    yb[c * L + t] = static_cast<float>(v);
                }
            }
        }
    }
}

inline void gelu_f32(const float* x, float* y, size_t n) {
    constexpr float kBeta = 0.7978845608028654f; // sqrt(2/pi)
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        const float inner = kBeta * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

inline void silu_f32(const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] / (1.0f + std::exp(-x[i]));
    }
}

inline void snake_f32(const float* x, float* y, size_t n, float alpha = 1.0f) {
    const float safe_a = (std::abs(alpha) < 1e-6f) ? 1e-6f : alpha;
    const float inv_a = 1.0f / safe_a;
    for (size_t i = 0; i < n; ++i) {
        const float s = std::sin(safe_a * x[i]);
        y[i] = x[i] + inv_a * s * s;
    }
}

} // namespace scalar_ref

// ---------------------------------------------------------------------------
// AVX2 + FMA + F16C kernels (compiled with explicit target attribute so this
// header also compiles in non-AVX2 translation units on x86_64).
// ---------------------------------------------------------------------------
#if ARCANE_VOICE_SIMD_X86
namespace simd_detail {

ARCANE_VOICE_INLINE_AVX2 float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

ARCANE_VOICE_INLINE_AVX2 __m256 exp256_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    const __m256 nan_mask = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 pos_ovf_mask = _mm256_cmp_ps(x, max_x, _CMP_GT_OQ);
    const __m256 neg_udf_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-104.0f), _CMP_LT_OQ);
    x = _mm256_min_ps(x, max_x);
    x = _mm256_max_ps(x, min_x);
    __m256 fx = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    fx = _mm256_add_ps(fx, _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    __m256 tmp = _mm256_mul_ps(fx, _mm256_set1_ps(0.693359375f));
    __m256 z = _mm256_mul_ps(fx, _mm256_set1_ps(-2.12194440e-4f));
    x = _mm256_sub_ps(x, tmp);
    x = _mm256_sub_ps(x, z);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i imm0 = _mm256_cvttps_epi32(fx);
    imm0 = _mm256_add_epi32(imm0, _mm256_set1_epi32(0x7f));
    imm0 = _mm256_slli_epi32(imm0, 23);
    __m256 res = _mm256_mul_ps(y, _mm256_castsi256_ps(imm0));
    res = _mm256_blendv_ps(res, _mm256_set1_ps(std::numeric_limits<float>::infinity()), pos_ovf_mask);
    res = _mm256_blendv_ps(res, _mm256_setzero_ps(), neg_udf_mask);
    res = _mm256_blendv_ps(res, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), nan_mask);
    return res;
}

ARCANE_VOICE_INLINE_AVX2 __m256 sin256_ps(__m256 x) {
    const __m256 orig_x = x;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    __m256 sign = _mm256_and_ps(x, sign_mask);
    __m256 ax = _mm256_andnot_ps(sign_mask, x);
    __m256 j = _mm256_round_ps(_mm256_mul_ps(ax, _mm256_set1_ps(0.63661977236758134f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(j, _mm256_set1_ps(1.5707962512969971f), ax);
    r = _mm256_fnmadd_ps(j, _mm256_set1_ps(7.5497894158615964e-8f), r);
    __m256i q = _mm256_cvttps_epi32(j);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_set1_ps(2.7526e-6f);
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.9841270114e-4f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.3333337680e-3f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666667163e-1f));
    __m256 sin_r = _mm256_fmadd_ps(_mm256_mul_ps(sp, r2), r, r);
    __m256 cp = _mm256_set1_ps(2.443315711809043e-5f);
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388731625493765e-3f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166664568298827e-2f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-5.0e-1f));
    __m256 cos_r = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(1.0f));
    __m256i odd_shifted = _mm256_slli_epi32(q, 31);
    __m256 odd_mask = _mm256_castsi256_ps(_mm256_srai_epi32(odd_shifted, 31));
    __m256 res = _mm256_blendv_ps(sin_r, cos_r, odd_mask);
    __m256i neg_shifted = _mm256_slli_epi32(q, 30);
    __m256 neg_mask = _mm256_castsi256_ps(_mm256_srai_epi32(neg_shifted, 31));
    res = _mm256_xor_ps(res, _mm256_and_ps(neg_mask, sign_mask));
    res = _mm256_xor_ps(res, sign);
    // Large |x| loses float range-reduction precision (and Inf/NaN must match std::sin).
    if (_mm256_movemask_ps(_mm256_cmp_ps(ax, _mm256_set1_ps(1e5f), _CMP_LT_OQ)) == 0xFF) {
        return res;
    }
    alignas(32) float in_lanes[8];
    alignas(32) float out_lanes[8];
    _mm256_store_ps(in_lanes, orig_x);
    _mm256_store_ps(out_lanes, res);
    for (int k = 0; k < 8; ++k) {
        const float a = std::abs(in_lanes[k]);
        if (!(a < 1e5f)) out_lanes[k] = std::sin(in_lanes[k]);
    }
    return _mm256_load_ps(out_lanes);
}

ARCANE_VOICE_TARGET_AVX2 inline void f16_to_f32(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) dst[i] = f16_bits_to_f32_scalar(src[i]);
}

ARCANE_VOICE_TARGET_AVX2 inline void f32_to_f16(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
#if defined(_MSC_VER) && !defined(__clang__)
        // F16C ignores bits 7:3. cl diagnoses _MM_FROUND_NO_EXC as out of range.
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
#else
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#endif
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_f16_bits_scalar(src[i]);
}

ARCANE_VOICE_INLINE_AVX2 float dot_f32_body(const float* a, const float* b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    float r = hsum256_ps(acc);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

ARCANE_VOICE_INLINE_AVX2 float dot_f32_f16_body(const float* a, const uint16_t* b_h, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_h + i));
        __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_h + i + 8));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(h0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_cvtph_ps(h1), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    float r = hsum256_ps(acc);
    for (; i < n; ++i) r += a[i] * f16_bits_to_f32_scalar(b_h[i]);
    return r;
}

ARCANE_VOICE_TARGET_AVX2 inline float dot_f32(const float* a, const float* b, size_t n) {
    return dot_f32_body(a, b, n);
}

ARCANE_VOICE_TARGET_AVX2 inline float dot_f32_f16(const float* a, const uint16_t* b_h, size_t n) {
    return dot_f32_f16_body(a, b_h, n);
}

ARCANE_VOICE_TARGET_AVX2 inline void gemv_f32(const float* w, const float* x, float* y,
                                              size_t rows, size_t cols, bool accum) {
    for (size_t r = 0; r < rows; ++r) {
        float v = dot_f32_body(w + r * cols, x, cols);
        if (accum) y[r] += v; else y[r] = v;
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void gemv_f32_f16(const uint16_t* w, const float* x, float* y,
                                                  size_t rows, size_t cols, bool accum) {
    for (size_t r = 0; r < rows; ++r) {
        float v = dot_f32_f16_body(x, w + r * cols, cols);
        if (accum) y[r] += v; else y[r] = v;
    }
}

// Vectorized across contiguous output time positions t.
ARCANE_VOICE_TARGET_AVX2 inline void conv1d_f32(const float* in, size_t in_channels, size_t in_len,
                                                const float* weight, size_t out_channels, size_t kernel_size,
                                                float* out, size_t stride, size_t dilation,
                                                size_t pad, size_t groups, const float* bias) {
    if (groups == 0 || in_channels % groups != 0 || out_channels % groups != 0) {
        throw std::invalid_argument("conv1d: groups must divide in_channels and out_channels");
    }
    const size_t out_len = scalar_ref::conv1d_out_len(in_len, kernel_size, stride, dilation, pad);
    const size_t in_cpg = in_channels / groups;
    const size_t out_cpg = out_channels / groups;
    for (size_t oc = 0; oc < out_channels; ++oc) {
        const size_t g = oc / out_cpg;
        float* out_row = out + oc * out_len;
        for (size_t t = 0; t < out_len; ++t) out_row[t] = bias ? bias[oc] : 0.0f;
        for (size_t icl = 0; icl < in_cpg; ++icl) {
            const size_t ic = g * in_cpg + icl;
            const float* in_row = in + ic * in_len;
            const float* w_row = weight + (oc * in_cpg + icl) * kernel_size;
            for (size_t k = 0; k < kernel_size; ++k) {
                const float wv = w_row[k];
                const __m256 wv8 = _mm256_set1_ps(wv);
                const size_t k_off = k * dilation;
                size_t t = 0;
                for (; t + 8 <= out_len; t += 8) {
                    const size_t first_in = t * stride + k_off;
                    const size_t last_in = (t + 7) * stride + k_off;
                    if (stride == 1 && first_in >= pad && last_in - pad < in_len) {
                        const size_t in_start = first_in - pad;
                        __m256 acc = _mm256_loadu_ps(out_row + t);
                        __m256 xv = _mm256_loadu_ps(in_row + in_start);
                        _mm256_storeu_ps(out_row + t, _mm256_fmadd_ps(wv8, xv, acc));
                    } else {
                        for (size_t lane = 0; lane < 8; ++lane) {
                            const size_t tl = t + lane;
                            const size_t in_pos = tl * stride + k_off;
                            if (in_pos >= pad && in_pos - pad < in_len) {
                                out_row[tl] += wv * in_row[in_pos - pad];
                            }
                        }
                    }
                }
                for (; t < out_len; ++t) {
                    const size_t in_pos = t * stride + k_off;
                    if (in_pos >= pad && in_pos - pad < in_len) {
                        out_row[t] += wv * in_row[in_pos - pad];
                    }
                }
            }
        }
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void layernorm_f32(const float* x, float* y, size_t rows, size_t cols,
                                                   const float* weight, const float* bias, float eps) {
    if (cols == 0) throw std::invalid_argument("layernorm: cols must be > 0");
    if (!(eps > 0.0f)) throw std::invalid_argument("layernorm: eps must be > 0");
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* yr = y + r * cols;
        double sum = 0.0;
        for (size_t c = 0; c < cols; ++c) sum += static_cast<double>(xr[c]);
        const double mean = sum / static_cast<double>(cols);
        double var_sum = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            const double d = static_cast<double>(xr[c]) - mean;
            var_sum += d * d;
        }
        const double var = var_sum / static_cast<double>(cols);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
        const __m256d mean4 = _mm256_set1_pd(mean);
        const __m256d inv4 = _mm256_set1_pd(inv_std);
        size_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            __m128 f4 = _mm_loadu_ps(xr + c);
            __m256d d = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(f4), mean4), inv4);
            if (weight) d = _mm256_mul_pd(d, _mm256_cvtps_pd(_mm_loadu_ps(weight + c)));
            if (bias) d = _mm256_add_pd(d, _mm256_cvtps_pd(_mm_loadu_ps(bias + c)));
            _mm_storeu_ps(yr + c, _mm256_cvtpd_ps(d));
        }
        for (; c < cols; ++c) {
            double v = (static_cast<double>(xr[c]) - mean) * inv_std;
            if (weight) v *= static_cast<double>(weight[c]);
            if (bias) v += static_cast<double>(bias[c]);
            yr[c] = static_cast<float>(v);
        }
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void groupnorm_f32(const float* x, float* y, size_t N, size_t C, size_t L,
                                                   size_t num_groups, const float* weight, const float* bias,
                                                   float eps) {
    if (num_groups == 0 || C == 0 || C % num_groups != 0) {
        throw std::invalid_argument("groupnorm: num_groups must divide non-zero C");
    }
    if (!(eps > 0.0f)) throw std::invalid_argument("groupnorm: eps must be > 0");
    if (L == 0 || C / num_groups > std::numeric_limits<size_t>::max() / L ||
        C > std::numeric_limits<size_t>::max() / L) {
        throw std::invalid_argument("groupnorm: group_elems must be > 0 and non-overflowing");
    }
    const size_t group_c = C / num_groups;
    const size_t group_elems = group_c * L;
    const size_t plane = C * L;
    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t base = n * plane + g * group_elems;
            const float* xb = x + base;
            float* yb = y + base;
            double sum = 0.0;
            for (size_t i = 0; i < group_elems; ++i) sum += static_cast<double>(xb[i]);
            const double mean = sum / static_cast<double>(group_elems);
            double var_sum = 0.0;
            for (size_t i = 0; i < group_elems; ++i) {
                const double d = static_cast<double>(xb[i]) - mean;
                var_sum += d * d;
            }
            const double var = var_sum / static_cast<double>(group_elems);
            const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
            const __m256d mean4 = _mm256_set1_pd(mean);
            const __m256d inv4 = _mm256_set1_pd(inv_std);
            for (size_t c = 0; c < group_c; ++c) {
                const size_t ch = g * group_c + c;
                const float* xc = xb + c * L;
                float* yc = yb + c * L;
                const __m256d w4 = _mm256_set1_pd(weight ? static_cast<double>(weight[ch]) : 1.0);
                const __m256d b4 = _mm256_set1_pd(bias ? static_cast<double>(bias[ch]) : 0.0);
                size_t t = 0;
                for (; t + 4 <= L; t += 4) {
                    __m128 f4 = _mm_loadu_ps(xc + t);
                    __m256d d = _mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(f4), mean4), inv4);
                    d = _mm256_add_pd(_mm256_mul_pd(d, w4), b4);
                    _mm_storeu_ps(yc + t, _mm256_cvtpd_ps(d));
                }
                for (; t < L; ++t) {
                    double v = (static_cast<double>(xc[t]) - mean) * inv_std;
                    if (weight) v *= static_cast<double>(weight[ch]);
                    if (bias) v += static_cast<double>(bias[ch]);
                    yc[t] = static_cast<float>(v);
                }
            }
        }
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void gelu_f32(const float* x, float* y, size_t n) {
    const __m256 kBeta = _mm256_set1_ps(0.7978845608028654f);
    const __m256 kC = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 clamp_hi = _mm256_set1_ps(12.0f);
    const __m256 clamp_lo = _mm256_set1_ps(-12.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 inner = _mm256_mul_ps(kBeta, _mm256_fmadd_ps(_mm256_mul_ps(v, v), _mm256_mul_ps(kC, v), v));
        inner = _mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, inner));
        __m256 e = exp256_ps(_mm256_mul_ps(_mm256_set1_ps(2.0f), inner));
        __m256 t = _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
        __m256 out = _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, t));
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < n; ++i) {
        const float v = x[i];
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void silu_f32(const float* x, float* y, size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 denom = _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), v)));
        _mm256_storeu_ps(y + i, _mm256_div_ps(v, denom));
    }
    for (; i < n; ++i) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}

ARCANE_VOICE_TARGET_AVX2 inline void snake_f32(const float* x, float* y, size_t n, float alpha) {
    const float safe_a = (std::abs(alpha) < 1e-6f) ? 1e-6f : alpha;
    const __m256 a8 = _mm256_set1_ps(safe_a);
    const __m256 inv8 = _mm256_set1_ps(1.0f / safe_a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 s = sin256_ps(_mm256_mul_ps(a8, v));
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(inv8, _mm256_mul_ps(s, s), v));
    }
    const float inv_a = 1.0f / safe_a;
    for (; i < n; ++i) {
        const float s = std::sin(safe_a * x[i]);
        y[i] = x[i] + inv_a * s * s;
    }
}

} // namespace simd_detail
#endif

// ---------------------------------------------------------------------------
// Runtime CPUID feature detection & public dispatch
// ---------------------------------------------------------------------------
inline bool has_avx2_fma_f16c() {
#if ARCANE_VOICE_SIMD_X86
    static const bool supported = []() {
#if defined(_MSC_VER)
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 1, 0);
        // FMA, OSXSAVE, AVX and F16C. XGETBV is safe only after OSXSAVE.
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
        if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
#else
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c");
#endif
    }();
    return supported;
#else
    return false;
#endif
}

inline void f16_to_f32(const uint16_t* src, float* dst, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::f16_to_f32(src, dst, n); return; }
#endif
    scalar_ref::f16_to_f32(src, dst, n);
}

inline void f32_to_f16(const float* src, uint16_t* dst, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::f32_to_f16(src, dst, n); return; }
#endif
    scalar_ref::f32_to_f16(src, dst, n);
}

inline float dot_f32(const float* a, const float* b, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) return simd_detail::dot_f32(a, b, n);
#endif
    return scalar_ref::dot_f32(a, b, n);
}

inline float dot_f32_f16(const float* a, const uint16_t* b_h, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) return simd_detail::dot_f32_f16(a, b_h, n);
#endif
    return scalar_ref::dot_f32_f16(a, b_h, n);
}

inline void gemv_f32(const float* w, const float* x, float* y, size_t rows, size_t cols, bool accum = false) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::gemv_f32(w, x, y, rows, cols, accum); return; }
#endif
    scalar_ref::gemv_f32(w, x, y, rows, cols, accum);
}

inline void gemv_f32_f16(const uint16_t* w, const float* x, float* y, size_t rows, size_t cols, bool accum = false) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::gemv_f32_f16(w, x, y, rows, cols, accum); return; }
#endif
    scalar_ref::gemv_f32_f16(w, x, y, rows, cols, accum);
}

inline size_t conv1d_out_len(size_t in_len, size_t kernel_size, size_t stride = 1,
                             size_t dilation = 1, size_t pad = 0) {
    return scalar_ref::conv1d_out_len(in_len, kernel_size, stride, dilation, pad);
}

inline void conv1d_f32(const float* in, size_t in_channels, size_t in_len,
                       const float* weight, size_t out_channels, size_t kernel_size,
                       float* out, size_t stride = 1, size_t dilation = 1,
                       size_t pad = 0, size_t groups = 1, const float* bias = nullptr) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) {
        simd_detail::conv1d_f32(in, in_channels, in_len, weight, out_channels, kernel_size,
                                out, stride, dilation, pad, groups, bias);
        return;
    }
#endif
    scalar_ref::conv1d_f32(in, in_channels, in_len, weight, out_channels, kernel_size,
                           out, stride, dilation, pad, groups, bias);
}

inline void layernorm_f32(const float* x, float* y, size_t rows, size_t cols,
                          const float* weight, const float* bias, float eps = 1e-5f) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::layernorm_f32(x, y, rows, cols, weight, bias, eps); return; }
#endif
    scalar_ref::layernorm_f32(x, y, rows, cols, weight, bias, eps);
}

inline void groupnorm_f32(const float* x, float* y, size_t N, size_t C, size_t L,
                          size_t num_groups, const float* weight, const float* bias,
                          float eps = 1e-5f) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::groupnorm_f32(x, y, N, C, L, num_groups, weight, bias, eps); return; }
#endif
    scalar_ref::groupnorm_f32(x, y, N, C, L, num_groups, weight, bias, eps);
}

inline void gelu_f32(const float* x, float* y, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::gelu_f32(x, y, n); return; }
#endif
    scalar_ref::gelu_f32(x, y, n);
}

inline void silu_f32(const float* x, float* y, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::silu_f32(x, y, n); return; }
#endif
    scalar_ref::silu_f32(x, y, n);
}

inline void snake_f32(const float* x, float* y, size_t n, float alpha = 1.0f) {
#if ARCANE_VOICE_SIMD_X86
    if (has_avx2_fma_f16c()) { simd_detail::snake_f32(x, y, n, alpha); return; }
#endif
    scalar_ref::snake_f32(x, y, n, alpha);
}

// ---------------------------------------------------------------------------
// Iterative radix-2 complex FFT / IFFT + Hann-windowed STFT / iSTFT + Log-Mel
// ---------------------------------------------------------------------------
using complex_f = std::complex<float>;

inline void fft_inplace(std::vector<complex_f>& a, bool inverse = false) {
    const size_t n = a.size();
    if (n == 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument("fft_inplace: size must be a non-zero power of two");
    }
    if (n == 1) return;
    // Bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    constexpr double kPi = 3.14159265358979323846;
    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * kPi / static_cast<double>(len);
        // Double-precision twiddle recurrence avoids phase drift for large n_fft (>= 16384).
        const std::complex<double> wlen = std::polar(1.0, ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<double> u(static_cast<double>(a[i + j].real()),
                                             static_cast<double>(a[i + j].imag()));
                const std::complex<double> b(static_cast<double>(a[i + j + half].real()),
                                             static_cast<double>(a[i + j + half].imag()));
                const std::complex<double> v = b * w;
                const std::complex<double> s = u + v;
                const std::complex<double> d = u - v;
                a[i + j] = complex_f(static_cast<float>(s.real()), static_cast<float>(s.imag()));
                a[i + j + half] = complex_f(static_cast<float>(d.real()), static_cast<float>(d.imag()));
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (auto& v : a) v *= inv_n;
    }
}

inline std::vector<float> hann_window(size_t win_length) {
    std::vector<float> w(win_length, 1.0f);
    if (win_length <= 1) return w;
    constexpr double kPi = 3.14159265358979323846;
    // Periodic Hann window (good COLA properties with overlap-add).
    for (size_t i = 0; i < win_length; ++i) {
        w[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(win_length)));
    }
    return w;
}

// Symmetric placement of win_length inside the n_fft frame, plus matching slice
// offsets shared by stft/istft so overlap-add reconstructs with zero sample shift.
namespace detail_stft {

inline size_t window_offset(size_t n_fft, size_t win_length) { return (n_fft - win_length) / 2; }

inline size_t left_pad(size_t n_fft, size_t win_length, bool center) {
    // For center=false keep sig[0] inside the first window with non-zero weight so
    // boundary samples are recoverable; for center=true center frame 0 on sig[0].
    return center ? (n_fft / 2) : (window_offset(n_fft, win_length) + win_length / 4);
}

inline size_t right_pad(size_t n_fft, size_t win_length, bool center) {
    if (center) return n_fft / 2;
    return n_fft - window_offset(n_fft, win_length) - win_length / 2;
}

} // namespace detail_stft

// Returns [num_frames][n_fft/2 + 1] complex spectra. With center=true, pads n_fft/2
// zeros on each side so sample 0 aligns with frame 0 window center.
inline std::vector<std::vector<complex_f>> stft(const std::vector<float>& signal,
                                               size_t n_fft, size_t hop_length,
                                               size_t win_length = 0, bool center = true) {
    if (win_length == 0) win_length = n_fft;
    if (n_fft == 0 || (n_fft & (n_fft - 1)) != 0 || hop_length == 0 || win_length > n_fft) {
        throw std::invalid_argument("stft: n_fft must be power of 2, 0 < hop, win_length <= n_fft");
    }
    std::vector<std::vector<complex_f>> out;
    if (signal.empty()) return out;
    const size_t win_off = detail_stft::window_offset(n_fft, win_length);
    const size_t left_pad = detail_stft::left_pad(n_fft, win_length, center);
    const size_t right_pad = detail_stft::right_pad(n_fft, win_length, center);
    size_t padded_size = left_pad + signal.size() + right_pad;
    if (padded_size < n_fft) padded_size = n_fft;
    std::vector<float> padded(padded_size, 0.0f);
    std::copy(signal.begin(), signal.end(), padded.begin() + static_cast<std::ptrdiff_t>(left_pad));
    const size_t bins = n_fft / 2 + 1;
    std::vector<complex_f> buf(n_fft);
    const std::vector<float> win = hann_window(win_length);
    for (size_t start = 0; start <= padded.size() - n_fft; start += hop_length) {
        std::fill(buf.begin(), buf.end(), complex_f(0.0f, 0.0f));
        for (size_t i = 0; i < win_length; ++i) {
            buf[win_off + i] = complex_f(padded[start + win_off + i] * win[i], 0.0f);
        }
        fft_inplace(buf, false);
        out.emplace_back(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(bins));
        if (hop_length > padded.size() || start > padded.size() - hop_length) break;
    }
    return out;
}

// Overlap-add inverse STFT with window-envelope normalization (exact reconstruction
// for hop <= win_length/2 and standard Hann). Reads full[win_off + i] back to the same
// absolute padded position off + win_off + i it came from in stft (no extra win_off shift).
inline std::vector<float> istft(const std::vector<std::vector<complex_f>>& spec,
                               size_t n_fft, size_t hop_length,
                               size_t win_length = 0, size_t orig_len = 0, bool center = true) {
    if (win_length == 0) win_length = n_fft;
    if (n_fft == 0 || (n_fft & (n_fft - 1)) != 0 || hop_length == 0 || win_length > n_fft) {
        throw std::invalid_argument("istft: invalid n_fft/hop/win_length");
    }
    if (spec.empty()) return {};
    const size_t bins = n_fft / 2 + 1;
    const size_t win_off = detail_stft::window_offset(n_fft, win_length);
    const size_t left_pad = detail_stft::left_pad(n_fft, win_length, center);
    const size_t right_pad = detail_stft::right_pad(n_fft, win_length, center);
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t last_frame = spec.size() - 1;
    if (last_frame > 0 && hop_length > max_sz / last_frame) {
        throw std::overflow_error("istft: frame span overflows size_t");
    }
    const size_t hop_span = last_frame * hop_length;
    if (hop_span > max_sz - n_fft) {
        throw std::overflow_error("istft: frames_span overflows size_t");
    }
    const size_t frames_span = hop_span + n_fft;
    size_t out_len = orig_len;
    if (out_len == 0) {
        const size_t win_end = hop_span + win_off + win_length; // <= frames_span since win_off + win_length <= n_fft
        out_len = win_end > left_pad ? win_end - left_pad : 0;
    }
    if (left_pad > max_sz - right_pad || out_len > max_sz - (left_pad + right_pad)) {
        throw std::overflow_error("istft: output span overflows size_t");
    }
    size_t total = std::max(frames_span, left_pad + out_len + right_pad);
    std::vector<float> acc(total, 0.0f);
    std::vector<float> env(total, 0.0f);
    const std::vector<float> win = hann_window(win_length);
    std::vector<complex_f> full(n_fft);
    for (size_t f = 0; f < spec.size(); ++f) {
        if (spec[f].size() < bins) throw std::invalid_argument("istft: spectrum row has too few bins");
        for (size_t k = 0; k < bins; ++k) full[k] = spec[f][k];
        for (size_t k = 1; k <= (n_fft - 1) / 2; ++k) full[n_fft - k] = std::conj(spec[f][k]);
        fft_inplace(full, true);
        const size_t off = f * hop_length + win_off;
        for (size_t i = 0; i < win_length; ++i) {
            const float w = win[i];
            acc[off + i] += full[win_off + i].real() * w;
            env[off + i] += w * w;
        }
    }
    for (size_t i = 0; i < total; ++i) {
        if (env[i] > 1e-8f) acc[i] /= env[i];
    }
    std::vector<float> out(out_len, 0.0f);
    for (size_t i = 0; i < out_len; ++i) {
        const size_t idx = i + left_pad;
        out[i] = idx < total ? acc[idx] : 0.0f;
    }
    return out;
}

inline float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

inline float mel_to_hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

// Triangular mel filterbank [n_mels][n_fft/2 + 1] (Slaney HTK formula, area-normalized).
inline std::vector<std::vector<float>> mel_filterbank(size_t n_mels, size_t n_fft,
                                                     uint32_t sample_rate,
                                                     float fmin = 0.0f, float fmax = 0.0f) {
    if (n_mels == 0 || n_fft < 2 || sample_rate == 0) {
        throw std::invalid_argument("mel_filterbank: invalid dimensions");
    }
    if (!std::isfinite(fmin) || !std::isfinite(fmax) || fmin < 0.0f || fmax < 0.0f) {
        throw std::invalid_argument("mel_filterbank: fmin/fmax must be finite and >= 0 (fmax=0 -> Nyquist)");
    }
    if (fmax == 0.0f) fmax = static_cast<float>(sample_rate) * 0.5f;
    if (fmax <= fmin) throw std::invalid_argument("mel_filterbank: fmax must exceed fmin");
    const size_t bins = n_fft / 2 + 1;
    const float mel_min = hz_to_mel(fmin);
    const float mel_max = hz_to_mel(fmax);
    std::vector<float> mel_pts(n_mels + 2);
    for (size_t i = 0; i < mel_pts.size(); ++i) {
        const float m = mel_min + (mel_max - mel_min) * static_cast<float>(i) / static_cast<float>(n_mels + 1);
        mel_pts[i] = mel_to_hz(m);
    }
    std::vector<float> bin_hz(bins);
    for (size_t k = 0; k < bins; ++k) {
        bin_hz[k] = static_cast<float>(sample_rate) * static_cast<float>(k) / static_cast<float>(n_fft);
    }
    std::vector<std::vector<float>> fb(n_mels, std::vector<float>(bins, 0.0f));
    for (size_t m = 0; m < n_mels; ++m) {
        const float left = mel_pts[m];
        const float center = mel_pts[m + 1];
        const float right = mel_pts[m + 2];
        if (!(right > left) || !(center > left) || !(right > center)) {
            throw std::invalid_argument("mel_filterbank: degenerate triangle filter (right <= left or non-monotonic)");
        }
        const float enorm = 2.0f / (right - left);
        for (size_t k = 0; k < bins; ++k) {
            const float f = bin_hz[k];
            float w = 0.0f;
            if (f > left && f < center) w = (f - left) / (center - left);
            else if (f >= center && f < right) w = (right - f) / (right - center);
            fb[m][k] = w * enorm;
        }
    }
    return fb;
}

// Log-mel spectrogram [n_mels][num_frames] from power STFT.
inline std::vector<std::vector<float>> log_mel_spectrogram(const std::vector<float>& signal,
                                                         uint32_t sample_rate,
                                                         size_t n_mels = 80,
                                                         size_t n_fft = 1024,
                                                         size_t hop_length = 256,
                                                         float fmin = 0.0f, float fmax = 0.0f) {
    const auto fb = mel_filterbank(n_mels, n_fft, sample_rate, fmin, fmax);
    const auto spec = stft(signal, n_fft, hop_length, n_fft, true);
    const size_t bins = n_fft / 2 + 1;
    std::vector<std::vector<float>> out(n_mels, std::vector<float>(spec.size(), 0.0f));
    for (size_t m = 0; m < n_mels; ++m) {
        for (size_t t = 0; t < spec.size(); ++t) {
            double power = 0.0;
            for (size_t k = 0; k < bins; ++k) {
                const auto& c = spec[t][k];
                power += static_cast<double>(c.real() * c.real() + c.imag() * c.imag()) * fb[m][k];
            }
            out[m][t] = std::log(static_cast<float>(power) + 1e-10f);
        }
    }
    return out;
}

} // namespace arcane::voice::simd
