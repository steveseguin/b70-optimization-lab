// arcane/tests/test_lfm_xmx_lossless_794_cpu.cpp
// Wave DP (#794): Exact FP64-vs-FP16/BF16 XMX (1P vs 2P scaled-residual FTZ-safe vs 2P BF16 vs 3P BF16)
// precision & M=1..8 verify-invariance CPU golden oracle covering LFM2 / LFM2.5 / LFM3 dense/hybrid
// non-MoE projections across Q4_K, Q8_0, Q6_K, and F16 weight formats, plus #794 Lossless/verify/hc_key policy.
//
// Builds cleanly with zero warnings under BOTH:
//   - Win11 MSVC: cl /std:c++20 /O2 /EHsc /W4 /WX ...
//   - WSL/Linux GCC & Clang: g++/clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined ...

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 (FP16) & bfloat16 (BF16) conversions + FTZ simulator
// ---------------------------------------------------------------------------

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    const uint32_t u = f32_to_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_f16(float f, bool flush_subnormals = false) noexcept {
    const uint32_t bits = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        uint16_t nan_p = static_cast<uint16_t>(frac >> 13);
        if (nan_p == 0u) nan_p = 1u;
        return static_cast<uint16_t>(sign | 0x7E00u | nan_p);
    }
    int32_t h_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (flush_subnormals || h_exp < -10) return sign;
        const uint32_t mant = frac | 0x800000u;
        const int shift = 14 - h_exp;
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        const uint32_t up = (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + up));
    }
    uint32_t half_frac = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_frac & 1u) != 0u)) {
        ++half_frac;
        if (half_frac == 0x400u) {
            half_frac = 0u;
            ++h_exp;
            if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | half_frac);
}

inline float f16_to_f32(uint16_t h, bool flush_subnormals = false) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (frac == 0u || flush_subnormals) return bits_to_f32(sign);
        uint32_t m = frac;
        int32_t e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        return bits_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (frac == 0u) return bits_to_f32(sign | 0x7F800000u);
        return bits_to_f32(sign | 0x7FC00000u | (frac << 13));
    }
    return bits_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

// ---------------------------------------------------------------------------
// Activation Splitting Modes: 1P FP16, 2P Unscaled FP16, 2P Scaled-Residual FTZ-Safe,
//                             2P BF16 (bf16_split2), 3P BF16 (bf16_split3)
// ---------------------------------------------------------------------------

inline constexpr float kFp16Max = 65504.0f;
inline constexpr float kFp16ResidScale = 2048.0f;      // 2^11: lifts FP16 residual out of subnormal FTZ zone!
inline constexpr float kFp16ResidInvScale = 1.0f / kFp16ResidScale;

inline void split_1p_fp16(float x, float& p0, bool ftz = false) noexcept {
    const float xc = std::clamp(x, -kFp16Max, kFp16Max);
    p0 = f16_to_f32(f32_to_f16(xc, ftz), ftz);
}

inline void split_2p_fp16_unscaled(float x, float& p0, float& p1, bool ftz = false) noexcept {
    const float xc = std::clamp(x, -kFp16Max, kFp16Max);
    p0 = f16_to_f32(f32_to_f16(xc, ftz), ftz);
    p1 = f16_to_f32(f32_to_f16(xc - p0, ftz), ftz);
}

inline void split_2p_fp16_ftz_safe(float x, float& p0, float& p1_scaled, bool ftz = false) noexcept {
    const float xc = std::clamp(x, -kFp16Max, kFp16Max);
    p0 = f16_to_f32(f32_to_f16(xc, ftz), ftz);
    const float r = std::clamp((xc - p0) * kFp16ResidScale, -kFp16Max, kFp16Max);
    p1_scaled = f16_to_f32(f32_to_f16(r, ftz), ftz);
}

inline void split_2p_bf16(float x, float& b0, float& b1) noexcept {
    b0 = bf16_to_f32(f32_to_bf16(x));
    b1 = bf16_to_f32(f32_to_bf16(x - b0));
}

inline constexpr float kBf16SafeMax = 3.38953139e38f;   // 0x7F7F0000: max finite BF16 (above 0x7F7F8000 RNE -> +Inf)
inline constexpr float kBf16SafeMinNormal = 7.70371978e-34f;  // 2^-110: safe normal floor for 3P BF16 exact split

inline bool is_3p_bf16_safe(float x) noexcept {
    if (!std::isfinite(x)) return false;
    const float ax = std::fabs(x);
    return ax == 0.0f || (ax >= kBf16SafeMinNormal && ax <= kBf16SafeMax);
}

inline void split_3p_bf16(float x, float& b0, float& b1, float& b2) noexcept {
    if (!is_3p_bf16_safe(x)) {
        // Explicit finite-extreme / subnormal / non-finite fallback: avoid Inf - Inf = NaN!
        b0 = x;
        b1 = 0.0f;
        b2 = 0.0f;
        return;
    }
    b0 = bf16_to_f32(f32_to_bf16(x));
    const float r1 = x - b0;
    b1 = bf16_to_f32(f32_to_bf16(r1));
    b2 = bf16_to_f32(f32_to_bf16(r1 - b1));
}

struct Rng {
    uint64_t s = 0x7941f23b98765431ULL;
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
    }
};

// ---------------------------------------------------------------------------
// Exact GGML Block Quantizers / Dequantizers for F16, Q8_0, Q6_K, Q4_K
// ---------------------------------------------------------------------------

enum class WeightFmt : uint8_t { F16 = 0, Q8_0 = 1, Q6_K = 2, Q4_K = 3 };

struct QuantMatrix {
    WeightFmt fmt = WeightFmt::F16;
    int N = 0;
    int K = 0;
    std::vector<float> deq; // exact decoded FP32 weights [N, K] matching GGML dequantization
    // For Q4_K affine dmin term verification (matching xe2_gemv.hpp HAS_DMIN / SX_T path):
    std::vector<float> q4k_sub_d;    // [N, K/32] effective d*sc
    std::vector<float> q4k_sub_min;  // [N, K/32] effective dmin*m
    std::vector<uint8_t> q4k_qs;     // [N, K] unsigned 4-bit nibbles 0..15
};

QuantMatrix make_quant_matrix(WeightFmt fmt, int N, int K, Rng& rng) {
    QuantMatrix mat{};
    mat.fmt = fmt;
    mat.N = N;
    mat.K = K;
    mat.deq.resize(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);

    if (fmt == WeightFmt::F16) {
        for (float& w : mat.deq) {
            w = f16_to_f32(f32_to_f16(rng.uniform(-0.45f, 0.45f)));
        }
        return mat;
    }

    if (fmt == WeightFmt::Q8_0) {
        // 32-element block: FP16 scale d + int8 q in [-127, 127]
        for (int n = 0; n < N; ++n) {
            for (int k0 = 0; k0 < K; k0 += 32) {
                const float d = f16_to_f32(f32_to_f16(rng.uniform(0.002f, 0.012f)));
                for (int i = 0; i < 32; ++i) {
                    const int q = static_cast<int>(rng.next_u64() % 255u) - 127;
                    mat.deq[static_cast<size_t>(n) * K + k0 + i] = d * static_cast<float>(q);
                }
            }
        }
        return mat;
    }

    if (fmt == WeightFmt::Q6_K) {
        // 256-element super-block: FP16 d, 16 x int8 sub-scales (16 elems each), signed 6-bit q in [-32, 31]
        for (int n = 0; n < N; ++n) {
            for (int k0 = 0; k0 < K; k0 += 256) {
                const float d = f16_to_f32(f32_to_f16(rng.uniform(0.0004f, 0.0020f)));
                for (int sb = 0; sb < 16; ++sb) {
                    const int sc = static_cast<int>(rng.next_u64() % 63u) - 31;
                    const float eff_d = d * static_cast<float>(sc == 0 ? 1 : sc);
                    for (int i = 0; i < 16; ++i) {
                        const int q = static_cast<int>(rng.next_u64() % 64u) - 32;
                        mat.deq[static_cast<size_t>(n) * K + k0 + sb * 16 + i] = eff_d * static_cast<float>(q);
                    }
                }
            }
        }
        return mat;
    }

    // WeightFmt::Q4_K: 256-element super-block, 8 x 32-element sub-blocks, affine w = d*sc*q - dmin*m
    mat.q4k_sub_d.resize(static_cast<size_t>(N) * static_cast<size_t>(K / 32), 0.0f);
    mat.q4k_sub_min.resize(static_cast<size_t>(N) * static_cast<size_t>(K / 32), 0.0f);
    mat.q4k_qs.resize(static_cast<size_t>(N) * static_cast<size_t>(K), 0u);
    for (int n = 0; n < N; ++n) {
        for (int k0 = 0; k0 < K; k0 += 256) {
            const float d = f16_to_f32(f32_to_f16(rng.uniform(0.001f, 0.004f)));
            const float dmin = f16_to_f32(f32_to_f16(rng.uniform(0.001f, 0.004f)));
            for (int sb = 0; sb < 8; ++sb) {
                const int sc = 1 + static_cast<int>(rng.next_u64() % 31u);
                const int mn = 1 + static_cast<int>(rng.next_u64() % 31u);
                const float eff_d = d * static_cast<float>(sc);
                const float eff_m = dmin * static_cast<float>(mn);
                const size_t sb_idx = static_cast<size_t>(n) * (K / 32) + (k0 / 32) + sb;
                mat.q4k_sub_d[sb_idx] = eff_d;
                mat.q4k_sub_min[sb_idx] = eff_m;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t q = static_cast<uint8_t>(rng.next_u64() & 15u);
                    const size_t idx = static_cast<size_t>(n) * K + k0 + sb * 32 + i;
                    mat.q4k_qs[idx] = q;
                    mat.deq[idx] = eff_d * static_cast<float>(q) - eff_m;
                }
            }
        }
    }
    return mat;
}

// ---------------------------------------------------------------------------
// Reference FP64 GEMM vs Serial FP32 GEMV vs XMX 1P / 2P-FTZ / 2P-BF16 / 3P-BF16
// ---------------------------------------------------------------------------

enum class GemmMode : uint8_t {
    SerialFp32 = 0,
    Xmx1pFp16 = 1,
    Xmx2pFp16Unscaled = 2,
    Xmx2pFp16FtzSafe = 3,
    Xmx2pBf16 = 4,
    Xmx3pBf16 = 5,
};

void gemm_fp64_ref(const QuantMatrix& W, const float* X, double* Y, int M) {
    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * W.K;
        double* ym = Y + static_cast<size_t>(m) * W.N;
        for (int n = 0; n < W.N; ++n) {
            const float* wn = W.deq.data() + static_cast<size_t>(n) * W.K;
            double acc = 0.0;
            for (int k = 0; k < W.K; ++k) acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            ym[n] = acc;
        }
    }
}

void gemm_model(const QuantMatrix& W, const float* X, float* Y, int M, GemmMode mode, bool ftz = false) {
    // Row-independent inner K-loop (identical across M=1 and M=2..8 when verify invariance holds!)
    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * W.K;
        float* ym = Y + static_cast<size_t>(m) * W.N;

        // Precompute SX_T[b] = sum_{i=0..31} X[m, b*32 + i] for Q4_K dmin subtraction (mirrors xe2_gemv.hpp:2786)
        std::vector<float> sx;
        if (W.fmt == WeightFmt::Q4_K && mode != GemmMode::SerialFp32) {
            sx.resize(static_cast<size_t>(W.K / 32), 0.0f);
            for (int b = 0; b < W.K / 32; ++b) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += xm[b * 32 + i];
                sx[static_cast<size_t>(b)] = s;
            }
        }

        for (int n = 0; n < W.N; ++n) {
            if (mode == GemmMode::SerialFp32) {
                const float* wn = W.deq.data() + static_cast<size_t>(n) * W.K;
                float acc = 0.0f;
                for (int k = 0; k < W.K; ++k) acc += xm[k] * wn[k];
                ym[n] = acc;
                continue;
            }

            // DPAS K-tile (16 elements per systolic step, FP32 accumulation)
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
            float dmin_corr = 0.0f;
            for (int b = 0; b < W.K / 32; ++b) {
                if (W.fmt == WeightFmt::Q4_K) {
                    dmin_corr += W.q4k_sub_min[static_cast<size_t>(n) * (W.K / 32) + b] * sx[static_cast<size_t>(b)];
                }
                for (int i = 0; i < 32; ++i) {
                    const int k = b * 32 + i;
                    const float xk = xm[k];
                    const float wk_eff = (W.fmt == WeightFmt::Q4_K)
                                             ? (W.q4k_sub_d[static_cast<size_t>(n) * (W.K / 32) + b] *
                                                static_cast<float>(W.q4k_qs[static_cast<size_t>(n) * W.K + k]))
                                             : W.deq[static_cast<size_t>(n) * W.K + k];
                    if (mode == GemmMode::Xmx1pFp16) {
                        float p0 = 0.0f;
                        split_1p_fp16(xk, p0, ftz);
                        acc0 += p0 * wk_eff;
                    } else if (mode == GemmMode::Xmx2pFp16Unscaled) {
                        float p0 = 0.0f, p1 = 0.0f;
                        split_2p_fp16_unscaled(xk, p0, p1, ftz);
                        acc0 += p0 * wk_eff;
                        acc1 += p1 * wk_eff;
                    } else if (mode == GemmMode::Xmx2pFp16FtzSafe) {
                        float p0 = 0.0f, p1s = 0.0f;
                        split_2p_fp16_ftz_safe(xk, p0, p1s, ftz);
                        acc0 += p0 * wk_eff;
                        acc1 += p1s * wk_eff;
                    } else if (mode == GemmMode::Xmx2pBf16) {
                        float b0 = 0.0f, b1 = 0.0f;
                        split_2p_bf16(xk, b0, b1);
                        acc0 += b0 * wk_eff;
                        acc1 += b1 * wk_eff;
                    } else {
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
                        split_3p_bf16(xk, b0, b1, b2);
                        acc0 += b0 * wk_eff;
                        acc1 += b1 * wk_eff;
                        acc2 += b2 * wk_eff;
                    }
                }
            }
            float res = acc0;
            if (mode == GemmMode::Xmx2pFp16FtzSafe) res = acc0 + acc1 * kFp16ResidInvScale;
            else if (mode == GemmMode::Xmx2pFp16Unscaled || mode == GemmMode::Xmx2pBf16) res = acc0 + acc1;
            else if (mode == GemmMode::Xmx3pBf16) res = acc0 + acc1 + acc2;
            if (W.fmt == WeightFmt::Q4_K) res -= dmin_corr;
            ym[n] = res;
        }
    }
}

double rel_l2_err(const float* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// ---------------------------------------------------------------------------
// Test 1: FTZ-safe 2P scaled-residual vs unscaled 2P FP16 in subnormal regime
// ---------------------------------------------------------------------------
void test_scaled_residual_ftz_safety() {
    Rng rng;
    // Small LLM activations in [2e-3, 8e-3] (~2^-9..2^-7): FP16 primary part p0 is well inside
    // normal range, while residual (x - p0) is <= 2^-18 < 2^-14 -> 100% SUBNORMAL in FP16 and
    // FLUSHED TO ZERO under FTZ! Multiplying residual by 2^11 (2048) lifts it into normal FP16
    // range while remaining provably overflow-free across the entire FP16 domain (|r*2^11| <= |x|).
    double err_1p_sq = 0.0;
    double err_unscaled_sq = 0.0;
    double err_ftz_safe_sq = 0.0;
    double ref_sq = 0.0;

    for (int i = 0; i < 4096; ++i) {
        const float x = rng.uniform(2.0e-3f, 8.0e-3f) * ((i & 1) ? -1.0f : 1.0f);
        float p0_1 = 0.0f;
        split_1p_fp16(x, p0_1, /*ftz=*/true);

        float p0_u = 0.0f, p1_u = 0.0f;
        split_2p_fp16_unscaled(x, p0_u, p1_u, /*ftz=*/true);
        const double recon_u = static_cast<double>(p0_u) + static_cast<double>(p1_u);

        float p0_s = 0.0f, p1_s = 0.0f;
        split_2p_fp16_ftz_safe(x, p0_s, p1_s, /*ftz=*/true);
        const double recon_s = static_cast<double>(p0_s) + static_cast<double>(p1_s) * static_cast<double>(kFp16ResidInvScale);

        const double dx = static_cast<double>(x);
        ref_sq += dx * dx;
        err_1p_sq += (static_cast<double>(p0_1) - dx) * (static_cast<double>(p0_1) - dx);
        err_unscaled_sq += (recon_u - dx) * (recon_u - dx);
        err_ftz_safe_sq += (recon_s - dx) * (recon_s - dx);
    }

    const double rel_1p = std::sqrt(err_1p_sq / ref_sq);
    const double rel_unscaled = std::sqrt(err_unscaled_sq / ref_sq);
    const double rel_ftz_safe = std::sqrt(err_ftz_safe_sq / ref_sq);

    // Under FTZ, unscaled 2P collapses identically to 1P accuracy (~2.4e-4), while scaled-residual
    // FTZ-safe reaches <1e-6 (>250x better!)
    CHECK(rel_unscaled > 1.0e-4);
    CHECK(std::fabs(rel_unscaled - rel_1p) < 1.0e-6);
    CHECK(rel_ftz_safe < 1.0e-6);
    CHECK(rel_ftz_safe * 250.0 < rel_unscaled);

    // Verify 2^11 scaled-residual is overflow-free near FP16 max (|x| <= 65504)
    {
        const float x_big = 60000.125f;
        float p0_b = 0.0f, p1_b = 0.0f;
        split_2p_fp16_ftz_safe(x_big, p0_b, p1_b, /*ftz=*/true);
        const double recon_b = static_cast<double>(p0_b) + static_cast<double>(p1_b) * static_cast<double>(kFp16ResidInvScale);
        CHECK(std::isfinite(p1_b));
        CHECK(std::fabs(recon_b - static_cast<double>(x_big)) <= 1.0e-6 * static_cast<double>(x_big));
    }

    // #794 auditor boundary grid: verify exact residual FTZ floor (|r| < 2^-25 STILL FTZ-flushes!)
    // Exact counterexample: x = 2^-14 + 2^-26 -> h0 = 2^-14, r = 2^-26, r*2048 = 2^-15 < 2^-14 -> FTZ flushed!
    {
        const float x_edge = std::ldexp(1.0f, -14) + std::ldexp(1.0f, -26);
        float p0_e = 0.0f, p1_e = 0.0f;
        split_2p_fp16_ftz_safe(x_edge, p0_e, p1_e, /*ftz=*/true);
        CHECK(p0_e == std::ldexp(1.0f, -14));
        CHECK(p1_e == 0.0f); // r * 2048 = 2^-15 is subnormal in FP16 and flushed under FTZ!
        const double rel_edge = std::fabs(static_cast<double>(p0_e) - static_cast<double>(x_edge)) / static_cast<double>(x_edge);
        CHECK(rel_edge > 2.4e-4 && rel_edge < 2.5e-4);
    }

    // Boundary grid spanning primary FTZ (<2^-14), transition [2^-14..2^-3], normal [2^-3..60000], and nonfinite
    {
        const std::array<float, 9> grid = {
            std::ldexp(1.0f, -16),                          // primary FTZ subnormal (<2^-14)
            std::ldexp(1.0f, -14) + std::ldexp(1.0f, -25),  // primary normal, r*2048 == 2^-14 (exact FTZ boundary!)
            std::ldexp(1.0f, -12) * 1.123456f,
            std::ldexp(1.0f, -9) * 1.345678f,
            std::ldexp(1.0f, -6) * 1.654321f,
            std::ldexp(1.0f, -3) * 1.789012f,
            1.2345678f,
            123.45678f,
            60000.125f,
        };
        const double ftz_resid_floor = std::ldexp(1.0, -25);
        for (float xg : grid) {
            float p0_g = 0.0f, p1_g = 0.0f;
            split_2p_fp16_ftz_safe(xg, p0_g, p1_g, /*ftz=*/true);
            const double recon_g = static_cast<double>(p0_g) + static_cast<double>(p1_g) * static_cast<double>(kFp16ResidInvScale);
            const double err_g = std::fabs(recon_g - static_cast<double>(xg));
            if (xg < std::ldexp(1.0f, -14)) {
                // Primary p0 itself flushes to 0 under FTZ; residual = xg is lifted by 2048 into normal FP16!
                CHECK(p0_g == 0.0f);
                CHECK(err_g <= 1.0e-3 * static_cast<double>(xg));
            } else {
                // Exact analytical bound: max(2^-25 FTZ residual floor, 2^-21 * |x| FP16-2P mantissa floor)
                const double bound = std::max(ftz_resid_floor, std::ldexp(1.0, -21) * static_cast<double>(xg)) * 1.05;
                CHECK(err_g <= bound);
            }
        }
        // Nonfinite edge preservation
        float pn0 = 0.0f, pn1 = 0.0f;
        split_2p_fp16_ftz_safe(std::numeric_limits<float>::quiet_NaN(), pn0, pn1, /*ftz=*/true);
        CHECK(std::isnan(pn0));
    }

    // Verify 3P BF16 BIT-EXACT (0-ULP) FP32 reconstruction on normal FP32 range (separate extreme/subnormal)
    for (int i = 0; i < 2048; ++i) {
        const float x = rng.uniform(-50.0f, 50.0f);
        if (std::fabs(x) < std::ldexp(1.0f, -100)) continue;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        split_3p_bf16(x, b0, b1, b2);
        const float recon_f32 = static_cast<float>(static_cast<double>(b0) + static_cast<double>(b1) + static_cast<double>(b2));
        CHECK(f32_to_bits(recon_f32) == f32_to_bits(x));
    }
    // Separate normal wide-exponent & extreme/subnormal checks for 3P BF16
    for (int exp_i : {-100, -40, -14, -3, 0, 10, 40, 100}) {
        const float x = std::ldexp(1.372941f, exp_i);
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        split_3p_bf16(x, b0, b1, b2);
        const float recon_f32 = static_cast<float>(static_cast<double>(b0) + static_cast<double>(b1) + static_cast<double>(b2));
        CHECK(f32_to_bits(recon_f32) == f32_to_bits(x));
    }
    {
        // #794 near-min-normal FTZ boundary: x = 2^-14 + 3*2^-27 -> h0 = 2^-14, r*2048 = 3*2^-16 (subnormal, FTZ->0)
        // rel = 3/8195 ~= 3.66077e-4 (> 2^-12, bounded by ~2^-11).
        const float x_edge = std::ldexp(1.0f, -14) + std::ldexp(3.0f, -27);
        float p0 = 0.0f, p1s = 0.0f;
        split_2p_fp16_ftz_safe(x_edge, p0, p1s, /*ftz=*/true);
        const double recon = static_cast<double>(p0) + static_cast<double>(p1s) * static_cast<double>(kFp16ResidInvScale);
        const double rel = std::fabs(recon - static_cast<double>(x_edge)) / static_cast<double>(x_edge);
        CHECK(p1s == 0.0f);
        CHECK(rel > std::ldexp(1.0, -12) && rel < std::ldexp(1.0, -11));
    }
    {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        split_3p_bf16(0.0f, b0, b1, b2);
        CHECK(b0 == 0.0f && b1 == 0.0f && b2 == 0.0f);
        // Upper finite extreme: FLT_MAX rounds to +Inf in BF16 RNE, so safe guard routes cleanly without NaN!
        const float fmax = std::numeric_limits<float>::max();
        CHECK(!is_3p_bf16_safe(fmax));
        CHECK(std::isinf(bf16_to_f32(f32_to_bf16(fmax))));
        split_3p_bf16(fmax, b0, b1, b2);
        CHECK(b0 == fmax && b1 == 0.0f && b2 == 0.0f && !std::isnan(b1) && !std::isnan(b2));
        // Just inside upper-safe range reconstructs bit-exact 0-ULP!
        CHECK(is_3p_bf16_safe(kBf16SafeMax));
        split_3p_bf16(kBf16SafeMax, b0, b1, b2);
        CHECK(f32_to_bits(static_cast<float>(static_cast<double>(b0) + static_cast<double>(b1) + static_cast<double>(b2))) == f32_to_bits(kBf16SafeMax));
        split_3p_bf16(std::numeric_limits<float>::infinity(), b0, b1, b2);
        CHECK(std::isinf(b0) && b1 == 0.0f && b2 == 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Exact FP64 vs 1P / 2P-FTZ / 2P-BF16 / 3P-BF16 across Q4_K, Q8_0, Q6_K, F16
//         and exact 0-ULP M=1..8 verify invariance
// ---------------------------------------------------------------------------
void test_all_lfm_quant_formats_precision_and_m_invariance() {
    constexpr int N = 64;
    constexpr int K = 512; // multiple of 256 (Q4_K / Q6_K super-block) and 32 (Q8_0)
    Rng rng;

    const std::array<WeightFmt, 4> fmts = {WeightFmt::F16, WeightFmt::Q8_0, WeightFmt::Q6_K, WeightFmt::Q4_K};
    for (const WeightFmt fmt : fmts) {
        const QuantMatrix W = make_quant_matrix(fmt, N, K, rng);
        std::vector<float> X8(static_cast<size_t>(8) * K);
        for (float& v : X8) v = rng.uniform(-1.5f, 1.5f);

        std::vector<double> ref8(static_cast<size_t>(8) * N, 0.0);
        gemm_fp64_ref(W, X8.data(), ref8.data(), 8);

        std::vector<float> y_ser(static_cast<size_t>(8) * N, 0.0f);
        std::vector<float> y_1p(static_cast<size_t>(8) * N, 0.0f);
        std::vector<float> y_2p_ftz(static_cast<size_t>(8) * N, 0.0f);
        std::vector<float> y_2p_bf(static_cast<size_t>(8) * N, 0.0f);
        std::vector<float> y_3p_bf(static_cast<size_t>(8) * N, 0.0f);

        gemm_model(W, X8.data(), y_ser.data(), 8, GemmMode::SerialFp32);
        gemm_model(W, X8.data(), y_1p.data(), 8, GemmMode::Xmx1pFp16, /*ftz=*/true);
        gemm_model(W, X8.data(), y_2p_ftz.data(), 8, GemmMode::Xmx2pFp16FtzSafe, /*ftz=*/true);
        gemm_model(W, X8.data(), y_2p_bf.data(), 8, GemmMode::Xmx2pBf16);
        gemm_model(W, X8.data(), y_3p_bf.data(), 8, GemmMode::Xmx3pBf16);

        const double e_ser = rel_l2_err(y_ser.data(), ref8.data(), ref8.size());
        const double e_1p = rel_l2_err(y_1p.data(), ref8.data(), ref8.size());
        const double e_2p_ftz = rel_l2_err(y_2p_ftz.data(), ref8.data(), ref8.size());
        const double e_2p_bf = rel_l2_err(y_2p_bf.data(), ref8.data(), ref8.size());
        const double e_3p_bf = rel_l2_err(y_3p_bf.data(), ref8.data(), ref8.size());

        // Strict accuracy hierarchy across all 4 LFM formats:
        // 3P_BF16 & 2P_FP16_FTZ (~1e-6) << 2P_BF16 (~1e-5) << 1P_FP16 (~3e-4)
        CHECK(e_ser < 1.0e-5);
        CHECK(e_3p_bf < 1.0e-5);
        CHECK(e_2p_ftz < 1.0e-5);
        CHECK(e_2p_bf < 1.0e-4);
        CHECK(e_1p > e_2p_ftz * 10.0);
        CHECK(e_1p > e_3p_bf * 10.0);

        // Exact 0-ULP M=1..8 verify invariance for BOTH SerialFp32 and row-independent XMX modes!
        std::vector<float> ser_m1_all(static_cast<size_t>(8) * N, 0.0f);
        std::vector<float> ftz_m1_all(static_cast<size_t>(8) * N, 0.0f);
        for (int m = 0; m < 8; ++m) {
            gemm_model(W, X8.data() + static_cast<size_t>(m) * K, ser_m1_all.data() + static_cast<size_t>(m) * N, 1, GemmMode::SerialFp32);
            gemm_model(W, X8.data() + static_cast<size_t>(m) * K, ftz_m1_all.data() + static_cast<size_t>(m) * N, 1, GemmMode::Xmx2pFp16FtzSafe, true);
        }
        for (const int M : {1, 2, 4, 8}) {
            std::vector<float> b_ser(static_cast<size_t>(M) * N, 0.0f);
            std::vector<float> b_ftz(static_cast<size_t>(M) * N, 0.0f);
            gemm_model(W, X8.data(), b_ser.data(), M, GemmMode::SerialFp32);
            gemm_model(W, X8.data(), b_ftz.data(), M, GemmMode::Xmx2pFp16FtzSafe, true);
            CHECK(std::memcmp(b_ser.data(), ser_m1_all.data(), b_ser.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(b_ftz.data(), ftz_m1_all.data(), b_ftz.size() * sizeof(float)) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: Near-tie argmax vulnerability of 1P FP16 vs 2P FTZ-safe & 3P BF16
// ---------------------------------------------------------------------------
void test_near_tie_argmax_1p_fp16_flips_while_2p_ftz_and_3p_preserve_exact() {
    // Construct a 2-row Q8_0 / F16 head where FP64 margin is +2e-4 (clearly token 0),
    // but 1P FP16 rounding flips the sign to token 1 — proving why 1P FP16 is forbidden in Lossless!
    constexpr int K = 256;
    QuantMatrix W{};
    W.fmt = WeightFmt::F16;
    W.N = 2;
    W.K = K;
    W.deq.assign(static_cast<size_t>(2) * K, 0.0f);

    std::vector<float> X(K, 0.0f);
    // x_k = 1.0 + 0.0004f (just below FP16 ULP/2 = 0.00048828 -> rounds DOWN to 1.0f in FP16!)
    // Row 0 weights = +1.0f -> exact sum = 256 * 1.0004 = 256.1024; 1P FP16 sees 256.0!
    // Row 1 weights = +1.0f except 1 lane = +1.0625f -> exact sum = 256.0625 * 1.0004 = 256.1649?
    // Make Row 0 win in FP64/FP32 and lose in 1P FP16:
    //   X[k] = 1.0004f (rounds to 1.0f in FP16, error = -0.0004f per element -> -0.1024 total!)
    //   W[0, k] = +1.0f -> FP64 dot = 256.1024, 1P FP16 dot = 256.0000
    //   W[1, 0] = +256.05f (exact in FP16 = 256.0? use 128 lanes of +1.0 + 128 lanes of +1.0009765625)
    // Better: use exact FP16 weights!
    //   Row 0: 256 lanes of +1.0f, with X[k] = 1.0004f -> FP64 = 256.1024, 1P FP16 = 256.0
    //   Row 1: 255 lanes of +1.0f + 1 lane of +1.0625f, with X[255] = 1.0f (exact in FP16!)
    //   Wait: X is shared across rows 0 and 1! So give Row 0 positive weight on X[0..254] (1.0004f)
    //   and Row 1 positive weight on X[255] (1.0f exact in FP16):
    //   X[0..254] = 1.0004f (FP16 -> 1.0f); X[255] = 1.0f (FP16 -> 1.0f).
    //   W[0, 0..254] = +1.0f, W[0, 255] = 0.0f  -> FP64 = 255.1020, 1P FP16 = 255.0000
    //   W[1, 0..254] = 0.0f,  W[1, 255] = 255.05 -> use exact FP16 255.0 + 0.0625? Wait 255.0625 isn't FP16 (ULP at 255 is 0.125).
    //   Use W[1, 0..253] = 0, W[1, 254] = 0, W[1, 255] = 255.0f + 0.05 -> split across 256 lanes:
    //   X[0..127] = 1.0004f (FP16 -> 1.0f), X[128..255] = 1.0f (exact FP16).
    //   W[0, 0..127] = +1.0f, W[0, 128..255] = 0.0f      -> FP64 = 128.0512, 1P FP16 = 128.0000
    //   W[1, 0..127] = 0.0f,  W[1, 128..254] = +1.0f, W[1, 255] = 1.03125f (exact FP16!) -> FP64 = 128.03125, 1P FP16 = 128.03125!
    for (int k = 0; k < 128; ++k) {
        X[static_cast<size_t>(k)] = 1.0004f;
        W.deq[static_cast<size_t>(0) * K + k] = 1.0f;
    }
    for (int k = 128; k < 256; ++k) {
        X[static_cast<size_t>(k)] = 1.0f;
        W.deq[static_cast<size_t>(1) * K + k] = (k == 255) ? 1.03125f : 1.0f;
    }

    double ref[2]{};
    float y_1p[2]{}, y_2p_ftz[2]{}, y_3p_bf[2]{}, y_ser[2]{};
    gemm_fp64_ref(W, X.data(), ref, 1);
    gemm_model(W, X.data(), y_ser, 1, GemmMode::SerialFp32);
    gemm_model(W, X.data(), y_1p, 1, GemmMode::Xmx1pFp16, /*ftz=*/true);
    gemm_model(W, X.data(), y_2p_ftz, 1, GemmMode::Xmx2pFp16FtzSafe, /*ftz=*/true);
    gemm_model(W, X.data(), y_3p_bf, 1, GemmMode::Xmx3pBf16);

    const int arg_ref = (ref[0] > ref[1]) ? 0 : 1;
    const int arg_ser = (y_ser[0] > y_ser[1]) ? 0 : 1;
    const int arg_1p = (y_1p[0] > y_1p[1]) ? 0 : 1;
    const int arg_2p_ftz = (y_2p_ftz[0] > y_2p_ftz[1]) ? 0 : 1;
    const int arg_3p_bf = (y_3p_bf[0] > y_3p_bf[1]) ? 0 : 1;

    CHECK(arg_ref == 0);
    CHECK(arg_ser == 0);
    CHECK(arg_2p_ftz == 0);
    CHECK(arg_3p_bf == 0);
    CHECK(arg_1p == 1); // 1P FP16 flips argmax on exact FP16 weights!
}

// ---------------------------------------------------------------------------
// Test 4: #794 Lossless / Verify / Balanced Gating & hc_key() Isolation Contract
// ---------------------------------------------------------------------------
enum class QualityMode : uint8_t { Lossless = 0, Balanced = 1 };

struct Lfm794DispatchDecision {
    bool use_xmx = false;
    int xmx_parts = 0;       // 0 = serial GEMV, 1 = 1P FP16, 2 = 2P, 3 = 3P
    bool allow_1p_fp16 = false;
    int effective_md = 0;
};

Lfm794DispatchDecision decide_lfm_nonmoe_dispatch(
    QualityMode mode,
    bool verifying,
    bool outer_verify,
    bool xmx_prefill_env,
    int M,
    int N,
    bool is_iq3s_or_iq4xs) noexcept {
    Lfm794DispatchDecision d{};
    const bool strict_verify = verifying || outer_verify || (M == 1);
    d.effective_md = strict_verify ? 1 : M;
    // Target #794 contract:
    //   - Never allow 1P FP16 in Lossless OR verify (closes IQ3_S/IQ4_XS M>=64 Lossless leak!)
    //   - Verify (M=1..8) stays on Md=1 serial-equivalent GEMV in BOTH Lossless & Balanced!
    //   - Lossless prefill (non-verify) blocks lossy 1P/2P XMX unless explicitly exact/qualified.
    d.allow_1p_fp16 = (mode != QualityMode::Lossless) && !strict_verify;
    if (!xmx_prefill_env || strict_verify || d.effective_md < 8 || N < 16) {
        d.use_xmx = false;
        d.xmx_parts = 0;
        return d;
    }
    if (mode == QualityMode::Lossless) {
        // Strict Lossless contract: block 1P/2P non-MoE XMX (stay exact serial/3P)
        d.use_xmx = false;
        d.xmx_parts = 0;
        return d;
    }
    if (is_iq3s_or_iq4xs) {
        if (d.effective_md >= 64 && d.allow_1p_fp16) {
            d.use_xmx = true;
            d.xmx_parts = 1;
        }
        return d;
    }
    d.use_xmx = true;
    d.xmx_parts = 2;
    return d;
}

struct LfmHcKey {
    QualityMode mode = QualityMode::Lossless;
    bool q8_kv = false;
    bool xmx_prefill_override = false;
    bool operator==(const LfmHcKey& o) const noexcept = default;
};

void test_794_dispatch_contract_and_hc_key_isolation() {
    // 1. Lossless prefill across M=1,8,32,33,64,102 NEVER permits 1P FP16 (even for IQ3_S/IQ4_XS!)
    for (const int M : {1, 8, 32, 33, 64, 102}) {
        const auto d_q8 = decide_lfm_nonmoe_dispatch(QualityMode::Lossless, false, false, true, M, 2048, false);
        const auto d_iq = decide_lfm_nonmoe_dispatch(QualityMode::Lossless, false, false, true, M, 2048, true);
        CHECK(!d_q8.allow_1p_fp16);
        CHECK(!d_q8.use_xmx);
        CHECK(!d_iq.allow_1p_fp16);
        CHECK(!d_iq.use_xmx);
    }

    // 2. Speculative verify M=1..8 uses Md=1 serial GEMV in BOTH Lossless AND Balanced (closes M=8 asymmetry!)
    for (const QualityMode qm : {QualityMode::Lossless, QualityMode::Balanced}) {
        for (const int M : {1, 2, 4, 7, 8}) {
            const auto dv = decide_lfm_nonmoe_dispatch(qm, /*verifying=*/true, false, true, M, 2048, false);
            CHECK(dv.effective_md == 1);
            CHECK(!dv.use_xmx);
            CHECK(!dv.allow_1p_fp16);
        }
    }

    // 3. Balanced non-verify prefill retains fast XMX when B70_XMX_PREFILL=1 and rolls back when =0
    const auto bal_m33_on = decide_lfm_nonmoe_dispatch(QualityMode::Balanced, false, false, true, 33, 2048, false);
    const auto bal_m33_off = decide_lfm_nonmoe_dispatch(QualityMode::Balanced, false, false, false, 33, 2048, false);
    const auto bal_iq_m64 = decide_lfm_nonmoe_dispatch(QualityMode::Balanced, false, false, true, 64, 2048, true);
    CHECK(bal_m33_on.use_xmx && bal_m33_on.xmx_parts == 2);
    CHECK(!bal_m33_off.use_xmx && bal_m33_off.xmx_parts == 0);
    CHECK(bal_iq_m64.use_xmx && bal_iq_m64.xmx_parts == 1);

    // 4. hc_key() isolates Lossless, Balanced, and any explicit XMX override
    const LfmHcKey k_ll{QualityMode::Lossless, false, false};
    const LfmHcKey k_ll_ov{QualityMode::Lossless, false, true};
    const LfmHcKey k_bal{QualityMode::Balanced, false, false};
    const LfmHcKey k_ll_q8{QualityMode::Lossless, true, false};
    CHECK(!(k_ll == k_bal));
    CHECK(!(k_ll == k_ll_ov));
    CHECK(!(k_ll == k_ll_q8));
    CHECK(k_ll == LfmHcKey(QualityMode::Lossless, false, false));
}

} // namespace

int main() {
    test_scaled_residual_ftz_safety();
    test_all_lfm_quant_formats_precision_and_m_invariance();
    test_near_tie_argmax_1p_fp16_flips_while_2p_ftz_and_3p_preserve_exact();
    test_794_dispatch_contract_and_hc_key_isolation();

    std::printf("test_lfm_xmx_lossless_794_cpu: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
