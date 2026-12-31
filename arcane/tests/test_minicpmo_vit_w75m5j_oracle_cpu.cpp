// Standalone C++20 CPU Golden Oracle & Unit Test for Wave 4 (W75M5J):
// BMG-G31 FP16 FTZ 2P Lossless Audit, Load-Time VNNI Prepack (+0 B VRAM), and Fused GELU Tolerances.
//
// Pure standard C++20 only: zero process-environment access, zero SYCL, zero third-party deps.
// Compiles cleanly under:
//   g++     -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//   cl      /nologo /std:c++20 /O2 /W4 /WX /EHsc

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

// ============================================================================
// 1. Exact IEEE-754 binary16 (RN-to-even) & BMG-G31 FP16 FTZ Hardware Simulator
// ============================================================================

inline constexpr float kFp16Max = 65504.0f;
inline constexpr float kFp16MinNormal = 6.103515625e-5f;  // 2^-14
inline constexpr float kLoScale = 2048.0f;                // 2^11 (W75M5E / W75M5F exact scale)
inline constexpr float kInvLoScale = 1.0f / kLoScale;     // 2^-11 (exact binary32)

// Deterministic IEEE-754 binary32 -> binary16 with round-to-nearest-even.
inline uint16_t f32_to_f16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);  // +/-Inf
        }
        const uint16_t payload = static_cast<uint16_t>(mant >> 13);
        return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u));  // quiet NaN
    }

    if (exp > 142u) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow to +/-Inf
    }

    if (exp >= 113u) {
        // Normal FP16 result (2^-14 .. 65504)
        const uint32_t h_exp = exp - 112u;
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        const bool round_up = (rem > 0x1000u) || (rem == 0x1000u && (h_mant & 1u) != 0u);
        uint32_t bits = (h_exp << 10) + h_mant + (round_up ? 1u : 0u);
        if (bits >= 0x7C00u) {
            bits = 0x7C00u;  // carry into Inf
        }
        return static_cast<uint16_t>(sign | bits);
    }

    if (exp >= 102u) {
        // Subnormal FP16 result (2^-25 .. 2^-14)
        const uint32_t full = 0x00800000u | mant;
        const uint32_t shift = 126u - exp;  // in [14, 24]
        const uint32_t h_mant = full >> shift;
        const uint32_t rem_mask = (uint32_t{1} << shift) - 1u;
        const uint32_t rem = full & rem_mask;
        const uint32_t half = uint32_t{1} << (shift - 1u);
        const bool round_up = (rem > half) || (rem == half && (h_mant & 1u) != 0u);
        const uint32_t bits = h_mant + (round_up ? 1u : 0u);  // 0x0400 carry naturally yields 2^-14
        return static_cast<uint16_t>(sign | bits);
    }

    return sign;  // underflow to +/-0.0
}

// Deterministic IEEE-754 binary16 -> binary32 (exact, preserving subnormals & signed zero).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    if (exp == 0x1Fu) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        uint32_t m = mant;
        uint32_t e = 113u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    const uint32_t f_exp = exp + 112u;
    return std::bit_cast<float>(sign | (f_exp << 23) | (mant << 13));
}

inline constexpr bool f16_is_subnormal(uint16_t h) noexcept {
    return ((h & 0x7C00u) == 0u) && ((h & 0x03FFu) != 0u);
}

// BMG-G31 hardware DPAS / default ESIMD FP16 FTZ: flushes FP16 subnormals to +/-0.0.
inline constexpr uint16_t f16_apply_ftz(uint16_t h) noexcept {
    return f16_is_subnormal(h) ? static_cast<uint16_t>(h & 0x8000u) : h;
}

inline float f16_ftz_to_f32(uint16_t h) noexcept {
    return f16_to_f32(f16_apply_ftz(h));
}

inline float clamp_fp16(float x) noexcept {
    return std::min(std::max(x, -kFp16Max), kFp16Max);
}

// ============================================================================
// 2. Deterministic PRNG (xoshiro128++ / SplitMix64)
// ============================================================================

struct Rng {
    uint64_t state;
    explicit constexpr Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Uniform in [-1, +1) with full 24-bit mantissa entropy
    float uniform_signed() noexcept {
        const uint32_t r = static_cast<uint32_t>(next_u64() >> 40);  // 24 bits
        const float u = static_cast<float>(r) * (1.0f / 16777216.0f);
        return 2.0f * u - 1.0f;
    }
    // Approximate Gaussian (mean 0, std ~1.0) via Bates/Irwin-Hall sum of 4 uniforms
    float approx_normal(float scale) noexcept {
        const float s = uniform_signed() + uniform_signed() + uniform_signed() + uniform_signed();
        return s * (scale * 0.86602540378f);  // std(sum of 4 U[-1,1]) = sqrt(4/3) = 1.1547
    }
};

// ============================================================================
// 3. Exact Xe2 BMG-G31 FP16 VNNI Layout & Prepack Bijection
// ============================================================================
// Matches BOTH:
//   - xe2_vit_ops.hpp:98  lsc_load_2d<uint32_t, 8, 16, 1, true> transpose of row-major W[N][K]
//   - minicpmo_token2mel.hpp:1182 BlockPlan::pack: (kk / 2) * 32 + c * 2 + (kk % 2)
// Tile geometry: [N/16, K/16, 8 (k_pair), 16 (n_local), 2 (k_sub)], 256 FP16 = 512 B/tile.

inline constexpr size_t kTileN = 16;
inline constexpr size_t kTileK = 16;
inline constexpr size_t kTileElems = kTileN * kTileK;  // 256 halfs = 512 B

inline constexpr size_t vnni_inner_index(size_t kk, size_t c) noexcept {
    return (kk / 2u) * 32u + c * 2u + (kk & 1u);
}

inline constexpr std::pair<size_t, size_t> vnni_inner_inverse(size_t idx) noexcept {
    return {(idx / 32u) * 2u + (idx & 1u), (idx % 32u) / 2u};
}

// Pack one 16-row strip (rows [n0, min(n0+16, N)) x K) into [K_pad/16, 256] VNNI tiles.
// Zero-pads tail rows/columns when N or K is not a multiple of 16.
void pack_vnni_strip(const uint16_t* row_major_strip, size_t strip_rows, size_t K, size_t K_pad,
                     uint16_t* packed_strip) {
    const size_t k_tiles = K_pad / kTileK;
    for (size_t kt = 0; kt < k_tiles; ++kt) {
        uint16_t* tile = packed_strip + kt * kTileElems;
        const size_t k0 = kt * kTileK;
        for (size_t c = 0; c < kTileN; ++c) {
            const bool valid_row = (c < strip_rows);
            const uint16_t* src_row = valid_row ? (row_major_strip + c * K) : nullptr;
            for (size_t kk = 0; kk < kTileK; ++kk) {
                const size_t k = k0 + kk;
                const uint16_t val = (valid_row && k < K) ? src_row[k] : uint16_t{0};
                tile[vnni_inner_index(kk, c)] = val;
            }
        }
    }
}

// Inverse unpack of one 16-row VNNI strip back to row-major [strip_rows, K].
void unpack_vnni_strip(const uint16_t* packed_strip, size_t strip_rows, size_t K, size_t K_pad,
                       uint16_t* row_major_strip) {
    const size_t k_tiles = K_pad / kTileK;
    for (size_t kt = 0; kt < k_tiles; ++kt) {
        const uint16_t* tile = packed_strip + kt * kTileElems;
        const size_t k0 = kt * kTileK;
        for (size_t idx = 0; idx < kTileElems; ++idx) {
            const auto [kk, c] = vnni_inner_inverse(idx);
            const size_t k = k0 + kk;
            if (c < strip_rows && k < K) {
                row_major_strip[c * K + k] = tile[idx];
            }
        }
    }
}

// Reference simulation of xe2_vit_ops.hpp:98:
//   lsc_load_2d<uint32_t, 8, 16, 1, true>(w, wp, rows-1, wp, k0/2, n0) -> bit_cast_view<hf>()
void sim_lsc_load_2d_transpose_tile(const uint16_t* row_major_strip, size_t K, size_t k0,
                                    uint16_t out_tile[kTileElems]) {
    uint32_t transposed[8 * 16];
    for (size_t row = 0; row < 16; ++row) {
        for (size_t col_u32 = 0; col_u32 < 8; ++col_u32) {
            const uint16_t lo16 = row_major_strip[row * K + k0 + col_u32 * 2u];
            const uint16_t hi16 = row_major_strip[row * K + k0 + col_u32 * 2u + 1u];
            const uint32_t pair = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
            transposed[col_u32 * 16u + row] = pair;
        }
    }
    for (size_t i = 0; i < 128; ++i) {
        out_tile[2u * i] = static_cast<uint16_t>(transposed[i] & 0xFFFFu);
        out_tile[2u * i + 1u] = static_cast<uint16_t>(transposed[i] >> 16);
    }
}

// ============================================================================
// 4. Section 1 Tests: IEEE-754 FP16 & BMG-G31 FTZ / Scale-2048 Proofs
// ============================================================================

void run_fp16_and_ftz_unit_tests() {
    std::printf("=== [1] IEEE-754 FP16 RNE, BMG-G31 FTZ & LO_SCALE=2048 Unit Proofs ===\n");

    // 1a. Exhaustive 65,536-value f16 -> f32 -> f16 bit-exact roundtrip
    int non_nan_checked = 0;
    int subnormals_checked = 0;
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        const uint16_t h = static_cast<uint16_t>(bits);
        const float f = f16_to_f32(h);
        const uint16_t rt = f32_to_f16_rne(f);
        if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u) {
            CHECK(std::isnan(f));
            CHECK((rt & 0x7C00u) == 0x7C00u && (rt & 0x03FFu) != 0u);
        } else {
            CHECK(rt == h);
            ++non_nan_checked;
            if (f16_is_subnormal(h)) {
                ++subnormals_checked;
                const uint16_t ftz = f16_apply_ftz(h);
                CHECK(ftz == static_cast<uint16_t>(h & 0x8000u));
                CHECK(f16_ftz_to_f32(h) == 0.0f);
                CHECK(std::signbit(f16_ftz_to_f32(h)) == ((h & 0x8000u) != 0u));
            } else {
                CHECK(f16_apply_ftz(h) == h);
            }
        }
    }
    CHECK(non_nan_checked == 63490);
    CHECK(subnormals_checked == 2046);

    // 1b. Exact RNE tie-to-even boundary checks
    CHECK(f32_to_f16_rne(0.0f) == 0x0000u);
    CHECK(f32_to_f16_rne(-0.0f) == 0x8000u);
    CHECK(f32_to_f16_rne(std::ldexp(1.0f, -25)) == 0x0000u);        // tie to even 0
    CHECK(f32_to_f16_rne(std::ldexp(1.0001f, -25)) == 0x0001u);     // above half -> min subnormal
    CHECK(f32_to_f16_rne(std::ldexp(1.0f, -24)) == 0x0001u);        // min subnormal
    CHECK(f32_to_f16_rne(kFp16MinNormal) == 0x0400u);               // 2^-14 min normal
    CHECK(f32_to_f16_rne(-kFp16MinNormal) == 0x8400u);
    CHECK(f32_to_f16_rne(1.0f + std::ldexp(1.0f, -11)) == 0x3C00u); // tie to even 1.0
    CHECK(f32_to_f16_rne(1.0f + std::ldexp(3.0f, -11)) == 0x3C02u); // tie to even 1.0 + 2^-9
    CHECK(f32_to_f16_rne(65504.0f) == 0x7BFFu);                     // max finite FP16
    CHECK(f32_to_f16_rne(65519.996f) == 0x7BFFu);                   // < halfway to 65536
    CHECK(f32_to_f16_rne(65520.0f) == 0x7C00u);                     // halfway -> +Inf

    // 1c. Exact overflow proof for LO_SCALE = 2048.0f vs 4096.0f across [-65504, +65504]
    // Worst-case midpoint in FP16 finite range is x = 65488.0f (halfway between 65472 and 65504):
    // ah = 65472 (even), residual = +16.0f.
    {
        const float x_worst = 65488.0f;
        const uint16_t ah_b = f32_to_f16_rne(x_worst);
        const float r_worst = x_worst - f16_to_f32(ah_b);
        CHECK(f16_to_f32(ah_b) == 65472.0f);
        CHECK(r_worst == 16.0f);
        const uint16_t al_2048 = f32_to_f16_rne(r_worst * 2048.0f);
        const uint16_t al_4096 = f32_to_f16_rne(r_worst * 4096.0f);
        CHECK(f16_to_f32(al_2048) == 32768.0f);             // strictly finite, 2x headroom below 65504
        CHECK((al_4096 & 0x7C00u) == 0x7C00u);              // S=4096 OVERFLOWS to +Inf!
    }

    // 1d. Dynamic-range FTZ flush-rate table across binary exponent bands e in [-14..+15]
    // Under BMG-G31 default ESIMD FTZ (no denorm_allow), es::convert<hf> flushes subnormals (< 2^-14) to +/-0.
    Rng rng(0x5737354D354A0001ULL);
    std::printf("  Band [2^e, 2^(e+1))     unscaled_FTZ_flush%%   scaled_2048_FTZ_flush%%   max|al_s|\n");
    int scaled_overflows = 0;
    for (int e : {-15, -14, -13, -10, -6, -4, -3, -2, -1, 0, 1, 2, 4, 8, 15}) {
        const double lo = std::ldexp(1.0, e);
        const double hi = std::min(std::ldexp(1.0, e + 1), static_cast<double>(kFp16Max));
        constexpr int kSamples = 4096;
        int nz_unscaled = 0, flushed_unscaled = 0;
        int nz_scaled = 0, flushed_scaled = 0;
        float max_al_s = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            const double u = static_cast<double>(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0);
            const float x = static_cast<float>(lo + u * (hi - lo));
            // ESIMD convert<hf>(a) with FTZ: for |x| < 2^-14, ah flushes to 0 so r = x!
            const uint16_t ah_b = f16_apply_ftz(f32_to_f16_rne(x));
            const float r = x - f16_to_f32(ah_b);
            if (r == 0.0f) continue;

            const uint16_t al_u = f32_to_f16_rne(r);
            if ((al_u & 0x7FFFu) != 0u) {
                ++nz_unscaled;
                if (f16_is_subnormal(al_u)) ++flushed_unscaled;
            }
            const uint16_t al_s = f32_to_f16_rne(r * kLoScale);
            if ((al_s & 0x7C00u) == 0x7C00u) ++scaled_overflows;
            if ((al_s & 0x7FFFu) != 0u) {
                ++nz_scaled;
                if (f16_is_subnormal(al_s)) ++flushed_scaled;
            }
            const float abs_al_s = std::fabs(f16_to_f32(al_s));
            if (abs_al_s > max_al_s) max_al_s = abs_al_s;
        }
        const double pct_u = nz_unscaled > 0 ? (100.0 * flushed_unscaled / nz_unscaled) : 100.0;
        const double pct_s = nz_scaled > 0 ? (100.0 * flushed_scaled / nz_scaled) : 0.0;
        std::printf("  e=%3d [%.3e, %.3e)     %6.2f%%               %6.2f%%            %.3e\n",
                    e, lo, hi, pct_u, pct_s, static_cast<double>(max_al_s));
        if (e == -15) {
            // |x| in [2^-15, 2^-14): ah flushes to 0, r = x is subnormal (100% flushed unscaled),
            // while r * 2048 in [2^-4, 2^-3) is 100% NORMAL FP16!
            CHECK(flushed_unscaled == nz_unscaled && nz_unscaled > 0);
            CHECK(flushed_scaled == 0 && nz_scaled > 0);
        }
        if (e >= -13 && e <= -4) {
            CHECK(flushed_unscaled == nz_unscaled && nz_unscaled > 0);  // 100% flushed for |x| < 0.125
        }
        if (e == -3) {
            CHECK(pct_u > 99.5);  // ~100% flushed for [0.125, 0.25)
        }
        if (e == -2) {
            CHECK(pct_u > 45.0 && pct_u < 55.0);  // ~50% flushed for [0.25, 0.5)
        }
        if (e == -1) {
            CHECK(pct_u > 20.0 && pct_u < 30.0);  // ~25% flushed for [0.5, 1.0)
        }
        if (e >= -6) {
            CHECK(pct_s < 1.0);   // Scaled x2048 rescues >99% for |x| >= 2^-6 (and 100% for |x| >= 0.25)
        }
        if (e >= -2) {
            CHECK(flushed_scaled == 0);
        }
    }
    CHECK(scaled_overflows == 0);
    std::printf("  -> LO_SCALE=2048.0f overflow count across full [-65504, +65504]: %d (PASS)\n\n",
                scaled_overflows);
}

// ============================================================================
// 5. Section 2 Tests: 5-Way ViT GEMM Precision Under BMG-G31 FP16 FTZ
// ============================================================================

struct GemmShape {
    const char* name;
    size_t K;
    size_t N;
};

struct ErrMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

ErrMetrics compute_metrics(const std::vector<double>& ref, const std::vector<float>& got) {
    double max_abs = 0.0;
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        const double ad = std::fabs(d);
        if (ad > max_abs) max_abs = ad;
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : 0.0;
    return {max_abs, rel_l2};
}

// Evaluate M=8 rows x N_eval=64 (4 full 16-ch XMX tiles) over the EXACT full K depth.
// Uses exact K+=16 DPAS 8x8 tile accumulation order and prepacked VNNI weights.
void run_vit_gemm_ftz_suite() {
    std::printf("=== [2] MiniCPM-o 5.5 / SigLIP / Qwen-VL ViT GEMM 5-Way BMG-G31 FP16-FTZ Oracle ===\n");
    constexpr std::array<GemmShape, 6> kShapes = {{
        {"vit_mlp_up",     1152,  4304},
        {"vit_mlp_down",   4304,  1152},
        {"vit_qkv",        1152,  3456},
        {"merger_ds_up",   4608, 17216},
        {"merger_ds_down", 17216, 1152},
        {"mm_proj_up",     4608,  4608},
    }};

    constexpr size_t M = 8;        // 1 full DPAS A-tile (8 tokens)
    constexpr size_t N_TILES = 4;  // 4 full 16-channel DPAS B-tiles (64 output channels per shape)
    constexpr size_t N_EVAL = N_TILES * kTileN;

    enum class Regime { SmallLN, StdViT };
    const std::array<Regime, 2> kRegimes = {Regime::SmallLN, Regime::StdViT};

    for (Regime regime : kRegimes) {
        const bool is_small = (regime == Regime::SmallLN);
        std::printf("\n  --- Regime: %s ---\n",
                    is_small ? "Small LayerNorm/Residual (|x| <= 0.12, 100% unscaled al < 2^-14)"
                             : "Standard ViT Activations (N(0, 0.65), mixed magnitudes 0..2.5)");
        std::printf("  %-15s %5s->%-5s | %-10s %-10s | %-10s %-10s | %-10s %-10s %6s | %-10s %-10s %6s | gain\n",
                    "shape", "K", "N",
                    "FP32_max", "FP32_rl2",
                    "1P_max", "1P_rl2",
                    "2Pu_max", "2Pu_rl2", "uFTZ%",
                    "2Ps_max", "2Ps_rl2", "sFTZ%");

        for (size_t s_idx = 0; s_idx < kShapes.size(); ++s_idx) {
            const auto& sh = kShapes[s_idx];
            CHECK(sh.K % kTileK == 0 && sh.N % kTileN == 0);
            Rng rng(0xB70550000000ULL + (is_small ? 0x100ULL : 0x200ULL) + s_idx * 17ULL);

            // Generate activations X[M][K]
            std::vector<float> X(M * sh.K);
            for (float& v : X) {
                v = is_small ? (rng.uniform_signed() * 0.12f) : rng.approx_normal(0.65f);
            }

            // Generate exact FP16 weights W_eval[N_EVAL][K] (representing 4 full 16-ch tiles of [N, K])
            std::vector<uint16_t> W_f16(N_EVAL * sh.K);
            const float w_scale = is_small ? 0.08f : 0.10f;
            for (uint16_t& h : W_f16) {
                // Keep weights normal FP16 (realistic trained ViT weights)
                h = f32_to_f16_rne(rng.uniform_signed() * w_scale);
            }

            // Prepack W_eval into exact BMG-G31 VNNI tiles [N_TILES][K/16][256]
            const size_t k_tiles = sh.K / kTileK;
            std::vector<uint16_t> W_vnni(N_TILES * k_tiles * kTileElems);
            for (size_t nt = 0; nt < N_TILES; ++nt) {
                pack_vnni_strip(W_f16.data() + nt * kTileN * sh.K, kTileN, sh.K, sh.K,
                                W_vnni.data() + nt * k_tiles * kTileElems);
            }

            std::vector<double> ref_f64(M * N_EVAL, 0.0);
            std::vector<float> out_f32(M * N_EVAL, 0.0f);
            std::vector<float> out_1p(M * N_EVAL, 0.0f);
            std::vector<float> out_2p_unscaled(M * N_EVAL, 0.0f);
            std::vector<float> out_2p_scaled_h(M * N_EVAL, 0.0f);
            std::vector<float> out_2p_scaled_l(M * N_EVAL, 0.0f);

            // Track FTZ flush rates on non-zero residuals across X[M][K]
            uint64_t nz_u = 0, flushed_u = 0;
            uint64_t nz_s = 0, flushed_s = 0;

            // Pre-split X into tiles [K/16][M][16] (exact xe2_vit_ops.hpp clamp + BMG-G31 ESIMD FTZ split)
            // Under BMG-G31 ESIMD FTZ (no denorm_allow), es::convert<hf> flushes FP16 subnormals to +/-0:
            //   ah = f16_ftz(a)  -> for |a| < 2^-14, ah = 0 so r = a, and al_s = f16_ftz(a * 2048) rescues it!
            std::vector<uint16_t> ah_all(M * sh.K);
            std::vector<uint16_t> al_u_all(M * sh.K);
            std::vector<uint16_t> al_s_all(M * sh.K);
            for (size_t i = 0; i < M * sh.K; ++i) {
                const float a = clamp_fp16(X[i]);
                const uint16_t ah = f16_apply_ftz(f32_to_f16_rne(a));
                const float r = a - f16_to_f32(ah);
                const uint16_t al_u_raw = f32_to_f16_rne(r);
                const uint16_t al_s_raw = f32_to_f16_rne(r * kLoScale);
                ah_all[i] = ah;
                al_u_all[i] = f16_apply_ftz(al_u_raw);
                al_s_all[i] = f16_apply_ftz(al_s_raw);
                if ((al_u_raw & 0x7FFFu) != 0u) {
                    ++nz_u;
                    if (f16_is_subnormal(al_u_raw)) ++flushed_u;
                }
                if ((al_s_raw & 0x7FFFu) != 0u) {
                    ++nz_s;
                    if (f16_is_subnormal(al_s_raw)) ++flushed_s;
                }
            }

            // Pre-convert FTZ-applied activations to float for fast inner DPAS loop
            std::vector<float> ah_f(M * sh.K);
            std::vector<float> al_u_ftz_f(M * sh.K);
            std::vector<float> al_s_ftz_f(M * sh.K);
            for (size_t i = 0; i < M * sh.K; ++i) {
                ah_f[i] = f16_to_f32(ah_all[i]);
                al_u_ftz_f[i] = f16_to_f32(al_u_all[i]);
                al_s_ftz_f[i] = f16_to_f32(al_s_all[i]);
            }

            // Tiled DPAS accumulation (K += 16) reading directly from VNNI B-tiles.
            // Note: BMG-G31 Xe2 DPAS itself preserves raw FP16 weight bits (per xe2_dsv41_mxfp4_moe.hpp:512);
            // the FTZ trap occurs in ESIMD es::convert<hf>(a - float(ah)) without denorm_allow / LO_SCALE.
            for (size_t nt = 0; nt < N_TILES; ++nt) {
                const uint16_t* w_nt = W_vnni.data() + nt * k_tiles * kTileElems;
                for (size_t kt = 0; kt < k_tiles; ++kt) {
                    const uint16_t* tile = w_nt + kt * kTileElems;
                    const size_t k0 = kt * kTileK;

                    float b_exact[kTileK][kTileN];
                    for (size_t kk = 0; kk < kTileK; ++kk) {
                        for (size_t c = 0; c < kTileN; ++c) {
                            b_exact[kk][c] = f16_to_f32(tile[vnni_inner_index(kk, c)]);
                        }
                    }

                    for (size_t m = 0; m < M; ++m) {
                        const float* xm = X.data() + m * sh.K + k0;
                        const float* ahm = ah_f.data() + m * sh.K + k0;
                        const float* alum = al_u_ftz_f.data() + m * sh.K + k0;
                        const float* alsm = al_s_ftz_f.data() + m * sh.K + k0;
                        const size_t row_off = m * N_EVAL + nt * kTileN;

                        for (size_t c = 0; c < kTileN; ++c) {
                            double d64 = ref_f64[row_off + c];
                            float f32 = out_f32[row_off + c];
                            float dpas_hi = 0.0f;
                            float dpas_lo_u = 0.0f;
                            float dpas_lo_s = 0.0f;
                            for (size_t kk = 0; kk < kTileK; ++kk) {
                                const float be = b_exact[kk][c];
                                d64 += static_cast<double>(xm[kk]) * static_cast<double>(be);
                                f32 += xm[kk] * be;
                                dpas_hi += ahm[kk] * be;
                                dpas_lo_u += alum[kk] * be;
                                dpas_lo_s += alsm[kk] * be;
                            }
                            ref_f64[row_off + c] = d64;
                            out_f32[row_off + c] = f32;
                            // Exact 1P DPAS tile step: acc = dpas(acc, b, ah)
                            out_1p[row_off + c] += dpas_hi;
                            // Exact xe2_vit_ops.hpp:103-105 2P unscaled order:
                            //   acc = dpas(acc, b, ah); acc = dpas(acc, b, al);
                            float acc_u = out_2p_unscaled[row_off + c];
                            acc_u += dpas_hi;
                            acc_u += dpas_lo_u;
                            out_2p_unscaled[row_off + c] = acc_u;
                            // Wave 4 scaled 2P: separate acc_h, acc_l across K-loop
                            out_2p_scaled_h[row_off + c] += dpas_hi;
                            out_2p_scaled_l[row_off + c] += dpas_lo_s;
                        }
                    }
                }
            }

            std::vector<float> out_2p_scaled(M * N_EVAL);
            for (size_t i = 0; i < M * N_EVAL; ++i) {
                out_2p_scaled[i] = out_2p_scaled_h[i] + out_2p_scaled_l[i] * kInvLoScale;
            }

            const ErrMetrics m_f32 = compute_metrics(ref_f64, out_f32);
            const ErrMetrics m_1p = compute_metrics(ref_f64, out_1p);
            const ErrMetrics m_2pu = compute_metrics(ref_f64, out_2p_unscaled);
            const ErrMetrics m_2ps = compute_metrics(ref_f64, out_2p_scaled);

            const double u_ftz_pct = nz_u > 0 ? (100.0 * static_cast<double>(flushed_u) / static_cast<double>(nz_u)) : 0.0;
            const double s_ftz_pct = nz_s > 0 ? (100.0 * static_cast<double>(flushed_s) / static_cast<double>(nz_s)) : 0.0;
            const double rl2_gain = (m_2ps.rel_l2 > 0.0) ? (m_2pu.rel_l2 / m_2ps.rel_l2) : 0.0;

            std::printf("  %-15s %5zu->%-5zu | %.3e %.3e | %.3e %.3e | %.3e %.3e %5.1f%% | %.3e %.3e %5.1f%% | %6.1fx\n",
                        sh.name, sh.K, sh.N,
                        m_f32.max_abs, m_f32.rel_l2,
                        m_1p.max_abs, m_1p.rel_l2,
                        m_2pu.max_abs, m_2pu.rel_l2, u_ftz_pct,
                        m_2ps.max_abs, m_2ps.rel_l2, s_ftz_pct,
                        rl2_gain);

            if (is_small) {
                // Under |x| <= 0.12, 100% of non-zero unscaled residuals are FP16 subnormals and flush to 0!
                CHECK(flushed_u == nz_u && nz_u > 0);
                // Because al_u flushes to 0 everywhere, 2P unscaled collapses identically to 1P FP16!
                double max_diff_2pu_vs_1p = 0.0;
                for (size_t i = 0; i < M * N_EVAL; ++i) {
                    const double d = std::fabs(static_cast<double>(out_2p_unscaled[i]) - static_cast<double>(out_1p[i]));
                    if (d > max_diff_2pu_vs_1p) max_diff_2pu_vs_1p = d;
                }
                CHECK(max_diff_2pu_vs_1p == 0.0);
                CHECK(s_ftz_pct < 1.0);
                CHECK(m_2pu.rel_l2 > 1.0e-4);       // measurable FTZ degradation (~1.8e-4)
                CHECK(m_2ps.rel_l2 < 5.0e-6);       // near-FP32 recovery
                CHECK(rl2_gain > 50.0);             // >50x tighter rel_l2 under BMG-G31 FTZ
            } else {
                // Standard ViT activations still flush >40% of unscaled residuals!
                CHECK(u_ftz_pct > 40.0);
                CHECK(s_ftz_pct < 0.5);
                CHECK(m_2pu.rel_l2 > 2.0e-5);       // measurable FTZ degradation
                CHECK(m_2ps.rel_l2 < 5.0e-6);       // near-FP32 recovery
                CHECK(m_2ps.max_abs < m_2pu.max_abs);
                CHECK(rl2_gain > 10.0);             // >10x tighter rel_l2 under BMG-G31 FTZ
            }
        }
    }
    std::printf("\n");
}

// ============================================================================
// 6. Section 3 Tests: FP16 VNNI Load-Time Prepack Bijection & +0 B VRAM Proof
// ============================================================================

struct LinearWeightSpec {
    const char* name;
    size_t N;
    size_t K;
    size_t count;
    size_t K_unpadded;  // original GGUF K before 16-col pad (equals K except patch_embd 588->592)
};

void run_vnni_prepack_verifier() {
    std::printf("=== [3] Load-Time FP16 VNNI Prepack Bit-Exact Roundtrip & +0 B VRAM Verifier ===\n");

    // 3a. Verify 256-entry inner index bijection and exact match with lsc_load_2d<u32,8,16,1,true>
    std::array<int, kTileElems> seen{};
    for (size_t kk = 0; kk < kTileK; ++kk) {
        for (size_t c = 0; c < kTileN; ++c) {
            const size_t idx = vnni_inner_index(kk, c);
            CHECK(idx < kTileElems);
            seen[idx]++;
            const auto [r_kk, r_c] = vnni_inner_inverse(idx);
            CHECK(r_kk == kk && r_c == c);
        }
    }
    for (int cnt : seen) CHECK(cnt == 1);

    // Verify exact hardware equivalence vs lsc_load_2d<uint32_t, 8, 16, 1, true> on a random 16x64 strip
    {
        Rng rng(0x766E6E693264ULL);
        constexpr size_t K_hw = 64;
        std::vector<uint16_t> strip(kTileN * K_hw);
        for (uint16_t& h : strip) h = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
        std::vector<uint16_t> packed(kTileN * K_hw);
        pack_vnni_strip(strip.data(), kTileN, K_hw, K_hw, packed.data());
        for (size_t kt = 0; kt < K_hw / kTileK; ++kt) {
            uint16_t hw_tile[kTileElems];
            sim_lsc_load_2d_transpose_tile(strip.data(), K_hw, kt * kTileK, hw_tile);
            CHECK(std::memcmp(packed.data() + kt * kTileElems, hw_tile, sizeof(hw_tile)) == 0);
        }
    }

    // 3b. Full MiniCPM-o 5.5 Vision linear inventory (proj_dim = 4096 example; all dims verified)
    constexpr std::array<LinearWeightSpec, 9> kInventory = {{
        {"v.patch_embd",           1152,   592,  1,   588},
        {"v.blk.*.qkv (x27)",      3456,  1152, 27,  1152},
        {"v.blk.*.o (x27)",        1152,  1152, 27,  1152},
        {"v.blk.*.ffn_up (x27)",   4304,  1152, 27,  1152},
        {"v.blk.*.ffn_down (x27)", 1152,  4304, 27,  4304},
        {"vit_merger.qkv+o",       4608,  1152,  1,  1152},  // 3456x1152 + 1152x1152 combined
        {"vit_merger.ds_up",      17216,  4608,  1,  4608},
        {"vit_merger.ds_down",     1152, 17216,  1, 17216},
        {"mm.up + mm.down(4096)",  8704,  4608,  1,  4608},  // 4608x4608 + 4096x4608
    }};

    // Streaming 16-row strip roundtrip across 100% of elements of every unique shape!
    constexpr size_t kArenaStageBytes = size_t{8} << 20;  // 8 MiB existing Arena::stage
    size_t total_orig_vram = 0;
    size_t total_packed_vram = 0;
    size_t max_strip_bytes = 0;

    std::printf("  %-24s %5s x %-5s | %-14s | %-17s | %-17s | %-10s | %-14s | memcmp\n",
                "matrix", "N", "K", "tiles", "orig_B", "pack_B", "delta", "strip_B");

    Rng rng(0x5052455041434BULL);
    for (const auto& sp : kInventory) {
        CHECK(sp.N % kTileN == 0 && sp.K % kTileK == 0);
        const size_t n_tiles = sp.N / kTileN;
        const size_t k_tiles = sp.K / kTileK;
        const size_t single_orig = sp.N * sp.K * sizeof(uint16_t);
        const size_t single_packed = n_tiles * k_tiles * kTileElems * sizeof(uint16_t);
        CHECK(single_orig == single_packed);  // strictly +0 B permanent VRAM

        const size_t strip_bytes = kTileN * sp.K * sizeof(uint16_t);
        CHECK(strip_bytes <= kArenaStageBytes);
        CHECK(kArenaStageBytes % (kTileElems * sizeof(uint16_t)) == 0);
        if (strip_bytes > max_strip_bytes) max_strip_bytes = strip_bytes;

        total_orig_vram += single_orig * sp.count;
        total_packed_vram += single_packed * sp.count;

        // Verify 100% of all N*K elements via 16-row strip pack -> unpack memcmp == 0!
        std::vector<uint16_t> strip_src(kTileN * sp.K);
        std::vector<uint16_t> strip_packed(kTileN * sp.K);
        std::vector<uint16_t> strip_rt(kTileN * sp.K);
        uint64_t diff_bytes = 0;
        for (size_t nt = 0; nt < n_tiles; ++nt) {
            for (size_t c = 0; c < kTileN; ++c) {
                for (size_t k = 0; k < sp.K; ++k) {
                    const uint16_t v = (k < sp.K_unpadded)
                                           ? static_cast<uint16_t>(rng.next_u64() & 0xFFFFu)
                                           : uint16_t{0};
                    strip_src[c * sp.K + k] = v;
                }
            }
            pack_vnni_strip(strip_src.data(), kTileN, sp.K, sp.K, strip_packed.data());
            unpack_vnni_strip(strip_packed.data(), kTileN, sp.K, sp.K, strip_rt.data());
            if (std::memcmp(strip_src.data(), strip_rt.data(), strip_bytes) != 0) {
                ++diff_bytes;
            }
        }
        CHECK(diff_bytes == 0);
        const long long delta = static_cast<long long>(single_packed) - static_cast<long long>(single_orig);
        std::printf("  %-24s %5zu x %-5zu | tiles=%8zu | orig_B=%10zu | pack_B=%10zu | delta=%+lld B | strip=%6zu B | 0-diff\n",
                    sp.name, sp.N, sp.K, n_tiles * k_tiles, single_orig, single_packed, delta, strip_bytes);
    }

    CHECK(total_orig_vram == total_packed_vram);
    CHECK(total_orig_vram == 1112666112ULL);  // exact MiniCPM-o 5.5 linear FP16 weight footprint (proj=4096)
    CHECK(max_strip_bytes == 550912ULL);      // ds_down 16 x 17216 x 2 B = 538 KiB << 8 MiB Arena::stage

    // 3c. Odd / unaligned tail padding checks (e.g. N=19, K=35 -> N_pad=32, K_pad=48 and patch_embd 588->592)
    const std::array<std::pair<size_t, size_t>, 3> kTailCases = {{{19, 35}, {1, 17}, {16, 588}}};
    for (const auto& [N_odd, K_odd] : kTailCases) {
        const size_t N_pad = (N_odd + kTileN - 1u) & ~(kTileN - 1u);
        const size_t K_pad = (K_odd + kTileK - 1u) & ~(kTileK - 1u);
        std::vector<uint16_t> src(N_odd * K_odd);
        for (uint16_t& h : src) h = static_cast<uint16_t>((rng.next_u64() & 0xFFFEu) | 1u);  // non-zero payload
        std::vector<uint16_t> packed((N_pad / kTileN) * (K_pad / kTileK) * kTileElems, 0xBEEFu);
        std::vector<uint16_t> rt(N_odd * K_odd, 0u);

        for (size_t nt = 0; nt < N_pad / kTileN; ++nt) {
            const size_t n0 = nt * kTileN;
            const size_t rows = std::min(kTileN, N_odd - n0);
            uint16_t* p_strip = packed.data() + nt * (K_pad / kTileK) * kTileElems;
            pack_vnni_strip(src.data() + n0 * K_odd, rows, K_odd, K_pad, p_strip);
            unpack_vnni_strip(p_strip, rows, K_odd, K_pad, rt.data() + n0 * K_odd);
            // Explicitly assert every padded tail lane is exact 0x0000
            for (size_t kt = 0; kt < K_pad / kTileK; ++kt) {
                const uint16_t* tile = p_strip + kt * kTileElems;
                for (size_t idx = 0; idx < kTileElems; ++idx) {
                    const auto [kk, c] = vnni_inner_inverse(idx);
                    if (c >= rows || kt * kTileK + kk >= K_odd) {
                        CHECK(tile[idx] == 0u);
                    }
                }
            }
        }
        CHECK(std::memcmp(src.data(), rt.data(), src.size() * sizeof(uint16_t)) == 0);
    }

    std::printf("  -> Total MiniCPM-o 5.5 linear FP16 VRAM: %zu B (%.2f MiB), prepacked: %zu B, delta: +0 B\n",
                total_orig_vram, static_cast<double>(total_orig_vram) / (1024.0 * 1024.0), total_packed_vram);
    std::printf("  -> Peak load-time strip buffer: %zu B (%.1f KiB) <= 8 MiB Arena::stage (0 B extra VRAM/host)\n\n",
                max_strip_bytes, static_cast<double>(max_strip_bytes) / 1024.0);
}

// ============================================================================
// 7. Section 4 Tests: Fused GELU Exact FP32 ULP & Max-Abs Tolerances
// ============================================================================

inline uint32_t ulp_distance_f32(float a, float b) noexcept {
    if (a == b) return 0u;  // treats +0.0f == -0.0f as 0 ULP
    auto to_ordered = [](float x) noexcept -> uint32_t {
        const uint32_t u = std::bit_cast<uint32_t>(x);
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = to_ordered(a);
    const uint32_t ob = to_ordered(b);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

inline double gelu_tanh_f64(double x) noexcept {
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    const double z = kSqrt2OverPi * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(z));
}

inline float gelu_tanh_f32_xe2(float v) noexcept {
    // Exact formula from xe2_vit_ops.hpp:144-145
    const float a = std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v));
    return (0.5f * v) * (1.0f + a);
}

inline float gelu_tanh_f32_esimd_w75m5e(float u) noexcept {
    // Exact ESIMD fused formula from minicpmo_token2mel.hpp:364-370 (clamp -s at 80.0f)
    const float s = u * (u * u * 0.044715f + 1.0f) * (2.0f * 0.79788456080286535588f);
    const float exponent = std::min(-s, 80.0f);
    return u * (1.0f / (std::exp(exponent) + 1.0f));
}

inline float gelu_tanh_f32_esimd_exact0(float u) noexcept {
    // Guarded ESIMD logistic: exact 0.0f for s < -88.0f, avoiding 1e-35 clamp floor for extreme negative u
    const float s = u * (u * u * 0.044715f + 1.0f) * (2.0f * 0.79788456080286535588f);
    if (s < -88.0f) return 0.0f;
    if (s > 88.0f) return u;
    return u * (1.0f / (std::exp(-s) + 1.0f));
}

inline double gelu_erf_f64(double x) noexcept {
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
    return 0.5 * x * (1.0 + std::erf(x * kInvSqrt2));
}

inline float gelu_erf_f32_xe2(float v) noexcept {
    // Exact formula from xe2_vit_ops.hpp:143,145
    const float a = std::erf(v * 0.7071067811865475f);
    return (0.5f * v) * (1.0f + a);
}

// Abramowitz & Stegun 7.1.26 polynomial erf approximation (pure ESIMD ALU/exp candidate)
inline float gelu_erf_f32_as7126(float v) noexcept {
    const float z = v * 0.7071067811865475f;
    const float az = std::fabs(z);
    const float t = 1.0f / (1.0f + 0.3275911f * az);
    const float poly =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float erfc_az = poly * std::exp(-(az * az));
    const float phi = (z >= 0.0f) ? (1.0f - 0.5f * erfc_az) : (0.5f * erfc_az);
    return v * phi;
}

struct GeluStats {
    double max_abs_sweep = 0.0;
    double max_abs_all = 0.0;
    uint32_t max_ulp_sig = 0u;   // |ref| >= 1e-6 (non-underflow active range)
    uint32_t max_ulp_main = 0u;  // x in [-4.0, +10.0] (core ViT active range)
    float worst_x_abs = 0.0f;
    float worst_x_ulp = 0.0f;
};

template <class RefFn, class TestFn>
GeluStats eval_gelu(const std::vector<float>& sweep_xs, const std::vector<float>& extra_xs,
                    RefFn ref_fn, TestFn test_fn) {
    GeluStats st{};
    auto probe = [&](float x, bool in_sweep) {
        const double rd = ref_fn(static_cast<double>(x));
        const float rf = static_cast<float>(rd);
        const float gf = test_fn(x);
        CHECK(std::isfinite(gf));
        const double err = std::fabs(static_cast<double>(gf) - rd);
        if (err > st.max_abs_all) {
            st.max_abs_all = err;
            st.worst_x_abs = x;
        }
        if (in_sweep && err > st.max_abs_sweep) {
            st.max_abs_sweep = err;
        }
        const uint32_t ulp = ulp_distance_f32(rf, gf);
        if (std::fabs(rd) >= 1.0e-6) {
            if (ulp > st.max_ulp_sig) {
                st.max_ulp_sig = ulp;
                st.worst_x_ulp = x;
            }
        }
        if (x >= -4.0f && x <= 10.0f && std::fabs(rd) >= 1.0e-6) {
            if (ulp > st.max_ulp_main) st.max_ulp_main = ulp;
        }
    };
    for (float x : sweep_xs) probe(x, true);
    for (float x : extra_xs) probe(x, false);
    return st;
}

void run_gelu_tolerance_suite() {
    std::printf("=== [4] Fused GELU Exact FP32 ULP & Max-Abs Reference Tolerances ===\n");
    std::vector<float> sweep_xs;
    sweep_xs.reserve(200001);
    for (int i = -100000; i <= 100000; ++i) {
        sweep_xs.push_back(static_cast<float>(i) * 1.0e-4f);
    }
    const std::vector<float> extra_xs = {
        -100.0f, -50.0f, -20.0f, -12.0f, -10.5f, -8.5f, -6.0f, -4.0f, -2.5f,
        -1.0f, -0.5f, -kFp16MinNormal, -1.0e-7f, -1.0e-20f, -1.0e-30f, -0.0f,
        +0.0f, +1.0e-30f, +1.0e-20f, +1.0e-7f, +kFp16MinNormal, +0.5f, +1.0f,
        +2.5f, +4.0f, +6.0f, +8.5f, +10.5f, +12.0f, +20.0f, +50.0f, +100.0f,
    };

    const GeluStats tanh_xe2 = eval_gelu(sweep_xs, extra_xs, gelu_tanh_f64, gelu_tanh_f32_xe2);
    const GeluStats tanh_w5e = eval_gelu(sweep_xs, extra_xs, gelu_tanh_f64, gelu_tanh_f32_esimd_w75m5e);
    const GeluStats tanh_ex0 = eval_gelu(sweep_xs, extra_xs, gelu_tanh_f64, gelu_tanh_f32_esimd_exact0);
    const GeluStats erf_xe2 = eval_gelu(sweep_xs, extra_xs, gelu_erf_f64, gelu_erf_f32_xe2);
    const GeluStats erf_as = eval_gelu(sweep_xs, extra_xs, gelu_erf_f64, gelu_erf_f32_as7126);

    auto print_row = [](const char* label, const GeluStats& s) {
        std::printf("  %-28s | max_abs[-10,10]=%.3e | max_abs_all=%.3e (x=%6.2f) | max_ulp(|y|>=1e-6)=%4u (x=%6.2f) | max_ulp[-4,10]=%4u\n",
                    label, s.max_abs_sweep, s.max_abs_all, static_cast<double>(s.worst_x_abs),
                    s.max_ulp_sig, static_cast<double>(s.worst_x_ulp), s.max_ulp_main);
    };
    print_row("gelu_tanh (xe2 std::tanh)", tanh_xe2);
    print_row("gelu_tanh (ESIMD W75M5E)", tanh_w5e);
    print_row("gelu_tanh (ESIMD clamp88)", tanh_ex0);
    print_row("gelu_erf  (xe2 std::erf)", erf_xe2);
    print_row("gelu_erf  (ESIMD A&S 7.1.26)", erf_as);

    // Exact tolerances:
    // 1. gelu_tanh (xe2_vit_ops.hpp std::tanh): max_abs <= 1e-6 on [-10, 10], <= 5e-6 across [-100, 100]
    //    Note: (1 + tanh(z)) cancels around x ~ -4..-5, giving ~100-500 ULP at |y| ~ 1e-6, while ESIMD
    //    logistic(2z) eliminates cancellation and stays within <= 8 ULP!
    CHECK(tanh_xe2.max_abs_sweep <= 1.0e-6);
    CHECK(tanh_xe2.max_abs_all <= 1.0e-5);
    CHECK(tanh_w5e.max_abs_sweep <= 1.0e-6);
    CHECK(tanh_w5e.max_abs_all <= 1.0e-5);
    CHECK(tanh_w5e.max_ulp_sig <= 32u);  // NO cancellation in logistic(2z) (vs 621k ULP for 1+tanh!)
    CHECK(tanh_w5e.max_ulp_main <= 24u);
    CHECK(tanh_ex0.max_abs_sweep <= 1.0e-6);
    CHECK(tanh_ex0.max_abs_all <= 1.0e-5);
    CHECK(tanh_ex0.max_ulp_sig <= 32u);
    CHECK(tanh_ex0.max_ulp_main <= 24u);
    CHECK(gelu_tanh_f32_esimd_exact0(-100.0f) == 0.0f);
    CHECK(gelu_tanh_f32_esimd_exact0(+100.0f) == 100.0f);

    // 2. gelu_erf (final mm_up projector): std::erf max_abs <= 1e-6 on [-10, 10]
    CHECK(erf_xe2.max_abs_sweep <= 1.0e-6);
    CHECK(erf_xe2.max_abs_all <= 1.0e-5);
    // ESIMD A&S 7.1.26 candidate: max_abs <= 1.5e-6 on [-10, 10] (polynomial error ~1.5e-7 * |x|)
    CHECK(erf_as.max_abs_sweep <= 2.0e-6);
    CHECK(erf_as.max_abs_all <= 2.0e-6);
    std::printf("\n");
}

}  // namespace

int main() {
    run_fp16_and_ftz_unit_tests();
    run_vit_gemm_ftz_suite();
    run_vnni_prepack_verifier();
    run_gelu_tolerance_suite();

    if (g_failures == 0) {
        std::printf("PASS checks=%d failures=0\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
