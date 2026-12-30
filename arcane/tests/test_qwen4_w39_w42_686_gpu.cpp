// Issue #686 (Wave-39 + Wave-42): Dual-mode C++20 reference, boundary, and live-GPU test for:
//   - W39 A2: GatherF16NfKernel / MoeSwigluFwhtF16NfKernel finite-only saturation, padded-row zeroing,
//             guard sentinels, grouped routing with nonuniform weights / repeated experts, and
//             use_wide_verify_mt1 / use_grouped_mt1 dispatch contracts.
//   - W39 A3: HeadPackT<true> finite-only conversion vs HeadPackT<false> clamp, M=8/9/64 full-vocab
//             vs shortlist refusal, and nonfinite Q8_0_P HeadQ8P reference.
//   - W42 B1: Row-table QSA (qwen4_wide_qsa_fast.hpp) ragged slots/positions, slot lower & upper
//             bounds (max_slots fail-closed guard), causal future-row poison, exact scratch required-1
//             refusal without write vs exact required + guard regions, M=64 cap, Q8/FP16 & GQA4/8.
//   - W42 B3: PLE BF16x2 packed input reuse (reuse_p=false then reuse_p=true) across two consecutive
//             distinct inputs proving zero stale packed plane leakage.
//
// Host/CI build (-DB70_SHARED_HOST_ONLY, zero SYCL dependency):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY
//       -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/src/models
//       arcane/tests/test_qwen4_w39_w42_686_gpu.cpp -o /tmp/test_qwen4_w39_w42_686_cpu
//
// Live Arc Pro B70 GPU build (SYCL / ESIMD):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra
//       -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//       -Iarcane/include/kernels/dpas -Iarcane/include/kernels/quant -Iarcane/include/kernels/moe
//       -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm
//       -Iarcane/include/kernels/sampling -Iarcane/src/models
//       arcane/tests/test_qwen4_w39_w42_686_gpu.cpp -o /tmp/test_qwen4_w39_w42_686_gpu

#include "ggml_types.hpp"
#include "qwen4_xebit4_moe_fast.hpp"
#include "qwen4_wide_qsa_fast.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "qwen4_wide_verify_p3.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// Fail-closed float comparator: never ignores NaN/Inf (unlike std::max(err, NaN) == err!).
inline bool update_max_abs_err_finite(double& max_err, double ref, double got) noexcept {
    if (!std::isfinite(ref) || !std::isfinite(got)) {
        max_err = std::numeric_limits<double>::infinity();
        return false;
    }
    const double d = std::abs(ref - got);
    if (!std::isfinite(d)) {
        max_err = std::numeric_limits<double>::infinity();
        return false;
    }
    if (d > max_err) max_err = d;
    return true;
}

// ============================================================================
// Exact IEEE-754 binary16 round-to-nearest-even codec + finite-only saturation
// ============================================================================

inline uint16_t f32_to_f16_rne_bits(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);  // +/-Inf
        uint16_t qmant = static_cast<uint16_t>((mant >> 13) | 0x0200u); // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u | qmant);
    }

    const int unb = static_cast<int>(exp) - 127;
    if (unb > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf

    if (unb < -14) {
        // Subnormal or underflow to signed zero.
        if (unb < -25) return sign;
        const uint32_t sig = (exp == 0u) ? mant : (0x00800000u | mant);
        const int shift = (-14 - unb) + 13;  // in [14, 24]
        const uint32_t half_ulp = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & rem_mask;
        if (rem > half_ulp || (rem == half_ulp && (hmant & 1u) != 0u)) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }

    const uint32_t hexp = static_cast<uint32_t>(unb + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0u;
            if (hexp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | ((hexp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

// Mirrors to_half_keep_nf (qwen4_xebit4_moe_fast.hpp:40-44) and HeadPackT<true> (qwen4_wide_verify_p3.hpp:63-66).
inline uint16_t to_half_keep_nf_bits(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t a = u & 0x7FFFFFFFu;
    const uint32_t top = (u & 0x80000000u) | 0x477FE000u;  // +/- 65504.0f
    if (a > 0x477FE000u && a < 0x7F800000u) u = top;
    return f32_to_f16_rne_bits(std::bit_cast<float>(u));
}

// Mirrors HeadPackT<false> (qwen4_wide_verify_p3.hpp:68): es::min(es::max(v, -65504.0f), 65504.0f).
inline uint16_t to_half_clamped_bits(float v) {
    if (std::isnan(v)) return f32_to_f16_rne_bits(v);
    const float c = std::min(std::max(v, -65504.0f), 65504.0f);
    return f32_to_f16_rne_bits(c);
}

inline bool f16_is_nan(uint16_t h) { return (h & 0x7FFFu) > 0x7C00u; }
inline bool f16_is_pos_inf(uint16_t h) { return h == 0x7C00u; }
inline bool f16_is_neg_inf(uint16_t h) { return h == 0xFC00u; }
inline bool f16_sign_bit(uint16_t h) { return (h & 0x8000u) != 0u; }

// Exact host mirror of b70::detail::fwht_inplace_esimd<BLOCK> (xe2_xebit4.hpp:65-103).
template <int BLOCK>
void fwht_inplace_ref(float* v, const int8_t* signs) {
    static_assert(BLOCK == 64 || BLOCK == 128);
    constexpr float inv_sqrt = (BLOCK == 128) ? 0.08838834764831845f : 0.125f;
    for (int i = 0; i < BLOCK; ++i) v[i] *= static_cast<float>(signs[i]);
    for (int stride = 1; stride < BLOCK; stride <<= 1) {
        const bool last = (stride == BLOCK / 2);
        for (int base = 0; base < BLOCK; base += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + stride];
                if (last) {
                    v[base + j] = (a + b) * inv_sqrt;
                    v[base + j + stride] = (a - b) * inv_sqrt;
                } else {
                    v[base + j] = a + b;
                    v[base + j + stride] = a - b;
                }
            }
        }
    }
}

// ============================================================================
// Suite 1 (Host): W39 A2 — GatherF16NfKernel / MoeSwigluFwhtF16NfKernel / MT=1
// ============================================================================

void run_host_a2_tests() {
    // 1a. Exhaustive finite-only saturation + IEEE-754 FP16 rounding / underflow / signed zero / +/-Inf / NaN.
    {
        check(to_half_keep_nf_bits(65504.0f) == 0x7BFFu, "A2 +65504 exact");
        check(to_half_keep_nf_bits(-65504.0f) == 0xFBFFu, "A2 -65504 exact");
        // Just above 65504 (next representable float and 65520 which rounds to Inf without saturation)
        const float just_above = std::nextafter(65504.0f, 70000.0f);
        check(to_half_keep_nf_bits(just_above) == 0x7BFFu, "A2 +nextafter(65504) saturates finite");
        check(to_half_keep_nf_bits(-just_above) == 0xFBFFu, "A2 -nextafter(65504) saturates finite");
        check(to_half_keep_nf_bits(65520.0f) == 0x7BFFu, "A2 +65520 saturates finite (not +Inf)");
        check(to_half_keep_nf_bits(-65520.0f) == 0xFBFFu, "A2 -65520 saturates finite (not -Inf)");
        check(to_half_keep_nf_bits(65536.0f) == 0x7BFFu, "A2 +65536 saturates finite");
        check(to_half_keep_nf_bits(std::numeric_limits<float>::max()) == 0x7BFFu, "A2 +FLT_MAX saturates finite");
        check(to_half_keep_nf_bits(-std::numeric_limits<float>::max()) == 0xFBFFu, "A2 -FLT_MAX saturates finite");

        // Signed zeros & underflow
        check(to_half_keep_nf_bits(+0.0f) == 0x0000u, "A2 +0.0 exact");
        check(to_half_keep_nf_bits(-0.0f) == 0x8000u, "A2 -0.0 preserves sign");
        check(to_half_keep_nf_bits(+1e-12f) == 0x0000u, "A2 +underflow -> +0.0");
        check(to_half_keep_nf_bits(-1e-12f) == 0x8000u, "A2 -underflow -> -0.0");
        // Smallest positive/negative FP16 subnormal: 2^-24 = 5.960464477539063e-8f
        check(to_half_keep_nf_bits(5.960464477539063e-8f) == 0x0001u, "A2 +min subnormal 0x0001");
        check(to_half_keep_nf_bits(-5.960464477539063e-8f) == 0x8001u, "A2 -min subnormal 0x8001");
        // RNE ties-to-even around 1.0 (ULP in FP16 at 1.0 is 2^-10 = 1/1024)
        const float half_ulp = 1.0f / 2048.0f;
        check(to_half_keep_nf_bits(1.0f + half_ulp) == 0x3C00u, "A2 RNE tie to even (1.0 + 0.5 ulp -> 1.0)");
        check(to_half_keep_nf_bits(1.0f + 3.0f * half_ulp) == 0x3C02u, "A2 RNE tie to even (1.0 + 1.5 ulp -> 1.0+2 ulp)");
        check(to_half_keep_nf_bits(1.0f + 2.0f * half_ulp) == 0x3C01u, "A2 exact 1.0 + 1 ulp -> 0x3C01");

        // +/-Inf & +/-NaN class & sign preservation (vs clamp destroying +/-Inf!)
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float pos_nan = std::bit_cast<float>(0x7FC12345u);
        const float neg_nan = std::bit_cast<float>(0xFFC12345u);
        check(f16_is_pos_inf(to_half_keep_nf_bits(pos_inf)), "A2 +Inf preserved");
        check(f16_is_neg_inf(to_half_keep_nf_bits(neg_inf)), "A2 -Inf preserved");
        check(to_half_clamped_bits(pos_inf) == 0x7BFFu, "A2 contrast: clamp converts +Inf -> +65504");
        check(to_half_clamped_bits(neg_inf) == 0xFBFFu, "A2 contrast: clamp converts -Inf -> -65504");
        const uint16_t h_pnan = to_half_keep_nf_bits(pos_nan);
        const uint16_t h_nnan = to_half_keep_nf_bits(neg_nan);
        check(f16_is_nan(h_pnan) && !f16_sign_bit(h_pnan), "A2 +qNaN class+sign preserved");
        check(f16_is_nan(h_nnan) && f16_sign_bit(h_nnan), "A2 -qNaN class+sign preserved");
    }

    // 1b. Production gate predicates use_wide_verify_mt1 & use_grouped_mt1 (qwen4_xebit4_moe_fast.hpp).
    {
        for (int m : {1, 8, 15, 65, 128}) {
            check(!b70::qwen4_wide::use_wide_verify_mt1(m, 8, 512, 2048, 0, 256, 256, 0, 1),
                  "A2 use_wide_verify_mt1 refuses out-of-range M=" + std::to_string(m));
        }
        for (int m : {16, 17, 31, 32, 33, 48, 64}) {
            check(b70::qwen4_wide::use_wide_verify_mt1(m, 8, 512, 2048, 0, 256, 256, 0, 1),
                  "A2 use_wide_verify_mt1 accepts M=" + std::to_string(m) + " top_k=8");
            check(b70::qwen4_wide::use_wide_verify_mt1(m, 6, 512, 2048, 0, 256, 256, 1, 2),
                  "A2 use_wide_verify_mt1 accepts M=" + std::to_string(m) + " top_k=6 forced_mt=1");
            check(!b70::qwen4_wide::use_wide_verify_mt1(m, 8, 512, 2048, 0, 256, 256, 2, 1),
                  "A2 use_wide_verify_mt1 refuses forced_mt=2 M=" + std::to_string(m));
            check(!b70::qwen4_wide::use_wide_verify_mt1(m, 8, 512, 2048, 0, 256, 256, 0, 2),
                  "A2 use_wide_verify_mt1 refuses chosen_mt=2 M=" + std::to_string(m));
            check(!b70::qwen4_wide::use_wide_verify_mt1(m, 4, 512, 2048, 0, 256, 256, 0, 1),
                  "A2 use_wide_verify_mt1 refuses top_k=4 M=" + std::to_string(m));
        }
        check(b70::qwen4_wide::use_grouped_mt1(16, 8, 512, 2048, 0, 256, 256, 0, 1), "A2 use_grouped_mt1(16) true");
        check(b70::qwen4_wide::use_grouped_mt1(32, 8, 512, 2048, 0, 256, 256, 0, 1), "A2 use_grouped_mt1(32) true");
        check(!b70::qwen4_wide::use_grouped_mt1(24, 8, 512, 2048, 0, 256, 256, 0, 1), "A2 use_grouped_mt1(24) false");
    }

    // 1c. GatherF16NfKernel host reference: ragged active, padded-row exact zeroing, guard sentinels.
    {
        constexpr int K = 256;
        constexpr size_t GUARD = 64;
        constexpr uint16_t SENTINEL = 0xDEADu;
        constexpr uint16_t PREFILL = 0xBEEFu;
        std::mt19937 rng(68601u);
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

        for (int active : {16, 17, 31, 32, 33, 48, 64}) {
            const int Msrc = 64;
            const int Mpad = active + 8;
            std::vector<float> X(static_cast<size_t>(Msrc) * K);
            for (float& x : X) x = dist(rng);
            // Inject saturation, underflow, signed zero, Inf, NaN into row 0 and last active source row.
            X[0] = 65504.0f;
            X[1] = -65504.0f;
            X[2] = 65520.0f;
            X[3] = -1e20f;
            X[4] = -0.0f;
            X[5] = 1e-12f;
            X[6] = std::numeric_limits<float>::infinity();
            X[7] = -std::numeric_limits<float>::infinity();
            X[8] = std::bit_cast<float>(0x7FC01234u);
            X[9] = std::bit_cast<float>(0xFFC01234u);

            std::vector<int32_t> row_idx(static_cast<size_t>(Mpad), 0);
            for (int r = 0; r < active; ++r) row_idx[r] = (r * 7) % Msrc;
            // Poison out-of-range indices on padded rows to prove GatherF16NfKernel never dereferences them!
            for (int r = active; r < Mpad; ++r) row_idx[r] = 999999;

            std::vector<uint16_t> buf(GUARD + static_cast<size_t>(Mpad) * K + GUARD, SENTINEL);
            uint16_t* out = buf.data() + GUARD;
            std::fill(out, out + static_cast<size_t>(Mpad) * K, PREFILL);

            // Execute GatherF16NfKernel host mirror
            for (int pos = 0; pos < Mpad; ++pos) {
                const size_t dst = static_cast<size_t>(pos) * K;
                if (pos >= active) {
                    std::fill(out + dst, out + dst + K, uint16_t{0});
                } else {
                    const int src_row = row_idx[pos];
                    for (int k = 0; k < K; ++k) {
                        out[dst + k] = to_half_keep_nf_bits(X[static_cast<size_t>(src_row) * K + k]);
                    }
                }
            }

            bool ok = true;
            for (size_t g = 0; g < GUARD; ++g) {
                if (buf[g] != SENTINEL || buf[GUARD + static_cast<size_t>(Mpad) * K + g] != SENTINEL) ok = false;
            }
            for (int r = active; r < Mpad; ++r) {
                for (int k = 0; k < K; ++k) {
                    if (out[static_cast<size_t>(r) * K + k] != 0x0000u) ok = false;
                }
            }
            // Check row 0 (src_row = 0) special values
            if (out[0] != 0x7BFFu || out[1] != 0xFBFFu || out[2] != 0x7BFFu || out[3] != 0xFBFFu ||
                out[4] != 0x8000u || out[5] != 0x0000u || !f16_is_pos_inf(out[6]) || !f16_is_neg_inf(out[7]) ||
                !f16_is_nan(out[8]) || f16_sign_bit(out[8]) || !f16_is_nan(out[9]) || !f16_sign_bit(out[9])) {
                ok = false;
            }
            check(ok, "A2 host GatherF16NfKernel ragged active=" + std::to_string(active) + " + padded zero + guard");
        }
    }

    // 1d. MoeSwigluFwhtF16NfKernel<64> and <128> host reference + padded zero + guard + saturation vs Inf/NaN.
    {
        constexpr int FF = 512;
        constexpr size_t GUARD = 64;
        constexpr uint16_t SENTINEL = 0xCAFEu;
        std::mt19937 rng(68602u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<int8_t> signs(FF + 128);
        for (size_t i = 0; i < signs.size(); ++i) signs[i] = (rng() & 1u) ? int8_t{1} : int8_t{-1};

        auto run_block = [&](auto tag_block, int k_sign_off) {
            constexpr int BLOCK = decltype(tag_block)::value;
            const int active = 19, Mpad = active + 8;
            std::vector<float> gu_work(static_cast<size_t>(Mpad) * 2 * FF, 0.0f);
            for (int r = 0; r < active; ++r) {
                for (int c = 0; c < 2 * FF; ++c) gu_work[static_cast<size_t>(r) * 2 * FF + c] = dist(rng);
            }
            // Row 0 block 0: huge finite values -> post-FWHT exceeds 65504 -> must saturate finite!
            for (int c = 0; c < BLOCK; ++c) {
                gu_work[c] = 1000.0f;
                gu_work[FF + c] = 500.0f;
            }
            // Row 1 block 0: +Inf in up -> must propagate nonfinite (Inf or NaN, never finite 65504!)
            gu_work[static_cast<size_t>(1) * 2 * FF + 0] = 2.0f;
            gu_work[static_cast<size_t>(1) * 2 * FF + FF + 0] = std::numeric_limits<float>::infinity();
            // Padded rows: poison gu_work with NaN to prove padded rows are zeroed without reading gu_work!
            for (int r = active; r < Mpad; ++r) {
                for (int c = 0; c < 2 * FF; ++c)
                    gu_work[static_cast<size_t>(r) * 2 * FF + c] = std::numeric_limits<float>::quiet_NaN();
            }

            std::vector<uint16_t> buf(GUARD + static_cast<size_t>(Mpad) * FF + GUARD, SENTINEL);
            uint16_t* out = buf.data() + GUARD;
            std::fill(out, out + static_cast<size_t>(Mpad) * FF, uint16_t{0x5555u});

            const int n_blks = FF / BLOCK;
            for (int row = 0; row < Mpad; ++row) {
                const size_t dst = static_cast<size_t>(row) * FF;
                if (row >= active) {
                    std::fill(out + dst, out + dst + FF, uint16_t{0});
                    continue;
                }
                for (int blk = 0; blk < n_blks; ++blk) {
                    const int k0 = blk * BLOCK;
                    const size_t src = static_cast<size_t>(row) * 2 * FF + k0;
                    float v[BLOCK];
                    for (int i = 0; i < BLOCK; ++i) {
                        const float g = gu_work[src + i];
                        const float u = gu_work[src + FF + i];
                        v[i] = (g / (1.0f + std::exp(-g))) * u;
                    }
                    fwht_inplace_ref<BLOCK>(v, signs.data() + k_sign_off + k0);
                    for (int i = 0; i < BLOCK; ++i) out[dst + k0 + i] = to_half_keep_nf_bits(v[i]);
                }
            }

            bool ok = true;
            for (size_t g = 0; g < GUARD; ++g) {
                if (buf[g] != SENTINEL || buf[GUARD + static_cast<size_t>(Mpad) * FF + g] != SENTINEL) ok = false;
            }
            for (int r = active; r < Mpad; ++r) {
                for (int c = 0; c < FF; ++c) if (out[static_cast<size_t>(r) * FF + c] != 0u) ok = false;
            }
            // Row 0 block 0: every output must be finite (no Inf/NaN), and at least one saturated to +/-65504.
            bool saw_sat = false;
            for (int c = 0; c < BLOCK; ++c) {
                const uint16_t h = out[c];
                if (f16_is_pos_inf(h) || f16_is_neg_inf(h) || f16_is_nan(h)) ok = false;
                if (h == 0x7BFFu || h == 0xFBFFu) saw_sat = true;
            }
            if (!saw_sat) ok = false;
            // Row 1 block 0: every element touched by FWHT from +Inf must be nonfinite (Inf or NaN).
            for (int c = 0; c < BLOCK; ++c) {
                const uint16_t h = out[static_cast<size_t>(1) * FF + c];
                if (!(f16_is_pos_inf(h) || f16_is_neg_inf(h) || f16_is_nan(h))) ok = false;
            }
            check(ok, "A2 host MoeSwigluFwhtF16NfKernel BLOCK=" + std::to_string(BLOCK) +
                          " k_sign_off=" + std::to_string(k_sign_off));
        };
        run_block(std::integral_constant<int, 64>{}, 0);
        run_block(std::integral_constant<int, 128>{}, 128);
    }

    // 1e. Grouped routing with nonuniform weights & repeated experts (both within same token and across tokens).
    {
        constexpr int M = 17, TOP_K = 6, E = 64, N_EXP = 16, TILE = 8;
        std::mt19937 rng(68603u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> X(static_cast<size_t>(M) * E);
        std::vector<float> W(static_cast<size_t>(N_EXP) * E * E);
        for (float& x : X) x = dist(rng);
        for (float& w : W) w = dist(rng) * 0.25f;

        std::vector<int32_t> exp_ids(static_cast<size_t>(M) * TOP_K);
        std::vector<float> exp_wts(static_cast<size_t>(M) * TOP_K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < TOP_K; ++k) {
                // Deliberately repeat experts within a token (e.g. slots 0 & 1 share expert) and across tokens.
                int eid = (k == 1) ? exp_ids[static_cast<size_t>(m) * TOP_K + 0] : ((m * 3 + k * 5) % N_EXP);
                exp_ids[static_cast<size_t>(m) * TOP_K + k] = eid;
                // Nonuniform weights: zero, tiny, negative, large
                const float pattern[6] = {0.0f, 0.73f, -0.15f, 1.42f, 0.05f, 0.31f};
                exp_wts[static_cast<size_t>(m) * TOP_K + k] = pattern[(m + k) % 6];
            }
        }

        // Build grouped tile plan (mirrors launch_moe_group_plan + GroupedMoeMt1 + launch_moe_weighted_reduce).
        std::vector<std::vector<int>> buckets(N_EXP);
        for (int s = 0; s < M * TOP_K; ++s) buckets[exp_ids[s]].push_back(s);
        std::vector<int> sorted_tok, slot_to_pos(M * TOP_K, -1), tile_exp, tile_start, tile_len;
        for (int e = 0; e < N_EXP; ++e) {
            int start = static_cast<int>(sorted_tok.size());
            for (int s : buckets[e]) {
                slot_to_pos[s] = static_cast<int>(sorted_tok.size());
                sorted_tok.push_back(s / TOP_K);
            }
            const int cnt = static_cast<int>(buckets[e].size());
            for (int off = 0; off < cnt; off += TILE) {
                tile_exp.push_back(e);
                tile_start.push_back(start + off);
                tile_len.push_back(std::min(TILE, cnt - off));
            }
        }
        const int active_pairs = static_cast<int>(sorted_tok.size());
        std::vector<float> work(static_cast<size_t>(active_pairs) * E, 0.0f);
        for (size_t t = 0; t < tile_exp.size(); ++t) {
            const int e = tile_exp[t], r0 = tile_start[t], len = tile_len[t];
            for (int i = 0; i < len; ++i) {
                const int tok = sorted_tok[r0 + i];
                for (int n = 0; n < E; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < E; ++k) {
                        acc += static_cast<double>(X[static_cast<size_t>(tok) * E + k]) *
                               static_cast<double>(W[(static_cast<size_t>(e) * E + n) * E + k]);
                    }
                    work[static_cast<size_t>(r0 + i) * E + n] = static_cast<float>(acc);
                }
            }
        }
        std::vector<float> out_grp(static_cast<size_t>(M) * E, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < E; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < TOP_K; ++k) {
                    const int pos = slot_to_pos[m * TOP_K + k];
                    acc += work[static_cast<size_t>(pos) * E + n] * exp_wts[m * TOP_K + k];
                }
                out_grp[static_cast<size_t>(m) * E + n] = acc;
            }
        }

        // Direct FP64 ungrouped reference
        double max_err = 0.0;
        bool all_finite = true;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < E; ++n) {
                double ref = 0.0;
                for (int k = 0; k < TOP_K; ++k) {
                    const int e = exp_ids[m * TOP_K + k];
                    double dot = 0.0;
                    for (int j = 0; j < E; ++j) {
                        dot += static_cast<double>(X[static_cast<size_t>(m) * E + j]) *
                               static_cast<double>(W[(static_cast<size_t>(e) * E + n) * E + j]);
                    }
                    ref += dot * static_cast<double>(exp_wts[m * TOP_K + k]);
                }
                if (!update_max_abs_err_finite(max_err, ref, static_cast<double>(out_grp[static_cast<size_t>(m) * E + n]))) {
                    all_finite = false;
                }
            }
        }
        check(all_finite && std::isfinite(max_err) && max_err < 1e-5,
              "A2 grouped routing nonuniform weights + repeated experts max_err=" + std::to_string(max_err));
    }
}

// ============================================================================
// Suite 2 (Host): W39 A3 — HeadPackT<true> & launch_head_q8p contract/reference
// ============================================================================

inline bool head_q8p_contract_ok(bool enabled, bool in_order, int M, int n,
                                 const void* w, const void* x, const void* scratch, const void* y) {
    constexpr int kMinRows = 9, kMaxRows = 64;
    const auto a64 = [](const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    return enabled && in_order && M >= kMinRows && M <= kMaxRows &&
           a64(w) && a64(x) && a64(scratch) && y != nullptr &&
           (reinterpret_cast<uintptr_t>(y) & 15u) == 0u &&
           n >= 65536 && (n % 16) == 0;
}

void run_host_a3_tests() {
    alignas(64) uint8_t w_dummy[64]{};
    alignas(64) float x_dummy[64]{};
    alignas(64) uint16_t s_dummy[64]{};
    alignas(64) float y_dummy[64]{};

    // 2a. M=8/9/64/65 and full-vocab vs shortlist refusal matrix.
    check(!head_q8p_contract_ok(true, true, 8, 65536, w_dummy, x_dummy, s_dummy, y_dummy), "A3 M=8 refused");
    check(head_q8p_contract_ok(true, true, 9, 65536, w_dummy, x_dummy, s_dummy, y_dummy), "A3 M=9 full-vocab accepted");
    check(head_q8p_contract_ok(true, true, 64, 248320, w_dummy, x_dummy, s_dummy, y_dummy), "A3 M=64 full-vocab accepted");
    check(!head_q8p_contract_ok(true, true, 65, 65536, w_dummy, x_dummy, s_dummy, y_dummy), "A3 M=65 refused");
    check(!head_q8p_contract_ok(true, true, 16, 1024, w_dummy, x_dummy, s_dummy, y_dummy), "A3 shortlist n=1024 refused");
    check(!head_q8p_contract_ok(true, true, 16, 16384, w_dummy, x_dummy, s_dummy, y_dummy), "A3 shortlist n=16384 refused");
    check(!head_q8p_contract_ok(true, true, 16, 65520, w_dummy, x_dummy, s_dummy, y_dummy), "A3 shortlist n=65520 refused");
    check(!head_q8p_contract_ok(true, true, 16, 65540, w_dummy, x_dummy, s_dummy, y_dummy), "A3 n%16!=0 refused");
    check(!head_q8p_contract_ok(true, false, 16, 65536, w_dummy, x_dummy, s_dummy, y_dummy), "A3 out-of-order refused");
    check(!head_q8p_contract_ok(false, true, 16, 65536, w_dummy, x_dummy, s_dummy, y_dummy), "A3 disabled env refused");
    check(!head_q8p_contract_ok(true, true, 16, 65536, w_dummy + 16, x_dummy, s_dummy, y_dummy), "A3 unaligned w refused");
    check(!head_q8p_contract_ok(true, true, 16, 65536, w_dummy, x_dummy, s_dummy, reinterpret_cast<const uint8_t*>(y_dummy) + 4),
          "A3 unaligned y refused");

    // 2b. HeadPackT<true> + HeadQ8P nonfinite propagation vs HeadPackT<false> clamping.
    constexpr int M = 9, K = 2048, N = 32;
    std::mt19937 rng(68604u);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> ddist(0.01f, 0.05f);

    std::vector<int8_t> wq(static_cast<size_t>(N) * K);
    std::vector<uint16_t> wd(static_cast<size_t>(N) * (K / 32));
    for (int8_t& q : wq) q = static_cast<int8_t>(qdist(rng));
    // Guarantee non-zero first weight in every row so Inf/NaN at col 0 cannot multiply by 0.
    for (int row = 0; row < N; ++row) {
        wq[static_cast<size_t>(row) * K + 0] = 3;
        wd[static_cast<size_t>(row) * (K / 32) + 0] = f32_to_f16_rne_bits(0.02f);
    }
    for (size_t i = 0; i < wd.size(); ++i) {
        if ((i % (K / 32)) != 0) wd[i] = f32_to_f16_rne_bits(ddist(rng));
    }

    std::vector<float> X(static_cast<size_t>(M) * K);
    for (float& x : X) x = xdist(rng);
    // Row 0: normal finite; Row 1: huge finite (>65504 saturates); Row 2: +Inf; Row 3: -Inf; Row 4: qNaN.
    X[static_cast<size_t>(1) * K + 0] = 1e10f;
    X[static_cast<size_t>(2) * K + 0] = std::numeric_limits<float>::infinity();
    X[static_cast<size_t>(3) * K + 0] = -std::numeric_limits<float>::infinity();
    X[static_cast<size_t>(4) * K + 0] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> p_nf(static_cast<size_t>(M) * K);
    std::vector<uint16_t> p_cl(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < X.size(); ++i) {
        p_nf[i] = to_half_keep_nf_bits(X[i]);
        p_cl[i] = to_half_clamped_bits(X[i]);
    }
    auto eval_head_q8p = [&](const std::vector<uint16_t>& p, int m, int row) {
        float acc = 0.0f;
        for (int blk = 0; blk < K / 32; ++blk) {
            float partial = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int k = blk * 32 + j;
                partial += static_cast<float>(wq[static_cast<size_t>(row) * K + k]) *
                           b70::f16_bits_to_f32(p[static_cast<size_t>(m) * K + k]);
            }
            acc += partial * b70::f16_bits_to_f32(wd[static_cast<size_t>(row) * (K / 32) + blk]);
        }
        return acc;
    };

    // Row 0 matches FP64 reference tightly.
    double max_fin_err = 0.0;
    bool fin_ok = true;
    for (int row = 0; row < N; ++row) {
        double ref = 0.0;
        for (int blk = 0; blk < K / 32; ++blk) {
            double partial = 0.0;
            for (int j = 0; j < 32; ++j) {
                const int k = blk * 32 + j;
                partial += static_cast<double>(wq[static_cast<size_t>(row) * K + k]) *
                           static_cast<double>(X[k]);
            }
            ref += partial * static_cast<double>(b70::f16_bits_to_f32(wd[static_cast<size_t>(row) * (K / 32) + blk]));
        }
        if (!update_max_abs_err_finite(max_fin_err, ref, static_cast<double>(eval_head_q8p(p_nf, 0, row)))) {
            fin_ok = false;
        }
    }
    check(fin_ok && std::isfinite(max_fin_err) && max_fin_err < 0.05,
          "A3 finite HeadQ8P matches FP64 ref max_err=" + std::to_string(max_fin_err));

    // Row 1 (1e10 saturated to 65504) stays finite.
    check(std::isfinite(eval_head_q8p(p_nf, 1, 0)), "A3 HeadPackT<true> finite saturation stays finite");
    // Row 2 (+Inf) & Row 3 (-Inf) propagate Inf under HeadPackT<true>, while HeadPackT<false> wrongly clamps to finite!
    const float y_pinf_nf = eval_head_q8p(p_nf, 2, 0);
    const float y_ninf_nf = eval_head_q8p(p_nf, 3, 0);
    const float y_nan_nf  = eval_head_q8p(p_nf, 4, 0);
    check(std::isinf(y_pinf_nf) && y_pinf_nf > 0.0f, "A3 HeadPackT<true> propagates +Inf");
    check(std::isinf(y_ninf_nf) && y_ninf_nf < 0.0f, "A3 HeadPackT<true> propagates -Inf");
    check(std::isnan(y_nan_nf), "A3 HeadPackT<true> propagates NaN");
    check(std::isfinite(eval_head_q8p(p_cl, 2, 0)), "A3 contrast: HeadPackT<false> silently clamps +Inf to finite");
}

// ============================================================================
// Suite 3 (Host): W42 Row-Table QSA — Real Production Guards + Split-K Causal
// ============================================================================

void run_host_w42_qsa_tests() {
    namespace qf = b70::qwen4_wide::fast;

    // 3a. Exhaustive validation against REAL production b70::qwen4_wide::fast::validate_verify_launch & fill_verify_row_table.
    alignas(64) uint8_t k_buf[256]{}, v_buf[256]{};
#ifdef B70_SHARED_HOST_ONLY
    alignas(64) uint16_t k_sc_buf[64]{}, v_sc_buf[64]{};
#else
    alignas(64) sycl::half k_sc_buf[64]{}, v_sc_buf[64]{};
#endif
    alignas(64) float q_buf[256]{}, o_buf[256]{};

    auto make_base_args = [&](int kv_heads, int splits, int slot_ctx, bool q8) {
        qf::Args a{};
        a.query = q_buf;
        a.k = k_buf;
        a.v = v_buf;
        a.k_sc = q8 ? k_sc_buf : nullptr;
        a.v_sc = q8 ? v_sc_buf : nullptr;
        a.slot_ctx = slot_ctx;
        a.kv_heads = kv_heads;
        a.splits = splits;
        a.scale = 1.0f / 16.0f;
        a.out = o_buf;
        return a;
    };

    // Slot lower & upper bounds (#686 W42 fix!) across start, middle, and end row indices.
    {
        constexpr int max_slots = 8, slot_ctx = 128, rows = 16, kv_heads = 2, heads = 16, splits = 4;
        const size_t req = qf::scratch_floats(rows, heads, splits);
        std::vector<float> scratch(req, 123.5f);
        std::vector<int32_t> slots(rows, 0), pos(rows, 10);
        for (int i = 0; i < rows; ++i) {
            slots[i] = i % max_slots;
            pos[i] = (i * 7) % slot_ctx;
        }
        qf::RowTable tbl{};
        qf::Args a = make_base_args(kv_heads, splits, slot_ctx, true);
        check(qf::validate_verify_launch<true>(true, rows, heads, a, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
              "W42 QSA valid baseline accepted");
        check(tbl.slot[0] == 0 && tbl.slot[7] == 7 && tbl.pos[15] == (15 * 7) % slot_ctx, "W42 QSA RowTable populated");

        // Slot upper bound: slot == max_slots and slot > max_slots at first, middle, last row.
        for (int bad_idx : {0, rows / 2, rows - 1}) {
            auto bad_slots = slots;
            bad_slots[bad_idx] = max_slots;
            qf::Args a2 = make_base_args(kv_heads, splits, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, bad_slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA refuses slot==max_slots at idx=" + std::to_string(bad_idx));

            bad_slots[bad_idx] = max_slots + 5;
            a2 = make_base_args(kv_heads, splits, slot_ctx, false);
            check(!qf::validate_verify_launch<false>(true, rows, heads, a2, bad_slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA refuses slot>max_slots at idx=" + std::to_string(bad_idx));

            bad_slots[bad_idx] = -1;
            a2 = make_base_args(kv_heads, splits, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, bad_slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA refuses slot<0 at idx=" + std::to_string(bad_idx));
        }

        // max_slots <= 0 fail-closed
        {
            qf::Args a2 = make_base_args(kv_heads, splits, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, slots.data(), pos.data(), scratch.data(), req, 0, tbl),
                  "W42 QSA refuses max_slots==0");
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, slots.data(), pos.data(), scratch.data(), req, -4, tbl),
                  "W42 QSA refuses max_slots<0");
        }

        // Position bounds: pos < 0 and pos >= slot_ctx
        {
            auto bad_pos = pos;
            bad_pos[rows - 1] = -1;
            qf::Args a2 = make_base_args(kv_heads, splits, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, slots.data(), bad_pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA refuses pos<0");
            bad_pos[rows - 1] = slot_ctx;
            check(!qf::validate_verify_launch<true>(true, rows, heads, a2, slots.data(), bad_pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA refuses pos==slot_ctx");
        }

        // Scratch exact required - 1 (refusal WITHOUT touching scratch) vs exact required
        {
            constexpr float SENT = -777.25f;
            std::vector<float> s_short(req, SENT);
            qf::Args a2 = make_base_args(kv_heads, splits, slot_ctx, true);
            const bool accepted = qf::validate_verify_launch<true>(
                true, rows, heads, a2, slots.data(), pos.data(), s_short.data(), req - 1, max_slots, tbl);
            bool untouched = true;
            for (float v : s_short) if (v != SENT) untouched = false;
            check(!accepted && untouched, "W42 QSA scratch required-1 refused without write");
        }

        // M=64 cap (rows=64 accepted, rows=0 and rows=65 refused)
        {
            std::vector<int32_t> s65(65, 0), p65(65, 5);
            const size_t req64 = qf::scratch_floats(64, 8, 2);
            std::vector<float> scr64(req64, 0.0f);
            qf::Args a64 = make_base_args(2, 2, slot_ctx, false);
            check(qf::validate_verify_launch<false>(true, 64, 8, a64, s65.data(), p65.data(), scr64.data(), req64, max_slots, tbl),
                  "W42 QSA M=64 accepted (GQA4, FP16)");
            qf::Args a65 = make_base_args(2, 2, slot_ctx, false);
            check(!qf::validate_verify_launch<false>(true, 65, 8, a65, s65.data(), p65.data(), scr64.data(), req64 * 2, max_slots, tbl),
                  "W42 QSA M=65 refused (>RowTable::kMax)");
            qf::Args a0 = make_base_args(2, 2, slot_ctx, false);
            check(!qf::validate_verify_launch<false>(true, 0, 8, a0, s65.data(), p65.data(), scr64.data(), req64, max_slots, tbl),
                  "W42 QSA M=0 refused");
        }

        // Q8/FP16 & GQA4/8 & alignment & queue-order dispatch guards
        {
            qf::Args a_gqa4 = make_base_args(2, 2, slot_ctx, true);
            check(qf::validate_verify_launch<true>(true, rows, 8, a_gqa4, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA GQA4 Q8 accepted");
            qf::Args a_gqa6 = make_base_args(2, 2, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, 12, a_gqa6, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA GQA6 refused");
            qf::Args a_q8_nullsc = make_base_args(2, 2, slot_ctx, false); // k_sc/v_sc == nullptr
            check(!qf::validate_verify_launch<true>(true, rows, 16, a_q8_nullsc, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA Q8_KV with null scales refused");
            check(qf::validate_verify_launch<false>(true, rows, 16, a_q8_nullsc, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA FP16_KV with null scales accepted");
            qf::Args a_oo = make_base_args(2, 2, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(false, rows, 16, a_oo, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA out-of-order queue refused");
            qf::Args a_unalign = make_base_args(2, 2, slot_ctx, true);
            a_unalign.k = k_buf + 32;  // not 64B aligned
            check(!qf::validate_verify_launch<true>(true, rows, 16, a_unalign, slots.data(), pos.data(), scratch.data(), req, max_slots, tbl),
                  "W42 QSA unaligned k (32B) refused");
            qf::Args a_bad_splits = make_base_args(2, qf::kSplitLimit + 1, slot_ctx, true);
            check(!qf::validate_verify_launch<true>(true, rows, 16, a_bad_splits, slots.data(), pos.data(), scratch.data(), req * 8, max_slots, tbl),
                  "W42 QSA splits>kSplitLimit refused");
        }
    }

    // 3b. Ragged multi-slot split-K causal numerical reference with future-row poison (+Inf/NaN) + guard regions.
    auto run_splitk_ref = [&](bool q8_kv, int gqa, int rows) {
        constexpr int max_slots = 4, slot_ctx = 80, kv_heads = 2, HD = qf::kHD;
        const int heads = kv_heads * gqa;
        const int kv_dim = kv_heads * HD;
        std::mt19937 rng(68610u + static_cast<uint32_t>(rows * 17 + gqa + (q8_kv ? 1000 : 0)));
        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        std::uniform_int_distribution<int> q8dist(-100, 100);
        std::uniform_real_distribution<float> sdist(0.005f, 0.02f);

        // Build ragged slots and positions (multiple rows per slot with distinct positions, plus untouched slot 3).
        std::vector<int32_t> slots(rows), pos(rows);
        int max_pos = 0;
        int slot_max_pos[max_slots] = {-1, -1, -1, -1};
        const int base_pos[3] = {5, 31, 52};
        int slot_count[3] = {0, 0, 0};
        for (int r = 0; r < rows; ++r) {
            const int sl = (r * 2 + (r / 7)) % 3;  // slots 0..2 active; slot 3 completely poisoned
            const int p = std::min(slot_ctx - 2, base_pos[sl] + slot_count[sl]);
            slot_count[sl]++;
            slots[r] = sl;
            pos[r] = p;
            max_pos = std::max(max_pos, p);
            slot_max_pos[sl] = std::max(slot_max_pos[sl], p);
        }
        const int splits = qf::verify_splits(rows, kv_heads, max_pos + 1);
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        const size_t kv_elems = static_cast<size_t>(max_slots) * slot_ctx * kv_dim;
        std::vector<int8_t> k_q8(q8_kv ? kv_elems : 1, 127), v_q8(q8_kv ? kv_elems : 1, 127);
        std::vector<uint16_t> k_sc(q8_kv ? kv_elems / 32 : 1, 0x7E00u), v_sc(q8_kv ? kv_elems / 32 : 1, 0x7E00u); // qNaN poison
        std::vector<uint16_t> k_f16(q8_kv ? 1 : kv_elems, 0x7E00u), v_f16(q8_kv ? 1 : kv_elems, 0x7E00u);        // qNaN poison

        // Populate ONLY [0..slot_max_pos[sl]] for each active slot; leave t > slot_max_pos[sl] and all of slot 3 poisoned!
        // Also remember per-row causal boundary: row r at pos[r] must NEVER read t > pos[r], even when another row in the same
        // slot has a larger pos! To verify per-row causal isolation, check against exact FP64 over [0..pos[r]].
        for (int sl = 0; sl < 3; ++sl) {
            for (int t = 0; t <= slot_max_pos[sl]; ++t) {
                const size_t row_off = (static_cast<size_t>(sl) * slot_ctx + t) * kv_dim;
                if (q8_kv) {
                    for (int d = 0; d < kv_dim; ++d) {
                        k_q8[row_off + d] = static_cast<int8_t>(q8dist(rng));
                        v_q8[row_off + d] = static_cast<int8_t>(q8dist(rng));
                    }
                    for (int b = 0; b < kv_dim / 32; ++b) {
                        k_sc[row_off / 32 + b] = f32_to_f16_rne_bits(sdist(rng));
                        v_sc[row_off / 32 + b] = f32_to_f16_rne_bits(sdist(rng));
                    }
                } else {
                    for (int d = 0; d < kv_dim; ++d) {
                        k_f16[row_off + d] = f32_to_f16_rne_bits(fdist(rng));
                        v_f16[row_off + d] = f32_to_f16_rne_bits(fdist(rng));
                    }
                }
            }
        }
        // For single-row slot 2 check, poison t == pos[r] + 1 explicitly with +Inf when no later row needs it.
        for (int sl = 0; sl < 3; ++sl) {
            const int poison_t = slot_max_pos[sl] + 1;
            if (poison_t < slot_ctx) {
                const size_t row_off = (static_cast<size_t>(sl) * slot_ctx + poison_t) * kv_dim;
                if (q8_kv) {
                    for (int b = 0; b < kv_dim / 32; ++b) {
                        k_sc[row_off / 32 + b] = 0x7C00u; // +Inf
                        v_sc[row_off / 32 + b] = 0x7E00u; // qNaN
                    }
                } else {
                    for (int d = 0; d < kv_dim; ++d) {
                        k_f16[row_off + d] = 0x7C00u;
                        v_f16[row_off + d] = 0x7E00u;
                    }
                }
            }
        }

        std::vector<float> query(static_cast<size_t>(rows) * heads * HD);
        for (float& q : query) q = fdist(rng);

        constexpr size_t GUARD = 64;
        constexpr float SENT = -999.75f;
        const size_t req = qf::scratch_floats(rows, heads, splits);
        std::vector<float> scratch_buf(GUARD + req + GUARD, SENT);
        std::vector<float> out_buf(GUARD + static_cast<size_t>(rows) * heads * HD + GUARD, SENT);
        float* scratch = scratch_buf.data() + GUARD;
        float* out = out_buf.data() + GUARD;

        // Validate via production RowTable builder.
        qf::RowTable tbl{};
        check(qf::fill_verify_row_table(rows, slot_ctx, max_slots, slots.data(), pos.data(), tbl),
              "W42 QSA host fill_verify_row_table valid M=" + std::to_string(rows));

        // Run split-K + merge mirroring Qwen4WideQsaSplitEsimdKernel + Qwen4WideQsaMergeEsimdKernel.
        float* vecs = scratch;
        float* stats = scratch + static_cast<size_t>(rows) * heads * splits * HD;
        auto load_kv = [&](bool is_v, int sl, int t, int kvh, int d) -> float {
            const size_t off = (static_cast<size_t>(sl) * slot_ctx + t) * kv_dim + static_cast<size_t>(kvh) * HD + d;
            if (q8_kv) {
                const int8_t q = is_v ? v_q8[off] : k_q8[off];
                const uint16_t sc = is_v ? v_sc[off / 32] : k_sc[off / 32];
                return static_cast<float>(q) * b70::f16_bits_to_f32(sc);
            }
            return b70::f16_bits_to_f32(is_v ? v_f16[off] : k_f16[off]);
        };

        for (int b = 0; b < rows; ++b) {
            const int sl = tbl.slot[b], len = tbl.pos[b] + 1;
            const int step = ((len + splits - 1) / splits + 15) & ~15;
            for (int kvh = 0; kvh < kv_heads; ++kvh) {
                for (int sp = 0; sp < splits; ++sp) {
                    const int begin = sp * step;
                    const int end = std::min(len, begin + step);
                    for (int h = 0; h < gqa; ++h) {
                        const size_t gh = static_cast<size_t>(b) * heads + kvh * gqa + h;
                        const size_t tile = gh * splits + sp;
                        if (begin >= end) {
                            std::fill(vecs + tile * HD, vecs + (tile + 1) * HD, 0.0f);
                            stats[tile * 2 + 0] = qf::kFloor;
                            stats[tile * 2 + 1] = 0.0f;
                            continue;
                        }
                        float m = qf::kFloor, l = 0.0f;
                        std::vector<float> acc(HD, 0.0f);
                        for (int t = begin; t < end; ++t) {
                            float dot = 0.0f;
                            for (int d = 0; d < HD; ++d) {
                                dot += query[gh * HD + d] * load_kv(false, sl, t, kvh, d);
                            }
                            const float sc = dot * scale;
                            const float nm = std::max(m, sc);
                            const float keep = std::exp(m - nm);
                            const float w = std::exp(sc - nm);
                            l = l * keep + w;
                            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * keep + w * load_kv(true, sl, t, kvh, d);
                            m = nm;
                        }
                        std::copy(acc.begin(), acc.end(), vecs + tile * HD);
                        stats[tile * 2 + 0] = m;
                        stats[tile * 2 + 1] = l;
                    }
                }
                // Merge splits
                for (int h = 0; h < gqa; ++h) {
                    const size_t gh = static_cast<size_t>(b) * heads + kvh * gqa + h;
                    float gm = qf::kFloor;
                    for (int sp = 0; sp < splits; ++sp) gm = std::max(gm, stats[(gh * splits + sp) * 2 + 0]);
                    float denom = 0.0f;
                    std::vector<float> w(splits, 0.0f);
                    for (int sp = 0; sp < splits; ++sp) {
                        const float sm = stats[(gh * splits + sp) * 2 + 0];
                        const float sl_v = stats[(gh * splits + sp) * 2 + 1];
                        w[sp] = (sl_v == 0.0f) ? 0.0f : std::exp(sm - gm);
                        denom += w[sp] * sl_v;
                    }
                    const float inv = denom == 0.0f ? 0.0f : 1.0f / denom;
                    for (int d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (int sp = 0; sp < splits; ++sp) acc += vecs[(gh * splits + sp) * HD + d] * (w[sp] * inv);
                        out[gh * HD + d] = acc;
                    }
                }
            }
        }

        // Compare against exact FP64 causal attention over [0..pos[b]] + check guard bands!
        bool guards_ok = true;
        for (size_t g = 0; g < GUARD; ++g) {
            if (scratch_buf[g] != SENT || scratch_buf[GUARD + req + g] != SENT ||
                out_buf[g] != SENT || out_buf[GUARD + static_cast<size_t>(rows) * heads * HD + g] != SENT) {
                guards_ok = false;
            }
        }
        double max_err = 0.0;
        bool all_finite = true;
        for (int b = 0; b < rows; ++b) {
            const int sl = slots[b], len = pos[b] + 1;
            for (int kvh = 0; kvh < kv_heads; ++kvh) {
                for (int h = 0; h < gqa; ++h) {
                    const size_t gh = static_cast<size_t>(b) * heads + kvh * gqa + h;
                    std::vector<double> scores(len);
                    double mx = -1e300;
                    for (int t = 0; t < len; ++t) {
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d)
                            dot += static_cast<double>(query[gh * HD + d]) * static_cast<double>(load_kv(false, sl, t, kvh, d));
                        scores[t] = dot * static_cast<double>(scale);
                        mx = std::max(mx, scores[t]);
                    }
                    double den = 0.0;
                    for (int t = 0; t < len; ++t) { scores[t] = std::exp(scores[t] - mx); den += scores[t]; }
                    for (int d = 0; d < HD; ++d) {
                        double ref = 0.0;
                        for (int t = 0; t < len; ++t) ref += (scores[t] / den) * static_cast<double>(load_kv(true, sl, t, kvh, d));
                        const float got = out[gh * HD + d];
                        if (!update_max_abs_err_finite(max_err, ref, static_cast<double>(got))) {
                            all_finite = false;
                        }
                    }
                }
            }
        }
        check(guards_ok && all_finite && std::isfinite(max_err) && max_err < 1e-4,
              "W42 host QSA split-K q8=" + std::to_string(q8_kv) + " gqa=" + std::to_string(gqa) +
              " M=" + std::to_string(rows) + " max_err=" + std::to_string(max_err));
    };

    for (int m : {16, 17, 31, 32, 33, 48, 64}) {
        run_splitk_ref(true, 8, m);
        run_splitk_ref(false, 4, m);
    }
}

// ============================================================================
// Suite 4 (Host): W42 PLE — BF16x2 Packed Input Reuse Across Consecutive Inputs
// ============================================================================

void run_host_w42_ple_tests() {
    constexpr int K = 128, N_KEY = 64, N_VAL = 96;
    std::mt19937 rng(68605u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    std::vector<uint16_t> w_key(static_cast<size_t>(N_KEY) * K);
    std::vector<uint16_t> w_val(static_cast<size_t>(N_VAL) * K);
    for (uint16_t& w : w_key) w = b70::bf_rn(dist(rng));
    for (uint16_t& w : w_val) w = b70::bf_rn(dist(rng));

    // Shared scratch pool reused across consecutive distinct inputs X1 -> X2 (mirrors gemv_xmx_pool).
    std::vector<uint16_t> packed_pool;

    auto run_bf16x2_gemm = [&](const std::vector<uint16_t>& W, const std::vector<float>& X,
                               std::vector<float>& Y, int N, int M, bool reuse_p) {
        const int Mpad = ((M + 15) / 16) * 16;
        const size_t plane = static_cast<size_t>(Mpad) * K;
        if (packed_pool.size() < 2 * plane) packed_pool.resize(2 * plane, 0xFFFFu);
        if (!reuse_p) {
            for (int m = 0; m < Mpad; ++m) {
                for (int k = 0; k < K; ++k) {
                    const float v = (m < M) ? X[static_cast<size_t>(m) * K + k] : 0.0f;
                    uint16_t a0 = 0, a1 = 0;
                    b70::bf16_split2(v, a0, a1);
                    packed_pool[0 * plane + static_cast<size_t>(m) * K + k] = a0;
                    packed_pool[1 * plane + static_cast<size_t>(m) * K + k] = a1;
                }
            }
        }
        Y.assign(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float wf = b70::bf16_bits_to_f32(W[static_cast<size_t>(n) * K + k]);
                    const float x0 = b70::bf16_bits_to_f32(packed_pool[0 * plane + static_cast<size_t>(m) * K + k]);
                    const float x1 = b70::bf16_bits_to_f32(packed_pool[1 * plane + static_cast<size_t>(m) * K + k]);
                    acc += wf * x0 + wf * x1;
                }
                Y[static_cast<size_t>(m) * N + n] = acc;
            }
        }
    };

    auto max_diff_fp64 = [&](const std::vector<uint16_t>& W, const std::vector<float>& X,
                             const std::vector<float>& Y, int N, int M) {
        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(b70::bf16_bits_to_f32(W[static_cast<size_t>(n) * K + k])) *
                           static_cast<double>(X[static_cast<size_t>(m) * K + k]);
                }
                const double got = static_cast<double>(Y[static_cast<size_t>(m) * N + n]);
                if (!update_max_abs_err_finite(max_err, ref, got)) {
                    return std::numeric_limits<double>::infinity();
                }
            }
        }
        return max_err;
    };

    for (int M : {16, 17, 31, 32, 33, 48, 64}) {
        std::vector<float> X1(static_cast<size_t>(M) * K), X2(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < X1.size(); ++i) {
            // Distinct magnitudes + opposite signs so stale plane leakage from X1 into X2 is unmistakable.
            X1[i] = 1.0f + 0.5f * dist(rng);
            X2[i] = -2.5f + 0.5f * dist(rng);
        }
        std::vector<float> yk1, yv1, yk2, yv2, yv_stale;
        run_bf16x2_gemm(w_key, X1, yk1, N_KEY, M, /*reuse_p=*/false);
        run_bf16x2_gemm(w_val, X1, yv1, N_VAL, M, /*reuse_p=*/true);
        // Deliberate negative control: reusing X1's packed plane for X2 produces huge error vs X2.
        run_bf16x2_gemm(w_val, X2, yv_stale, N_VAL, M, /*reuse_p=*/true);
        const double stale_err = max_diff_fp64(w_val, X2, yv_stale, N_VAL, M);

        // Actual W42 PLE sequence for X2: key refreshes packed BF16x2 (reuse_p=false), value reuses (reuse_p=true).
        run_bf16x2_gemm(w_key, X2, yk2, N_KEY, M, /*reuse_p=*/false);
        run_bf16x2_gemm(w_val, X2, yv2, N_VAL, M, /*reuse_p=*/true);

        const double ek1 = max_diff_fp64(w_key, X1, yk1, N_KEY, M);
        const double ev1 = max_diff_fp64(w_val, X1, yv1, N_VAL, M);
        const double ek2 = max_diff_fp64(w_key, X2, yk2, N_KEY, M);
        const double ev2 = max_diff_fp64(w_val, X2, yv2, N_VAL, M);
        check(std::isfinite(ek1) && std::isfinite(ev1) && std::isfinite(ek2) && std::isfinite(ev2) &&
              ek1 < 1e-3 && ev1 < 1e-3 && ek2 < 1e-3 && ev2 < 1e-3 &&
              std::isfinite(stale_err) && stale_err > 1.0,
              "W42 host PLE BF16x2 reuse M=" + std::to_string(M) +
              " ek2=" + std::to_string(ek2) + " ev2=" + std::to_string(ev2) +
              " stale_control=" + std::to_string(stale_err));

        if (M == 16) {
            // Explicit NaN / Inf negative controls proving the PLE comparator fails closed (never ignores NaN!).
            auto yk_one_nan = yk1;
            yk_one_nan[yk_one_nan.size() / 2] = std::numeric_limits<float>::quiet_NaN();
            const double e_one_nan = max_diff_fp64(w_key, X1, yk_one_nan, N_KEY, M);
            check(!std::isfinite(e_one_nan) && !(e_one_nan < 5e-3),
                  "W42 PLE comparator fail-closed negative control: single NaN rejected");

            std::vector<float> yk_all_nan(yk1.size(), std::numeric_limits<float>::quiet_NaN());
            const double e_all_nan = max_diff_fp64(w_key, X1, yk_all_nan, N_KEY, M);
            check(!std::isfinite(e_all_nan) && !(e_all_nan < 5e-3),
                  "W42 PLE comparator fail-closed negative control: all-NaN rejected");

            auto yk_inf = yk1;
            yk_inf[0] = std::numeric_limits<float>::infinity();
            const double e_inf = max_diff_fp64(w_key, X1, yk_inf, N_KEY, M);
            check(!std::isfinite(e_inf) && !(e_inf < 5e-3),
                  "W42 PLE comparator fail-closed negative control: +Inf rejected");

            // Also verify update_max_abs_err_finite rejects non-finite reference values.
            double ref_err = 0.0;
            const bool ref_ok = update_max_abs_err_finite(ref_err, std::numeric_limits<double>::quiet_NaN(), 0.0);
            check(!ref_ok && !std::isfinite(ref_err),
                  "W42 PLE comparator fail-closed negative control: NaN reference rejected");
        }
    }
}

#ifndef B70_SHARED_HOST_ONLY
// ============================================================================
// Live SYCL GPU Verification Suite (Arc Pro B70 Card 0 — M={16,17,31,32,33,48,64})
// ============================================================================

template <class T>
struct GuardedDevBuf {
    sycl::queue* q = nullptr;
    T* raw = nullptr;
    size_t guard = 0;
    size_t count = 0;
    T sentinel{};

    GuardedDevBuf(sycl::queue& q_, size_t count_, size_t guard_, T sentinel_)
        : q(&q_), guard(guard_), count(count_), sentinel(sentinel_) {
        // Ensure guard * sizeof(T) is 64B-aligned so data() stays strictly 64B-aligned!
        const size_t total = guard + count + guard;
        raw = sycl::aligned_alloc_device<T>(64, total, *q);
        std::vector<T> init(total, sentinel);
        q->memcpy(raw, init.data(), total * sizeof(T)).wait();
    }
    ~GuardedDevBuf() {
        if (raw && q) sycl::free(raw, *q);
    }
    GuardedDevBuf(const GuardedDevBuf&) = delete;
    GuardedDevBuf& operator=(const GuardedDevBuf&) = delete;

    T* data() { return raw + guard; }
    const T* data() const { return raw + guard; }

    void upload(const std::vector<T>& h) {
        q->memcpy(data(), h.data(), h.size() * sizeof(T)).wait();
    }
    void fill_active(T v) {
        std::vector<T> h(count, v);
        q->memcpy(data(), h.data(), count * sizeof(T)).wait();
    }
    std::vector<T> download_active() const {
        std::vector<T> h(count);
        q->memcpy(h.data(), data(), count * sizeof(T)).wait();
        return h;
    }
    bool guards_intact() const {
        std::vector<T> lo(guard), hi(guard);
        q->memcpy(lo.data(), raw, guard * sizeof(T)).wait();
        q->memcpy(hi.data(), raw + guard + count, guard * sizeof(T)).wait();
        for (size_t i = 0; i < guard; ++i) {
            if (std::memcmp(&lo[i], &sentinel, sizeof(T)) != 0 ||
                std::memcmp(&hi[i], &sentinel, sizeof(T)) != 0) return false;
        }
        return true;
    }
    bool active_equals(T expected) const {
        const auto h = download_active();
        for (const T& v : h) {
            if (std::memcmp(&v, &expected, sizeof(T)) != 0) return false;
        }
        return true;
    }
};

void run_gpu_a2_tests(sycl::queue& q) {
    using namespace b70::qwen4_wide;
    constexpr int K = 256, FF = 512;
    constexpr size_t GUARD_H = 64;   // 64 * 2B = 128B (64B-aligned)
    constexpr size_t GUARD_F = 64;   // 64 * 4B = 256B (64B-aligned)
    const uint16_t H_SENT = 0xDEADu;
    std::mt19937 rng(68621u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // Real GatherF16NfKernel across M={16,17,31,32,33,48,64} with ragged active counts + guard regions.
    for (int active : {16, 17, 31, 32, 33, 48, 64}) {
        const int Msrc = 64, Mpad = active + 8;
        std::vector<float> hX(static_cast<size_t>(Msrc) * K);
        for (float& x : hX) x = dist(rng);
        hX[0] = 65504.0f;
        hX[1] = -65504.0f;
        hX[2] = 65520.0f;
        hX[3] = -1e20f;
        hX[4] = -0.0f;
        hX[5] = 1e-12f;
        hX[6] = std::numeric_limits<float>::infinity();
        hX[7] = -std::numeric_limits<float>::infinity();
        hX[8] = std::bit_cast<float>(0x7FC01234u);
        hX[9] = std::bit_cast<float>(0xFFC01234u);

        std::vector<int32_t> hIdx(Mpad, 999999);
        for (int r = 0; r < active; ++r) hIdx[r] = (r * 7) % Msrc;
        std::vector<int32_t> hNum = {0, active};

        GuardedDevBuf<float> dX(q, hX.size(), GUARD_F, -123.0f);
        dX.upload(hX);
        GuardedDevBuf<int32_t> dIdx(q, hIdx.size(), GUARD_F, -1);
        dIdx.upload(hIdx);
        GuardedDevBuf<int32_t> dNum(q, 2, GUARD_F, 0);
        dNum.upload(hNum);
        GuardedDevBuf<uint16_t> dOut(q, static_cast<size_t>(Mpad) * K, GUARD_H, H_SENT);
        dOut.fill_active(0xBEEFu);

        const int total = Mpad * (K / 64);
        constexpr int wg = 8;
        const int global = ((total + wg - 1) / wg) * wg;
        q.parallel_for(
            sycl::nd_range<1>(global, wg),
            GatherF16NfKernel{dX.data(), dIdx.data(), dNum.data(),
                              reinterpret_cast<sycl::half*>(dOut.data()), Mpad, K}
        ).wait_and_throw();

        const auto hOut = dOut.download_active();
        bool ok = dOut.guards_intact();
        for (int r = 0; r < Mpad && ok; ++r) {
            for (int k = 0; k < K; ++k) {
                const uint16_t got = hOut[static_cast<size_t>(r) * K + k];
                if (r >= active) {
                    if (got != 0x0000u) { ok = false; break; }
                } else {
                    const uint16_t exp = to_half_keep_nf_bits(hX[static_cast<size_t>(hIdx[r]) * K + k]);
                    if (f16_is_nan(exp)) {
                        if (!f16_is_nan(got) || f16_sign_bit(got) != f16_sign_bit(exp)) { ok = false; break; }
                    } else if (got != exp) {
                        ok = false; break;
                    }
                }
            }
        }
        check(ok, "GPU A2 GatherF16NfKernel bit-exact + padded zero + guard active=" + std::to_string(active));
    }

    // Real MoeSwigluFwhtF16NfKernel<64> & <128> on GPU.
    std::vector<int8_t> hSigns(FF + 128);
    for (size_t i = 0; i < hSigns.size(); ++i) hSigns[i] = (rng() & 1u) ? int8_t{1} : int8_t{-1};
    GuardedDevBuf<int8_t> dSigns(q, hSigns.size(), 64, int8_t{0});
    dSigns.upload(hSigns);

    auto run_gpu_swiglu = [&](auto tag_block, int active, int k_sign_off) {
        constexpr int BLOCK = decltype(tag_block)::value;
        const int Mpad = active + 8;
        std::vector<float> hWork(static_cast<size_t>(Mpad) * 2 * FF, 0.0f);
        for (int r = 0; r < active; ++r) {
            for (int c = 0; c < 2 * FF; ++c) hWork[static_cast<size_t>(r) * 2 * FF + c] = dist(rng);
        }
        for (int c = 0; c < BLOCK; ++c) {
            hWork[c] = 1000.0f;
            hWork[FF + c] = 500.0f;
        }
        hWork[static_cast<size_t>(1) * 2 * FF + 0] = 2.0f;
        hWork[static_cast<size_t>(1) * 2 * FF + FF + 0] = std::numeric_limits<float>::infinity();
        for (int r = active; r < Mpad; ++r) {
            for (int c = 0; c < 2 * FF; ++c)
                hWork[static_cast<size_t>(r) * 2 * FF + c] = std::numeric_limits<float>::quiet_NaN();
        }
        GuardedDevBuf<float> dWork(q, hWork.size(), GUARD_F, -7.0f);
        dWork.upload(hWork);
        GuardedDevBuf<int32_t> dNum(q, 2, GUARD_F, 0);
        dNum.upload({0, active});
        GuardedDevBuf<uint16_t> dOut(q, static_cast<size_t>(Mpad) * FF, GUARD_H, H_SENT);
        dOut.fill_active(0x5555u);

        const int n_blks = FF / BLOCK;
        constexpr int wg = 8;
        const int global = ((Mpad * n_blks + wg - 1) / wg) * wg;
        q.parallel_for(
            sycl::nd_range<1>(global, wg),
            MoeSwigluFwhtF16NfKernel<BLOCK>{dWork.data(), dSigns.data(), dNum.data(),
                                            reinterpret_cast<sycl::half*>(dOut.data()),
                                            Mpad, FF, n_blks, k_sign_off}
        ).wait_and_throw();

        const auto hOut = dOut.download_active();
        bool ok = dOut.guards_intact();
        for (int r = active; r < Mpad && ok; ++r) {
            for (int c = 0; c < FF; ++c) if (hOut[static_cast<size_t>(r) * FF + c] != 0u) { ok = false; break; }
        }
        bool saw_sat = false;
        for (int c = 0; c < BLOCK && ok; ++c) {
            const uint16_t h = hOut[c];
            if (f16_is_pos_inf(h) || f16_is_neg_inf(h) || f16_is_nan(h)) ok = false;
            if (h == 0x7BFFu || h == 0xFBFFu) saw_sat = true;
        }
        if (!saw_sat) ok = false;
        for (int c = 0; c < BLOCK && ok; ++c) {
            const uint16_t h = hOut[static_cast<size_t>(1) * FF + c];
            if (!(f16_is_pos_inf(h) || f16_is_neg_inf(h) || f16_is_nan(h))) ok = false;
        }
        check(ok, "GPU A2 MoeSwigluFwhtF16NfKernel BLOCK=" + std::to_string(BLOCK) +
                      " active=" + std::to_string(active));
    };
    run_gpu_swiglu(std::integral_constant<int, 64>{}, 17, 0);
    run_gpu_swiglu(std::integral_constant<int, 128>{}, 33, 128);
}

void run_gpu_a3_tests(sycl::queue& q, sycl::queue& q_oo) {
    namespace wvp = b70::qwen4_wvp;
    constexpr int K = 2048, N_FULL = 65536;
    constexpr size_t GUARD_F = 64, GUARD_H = 64;
    std::mt19937 rng(68622u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    // Real HeadPackT<true> vs HeadPackT<false> across M={16,17,31,32,33,48,64}.
    for (int M : {16, 17, 31, 32, 33, 48, 64}) {
        std::vector<float> hX(static_cast<size_t>(M) * K);
        for (float& x : hX) x = xdist(rng);
        hX[0] = 65504.0f;
        hX[1] = 65520.0f;
        hX[2] = -1e12f;
        hX[3] = std::numeric_limits<float>::infinity();
        hX[4] = -std::numeric_limits<float>::infinity();
        hX[5] = std::bit_cast<float>(0x7FC05678u);
        hX[6] = -0.0f;

        GuardedDevBuf<float> dX(q, hX.size(), GUARD_F, -5.0f);
        dX.upload(hX);
        GuardedDevBuf<uint16_t> dPnf(q, hX.size(), GUARD_H, uint16_t{0xDEADu});
        GuardedDevBuf<uint16_t> dPcl(q, hX.size(), GUARD_H, uint16_t{0xDEADu});

        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 8, 8),
                       wvp::HeadPackT<true>(dX.data(), reinterpret_cast<sycl::half*>(dPnf.data()))).wait_and_throw();
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 8, 8),
                       wvp::HeadPackT<false>(dX.data(), reinterpret_cast<sycl::half*>(dPcl.data()))).wait_and_throw();

        const auto pnf = dPnf.download_active();
        const auto pcl = dPcl.download_active();
        const bool ok = dPnf.guards_intact() && dPcl.guards_intact() &&
                        pnf[0] == 0x7BFFu && pnf[1] == 0x7BFFu && pnf[2] == 0xFBFFu &&
                        f16_is_pos_inf(pnf[3]) && f16_is_neg_inf(pnf[4]) && f16_is_nan(pnf[5]) &&
                        pnf[6] == 0x8000u && pcl[3] == 0x7BFFu && pcl[4] == 0xFBFFu;
        check(ok, "GPU A3 HeadPackT<true> vs <false> M=" + std::to_string(M));
    }

    // Real launch_head_q8p on 64B-aligned full-vocab Q8_0_P weight [65536][2048] (~136 MiB).
    const size_t w_bytes = static_cast<size_t>(N_FULL) * K + static_cast<size_t>(N_FULL) * (K / 32) * sizeof(uint16_t);
    auto* dW = sycl::aligned_alloc_device<uint8_t>(64, w_bytes, q);
    {
        // Fill first 64 rows deterministically on host; zero remaining rows on device for speed.
        q.memset(dW, 0, w_bytes).wait();
        std::vector<int8_t> qrows(64u * K);
        std::vector<uint16_t> drows(64u * (K / 32));
        for (size_t i = 0; i < qrows.size(); ++i) qrows[i] = static_cast<int8_t>((static_cast<int>(i * 37u) % 21) - 10);
        for (int r = 0; r < 64; ++r) qrows[static_cast<size_t>(r) * K + 0] = 5;
        for (size_t i = 0; i < drows.size(); ++i) drows[i] = f32_to_f16_rne_bits(0.01f);
        q.memcpy(dW, qrows.data(), qrows.size()).wait();
        q.memcpy(dW + static_cast<size_t>(N_FULL) * K, drows.data(), drows.size() * sizeof(uint16_t)).wait();
    }

    GuardedDevBuf<float> dX64(q, 64u * K, GUARD_F, -3.0f);
    GuardedDevBuf<uint16_t> dScr64(q, 64u * K, GUARD_H, uint16_t{0xBEEFu});
    GuardedDevBuf<float> dY64(q, 64u * N_FULL, GUARD_F, -777.0f);

    // Explicit refusal checks: M=8, M=65, shortlist n=65520, out-of-order queue (must NOT write dY64!).
    dY64.fill_active(-888.0f);
    check(!wvp::launch_head_q8p(q, dW, dX64.data(), reinterpret_cast<sycl::half*>(dScr64.data()), dY64.data(), N_FULL, 8),
          "GPU A3 launch_head_q8p refuses M=8");
    check(!wvp::launch_head_q8p(q, dW, dX64.data(), reinterpret_cast<sycl::half*>(dScr64.data()), dY64.data(), N_FULL, 65),
          "GPU A3 launch_head_q8p refuses M=65");
    check(!wvp::launch_head_q8p(q, dW, dX64.data(), reinterpret_cast<sycl::half*>(dScr64.data()), dY64.data(), 65520, 16),
          "GPU A3 launch_head_q8p refuses shortlist n=65520");
    check(!wvp::launch_head_q8p(q_oo, dW, dX64.data(), reinterpret_cast<sycl::half*>(dScr64.data()), dY64.data(), N_FULL, 16),
          "GPU A3 launch_head_q8p refuses out-of-order queue");
    check(dY64.active_equals(-888.0f) && dY64.guards_intact(), "GPU A3 refused launches did not touch output");

    // Live full-vocab dispatch confirmation across M={9,16,17,31,32,33,48,64}.
    std::vector<float> hX64(64u * K, 0.25f);
    hX64[static_cast<size_t>(1) * K + 0] = 1e10f;
    hX64[static_cast<size_t>(2) * K + 0] = std::numeric_limits<float>::infinity();
    hX64[static_cast<size_t>(3) * K + 0] = std::numeric_limits<float>::quiet_NaN();
    dX64.upload(hX64);

    for (int M : {9, 16, 17, 31, 32, 33, 48, 64}) {
        GuardedDevBuf<float> dY(q, static_cast<size_t>(M) * N_FULL, GUARD_F, -777.0f);
        const bool launched = wvp::launch_head_q8p(
            q, dW, dX64.data(), reinterpret_cast<sycl::half*>(dScr64.data()), dY.data(), N_FULL, M);
        q.wait_and_throw();
        std::vector<float> row0(16), row1(16), row2(16), row3(16);
        q.memcpy(row0.data(), dY.data() + 0u * N_FULL, 16 * sizeof(float)).wait();
        q.memcpy(row1.data(), dY.data() + 1u * N_FULL, 16 * sizeof(float)).wait();
        q.memcpy(row2.data(), dY.data() + 2u * N_FULL, 16 * sizeof(float)).wait();
        q.memcpy(row3.data(), dY.data() + 3u * N_FULL, 16 * sizeof(float)).wait();
        const bool ok = launched && dY.guards_intact() && dScr64.guards_intact() &&
                        std::isfinite(row0[0]) && std::isfinite(row1[0]) &&
                        std::isinf(row2[0]) && row2[0] > 0.0f && std::isnan(row3[0]);
        check(ok, "GPU A3 launch_head_q8p live dispatch+nonfinite M=" + std::to_string(M));
    }
    sycl::free(dW, q);
}

void run_gpu_w42_qsa_tests(sycl::queue& q, sycl::queue& q_oo) {
    namespace qf = b70::qwen4_wide::fast;
    constexpr int max_slots = 4, slot_ctx = 80, kv_heads = 2, HD = qf::kHD;
    constexpr int kv_dim = kv_heads * HD;
    constexpr size_t GUARD_F = 64;
    std::mt19937 rng(68623u);
    std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);
    std::uniform_int_distribution<int> q8dist(-90, 90);
    std::uniform_real_distribution<float> sdist(0.005f, 0.02f);

    auto run_one = [&](bool q8_kv, int gqa, int rows) {
        const int heads = kv_heads * gqa;
        std::vector<int32_t> slots(rows), pos(rows);
        int max_pos = 0, slot_max_pos[max_slots] = {-1, -1, -1, -1}, slot_cnt[3] = {0, 0, 0};
        const int base_pos[3] = {6, 28, 49};
        for (int r = 0; r < rows; ++r) {
            const int sl = (r * 2 + (r / 7)) % 3;
            const int p = std::min(slot_ctx - 2, base_pos[sl] + slot_cnt[sl]++);
            slots[r] = sl;
            pos[r] = p;
            max_pos = std::max(max_pos, p);
            slot_max_pos[sl] = std::max(slot_max_pos[sl], p);
        }
        const int splits = qf::verify_splits(rows, kv_heads, max_pos + 1);
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const size_t kv_elems = static_cast<size_t>(max_slots) * slot_ctx * kv_dim;

        std::vector<int8_t> hKq8(q8_kv ? kv_elems : 64, 127), hVq8(q8_kv ? kv_elems : 64, 127);
        std::vector<uint16_t> hKsc(q8_kv ? kv_elems / 32 : 64, 0x7E00u), hVsc(q8_kv ? kv_elems / 32 : 64, 0x7E00u);
        std::vector<uint16_t> hKf16(q8_kv ? 64 : kv_elems, 0x7E00u), hVf16(q8_kv ? 64 : kv_elems, 0x7E00u);
        for (int sl = 0; sl < 3; ++sl) {
            for (int t = 0; t <= slot_max_pos[sl]; ++t) {
                const size_t row_off = (static_cast<size_t>(sl) * slot_ctx + t) * kv_dim;
                if (q8_kv) {
                    for (int d = 0; d < kv_dim; ++d) {
                        hKq8[row_off + d] = static_cast<int8_t>(q8dist(rng));
                        hVq8[row_off + d] = static_cast<int8_t>(q8dist(rng));
                    }
                    for (int b = 0; b < kv_dim / 32; ++b) {
                        hKsc[row_off / 32 + b] = f32_to_f16_rne_bits(sdist(rng));
                        hVsc[row_off / 32 + b] = f32_to_f16_rne_bits(sdist(rng));
                    }
                } else {
                    for (int d = 0; d < kv_dim; ++d) {
                        hKf16[row_off + d] = f32_to_f16_rne_bits(fdist(rng));
                        hVf16[row_off + d] = f32_to_f16_rne_bits(fdist(rng));
                    }
                }
            }
        }
        std::vector<float> hQ(static_cast<size_t>(rows) * heads * HD);
        for (float& x : hQ) x = fdist(rng);

        GuardedDevBuf<float> dQ(q, hQ.size(), GUARD_F, -11.0f);
        dQ.upload(hQ);
        GuardedDevBuf<int8_t> dKq8(q, hKq8.size(), 64, int8_t{0}), dVq8(q, hVq8.size(), 64, int8_t{0});
        GuardedDevBuf<uint16_t> dKsc(q, hKsc.size(), 64, uint16_t{0}), dVsc(q, hVsc.size(), 64, uint16_t{0});
        GuardedDevBuf<uint16_t> dKf16(q, hKf16.size(), 64, uint16_t{0}), dVf16(q, hVf16.size(), 64, uint16_t{0});
        if (q8_kv) { dKq8.upload(hKq8); dVq8.upload(hVq8); dKsc.upload(hKsc); dVsc.upload(hVsc); }
        else       { dKf16.upload(hKf16); dVf16.upload(hVf16); }

        const size_t req = qf::scratch_floats(rows, heads, splits);
        GuardedDevBuf<float> dScr(q, req, GUARD_F, -999.5f);
        GuardedDevBuf<float> dOut(q, static_cast<size_t>(rows) * heads * HD, GUARD_F, -999.5f);

        qf::Args a{};
        a.query = dQ.data();
        a.k = q8_kv ? static_cast<const void*>(dKq8.data()) : static_cast<const void*>(dKf16.data());
        a.v = q8_kv ? static_cast<const void*>(dVq8.data()) : static_cast<const void*>(dVf16.data());
        a.k_sc = q8_kv ? reinterpret_cast<const sycl::half*>(dKsc.data()) : nullptr;
        a.v_sc = q8_kv ? reinterpret_cast<const sycl::half*>(dVsc.data()) : nullptr;
        a.slot_ctx = slot_ctx;
        a.kv_heads = kv_heads;
        a.splits = splits;
        a.scale = scale;
        a.out = dOut.data();

        auto dispatch = [&](sycl::queue& qq, int r_, int h_, const int32_t* sl_, const int32_t* po_, size_t cap_, int ms_) {
            return q8_kv ? qf::try_launch_verify<true>(qq, r_, h_, a, sl_, po_, dScr.data(), cap_, ms_)
                         : qf::try_launch_verify<false>(qq, r_, h_, a, sl_, po_, dScr.data(), cap_, ms_);
        };

        // Explicit refusal tests on M==16: scratch req-1, slot==max_slots, slot==-1, out-of-order queue.
        if (rows == 16) {
            dScr.fill_active(-555.0f);
            dOut.fill_active(-555.0f);
            auto bad_slots = slots;
            bad_slots[rows - 1] = max_slots;
            check(!dispatch(q, rows, heads, bad_slots.data(), pos.data(), req, max_slots), "GPU W42 QSA refuses slot==max_slots");
            bad_slots[0] = -1;
            check(!dispatch(q, rows, heads, bad_slots.data(), pos.data(), req, max_slots), "GPU W42 QSA refuses slot<0");
            check(!dispatch(q, rows, heads, slots.data(), pos.data(), req - 1, max_slots), "GPU W42 QSA refuses scratch req-1");
            check(!dispatch(q_oo, rows, heads, slots.data(), pos.data(), req, max_slots), "GPU W42 QSA refuses out-of-order");
            check(dScr.active_equals(-555.0f) && dOut.active_equals(-555.0f) && dScr.guards_intact() && dOut.guards_intact(),
                  "GPU W42 QSA refused calls did not write scratch or output");
        }

        // Real GPU launch with explicit dispatch confirmation (must return true!).
        const bool launched = dispatch(q, rows, heads, slots.data(), pos.data(), req, max_slots);
        q.wait_and_throw();
        const auto hOut = dOut.download_active();

        auto load_kv = [&](bool is_v, int sl, int t, int kvh, int d) -> double {
            const size_t off = (static_cast<size_t>(sl) * slot_ctx + t) * kv_dim + static_cast<size_t>(kvh) * HD + d;
            if (q8_kv) {
                const int8_t qv = is_v ? hVq8[off] : hKq8[off];
                const uint16_t sc = is_v ? hVsc[off / 32] : hKsc[off / 32];
                return static_cast<double>(qv) * static_cast<double>(b70::f16_bits_to_f32(sc));
            }
            return static_cast<double>(b70::f16_bits_to_f32(is_v ? hVf16[off] : hKf16[off]));
        };

        double max_err = 0.0;
        bool all_finite = true;
        for (int b = 0; b < rows; ++b) {
            const int sl = slots[b], len = pos[b] + 1;
            for (int kvh = 0; kvh < kv_heads; ++kvh) {
                for (int h = 0; h < gqa; ++h) {
                    const size_t gh = static_cast<size_t>(b) * heads + kvh * gqa + h;
                    std::vector<double> scores(len);
                    double mx = -1e300;
                    for (int t = 0; t < len; ++t) {
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += static_cast<double>(hQ[gh * HD + d]) * load_kv(false, sl, t, kvh, d);
                        scores[t] = dot * static_cast<double>(scale);
                        mx = std::max(mx, scores[t]);
                    }
                    double den = 0.0;
                    for (int t = 0; t < len; ++t) { scores[t] = std::exp(scores[t] - mx); den += scores[t]; }
                    for (int d = 0; d < HD; ++d) {
                        double ref = 0.0;
                        for (int t = 0; t < len; ++t) ref += (scores[t] / den) * load_kv(true, sl, t, kvh, d);
                        const float got = hOut[gh * HD + d];
                        if (!update_max_abs_err_finite(max_err, ref, static_cast<double>(got))) {
                            all_finite = false;
                        }
                    }
                }
            }
        }
        check(launched && dScr.guards_intact() && dOut.guards_intact() && all_finite && std::isfinite(max_err) && max_err < 5e-4,
              "GPU W42 QSA q8=" + std::to_string(q8_kv) + " gqa=" + std::to_string(gqa) +
              " M=" + std::to_string(rows) + " max_err=" + std::to_string(max_err));
    };

    for (int m : {16, 17, 31, 32, 33, 48, 64}) {
        run_one(true, 8, m);
        run_one(false, 4, m);
    }
}

void run_gpu_w42_ple_tests(sycl::queue& q) {
    constexpr int K = 256, N_KEY = 256, N_VAL = 512;
    constexpr size_t GUARD_F = 64, GUARD_H = 64;
    std::mt19937 rng(68624u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint16_t> hWk(static_cast<size_t>(N_KEY) * K), hWv(static_cast<size_t>(N_VAL) * K);
    for (uint16_t& w : hWk) w = b70::bf_rn(dist(rng));
    for (uint16_t& w : hWv) w = b70::bf_rn(dist(rng));

    GuardedDevBuf<uint16_t> dWk(q, hWk.size(), GUARD_H, uint16_t{0});
    GuardedDevBuf<uint16_t> dWv(q, hWv.size(), GUARD_H, uint16_t{0});
    dWk.upload(hWk);
    dWv.upload(hWv);

    const auto plan = b70::kernel_plan::gemv_runtime_plan();

    for (int M : {16, 17, 31, 32, 33, 48, 64}) {
        std::vector<float> hX1(static_cast<size_t>(M) * K), hX2(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < hX1.size(); ++i) {
            hX1[i] = 1.0f + 0.4f * dist(rng);
            hX2[i] = -2.5f + 0.4f * dist(rng);
        }
        GuardedDevBuf<float> dX1(q, hX1.size(), GUARD_F, -1.0f), dX2(q, hX2.size(), GUARD_F, -1.0f);
        dX1.upload(hX1);
        dX2.upload(hX2);
        GuardedDevBuf<float> dYk1(q, static_cast<size_t>(M) * N_KEY, GUARD_F, -777.0f);
        GuardedDevBuf<float> dYv1(q, static_cast<size_t>(M) * N_VAL, GUARD_F, -777.0f);
        GuardedDevBuf<float> dYk2(q, static_cast<size_t>(M) * N_KEY, GUARD_F, -777.0f);
        GuardedDevBuf<float> dYv2(q, static_cast<size_t>(M) * N_VAL, GUARD_F, -777.0f);

        // Consecutive distinct inputs X1 then X2 using exact W42 PLE reuse_p=false -> reuse_p=true sequence.
        b70::launch_gemm_xmx_dpas<b70::GGML_BF16, 2, 8>(
            q, reinterpret_cast<const uint8_t*>(dWk.data()), dX1.data(), dYk1.data(), N_KEY, K, M, nullptr, false, false, plan);
        b70::launch_gemm_xmx_dpas<b70::GGML_BF16, 2, 8>(
            q, reinterpret_cast<const uint8_t*>(dWv.data()), dX1.data(), dYv1.data(), N_VAL, K, M, nullptr, false, true, plan);
        b70::launch_gemm_xmx_dpas<b70::GGML_BF16, 2, 8>(
            q, reinterpret_cast<const uint8_t*>(dWk.data()), dX2.data(), dYk2.data(), N_KEY, K, M, nullptr, false, false, plan);
        b70::launch_gemm_xmx_dpas<b70::GGML_BF16, 2, 8>(
            q, reinterpret_cast<const uint8_t*>(dWv.data()), dX2.data(), dYv2.data(), N_VAL, K, M, nullptr, false, true, plan);
        q.wait_and_throw();

        auto max_err = [&](const std::vector<uint16_t>& W, const std::vector<float>& X,
                           const std::vector<float>& Y, int N) {
            double e = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k)
                        ref += static_cast<double>(b70::bf16_bits_to_f32(W[static_cast<size_t>(n) * K + k])) *
                               static_cast<double>(X[static_cast<size_t>(m) * K + k]);
                    const double got = static_cast<double>(Y[static_cast<size_t>(m) * N + n]);
                    if (!update_max_abs_err_finite(e, ref, got)) {
                        return std::numeric_limits<double>::infinity();
                    }
                }
            }
            return e;
        };

        const double ek1 = max_err(hWk, hX1, dYk1.download_active(), N_KEY);
        const double ev1 = max_err(hWv, hX1, dYv1.download_active(), N_VAL);
        const double ek2 = max_err(hWk, hX2, dYk2.download_active(), N_KEY);
        const double ev2 = max_err(hWv, hX2, dYv2.download_active(), N_VAL);
        const bool ok = dYk1.guards_intact() && dYv1.guards_intact() && dYk2.guards_intact() && dYv2.guards_intact() &&
                        std::isfinite(ek1) && std::isfinite(ev1) && std::isfinite(ek2) && std::isfinite(ev2) &&
                        ek1 < 5e-3 && ev1 < 5e-3 && ek2 < 5e-3 && ev2 < 5e-3;
        check(ok, "GPU W42 PLE BF16x2 reuse M=" + std::to_string(M) +
                      " ek2=" + std::to_string(ek2) + " ev2=" + std::to_string(ev2));
    }
}
#endif  // !B70_SHARED_HOST_ONLY

}  // namespace

int main() {
    run_host_a2_tests();
    run_host_a3_tests();
    run_host_w42_qsa_tests();
    run_host_w42_ple_tests();

#ifndef B70_SHARED_HOST_ONLY
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    sycl::queue q_oo(q.get_context(), q.get_device());
    std::printf("GPU device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    run_gpu_a2_tests(q);
    run_gpu_a3_tests(q, q_oo);
    run_gpu_w42_qsa_tests(q, q_oo);
    run_gpu_w42_ple_tests(q);
    std::printf("QWEN4_W39_W42_686_GPU %s checks=%d failures=%d\n",
                g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
#else
    std::printf("QWEN4_W39_W42_686_CPU %s checks=%d failures=%d\n",
                g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
#endif
    return g_fails == 0 ? 0 : 1;
}
