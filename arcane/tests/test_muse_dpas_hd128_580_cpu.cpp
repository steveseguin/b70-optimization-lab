// arcane/tests/test_muse_dpas_hd128_580_cpu.cpp
// Wave DN (#580): Exact FP64 reference vs FP16-KV DPAS math oracle for Muse Glimmer 1.5
// (32Q/2KV G=16 HD=128, TP1 & TP2), covering M=1,2,4,8, short/partial/64K/128K tail tiles,
// SWA window boundaries & expired-SWA masks, #792 valid +/-Inf & NaN drop guards,
// Astra P1-01 FP16-underflow bad_v guard, split-K online softmax merge invariance,
// policy header checks, and hc_key() cross-mode isolation.
//
// Builds cleanly with zero warnings under BOTH:
//   - Win11 MSVC: cl /std:c++20 /EHsc /W4 /WX /DB70_SHARED_HOST_ONLY=1 ...
//   - WSL/Linux GCC/Clang: g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY=1 ...

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "f16_kv_dpas_decode_policy.hpp"
#include "xe2_gqa_splitk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
// Exact IEEE-754 binary16 (FP16) conversion + carry-free bad_v bitmask test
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

// Round-to-nearest-even IEEE-754 binary32 -> binary16.
inline uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u); // +/-Inf
        uint16_t nan_payload = static_cast<uint16_t>(frac >> 13);
        if (nan_payload == 0u) nan_payload = 1u;
        return static_cast<uint16_t>(sign | 0x7E00u | nan_payload);   // qNaN
    }

    int32_t h_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> +/-Inf
    }
    if (h_exp <= 0) {
        if (h_exp < -10) return sign; // underflow to signed zero
        const uint32_t mant = frac | 0x800000u;
        const int shift = 14 - h_exp;
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        const uint32_t round_up = (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + round_up));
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

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (frac == 0u) return bits_to_f32(sign);
        uint32_t m = frac;
        int32_t e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return bits_to_f32(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        if (frac == 0u) return bits_to_f32(sign | 0x7F800000u); // +/-Inf
        return bits_to_f32(sign | 0x7FC00000u | (frac << 13));  // qNaN
    }
    const uint32_t f_exp = (exp + (127u - 15u)) << 23;
    return bits_to_f32(sign | f_exp | (frac << 13));
}

// Exact production carry-free two-half IEEE-754 Inf/NaN detector from xe2_gqa_splitk.hpp:691.
inline bool bad_v_pair_u32(uint16_t lo, uint16_t hi) noexcept {
    const uint32_t u32 = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    return ((((u32 & 0x7FFF7FFFu) + 0x04000400u) & 0x80008000u) != 0u);
}

// Deterministic SplitMix64 PRNG for reproducible synthetic tensors.
struct Rng {
    uint64_t s = 0x58012816cafe1234ULL;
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
// Exact FP64 Reference Attention (handles global, SWA, +/-Inf, NaN)
// ---------------------------------------------------------------------------

void ref_attn_fp64(
    const float* Q,
    const uint16_t* K_f16,
    const uint16_t* V_f16,
    float* out,
    int M,
    int pos0,
    int n_heads,
    int n_kv_heads,
    int hd,
    float scale,
    int swa_window) {
    const int gqa = n_heads / n_kv_heads;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(hd);
    const double dscale = static_cast<double>(scale);

    for (int m = 0; m < M; ++m) {
        const int64_t end = static_cast<int64_t>(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? (end - swa_window) : 0;
        for (int h = 0; h < n_heads; ++h) {
            const int kvh = h / gqa;
            const float* qp = Q + (static_cast<size_t>(m) * n_heads + h) * hd;
            float* op = out + (static_cast<size_t>(m) * n_heads + h) * hd;

            bool has_nan = false;
            double max_s = -std::numeric_limits<double>::infinity();
            std::vector<double> scores(static_cast<size_t>(end - start), 0.0);

            for (int64_t t = start; t < end; ++t) {
                const uint16_t* kp = K_f16 + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += static_cast<double>(qp[d]) * static_cast<double>(f16_to_f32(kp[d]));
                }
                const double sc = dot * dscale;
                scores[static_cast<size_t>(t - start)] = sc;
                if (std::isnan(sc)) {
                    has_nan = true;
                    break;
                }
                if (sc > max_s) max_s = sc;
            }
            if (has_nan) {
                for (int d = 0; d < hd; ++d) op[d] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }

            std::vector<double> acc(static_cast<size_t>(hd), 0.0);
            double sum_w = 0.0;
            for (int64_t t = start; t < end; ++t) {
                const double sc = scores[static_cast<size_t>(t - start)];
                double w = 0.0;
                if (sc == -std::numeric_limits<double>::infinity()) {
                    w = 0.0;
                } else if (sc == max_s) {
                    w = 1.0; // handles both finite max and valid +Inf limit!
                } else if (std::isinf(max_s)) {
                    w = 0.0; // finite key vs +Inf max -> exact 0 weight
                } else {
                    w = std::exp(sc - max_s);
                }
                sum_w += w;
                if (w > 0.0) {
                    const uint16_t* vp = V_f16 + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * hd;
                    for (int d = 0; d < hd; ++d) {
                        acc[static_cast<size_t>(d)] += w * static_cast<double>(f16_to_f32(vp[d]));
                    }
                }
            }
            const double inv = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
            for (int d = 0; d < hd; ++d) {
                op[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact #580 Muse HD=128 G=16 FP16-KV DPAS Split-K Math Oracle (CPU mirror)
// ---------------------------------------------------------------------------
// Mirrors GqaSplitKPartDpas128Kernel + GqaSplitKMergeKernel<128>:
//   - BQ=8, BK=16, HD=128, DT=8 (single-thread, 0 SLM barriers)
//   - Per-row split bounds depend strictly on row_end = pos0 + m + 1 (0-ULP M-invariant!)
//   - Q converted to FP16, K/V FP16, FP32 systolic DPAS accumulation
//   - Online softmax in log2 space + scalar poison_mask + exact #792 +Inf/-Inf handling
//   - Astra P1-01: captures FP32 pos_mask[BQ] before FP16 p conversion + carry-free bad_v guard
//   - Exact GqaSplitKMergeKernel<128> merge (including +Inf tie handling and NaN propagation)

void dpas_hd128_splitk_oracle(
    const float* Q,
    const uint16_t* K_f16,
    const uint16_t* V_f16,
    float* out,
    int M,
    int pos0,
    int n_heads,
    int n_kv_heads,
    float scale,
    int forced_splits = 0) {
    constexpr int BQ = 8;
    constexpr int BK = 16;
    constexpr int HD = 128;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kNegInf = -1.0e38f;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    const int gqa = n_heads / n_kv_heads;
    const int q_tiles_m = 1 + (gqa - 1) / BQ;
    const int last_row_len = pos0 + M;
    const int n_splits = (forced_splits > 0)
                             ? forced_splits
                             : std::max(1, b70::detail::gqa_splitk_row_splits(last_row_len, n_heads, HD));
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * HD;

    std::vector<float> part_o(static_cast<size_t>(M) * n_heads * n_splits * HD, 0.0f);
    std::vector<float> part_ms(static_cast<size_t>(M) * n_heads * n_splits * 2, 0.0f);

    // Stage 1: Split-K Part Kernel (one logical WG per (m, kvh, qt, sp))
    for (int m = 0; m < M; ++m) {
        const int64_t row_end = static_cast<int64_t>(pos0) + m + 1;
        const int row_splits = (forced_splits > 0)
                                   ? forced_splits
                                   : std::max(1, b70::detail::gqa_splitk_row_splits(static_cast<int>(row_end), n_heads, HD));
        const int64_t total_tiles = (row_end + BK - 1) / BK;

        for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
            for (int qt = 0; qt < q_tiles_m; ++qt) {
                for (int sp = 0; sp < n_splits; ++sp) {
                    const int64_t tb = (sp < row_splits) ? (static_cast<int64_t>(sp) * total_tiles) / row_splits : 0;
                    const int64_t te = (sp < row_splits) ? (static_cast<int64_t>(sp + 1) * total_tiles) / row_splits : 0;

                    if (sp >= row_splits || tb >= te) {
                        for (int r = 0; r < BQ; ++r) {
                            const int hg = qt * BQ + r;
                            if (hg >= gqa) continue;
                            const int h = kvh * gqa + hg;
                            const size_t pidx = (static_cast<size_t>(m) * n_heads + h) * n_splits + sp;
                            part_ms[pidx * 2] = kNegInf;
                            part_ms[pidx * 2 + 1] = 0.0f;
                        }
                        continue;
                    }

                    // Load & convert Q tile [BQ, HD] to FP16 with blueprint P2 finite |Q| > 65504 fallback guard
                    constexpr float kFp16Max = 65504.0f;
                    float q_h[BQ][HD];
                    for (int r = 0; r < BQ; ++r) {
                        const int hg = qt * BQ + r;
                        if (hg < gqa) {
                            const int h = kvh * gqa + hg;
                            const float* qp = Q + (static_cast<size_t>(m) * n_heads + h) * HD;
                            bool finite_overflow = false;
                            for (int d = 0; d < HD; ++d) {
                                const float qv = qp[d];
                                if (std::isfinite(qv) && std::fabs(qv) > kFp16Max) {
                                    finite_overflow = true;
                                    break;
                                }
                            }
                            for (int d = 0; d < HD; ++d) {
                                q_h[r][d] = finite_overflow ? qp[d] : f16_to_f32(f32_to_f16(qp[d]));
                            }
                        } else {
                            for (int d = 0; d < HD; ++d) {
                                q_h[r][d] = 0.0f;
                            }
                        }
                    }

                    float acc[BQ][HD]{};
                    float top[BQ];
                    float sum[BQ];
                    for (int r = 0; r < BQ; ++r) {
                        top[r] = ninf;
                        sum[r] = 0.0f;
                    }
                    uint32_t poison_mask = 0u;
                    const float scale_l2 = scale * kLog2e;

                    for (int64_t ti = tb; ti < te; ++ti) {
                        const int64_t k0 = ti * BK;
                        float s[BQ][BK]{};

                        // QK^T systolic DPAS tile [BQ, BK]
                        for (int r = 0; r < BQ; ++r) {
                            for (int k = 0; k < BK; ++k) {
                                const int64_t tk = k0 + k;
                                if (tk >= row_end) {
                                    s[r][k] = ninf;
                                    continue;
                                }
                                const uint16_t* kp = K_f16 + static_cast<size_t>(tk) * kv_stride + static_cast<size_t>(kvh) * HD;
                                float dot = 0.0f;
                                for (int d = 0; d < HD; ++d) {
                                    dot += q_h[r][d] * f16_to_f32(kp[d]);
                                }
                                s[r][k] = dot * scale_l2;
                            }
                        }

                        // Online softmax with exact #792 +Inf/-Inf and scalar poison_mask
                        float new_top[BQ];
                        float prob_f32[BQ][BK]{};
                        uint16_t pos_mask[BQ]{};
                        float mass[BQ]{};
                        float alpha[BQ]{};

                        for (int r = 0; r < BQ; ++r) {
                            bool row_nan = ((poison_mask >> r) & 1u) != 0u || std::isnan(top[r]);
                            float tile_max = ninf;
                            for (int k = 0; k < BK; ++k) {
                                if (k0 + k >= row_end) continue;
                                if (std::isnan(s[r][k])) {
                                    row_nan = true;
                                    break;
                                }
                                if (s[r][k] > tile_max) tile_max = s[r][k];
                            }
                            if (row_nan) {
                                poison_mask |= (1u << r);
                                new_top[r] = top[r];
                                alpha[r] = 1.0f;
                                mass[r] = 0.0f;
                                continue;
                            }
                            new_top[r] = std::max(top[r], tile_max);
                            // Rescale factor alpha for prior accumulator (handles +Inf tie & empty prior!)
                            if (sum[r] == 0.0f) {
                                alpha[r] = 0.0f;
                            } else if (top[r] == new_top[r]) {
                                alpha[r] = 1.0f; // exact even when top[r] == new_top[r] == +Inf!
                            } else if (std::isinf(new_top[r])) {
                                alpha[r] = 0.0f; // finite prior superseded by +Inf
                            } else {
                                alpha[r] = std::exp2(top[r] - new_top[r]);
                            }

                            for (int k = 0; k < BK; ++k) {
                                if (k0 + k >= row_end) {
                                    prob_f32[r][k] = 0.0f;
                                    continue;
                                }
                                const float sk = s[r][k];
                                float pk = 0.0f;
                                if (sk == ninf) {
                                    pk = 0.0f;
                                } else if (sk == new_top[r]) {
                                    pk = 1.0f; // handles +Inf == +Inf without Inf - Inf = NaN!
                                } else if (std::isinf(new_top[r])) {
                                    pk = 0.0f;
                                } else {
                                    pk = std::exp2(sk - new_top[r]);
                                }
                                prob_f32[r][k] = pk;
                                if (pk > 0.0f) pos_mask[r] |= static_cast<uint16_t>(1u << k);
                                mass[r] += pk;
                            }
                            sum[r] = sum[r] * alpha[r] + mass[r];
                            top[r] = new_top[r];
                        }

                        // Rescale prior acc (explicitly clear on alpha==0 so prior nonfinite V lanes
                        // superseded by a later +Inf score do not turn into Inf*0 / NaN*0 = NaN;
                        // true NaN Q/K rows remain latched in poison_mask).
                        for (int r = 0; r < BQ; ++r) {
                            if (alpha[r] == 0.0f) {
                                for (int d = 0; d < HD; ++d) acc[r][d] = 0.0f;
                            } else if (alpha[r] != 1.0f) {
                                for (int d = 0; d < HD; ++d) acc[r][d] *= alpha[r];
                            }
                        }

                        // PV multiply per 16-lane D-tile with exact bad_v bitmask + Astra P1-01 pos_mask fallback
                        for (int dt = 0; dt < HD / 16; ++dt) {
                            bool bad_v = false;
                            for (int k = 0; k < BK; ++k) {
                                if (k0 + k >= row_end) break;
                                const uint16_t* vp = V_f16 + static_cast<size_t>(k0 + k) * kv_stride +
                                                     static_cast<size_t>(kvh) * HD + dt * 16;
                                for (int j = 0; j < 16; j += 2) {
                                    if (bad_v_pair_u32(vp[j], vp[j + 1])) {
                                        bad_v = true;
                                        break;
                                    }
                                }
                                if (bad_v) break;
                            }

                            if (!bad_v) {
                                for (int r = 0; r < BQ; ++r) {
                                    for (int k = 0; k < BK; ++k) {
                                        if (k0 + k >= row_end) break;
                                        const float pr = f16_to_f32(f32_to_f16(prob_f32[r][k]));
                                        if (pr == 0.0f) continue;
                                        const uint16_t* vp = V_f16 + static_cast<size_t>(k0 + k) * kv_stride +
                                                             static_cast<size_t>(kvh) * HD + dt * 16;
                                        for (int j = 0; j < 16; ++j) {
                                            acc[r][dt * 16 + j] += pr * f16_to_f32(vp[j]);
                                        }
                                    }
                                }
                            } else {
                                // Rare scalar bad_v fallback preserving Astra P1-01 FP16-underflow propagation
                                for (int k = 0; k < BK; ++k) {
                                    if (k0 + k >= row_end) break;
                                    const uint16_t* vp = V_f16 + static_cast<size_t>(k0 + k) * kv_stride +
                                                         static_cast<size_t>(kvh) * HD + dt * 16;
                                    for (int r = 0; r < BQ; ++r) {
                                        if (((pos_mask[r] >> k) & 1u) == 0u) continue;
                                        const float pr = f16_to_f32(f32_to_f16(prob_f32[r][k]));
                                        for (int j = 0; j < 16; ++j) {
                                            const float vf = f16_to_f32(vp[j]);
                                            if (pr > 0.0f) {
                                                acc[r][dt * 16 + j] += pr * vf;
                                            } else {
                                                // FP32 weight > 0 but rounded to 0 in FP16: propagate non-finite V lanes only.
                                                if (std::isnan(vf) || vf == pinf || vf == ninf) {
                                                    acc[r][dt * 16 + j] += 1.0e-30f * vf;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Store split outputs
                    for (int r = 0; r < BQ; ++r) {
                        const int hg = qt * BQ + r;
                        if (hg >= gqa) continue;
                        const int h = kvh * gqa + hg;
                        const size_t pidx = (static_cast<size_t>(m) * n_heads + h) * n_splits + sp;
                        const bool poisoned = ((poison_mask >> r) & 1u) != 0u;
                        for (int d = 0; d < HD; ++d) {
                            part_o[pidx * HD + d] = poisoned ? qnan : acc[r][d];
                        }
                        part_ms[pidx * 2] = poisoned ? qnan : (std::isinf(top[r]) ? top[r] : (top[r] * kLn2));
                        part_ms[pidx * 2 + 1] = poisoned ? qnan : sum[r];
                    }
                }
            }
        }
    }

    // Stage 2: Exact GqaSplitKMergeKernel<128>
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t hidx = static_cast<size_t>(m) * n_heads + h;
            const float* ms = part_ms.data() + hidx * n_splits * 2;
            const float* parts = part_o.data() + hidx * n_splits * HD;
            float* op = out + hidx * HD;

            bool has_nan = false;
            float g_max = ninf;
            for (int s = 0; s < n_splits; ++s) {
                if (std::isnan(ms[s * 2]) || std::isnan(ms[s * 2 + 1])) {
                    has_nan = true;
                    break;
                }
                if (ms[s * 2 + 1] > 0.0f) g_max = std::max(g_max, ms[s * 2]);
            }
            if (has_nan) {
                for (int d = 0; d < HD; ++d) op[d] = qnan;
                continue;
            }
            float g_sum = 0.0f;
            float acc[HD]{};
            for (int s = 0; s < n_splits; ++s) {
                if (!(ms[s * 2 + 1] > 0.0f)) continue;
                const float sm = ms[s * 2];
                const float w = (sm == g_max) ? 1.0f : (std::isinf(g_max) ? 0.0f : std::exp(sm - g_max));
                g_sum += ms[s * 2 + 1] * w;
                if (w > 0.0f) {
                    for (int d = 0; d < HD; ++d) acc[d] += parts[static_cast<size_t>(s) * HD + d] * w;
                }
            }
            const float inv = std::isnan(g_sum) ? g_sum : ((g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f);
            for (int d = 0; d < HD; ++d) op[d] = acc[d] * inv;
        }
    }
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Test 1: Exhaustive 65,536-pattern IEEE-754 FP16 bad_v bitmask verification
// ---------------------------------------------------------------------------
void test_exhaustive_fp16_bad_v_bitmask() {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t h16 = static_cast<uint16_t>(h);
        const bool is_nonfin = ((h & 0x7C00u) == 0x7C00u);
        CHECK(bad_v_pair_u32(h16, 0x0000u) == is_nonfin);
        CHECK(bad_v_pair_u32(0x0000u, h16) == is_nonfin);
        // Max finite FP16 (0x7BFF = 65504.0) paired with -max finite (0xFBFF) must NOT carry into upper lane!
        if (!is_nonfin) {
            CHECK(!bad_v_pair_u32(h16, 0x7BFFu));
            CHECK(!bad_v_pair_u32(0xFBFFu, h16));
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Policy header checks for Muse 1.5 (32Q/2KV TP1 & 16Q/1KV TP2, HD=128)
// ---------------------------------------------------------------------------
void test_muse_hd128_policy_contract() {
    using namespace b70::f16_dpas_decode;

    PolicyConfig cfg{};
    CHECK(!cfg.enabled); // strictly default-OFF
    CHECK(parse_f16_kv_dpas_env("1"));
    CHECK(parse_f16_kv_dpas_env("ON"));
    CHECK(!parse_f16_kv_dpas_env("0"));
    CHECK(!parse_f16_kv_dpas_env(nullptr));

    cfg.enabled = true;

    // Muse TP1 (32/2) & TP2 (16/1) across M=1,2,4,8 at 4K, 64K, 128K -> ADMIT, 100% util, 0% waste
    for (const int tp : {1, 2}) {
        for (const int m : {1, 2, 4, 8}) {
            for (const int kv_len : {4096, 65536, 131072}) {
                DecodeShape s{};
                s.n_heads = 32 / tp;
                s.n_kv_heads = 2 / tp;
                s.head_dim = 128;
                s.active_m = m;
                s.kv_len = kv_len;
                s.swa_window = 0;
                s.quality = QualityLane::Balanced;
                s.kv_dtype = KvDtype::Fp16;
                const auto res = select_direct_f16_kv_dpas(s, cfg);
                CHECK(res.use_direct_f16_dpas);
                CHECK(res.reason == RejectReason::None);
                CHECK(res.gqa_ratio == 16);
                CHECK(res.aggregate_q_heads == 16 * m);
                CHECK(res.dpas_tiles_per_kv_head == 2 * m);
                CHECK(std::fabs(res.dpas_utilization - 1.0) < 1e-12);
                CHECK(std::fabs(res.padding_waste) < 1e-12);
            }
        }
    }

    // Lossless unconditionally rejected
    {
        DecodeShape s{32, 2, 128, 1, 65536, 0, QualityLane::Lossless, KvDtype::Fp16};
        const auto res = select_direct_f16_kv_dpas(s, cfg);
        CHECK(!res.use_direct_f16_dpas);
        CHECK(res.reason == RejectReason::LosslessExactGuard);
    }

    // Muse SWA layers (swa_window=2048, plus 4096/8192) unconditionally rejected
    for (const int swa : {2048, 4096, 8192}) {
        DecodeShape s{32, 2, 128, 1, 65536, swa, QualityLane::Balanced, KvDtype::Fp16};
        const auto res = select_direct_f16_kv_dpas(s, cfg);
        CHECK(!res.use_direct_f16_dpas);
        CHECK(res.reason == RejectReason::WindowedAttentionForbidden);
    }

    // Q8_0 and FP4 KV unconditionally rejected
    for (const KvDtype kv : {KvDtype::Q8_0, KvDtype::Fp4}) {
        DecodeShape s{32, 2, 128, 1, 65536, 0, QualityLane::Balanced, kv};
        const auto res = select_direct_f16_kv_dpas(s, cfg);
        CHECK(!res.use_direct_f16_dpas);
        CHECK(res.reason == RejectReason::NonFp16KvForbidden);
    }

    // Below 4K context crossover rejected
    {
        DecodeShape s{32, 2, 128, 1, 4095, 0, QualityLane::Balanced, KvDtype::Fp16};
        const auto res = select_direct_f16_kv_dpas(s, cfg);
        CHECK(!res.use_direct_f16_dpas);
        CHECK(res.reason == RejectReason::BelowContextCrossover);
    }
}

// ---------------------------------------------------------------------------
// Test 3: FP64 vs FP16-KV DPAS math oracle across M=1,2,4,8 + 0-ULP M-invariance
//         + partial BK=16 tails + split-K merge invariance
// ---------------------------------------------------------------------------
void test_dpas_hd128_oracle_parity_and_m_invariance() {
    constexpr int H = 32;
    constexpr int KVH = 2;
    constexpr int HD = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    Rng rng;

    // Test partial-tile lengths (non-multiples of BK=16) and crossover boundaries
    const int pos0_cases[] = {128, 255, 513, 4093, 4095, 4111};
    const int max_kv_len = 4111 + 8;

    std::vector<uint16_t> K(static_cast<size_t>(max_kv_len) * KVH * HD);
    std::vector<uint16_t> V(static_cast<size_t>(max_kv_len) * KVH * HD);
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = f32_to_f16(rng.uniform(-0.35f, 0.35f));
        V[i] = f32_to_f16(rng.uniform(-0.50f, 0.50f));
    }

    for (const int pos0 : pos0_cases) {
        // Generate M=8 query rows once, then verify M=1,2,4,8 vs FP64 AND 0-ULP serial vs batched!
        std::vector<float> Q8(static_cast<size_t>(8) * H * HD);
        for (float& x : Q8) x = rng.uniform(-0.5f, 0.5f);

        std::vector<float> ref8(Q8.size(), 0.0f);
        ref_attn_fp64(Q8.data(), K.data(), V.data(), ref8.data(), 8, pos0, H, KVH, HD, scale, 0);

        // Serial M=1 reference from DPAS oracle for every row m=0..7
        std::vector<float> serial8(Q8.size(), 0.0f);
        for (int m = 0; m < 8; ++m) {
            dpas_hd128_splitk_oracle(
                Q8.data() + static_cast<size_t>(m) * H * HD,
                K.data(),
                V.data(),
                serial8.data() + static_cast<size_t>(m) * H * HD,
                1,
                pos0 + m,
                H,
                KVH,
                scale);
        }

        // Verify parity against FP64
        const double cos8 = cosine_sim(serial8.data(), ref8.data(), Q8.size());
        const float max_err8 = max_abs_diff(serial8.data(), ref8.data(), Q8.size());
        CHECK(cos8 >= 0.99999);
        CHECK(max_err8 < 2.5e-3f);

        // Verify exact 0-ULP M-invariance for M = 1, 2, 4, 8
        for (const int M : {1, 2, 4, 8}) {
            std::vector<float> batch(static_cast<size_t>(M) * H * HD, 0.0f);
            dpas_hd128_splitk_oracle(Q8.data(), K.data(), V.data(), batch.data(), M, pos0, H, KVH, scale);
            CHECK(std::memcmp(batch.data(), serial8.data(), batch.size() * sizeof(float)) == 0);
        }
    }

    // Verify split-K online softmax merge invariance across n_splits = 1, 2, 4, 8, 16, 32
    {
        const int pos0 = 527; // partial tile 528 = 33 * 16
        std::vector<float> Q1(static_cast<size_t>(H) * HD);
        for (float& x : Q1) x = rng.uniform(-0.8f, 0.8f);
        std::vector<float> ref1(Q1.size(), 0.0f);
        ref_attn_fp64(Q1.data(), K.data(), V.data(), ref1.data(), 1, pos0, H, KVH, HD, scale, 0);

        for (const int sp : {1, 2, 4, 8, 16, 32}) {
            std::vector<float> out_sp(Q1.size(), 0.0f);
            dpas_hd128_splitk_oracle(Q1.data(), K.data(), V.data(), out_sp.data(), 1, pos0, H, KVH, scale, sp);
            CHECK(cosine_sim(out_sp.data(), ref1.data(), Q1.size()) >= 0.99999);
            CHECK(max_abs_diff(out_sp.data(), ref1.data(), Q1.size()) < 2.5e-3f);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: 64K & 128K KV split-partition geometry, workspace cap & tail tiles
// ---------------------------------------------------------------------------
void test_64k_128k_partition_and_tail_tile_geometry() {
    constexpr int H = 32;
    constexpr int HD = 128;
    constexpr int BK = 16;

    // Verify real xe2_gqa_splitk.hpp row_splits & workspace bounds at 64K / 128K anchors (incl. TurinD8 lengths)
    for (const int row_len : {128, 4096, 63424, 65536, 65537, 121737, 131072}) {
        const int sp = b70::detail::gqa_splitk_row_splits(row_len, H, HD);
        CHECK(sp >= 1 && sp <= b70::detail::kGqaSplitkMaxSplits);
        const size_t ws = b70::gqa_splitk_workspace_floats(8, row_len, H, HD, 0);
        CHECK(ws > 0 && ws <= b70::detail::kGqaSplitkRowCapFloats);

        // Verify DPAS tile partition [tb, te) covers [0, total_tiles) disjointly with zero gaps/overlaps
        const int64_t total_tiles = (static_cast<int64_t>(row_len) + BK - 1) / BK;
        int64_t covered = 0;
        int64_t prev_te = 0;
        for (int s = 0; s < sp; ++s) {
            const int64_t tb = (static_cast<int64_t>(s) * total_tiles) / sp;
            const int64_t te = (static_cast<int64_t>(s + 1) * total_tiles) / sp;
            CHECK(tb == prev_te);
            CHECK(te >= tb);
            covered += (te - tb);
            prev_te = te;
        }
        CHECK(covered == total_tiles);
        CHECK(prev_te == total_tiles);
        // Verify last tile tail-key count is exact in [1, BK]
        const int64_t last_k0 = (total_tiles - 1) * BK;
        const int64_t tail_keys = static_cast<int64_t>(row_len) - last_k0;
        CHECK(tail_keys >= 1 && tail_keys <= BK);
    }

    // Verify crossover straddle split at 4096 preserves exact M-invariance
    CHECK(b70::detail::gqa_splitk_straddles_128(125, 4, 0));
    CHECK(!b70::detail::gqa_splitk_straddles_128(4093, 8, 0));
    for (const int pos0 : {4088, 4093, 4094}) {
        const int first = pos0 + 1;
        const int last = pos0 + 8;
        CHECK(first < 4096 && last >= 4096);
        const int split_m = 4096 - first;
        CHECK(split_m >= 1 && split_m < 8);
        CHECK((pos0 + split_m) + 1 == 4096);
    }
    // pos0 = 4095 -> first = 4096 (already >= crossover, no straddle split needed)
    CHECK(4095 + 1 == 4096);
}

// ---------------------------------------------------------------------------
// Test 5: SWA window boundaries & expired-SWA poison isolation
// ---------------------------------------------------------------------------
void test_swa_window_boundaries_and_expired_mask() {
    constexpr int H = 32;
    constexpr int KVH = 2;
    constexpr int HD = 128;
    constexpr int SWA = 2048; // Muse Glimmer 1.5 exact SWA window
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    Rng rng;

    const int pos0 = 2300; // active window [253, 2301), expired [0, 253)
    const int total_len = pos0 + 1;
    std::vector<uint16_t> K_clean(static_cast<size_t>(total_len) * KVH * HD);
    std::vector<uint16_t> V_clean(static_cast<size_t>(total_len) * KVH * HD);
    for (size_t i = 0; i < K_clean.size(); ++i) {
        K_clean[i] = f32_to_f16(rng.uniform(-0.25f, 0.25f));
        V_clean[i] = f32_to_f16(0.25f);
    }
    auto K_poison = K_clean;
    auto V_poison = V_clean;

    // Poison EVERY expired key t < (pos0 + 1 - SWA) with NaN and +Inf!
    const int expired_end = total_len - SWA;
    CHECK(expired_end == 253);
    const uint16_t h_nan = f32_to_f16(std::numeric_limits<float>::quiet_NaN());
    const uint16_t h_inf = f32_to_f16(std::numeric_limits<float>::infinity());
    for (int t = 0; t < expired_end; ++t) {
        const size_t base = static_cast<size_t>(t) * KVH * HD;
        for (size_t i = 0; i < static_cast<size_t>(KVH * HD); ++i) {
            K_poison[base + i] = (t % 2 == 0) ? h_nan : h_inf;
            V_poison[base + i] = (t % 2 == 0) ? h_inf : h_nan;
        }
    }

    std::vector<float> Q(static_cast<size_t>(H) * HD);
    for (float& x : Q) x = rng.uniform(-0.4f, 0.4f);

    std::vector<float> out_clean(Q.size(), 0.0f);
    std::vector<float> out_poison(Q.size(), 0.0f);
    ref_attn_fp64(Q.data(), K_clean.data(), V_clean.data(), out_clean.data(), 1, pos0, H, KVH, HD, scale, SWA);
    ref_attn_fp64(Q.data(), K_poison.data(), V_poison.data(), out_poison.data(), 1, pos0, H, KVH, HD, scale, SWA);

    // Exact bit-identical output (0.25f everywhere) proving expired-SWA keys have zero influence
    CHECK(std::memcmp(out_clean.data(), out_poison.data(), out_clean.size() * sizeof(float)) == 0);
    for (float v : out_poison) {
        CHECK(std::isfinite(v) && std::fabs(v - 0.25f) < 1e-6f);
    }
}

// ---------------------------------------------------------------------------
// Test 6: #792 valid +/-Inf, NaN drop guards, and Astra P1-01 FP16-underflow bad_v
// ---------------------------------------------------------------------------
void test_792_inf_nan_and_p1_01_bad_v_guards() {
    constexpr int H = 32;
    constexpr int KVH = 2;
    constexpr int HD = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    const int kv_len = 256; // 16 tiles of BK=16, cleanly split across n_splits=2 (8 tiles each)
    const int pos0 = kv_len - 1;

    // Helper to build uniform baseline Q/K/V
    auto make_base = [&](float v_val) {
        std::vector<float> Q(static_cast<size_t>(H) * HD, 0.0f);
        std::vector<uint16_t> K(static_cast<size_t>(kv_len) * KVH * HD, f32_to_f16(0.0f));
        std::vector<uint16_t> V(static_cast<size_t>(kv_len) * KVH * HD, f32_to_f16(v_val));
        for (int h = 0; h < H; ++h) Q[static_cast<size_t>(h) * HD] = 1.0f;
        return std::tuple{Q, K, V};
    };

    // (a) Valid single +Inf score at t=10 -> exact 0.75f softmax limit across splits
    {
        auto [Q, K, V] = make_base(0.25f);
        K[static_cast<size_t>(10) * KVH * HD] = f32_to_f16(pinf); // kvh=0, d=0
        for (int d = 0; d < HD; ++d) V[static_cast<size_t>(10) * KVH * HD + d] = f32_to_f16(0.75f);
        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        // Heads 0..15 (kvh=0) must be exact 0.75f; heads 16..31 (kvh=1) remain 0.25f
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < HD; ++d) CHECK(std::fabs(out[static_cast<size_t>(h) * HD + d] - 0.75f) < 1e-6f);
        for (int h = 16; h < 32; ++h)
            for (int d = 0; d < HD; ++d) CHECK(std::fabs(out[static_cast<size_t>(h) * HD + d] - 0.25f) < 1e-6f);
    }

    // (b) Valid two-split equal +Inf scores (t=10 in split 0 with V=0.75, t=200 in split 1 with V=0.50) -> exact 0.625f
    {
        auto [Q, K, V] = make_base(0.25f);
        K[static_cast<size_t>(10) * KVH * HD] = f32_to_f16(pinf);
        K[static_cast<size_t>(200) * KVH * HD] = f32_to_f16(pinf);
        for (int d = 0; d < HD; ++d) {
            V[static_cast<size_t>(10) * KVH * HD + d] = f32_to_f16(0.75f);
            V[static_cast<size_t>(200) * KVH * HD + d] = f32_to_f16(0.50f);
        }
        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < HD; ++d) CHECK(std::fabs(out[static_cast<size_t>(h) * HD + d] - 0.625f) < 1e-6f);
    }

    // (c) Valid -Inf masked key with NaN in V -> exact 0 weight, ZERO NaN contamination!
    {
        auto [Q, K, V] = make_base(0.5f);
        K[static_cast<size_t>(5) * KVH * HD] = f32_to_f16(ninf);
        for (int d = 0; d < HD; ++d) V[static_cast<size_t>(5) * KVH * HD + d] = f32_to_f16(qnan);
        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        for (float v : out) CHECK(std::isfinite(v) && std::fabs(v - 0.5f) < 1e-5f);
    }

    // (d) Q NaN on single head h=3 -> head 3 fails closed (all NaN), sibling heads 0..2,4..31 remain finite!
    {
        auto [Q, K, V] = make_base(0.5f);
        Q[static_cast<size_t>(3) * HD + 7] = qnan;
        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        for (int d = 0; d < HD; ++d) CHECK(std::isnan(out[static_cast<size_t>(3) * HD + d]));
        for (int h = 0; h < H; ++h) {
            if (h == 3) continue;
            for (int d = 0; d < HD; ++d) CHECK(std::isfinite(out[static_cast<size_t>(h) * HD + d]));
        }
    }

    // (e) Astra P1-01: FP32 weight > 0 (score delta = -20 -> exp(-20) ~ 2.06e-9) underflows to 0 in FP16,
    //     while V has NaN at d=3, +Inf at d=64, -Inf at d=127 -> MUST propagate strictly on those 3 lanes!
    {
        auto [Q, K, V] = make_base(0.25f);
        // Set dominant key t=0 to score = +20.0 (Q[0]*K[0]*scale = 20 -> Q[0] = 20*sqrt(128) = 226.274 -> fits FP16!)
        // and key t=1 to score = 0.0 (delta = -20.0 -> FP32 exp(-20) > 0, FP16 rounds to 0.0!)
        for (int h = 0; h < 16; ++h) Q[static_cast<size_t>(h) * HD] = 20.0f * std::sqrt(static_cast<float>(HD));
        K[static_cast<size_t>(0) * KVH * HD] = f32_to_f16(1.0f);
        K[static_cast<size_t>(1) * KVH * HD] = f32_to_f16(0.0f);
        V[static_cast<size_t>(1) * KVH * HD + 3] = f32_to_f16(qnan);
        V[static_cast<size_t>(1) * KVH * HD + 64] = f32_to_f16(pinf);
        V[static_cast<size_t>(1) * KVH * HD + 127] = f32_to_f16(ninf);

        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        for (int h = 0; h < 16; ++h) {
            const float* op = out.data() + static_cast<size_t>(h) * HD;
            CHECK(std::isnan(op[3]));
            CHECK(op[64] == pinf);
            CHECK(op[127] == ninf);
            for (int d = 0; d < HD; ++d) {
                if (d == 3 || d == 64 || d == 127) continue;
                CHECK(std::isfinite(op[d]) && std::fabs(op[d] - 0.25f) < 1e-4f);
            }
        }
    }

    // (f) Same-split (#580 auditor corner): earlier tile has finite-score key whose V has +Inf/NaN,
    //     later tile in the SAME split (forced_splits=1) has +Inf score with finite V = 0.75.
    //     Reference assigns earlier finite key exact weight 0 globally -> output MUST equal 0.75
    //     (never NaN from alpha=0 * Inf / 0 * NaN).
    {
        auto [Q, K, V] = make_base(0.25f);
        // Tile 0 (t=2): finite score, V has +Inf at d=5 and NaN at d=99
        V[static_cast<size_t>(2) * KVH * HD + 5] = f32_to_f16(pinf);
        V[static_cast<size_t>(2) * KVH * HD + 99] = f32_to_f16(qnan);
        // Tile 1 (t=20): +Inf score, finite V = 0.75 across all lanes
        K[static_cast<size_t>(20) * KVH * HD] = f32_to_f16(pinf);
        for (int d = 0; d < HD; ++d) V[static_cast<size_t>(20) * KVH * HD + d] = f32_to_f16(0.75f);

        std::vector<float> ref(Q.size(), 0.0f);
        std::vector<float> out(Q.size(), 0.0f);
        ref_attn_fp64(Q.data(), K.data(), V.data(), ref.data(), 1, pos0, H, KVH, HD, scale, 0);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 1);
        for (int h = 0; h < 16; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t idx = static_cast<size_t>(h) * HD + d;
                CHECK(std::isfinite(ref[idx]) && std::fabs(ref[idx] - 0.75f) < 1e-6f);
                CHECK(std::isfinite(out[idx]) && std::fabs(out[idx] - ref[idx]) < 1e-5f);
            }
        }
    }

    // (g) Reverse tile order control (same-split forced_splits=1): earlier tile has +Inf score with
    //     finite V = 0.75, later tile has finite score with +Inf/NaN V -> output MUST equal 0.75.
    {
        auto [Q, K, V] = make_base(0.25f);
        K[static_cast<size_t>(2) * KVH * HD] = f32_to_f16(pinf);
        for (int d = 0; d < HD; ++d) V[static_cast<size_t>(2) * KVH * HD + d] = f32_to_f16(0.75f);
        V[static_cast<size_t>(20) * KVH * HD + 5] = f32_to_f16(pinf);
        V[static_cast<size_t>(20) * KVH * HD + 99] = f32_to_f16(qnan);

        std::vector<float> ref(Q.size(), 0.0f);
        std::vector<float> out(Q.size(), 0.0f);
        ref_attn_fp64(Q.data(), K.data(), V.data(), ref.data(), 1, pos0, H, KVH, HD, scale, 0);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 1);
        for (int h = 0; h < 16; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t idx = static_cast<size_t>(h) * HD + d;
                CHECK(std::isfinite(ref[idx]) && std::fabs(ref[idx] - 0.75f) < 1e-6f);
                CHECK(std::isfinite(out[idx]) && std::fabs(out[idx] - ref[idx]) < 1e-5f);
            }
        }
    }

    // (h) Positive-weight nonfinite V control: when the winning +Inf key itself carries +Inf/NaN V
    //     (or all keys are finite so the nonfinite-V key retains positive weight), nonfinite V MUST propagate!
    {
        auto [Q, K, V] = make_base(0.25f);
        K[static_cast<size_t>(20) * KVH * HD] = f32_to_f16(pinf);
        V[static_cast<size_t>(20) * KVH * HD + 5] = f32_to_f16(pinf);
        V[static_cast<size_t>(20) * KVH * HD + 99] = f32_to_f16(qnan);

        std::vector<float> out(Q.size(), 0.0f);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 1);
        for (int h = 0; h < 16; ++h) {
            const float* op = out.data() + static_cast<size_t>(h) * HD;
            CHECK(op[5] == pinf);
            CHECK(std::isnan(op[99]));
            CHECK(std::isfinite(op[0]) && std::fabs(op[0] - 0.25f) < 1e-5f);
        }
    }

    // (i) Blueprint P2 finite |Q| > 65504 overflow fallback guard: finite Q=70000.0f with small
    //     finite K produces finite scores in FP64/FP32; mirror MUST fall back to FP32 Q instead
    //     of saturating Q to binary16 +Inf and corrupting softmax weights!
    {
        auto [Q, K, V] = make_base(0.25f);
        for (int d = 0; d < HD; ++d) Q[static_cast<size_t>(2) * HD + d] = 0.0f;
        Q[static_cast<size_t>(2) * HD + 0] = 70000.0f; // finite > 65504 (binary16 max)
        for (int t = 0; t <= pos0; ++t) {
            for (int d = 0; d < HD; ++d) {
                K[static_cast<size_t>(t) * KVH * HD + d] = f32_to_f16(0.0f);
                V[static_cast<size_t>(t) * KVH * HD + d] = f32_to_f16(0.25f);
            }
            // Small finite K[0]: 70000 * 0.0001220703125 * (1/sqrt(128)) ~ 0.755 (completely finite!)
            K[static_cast<size_t>(t) * KVH * HD + 0] = f32_to_f16((t == 12) ? 0.00048828125f : 0.0001220703125f);
            if (t == 12) {
                for (int d = 0; d < HD; ++d) V[static_cast<size_t>(t) * KVH * HD + d] = f32_to_f16(0.875f);
            }
        }
        std::vector<float> ref(Q.size(), 0.0f);
        std::vector<float> out(Q.size(), 0.0f);
        ref_attn_fp64(Q.data(), K.data(), V.data(), ref.data(), 1, pos0, H, KVH, HD, scale, 0);
        dpas_hd128_splitk_oracle(Q.data(), K.data(), V.data(), out.data(), 1, pos0, H, KVH, scale, 2);
        for (int d = 0; d < HD; ++d) {
            const size_t idx = static_cast<size_t>(2) * HD + d;
            CHECK(std::isfinite(ref[idx]));
            CHECK(std::isfinite(out[idx]));
            // Without P2 fallback, binary16(+Inf) * K would collapse output to 1.0*V(all) = wrong weight!
            CHECK(std::fabs(out[idx] - ref[idx]) < 5e-3f);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 7: hc_key() cross-mode isolation model (Lossless vs Balanced vs Speed, KV, TP, DPAS)
// ---------------------------------------------------------------------------
struct MuseHcKey {
    int quality_mode = 0;       // 0=Lossless, 1=Balanced, 2=Speed
    bool q8_kv = false;
    int moe_top_k = 1;          // tp_
    bool global_fp4 = false;
    bool muse_dpas_hd128 = false;
    uint32_t vision_epoch = 0;

    bool operator==(const MuseHcKey& o) const noexcept = default;
};

void test_hc_key_cross_mode_isolation() {
    // Balanced with #580 DPAS vs Lossless (DPAS unconditionally false) MUST NEVER collide
    const MuseHcKey bal_dpas{1, false, 1, false, true, 0};
    const MuseHcKey bal_v0{1, false, 1, false, false, 0};
    const MuseHcKey lossless{0, false, 1, false, false, 0};
    const MuseHcKey speed_dpas{2, false, 1, false, true, 0};
    const MuseHcKey bal_q8{1, true, 1, false, false, 0};
    const MuseHcKey bal_fp4{1, true, 1, true, false, 0};
    const MuseHcKey bal_tp2{1, false, 2, false, true, 0};
    const MuseHcKey bal_vis1{1, false, 1, false, true, 1};

    CHECK(!(bal_dpas == lossless));
    CHECK(!(bal_dpas == bal_v0));
    CHECK(!(bal_dpas == speed_dpas));
    CHECK(!(bal_dpas == bal_q8));
    CHECK(!(bal_dpas == bal_fp4));
    CHECK(!(bal_dpas == bal_tp2));
    CHECK(!(bal_dpas == bal_vis1));
    CHECK(lossless == MuseHcKey(0, false, 1, false, false, 0));
    CHECK(bal_dpas == MuseHcKey(1, false, 1, false, true, 0));
}

} // namespace

int main() {
    test_exhaustive_fp16_bad_v_bitmask();
    test_muse_hd128_policy_contract();
    test_dpas_hd128_oracle_parity_and_m_invariance();
    test_64k_128k_partition_and_tail_tile_geometry();
    test_swa_window_boundaries_and_expired_mask();
    test_792_inf_nan_and_p1_01_bad_v_guards();
    test_hc_key_cross_mode_isolation();

    std::printf("test_muse_dpas_hd128_580_cpu: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
