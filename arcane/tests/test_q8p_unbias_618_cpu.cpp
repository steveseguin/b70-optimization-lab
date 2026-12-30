// Host-only bit-exact FP32 CPU precision screen for Q8P / HC-INT8 DPAS unbias cancellation (issue #618).
// Zero production kernel edits: simulates exact arithmetic from:
//   - arcane/src/models/qwen4_q8p_prefill_fast.hpp (L198-208, L353-415): deferred post-K -12582912.0f*dsum
//   - arcane/src/models/qwen4_hc_int8_prefill_fast.hpp (L140-157, L230-265): group-local pre=-kBias*(d0+d1+d2+d3)
// Compares against:
//   - Chunk-periodic unbias (every G=4 K-blocks)
//   - Immediate per-block unbias: acc = fma(f - 12582912.0f, d, acc)
//   - Per-block unbias + Neumaier compensated summation
// Reference: exact FP64 accumulation.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-fast-math
//        arcane/tests/test_q8p_unbias_618_cpu.cpp
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kFloatOneAndHalf23Bits = 0x4b400000u;
constexpr float kBias = 12582912.0f; // 1.5 * 2^23 == bit_cast<float>(0x4b400000u)

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Bit-exact DPAS int32-in-FP32 trick used by both qwen4_q8p_prefill_fast.hpp & qwen4_hc_int8_prefill_fast.hpp.
inline float dpas_biased_float(int32_t int_dot) {
    // Valid for |int_dot| <= 32 * 127 * 128 = 520,192 (< 2^22).
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(kFloatOneAndHalf23Bits) + int_dot);
    return std::bit_cast<float>(bits);
}

// Exact signed ULP distance between two finite floats (ordered IEEE-754 bijection).
inline uint32_t ulp_distance(float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<uint32_t>::max();
    auto to_ordered = [](float x) -> uint32_t {
        uint32_t u = std::bit_cast<uint32_t>(x);
        return (u & 0x80000000u) ? (0x80000000u - u) : (u + 0x80000000u);
    };
    const uint32_t oa = to_ordered(a);
    const uint32_t ob = to_ordered(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

struct ErrorStats {
    double max_abs = 0.0;
    double l2_err_sq = 0.0;
    double l2_ref_sq = 0.0;
    uint32_t max_ulp = 0;
    std::vector<uint32_t> ulps;

    void record(float got, double ref) {
        const double err = std::abs(static_cast<double>(got) - ref);
        if (err > max_abs) max_abs = err;
        l2_err_sq += err * err;
        l2_ref_sq += ref * ref;
        const uint32_t u = ulp_distance(got, static_cast<float>(ref));
        if (u > max_ulp) max_ulp = u;
        ulps.push_back(u);
    }

    double rel_l2() const {
        if (l2_ref_sq == 0.0) return std::sqrt(l2_err_sq);
        return std::sqrt(l2_err_sq / l2_ref_sq);
    }

    uint32_t p99_ulp() const {
        if (ulps.empty()) return 0;
        auto v = ulps;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, (v.size() * 99) / 100)];
    }
};

// ---- Q8P Prefill Fast Kernel Simulation (qwen4_q8p_prefill_fast.hpp L353-415) ----
struct Q8PRow {
    std::vector<int32_t> int_dots; // per 32-elem K-block (already including odd-h sign flip)
    std::vector<float> scales;     // per 32-elem K-block (before odd-h sign flip)
    float act_scale = 1.0f;
};

double q8p_ref_fp64(const Q8PRow& row) {
    double acc = 0.0;
    for (size_t b = 0; b < row.int_dots.size(); ++b) {
        const double d = (b & 1u) ? -static_cast<double>(row.scales[b]) : static_cast<double>(row.scales[b]);
        acc += static_cast<double>(row.int_dots[b]) * d;
    }
    return acc * static_cast<double>(row.act_scale);
}

// Current production: deferred post-K unbias fma(dsum, -12582912.0f, acc) * act_scale
float q8p_current_deferred(const Q8PRow& row) {
    float acc = 0.0f;
    float dsum = 0.0f;
    for (size_t b = 0; b < row.int_dots.size(); ++b) {
        const float d = (b & 1u) ? -row.scales[b] : row.scales[b];
        dsum += d;
        const float f = dpas_biased_float(row.int_dots[b]);
        acc = std::fma(f, d, acc);
    }
    return std::fma(dsum, -kBias, acc) * row.act_scale;
}

// Chunk-periodic unbias (every G=4 K-blocks): unbiases local sub-accumulator before adding to acc.
float q8p_chunk4_unbias(const Q8PRow& row) {
    float acc = 0.0f;
    const size_t nb = row.int_dots.size();
    for (size_t b0 = 0; b0 < nb; b0 += 4) {
        float sub_acc = 0.0f;
        float sub_dsum = 0.0f;
        const size_t b1 = std::min(nb, b0 + 4);
        for (size_t b = b0; b < b1; ++b) {
            const float d = (b & 1u) ? -row.scales[b] : row.scales[b];
            sub_dsum += d;
            const float f = dpas_biased_float(row.int_dots[b]);
            sub_acc = std::fma(f, d, sub_acc);
        }
        acc += std::fma(sub_dsum, -kBias, sub_acc);
    }
    return acc * row.act_scale;
}

// Per-block immediate unbias: acc = fma(f - kBias, d, acc) (zero bias ever enters acc!)
float q8p_per_block_unbias(const Q8PRow& row) {
    float acc = 0.0f;
    for (size_t b = 0; b < row.int_dots.size(); ++b) {
        const float d = (b & 1u) ? -row.scales[b] : row.scales[b];
        const float f = dpas_biased_float(row.int_dots[b]);
        const float dot_f = f - kBias; // exact integer recovery in FP32 since |int_dot| < 2^22
        acc = std::fma(dot_f, d, acc);
    }
    return acc * row.act_scale;
}

// Per-block immediate unbias + Neumaier compensated summation.
float q8p_per_block_neumaier(const Q8PRow& row) {
    float sum = 0.0f;
    float c = 0.0f;
    for (size_t b = 0; b < row.int_dots.size(); ++b) {
        const float d = (b & 1u) ? -row.scales[b] : row.scales[b];
        const float dot_f = dpas_biased_float(row.int_dots[b]) - kBias;
        const float prod = dot_f * d;
        const float t = sum + prod;
        if (std::abs(sum) >= std::abs(prod)) {
            c += (sum - t) + prod;
        } else {
            c += (prod - t) + sum;
        }
        sum = t;
    }
    return (sum + c) * row.act_scale;
}

// ---- HC-INT8 Prefill Fast Kernel Simulation (qwen4_hc_int8_prefill_fast.hpp L140-157, L230-265) ----
struct HCRow {
    size_t n_groups = 0;               // each group = 4 blocks of 32 elems = 128 elems
    std::vector<int32_t> int_dots;     // 4 * n_groups
    std::vector<float> d_scales;       // 4 * n_groups (per-32-elem weight scale)
    std::vector<float> act_scales;     // n_groups (per-128-elem activation scale s_g)
};

double hc_ref_fp64(const HCRow& row) {
    double acc = 0.0;
    for (size_t g = 0; g < row.n_groups; ++g) {
        double gsum = 0.0;
        for (size_t j = 0; j < 4; ++j) {
            gsum += static_cast<double>(row.int_dots[g * 4 + j]) * static_cast<double>(row.d_scales[g * 4 + j]);
        }
        acc += gsum * static_cast<double>(row.act_scales[g]);
    }
    return acc;
}

// Current production HC-INT8: pre = -kBias * (d0+d1+d2+d3), rescale acc = fma(acc, mul, pre), then 4x add_block(f_j, d_j)
float hc_current_presub(const HCRow& row) {
    float acc = 0.0f;
    float prev_s = 1.0f;
    for (size_t g = 0; g < row.n_groups; ++g) {
        const float sg = row.act_scales[g];
        const float mul = (g == 0) ? 0.0f : (prev_s / sg);
        const float d0 = row.d_scales[g * 4 + 0];
        const float d1 = row.d_scales[g * 4 + 1];
        const float d2 = row.d_scales[g * 4 + 2];
        const float d3 = row.d_scales[g * 4 + 3];
        const float pre = -kBias * (d0 + d1 + d2 + d3);
        acc = std::fma(acc, mul, pre);
        for (size_t j = 0; j < 4; ++j) {
            const float f = dpas_biased_float(row.int_dots[g * 4 + j]);
            acc = std::fma(f, row.d_scales[g * 4 + j], acc);
        }
        prev_s = sg;
    }
    return acc * prev_s;
}

// Immediate per-block unbias in HC-INT8: acc *= mul; then 4x acc = fma(f_j - kBias, d_j, acc) (no -4*kBias*d swing!).
float hc_per_block_unbias(const HCRow& row) {
    float acc = 0.0f;
    float prev_s = 1.0f;
    for (size_t g = 0; g < row.n_groups; ++g) {
        const float sg = row.act_scales[g];
        const float mul = (g == 0) ? 0.0f : (prev_s / sg);
        acc *= mul;
        for (size_t j = 0; j < 4; ++j) {
            const float dot_f = dpas_biased_float(row.int_dots[g * 4 + j]) - kBias;
            acc = std::fma(dot_f, row.d_scales[g * 4 + j], acc);
        }
        prev_s = sg;
    }
    return acc * prev_s;
}

// HC-INT8 per-block unbias + Neumaier compensated group accumulation in physical units.
float hc_per_block_neumaier(const HCRow& row) {
    float sum = 0.0f;
    float c = 0.0f;
    for (size_t g = 0; g < row.n_groups; ++g) {
        float gsum = 0.0f;
        for (size_t j = 0; j < 4; ++j) {
            const float dot_f = dpas_biased_float(row.int_dots[g * 4 + j]) - kBias;
            gsum = std::fma(dot_f, row.d_scales[g * 4 + j], gsum);
        }
        const float term = gsum * row.act_scales[g];
        const float t = sum + term;
        if (std::abs(sum) >= std::abs(term)) {
            c += (sum - t) + term;
        } else {
            c += (term - t) + sum;
        }
        sum = t;
    }
    return sum + c;
}

void print_row_summary(const char* name, const ErrorStats& cur, const ErrorStats* chunk4,
                       const ErrorStats& perblk, const ErrorStats& neum) {
    std::printf("  %-34s\n", name);
    std::printf("    current   : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                cur.rel_l2(), cur.max_abs, cur.p99_ulp(), cur.max_ulp);
    if (chunk4) {
        std::printf("    chunk4    : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                    chunk4->rel_l2(), chunk4->max_abs, chunk4->p99_ulp(), chunk4->max_ulp);
    }
    std::printf("    per-block : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                perblk.rel_l2(), perblk.max_abs, perblk.p99_ulp(), perblk.max_ulp);
    std::printf("    neumaier  : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                neum.rel_l2(), neum.max_abs, neum.p99_ulp(), neum.max_ulp);
}

void test_dpas_bias_exactness() {
    // Verify bit-exact recovery of f - kBias == float(int_dot) across full 32-elem int8 dot range [-520192, +520192].
    const int32_t samples[] = {0, 1, -1, 127, -128, 32768, -32768, 520192, -520192};
    for (int32_t x : samples) {
        const float f = dpas_biased_float(x);
        const float recovered = f - kBias;
        check(recovered == static_cast<float>(x), "#618 dpas_biased_float: f - kBias recovers exact int_dot");
    }
}

void run_q8p_screen() {
    constexpr size_t N_ROWS = 512;
    constexpr size_t K_BLOCKS = 128; // K = 4096 (typical Qwen4/35B hidden size)
    std::mt19937 rng(0x6182026u);
    std::uniform_int_distribution<int32_t> dot_normal(-40000, 40000);
    std::uniform_real_distribution<float> scale_normal(0.005f, 0.05f);

    std::printf("=== #618 Q8P Deferred Post-K Unbias Screen (K=%zu, blocks=%zu, rows=%zu) ===\n",
                K_BLOCKS * 32, K_BLOCKS, N_ROWS);

    // W1: Normal Gaussian-like balanced rows.
    {
        ErrorStats s_cur, s_ch4, s_pb, s_nm;
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.int_dots.resize(K_BLOCKS);
            row.scales.resize(K_BLOCKS);
            row.act_scale = 0.02f;
            for (size_t b = 0; b < K_BLOCKS; ++b) {
                row.int_dots[b] = dot_normal(rng);
                row.scales[b] = scale_normal(rng);
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_ch4.record(q8p_chunk4_unbias(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
            s_nm.record(q8p_per_block_neumaier(row), ref);
        }
        print_row_summary("W1: Q8P normal balanced rows (K=4096)", s_cur, &s_ch4, s_pb, s_nm);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.01,
              "#618 W1 normal: per-block unbias cuts Q8P relative L2 error by >100x");
    }

    // W2: Adversarial alternating scales (even blocks 10x larger than odd blocks -> huge |dsum|!).
    {
        ErrorStats s_cur, s_ch4, s_pb, s_nm;
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.int_dots.resize(K_BLOCKS);
            row.scales.resize(K_BLOCKS);
            row.act_scale = 0.02f;
            for (size_t b = 0; b < K_BLOCKS; ++b) {
                row.int_dots[b] = dot_normal(rng);
                row.scales[b] = (b & 1u) ? 0.004f : 0.045f; // alternating 11.25x scale imbalance
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_ch4.record(q8p_chunk4_unbias(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
            s_nm.record(q8p_per_block_neumaier(row), ref);
        }
        print_row_summary("W2: Q8P alternating scales (huge |dsum|)", s_cur, &s_ch4, s_pb, s_nm);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.001,
              "#618 W2 alt-scale: per-block unbias cuts Q8P relative L2 error by >1,000x");
    }

    // W3: Catastrophic cancellation (near-zero net dot product with large sum(|d|) and large |dsum|).
    {
        ErrorStats s_cur, s_ch4, s_pb, s_nm;
        std::uniform_int_distribution<int32_t> dot_small(-200, 200);
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.int_dots.resize(K_BLOCKS);
            row.scales.resize(K_BLOCKS);
            row.act_scale = 0.02f;
            for (size_t b = 0; b < K_BLOCKS; ++b) {
                // Paired opposite-sign dots so true net dot is small (~O(100)) while |bias * dsum| is ~3.6e7!
                const int32_t base = (b & 1u) ? -dot_small(rng) : dot_small(rng);
                row.int_dots[b] = base;
                row.scales[b] = (b & 1u) ? 0.005f : 0.050f;
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_ch4.record(q8p_chunk4_unbias(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
            s_nm.record(q8p_per_block_neumaier(row), ref);
        }
        print_row_summary("W3: Q8P near-zero net dot (cancellation)", s_cur, &s_ch4, s_pb, s_nm);
        check(s_cur.rel_l2() > 1e-2,
              "#618 W3 cancellation: deferred post-K unbias suffers >1% catastrophic relative error");
        check(s_pb.rel_l2() < 1e-6,
              "#618 W3 cancellation: per-block unbias restores <1e-6 FP32 precision");
    }
}

void run_hc_screen() {
    constexpr size_t N_ROWS = 512;
    constexpr size_t N_GROUPS = 32; // 32 groups x 128 elems = K=4096
    std::mt19937 rng(0x618C0DEu);
    std::uniform_int_distribution<int32_t> dot_normal(-40000, 40000);
    std::uniform_int_distribution<int32_t> dot_small(-150, 150);
    std::uniform_real_distribution<float> scale_w(0.005f, 0.05f);
    std::uniform_real_distribution<float> scale_act(0.01f, 0.08f);

    std::printf("=== #618 HC-INT8 Group-Local Pre-Subtract Screen (K=%zu, groups=%zu, rows=%zu) ===\n",
                N_GROUPS * 128, N_GROUPS, N_ROWS);

    // W4a: Normal HC-INT8 rows.
    {
        ErrorStats s_cur, s_pb, s_nm;
        for (size_t r = 0; r < N_ROWS; ++r) {
            HCRow row;
            row.n_groups = N_GROUPS;
            row.int_dots.resize(N_GROUPS * 4);
            row.d_scales.resize(N_GROUPS * 4);
            row.act_scales.resize(N_GROUPS);
            for (size_t g = 0; g < N_GROUPS; ++g) {
                row.act_scales[g] = scale_act(rng);
                for (size_t j = 0; j < 4; ++j) {
                    row.int_dots[g * 4 + j] = dot_normal(rng);
                    row.d_scales[g * 4 + j] = scale_w(rng);
                }
            }
            const double ref = hc_ref_fp64(row);
            s_cur.record(hc_current_presub(row), ref);
            s_pb.record(hc_per_block_unbias(row), ref);
            s_nm.record(hc_per_block_neumaier(row), ref);
        }
        print_row_summary("W4a: HC-INT8 normal rows (K=4096)", s_cur, nullptr, s_pb, s_nm);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.01,
              "#618 W4a HC normal: per-block unbias cuts HC-INT8 relative L2 error by >100x");
    }

    // W4b: HC-INT8 group-local cancellation (small dots + varying inter-group scale mul=s_{g-1}/s_g).
    {
        ErrorStats s_cur, s_pb, s_nm;
        for (size_t r = 0; r < N_ROWS; ++r) {
            HCRow row;
            row.n_groups = N_GROUPS;
            row.int_dots.resize(N_GROUPS * 4);
            row.d_scales.resize(N_GROUPS * 4);
            row.act_scales.resize(N_GROUPS);
            for (size_t g = 0; g < N_GROUPS; ++g) {
                row.act_scales[g] = (g & 1u) ? 0.01f : 0.04f; // 4x inter-group rescale swing
                for (size_t j = 0; j < 4; ++j) {
                    row.int_dots[g * 4 + j] = dot_small(rng);
                    row.d_scales[g * 4 + j] = scale_w(rng);
                }
            }
            const double ref = hc_ref_fp64(row);
            s_cur.record(hc_current_presub(row), ref);
            s_pb.record(hc_per_block_unbias(row), ref);
            s_nm.record(hc_per_block_neumaier(row), ref);
        }
        print_row_summary("W4b: HC-INT8 group-local cancellation", s_cur, nullptr, s_pb, s_nm);
        check(s_cur.rel_l2() > 1e-2,
              "#618 W4b HC cancel: pre-subtract suffers >1% relative error on small cancelling dots");
        check(s_pb.rel_l2() < 1e-6,
              "#618 W4b HC cancel: per-block unbias restores <1e-6 FP32 precision");
    }
}

} // namespace

int main() {
    test_dpas_bias_exactness();
    run_q8p_screen();
    run_hc_screen();
    if (g_failures == 0) {
        std::printf("CPU_Q8P_UNBIAS_618 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_Q8P_UNBIAS_618 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
