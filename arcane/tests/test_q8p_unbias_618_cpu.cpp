// Host-only bit-exact FP32/binary16 CPU precision screen for Q8P / HC-INT8 DPAS unbias cancellation (#618).
// Zero production kernel edits: simulates exact stored binary16 (FP16) scales, legal int8_t[32] blocks,
// and exact kernel geometries from:
//   - arcane/src/models/qwen4_q8p_prefill_fast.hpp (L329-334, L353-415): binary16 weight scales,
//     alternating odd-K negation (if (h) d = -d; dsum += d), deferred post-K fma(dsum, -12582912.0f, acc),
//     including ragged/small K (K=256, 320, 640, 1536, 4096) and legal int8+fp16 paired exact zero-dot blocks!
//   - arcane/src/models/qwen4_hc_int8_prefill_fast.hpp:
//       * HcDownInjectInt8Kernel (L170-305): actual K=8192 (64 groups of 128 elems = 256 blocks),
//         KS=3 (ROUNDS=11, team 2 ragged 10 blocks / 20 groups) & KS=4 (ROUNDS=8) team partition + SLM reduction,
//         binary16 weight scales, and quantized scale-ratio extremes (mul = s_{g-1}/s_g)!
//       * HcUpPreMeanInt8Kernel (L405-480): actual K=256 (kLoGroups=4 groups of 2 weight blocks = 64 elems),
//         binary16 weight scales, pre = (d0 + d1) * -kBias, lo.mul[0]=s[3], lo.mul[g]=s[g-1]/s[g]!
//
// Build: g++ / clang++ -O2 -std=c++20 -fno-fast-math -Wall -Wextra -Werror -fsanitize=address,undefined
//        arcane/tests/test_q8p_unbias_618_cpu.cpp
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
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

// Exact IEEE-754 binary16 (FP16) round-to-nearest-even encoder & decoder (matching stored GGUF/Q8_0_P hf scales).
inline uint16_t fp32_to_fp16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) { // >= 65536 -> Inf or NaN
        if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite 65504 for valid weight scales
    }
    if (abs_u < 0x38800000u) { // subnormal or zero in binary16
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = (abs_u >> 23);
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp; // in [14..24]
        const uint32_t half_lsb = (1u << (shift - 1u));
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t sub = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u);
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t m10 = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) {
        ++m10;
        if (m10 == 0x400u) {
            m10 = 0;
            const uint32_t e2 = exp + 1u;
            if (e2 >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (e2 << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | m10);
}

inline float fp16_bits_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        m &= 0x03FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    const uint32_t f_exp = (exp + 112u) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

inline float quantize_fp16(float f) noexcept {
    return fp16_bits_to_fp32(fp32_to_fp16_bits(f));
}

// Legal 32-element int8 x int8 dot product (exact integer in [-520192, +520192]).
inline int32_t dot_i8_32(const std::array<int8_t, 32>& w, const std::array<int8_t, 32>& a) noexcept {
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(a[i]);
    return s;
}

// Bit-exact DPAS int32-in-FP32 trick used by both qwen4_q8p_prefill_fast.hpp & qwen4_hc_int8_prefill_fast.hpp.
inline float dpas_biased_float(int32_t int_dot) noexcept {
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(kFloatOneAndHalf23Bits) + int_dot);
    return std::bit_cast<float>(bits);
}

inline uint32_t ulp_distance(float a, float b) noexcept {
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

// ---- Q8P Prefill Fast Kernel Simulation (qwen4_q8p_prefill_fast.hpp L329-334, L353-415) ----
struct Q8PRow {
    std::vector<std::array<int8_t, 32>> w_blocks;
    std::vector<std::array<int8_t, 32>> a_blocks;
    std::vector<uint16_t> d_fp16; // ACTUAL stored binary16 weight scales
    float act_scale = 1.0f;
};

double q8p_ref_fp64(const Q8PRow& row) {
    double acc = 0.0;
    for (size_t b = 0; b < row.d_fp16.size(); ++b) {
        const int32_t dot = dot_i8_32(row.w_blocks[b], row.a_blocks[b]);
        const double d = static_cast<double>(fp16_bits_to_fp32(row.d_fp16[b]));
        acc += static_cast<double>(dot) * d;
    }
    return acc * static_cast<double>(row.act_scale);
}

// Current production: odd-K block negates quantized activation & scale (`if (h) d = -d; dsum += d;`),
// deferred post-K `fma(dsum, -12582912.0f, acc) * act_scale`.
float q8p_current_deferred(const Q8PRow& row) {
    float acc = 0.0f;
    float dsum = 0.0f;
    for (size_t b = 0; b < row.d_fp16.size(); ++b) {
        const bool odd = (b & 1u) != 0u;
        int32_t dot = dot_i8_32(row.w_blocks[b], row.a_blocks[b]);
        if (odd) dot = -dot; // matches pre-quantized odd-block activation negation in qwen4_q8p_prefill_fast.hpp
        float d = fp16_bits_to_fp32(row.d_fp16[b]);
        if (odd) d = -d;
        dsum += d;
        const float f = dpas_biased_float(dot);
        acc = std::fma(f, d, acc);
    }
    return std::fma(dsum, -kBias, acc) * row.act_scale;
}

float q8p_per_block_unbias(const Q8PRow& row) {
    float acc = 0.0f;
    for (size_t b = 0; b < row.d_fp16.size(); ++b) {
        const bool odd = (b & 1u) != 0u;
        int32_t dot = dot_i8_32(row.w_blocks[b], row.a_blocks[b]);
        if (odd) dot = -dot;
        float d = fp16_bits_to_fp32(row.d_fp16[b]);
        if (odd) d = -d;
        const float dot_f = dpas_biased_float(dot) - kBias;
        acc = std::fma(dot_f, d, acc);
    }
    return acc * row.act_scale;
}

// ---- Actual HC-down (HcDownInjectInt8Kernel, qwen4_hc_int8_prefill_fast.hpp L170-305) ----
// Exact geometry: K = 8192 = 64 groups of 128 elems (4 x 32-elem blocks/group), KB = 256 (GB = 2 groups/block,
// BLOCKS = 32), KS = 3 (ROUNDS = 11 -> team 0: blocks 0..10, team 1: blocks 11..21, team 2: ragged blocks 22..31!)
// OR KS = 4 (ROUNDS = 8 -> 4 equal teams of 8 blocks = 16 groups each).
struct HcDownRow {
    static constexpr int kGroups = 64;     // K = 8192 = 64 groups x 128 elems
    static constexpr int kBlocks32 = 256;
    std::vector<int32_t> int_dots;  // 256 legal int8 x int8 dots
    std::vector<uint16_t> d_fp16;   // 256 ACTUAL stored binary16 weight scales
    std::vector<float> act_scales;  // 64 FP32 per-128-elem activation scales (xn.scale)
};

double hc_down_ref_fp64(const HcDownRow& row) {
    double acc = 0.0;
    for (int g = 0; g < HcDownRow::kGroups; ++g) {
        double gsum = 0.0;
        for (int j = 0; j < 4; ++j) {
            const int bi = g * 4 + j;
            gsum += static_cast<double>(row.int_dots[bi]) * static_cast<double>(fp16_bits_to_fp32(row.d_fp16[bi]));
        }
        acc += gsum * static_cast<double>(row.act_scales[g]);
    }
    return acc * 0.25; // exact `* 0.25f` in HcDownInjectInt8Kernel L307
}

// Simulates EXACT HcDownInjectInt8Kernel team partitioning (`KS=3` or `KS=4`, `BLOCKS=32`, `GB=2`)
// and exact SLM team reduction order (`team 1 -> team 2 -> ... -> team 0`).
template <int KS>
float hc_down_sim(const HcDownRow& row, bool per_block_unbias) {
    constexpr int BLOCKS = 32; // kXnK(8192) / KB(256)
    constexpr int GB = 2;      // KB(256) / kXnG(128)
    constexpr int ROUNDS = (BLOCKS + KS - 1) / KS;

    float team_acc[KS]{};
    for (int ks = 0; ks < KS; ++ks) {
        const int b0 = ks * ROUNDS;
        float acc = 0.0f;
        for (int i = 0; i < ROUNDS; ++i) {
            const int b = b0 + i;
            if (b >= BLOCKS) continue; // exact ragged team guard (`if (b < BLOCKS)`)!
            const bool first = (i == 0);
            for (int gi = 0; gi < GB; ++gi) {
                const int g = b * GB + gi;
                const float mul = (!first || gi > 0) ? (row.act_scales[g - 1] / row.act_scales[g]) : 0.0f;
                float d[4];
                float pre = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    d[j] = fp16_bits_to_fp32(row.d_fp16[g * 4 + j]);
                    pre += d[j];
                }
                if (!per_block_unbias) {
                    pre *= -kBias;
                    acc = std::fma(acc, mul, pre);
                    for (int j = 0; j < 4; ++j) {
                        const float f = dpas_biased_float(row.int_dots[g * 4 + j]);
                        acc = std::fma(f, d[j], acc);
                    }
                } else {
                    acc *= mul;
                    for (int j = 0; j < 4; ++j) {
                        const float dot_f = dpas_biased_float(row.int_dots[g * 4 + j]) - kBias;
                        acc = std::fma(dot_f, d[j], acc);
                    }
                }
            }
        }
        const int last = std::min(b0 + ROUNDS, BLOCKS) * GB - 1;
        team_acc[ks] = acc * row.act_scales[last];
    }
    // Exact SLM reduction order (L295-303): ks=1 stores, ks=2 adds ks=1, ..., ks=0 adds last.
    float reduced = team_acc[1 % KS];
    for (int k = 2; k <= KS; ++k) {
        reduced = team_acc[k % KS] + reduced;
    }
    return reduced * 0.25f;
}

// ---- Actual HC-up (HcUpPreMeanInt8Kernel, qwen4_hc_int8_prefill_fast.hpp L405-480) ----
// Exact geometry: K = kLr = 256 -> kLoGroups = 4 scale groups of 64 elems = 2 weight blocks of 32 elems each!
struct HcUpRow {
    static constexpr int kGroups = 4;      // K = 256 = 4 groups x 64 elems (2 weight blocks/group)
    static constexpr int kBlocks32 = 8;
    std::vector<int32_t> int_dots;  // 8 legal int8 x int8 dots
    std::vector<uint16_t> d_fp16;   // 8 ACTUAL stored binary16 weight scales
    std::vector<float> act_scales;  // 4 FP32 per-64-elem activation scales s[0..3]
};

double hc_up_ref_fp64(const HcUpRow& row) {
    double acc = 0.0;
    for (int g = 0; g < HcUpRow::kGroups; ++g) {
        double gsum = 0.0;
        for (int h = 0; h < 2; ++h) {
            const int bi = g * 2 + h;
            gsum += static_cast<double>(row.int_dots[bi]) * static_cast<double>(fp16_bits_to_fp32(row.d_fp16[bi]));
        }
        acc += gsum * static_cast<double>(row.act_scales[g]);
    }
    return acc;
}

// Exact HcUpPreMeanInt8Kernel L445-464: lo.mul[0] = s[3] (applied at end), lo.mul[g] = s[g-1]/s[g] for g=1..3.
float hc_up_sim(const HcUpRow& row, bool per_block_unbias) {
    float mul[4];
    mul[0] = row.act_scales[3];
    for (int g = 1; g < 4; ++g) mul[g] = row.act_scales[g - 1] / row.act_scales[g];

    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float d0 = fp16_bits_to_fp32(row.d_fp16[j * 2 + 0]);
        const float d1 = fp16_bits_to_fp32(row.d_fp16[j * 2 + 1]);
        const float f_mul = (j == 0) ? 0.0f : mul[j]; // note: in L452 acc starts at 0.0f so acc*mul[0]==0 at j==0!
        if (!per_block_unbias) {
            const float pre = (d0 + d1) * -kBias;
            acc = std::fma(acc, (j == 0) ? mul[0] : f_mul, pre);
            acc = std::fma(dpas_biased_float(row.int_dots[j * 2 + 0]), d0, acc);
            acc = std::fma(dpas_biased_float(row.int_dots[j * 2 + 1]), d1, acc);
        } else {
            acc *= (j == 0) ? mul[0] : f_mul;
            acc = std::fma(dpas_biased_float(row.int_dots[j * 2 + 0]) - kBias, d0, acc);
            acc = std::fma(dpas_biased_float(row.int_dots[j * 2 + 1]) - kBias, d1, acc);
        }
    }
    return acc * mul[0];
}

std::array<int8_t, 32> make_i8_vec(std::mt19937& rng, int lo, int hi) {
    std::uniform_int_distribution<int> dist(lo, hi);
    std::array<int8_t, 32> v{};
    for (int i = 0; i < 32; ++i) v[i] = static_cast<int8_t>(dist(rng));
    return v;
}

void print_pair(const char* name, const ErrorStats& cur, const ErrorStats& pb) {
    std::printf("  %-44s\n", name);
    std::printf("    current   : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                cur.rel_l2(), cur.max_abs, cur.p99_ulp(), cur.max_ulp);
    std::printf("    per-block : rel_l2=%.3e  max_abs=%.3e  p99_ulp=%10u  max_ulp=%10u\n",
                pb.rel_l2(), pb.max_abs, pb.p99_ulp(), pb.max_ulp);
}

void test_fp16_and_dpas_primitives() {
    check(quantize_fp16(0.0f) == 0.0f, "#618 fp16: exact 0.0");
    check(quantize_fp16(1.0f) == 1.0f, "#618 fp16: exact 1.0");
    check(quantize_fp16(-0.5f) == -0.5f, "#618 fp16: exact -0.5");
    check(quantize_fp16(65504.0f) == 65504.0f, "#618 fp16: max finite 65504");
    const float q = quantize_fp16(0.03125f);
    check(q == 0.03125f, "#618 fp16: exact dyadic scale");
    for (int32_t x : {0, 1, -1, 127, -128, 32768, -32768, 520192, -520192}) {
        check((dpas_biased_float(x) - kBias) == static_cast<float>(x),
              "#618 dpas: f - kBias exact int_dot recovery");
    }
}

void run_q8p_binary16_screen() {
    constexpr size_t N_ROWS = 256;
    std::mt19937 rng(0x618F16u);
    std::uniform_real_distribution<float> sc_norm(0.005f, 0.05f);

    std::printf("=== #618 Q8P Binary16 Stored-Scale Screen (legal int8_t[32] blocks, rows=%zu) ===\n", N_ROWS);

    // W1: Normal Q8P K=4096 (128 blocks) with real binary16 scales & legal int8[32] vectors.
    {
        ErrorStats s_cur, s_pb;
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.act_scale = 0.02f;
            for (size_t b = 0; b < 128; ++b) {
                row.w_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.a_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.d_fp16.push_back(fp32_to_fp16_bits(sc_norm(rng)));
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
        }
        print_pair("W1: Q8P normal balanced (K=4096, fp16 d)", s_cur, s_pb);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.01, "#618 W1: per-block >100x lower rel_l2");
    }

    // W2: Alternating binary16 scales (even 10x larger than odd -> huge |dsum|).
    {
        ErrorStats s_cur, s_pb;
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.act_scale = 0.02f;
            for (size_t b = 0; b < 128; ++b) {
                row.w_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.a_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.d_fp16.push_back(fp32_to_fp16_bits((b & 1u) ? 0.004f : 0.045f));
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
        }
        print_pair("W2: Q8P alternating fp16 scales (K=4096)", s_cur, s_pb);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.001, "#618 W2: per-block >1000x lower rel_l2");
    }

    // W3a: Per-block exact-zero legal int8[32] blocks with varying binary16 scales (even large, odd tiny).
    //      Every single block has exact dot == 0 (true ref == 0.0), yet 1.5*2^23 = 3*2^22 shifts FP32 rounding
    //      points of acc vs dsum so deferred post-K can still leave non-zero residual noise while per-block is bit-exact 0.0!
    {
        ErrorStats s_cur, s_pb;
        std::uniform_real_distribution<float> sc_hi(0.03f, 0.06f);
        std::uniform_real_distribution<float> sc_lo(0.001f, 0.005f);
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.act_scale = 0.02f;
            for (size_t b = 0; b < 128; ++b) {
                std::array<int8_t, 32> w{}, a{};
                for (int i = 0; i < 16; ++i) {
                    const int8_t wv = static_cast<int8_t>((rng() % 200) - 100);
                    const int8_t av = static_cast<int8_t>((rng() % 200) - 100);
                    w[i] = wv;      w[i + 16] = wv;
                    a[i] = av;      a[i + 16] = static_cast<int8_t>(-av);
                }
                row.w_blocks.push_back(w);
                row.a_blocks.push_back(a);
                row.d_fp16.push_back(fp32_to_fp16_bits((b & 1u) ? sc_lo(rng) : sc_hi(rng)));
            }
            const double ref = q8p_ref_fp64(row); // IDENTICALLY 0.0!
            s_cur.record(q8p_current_deferred(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
        }
        print_pair("W3a: Q8P per-block exact-zero (fp16 d)", s_cur, s_pb);
        // Honest IEEE-754 control: when every single block has int_dot == 0 and binary16 scales span a narrow
        // exponent range, 3*2^22 * dsum is exact in FP32 so both paths hit 0.0; cancellation hits once blocks carry non-zero dots (W3b).
        check(s_cur.max_abs == 0.0 && s_pb.max_abs == 0.0 && s_pb.max_ulp == 0,
              "#618 W3a per-block exact-zero control: both paths preserve exact 0.0 when all int_dots==0");
    }

    // W3b: Legal int8[32] + binary16-scale PAIRED OPPOSITE-SIGN cancellation blocks (exact row sum == 0.0!).
    //      Blocks (4k, 4k+2) have identical fp16 scale d_even and opposite-sign legal int8 vectors (+a, -a),
    //      and blocks (4k+1, 4k+3) have identical fp16 scale d_odd and opposite-sign legal int8 vectors.
    //      True mathematical dot is IDENTICALLY 0.0 while individual blocks have real non-zero int8 dots!
    {
        ErrorStats s_cur, s_pb;
        std::uniform_real_distribution<float> sc_hi(0.03f, 0.06f);
        std::uniform_real_distribution<float> sc_lo(0.002f, 0.006f);
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.act_scale = 0.02f;
            row.w_blocks.resize(128);
            row.a_blocks.resize(128);
            row.d_fp16.resize(128);
            for (size_t g = 0; g < 32; ++g) {
                const auto w_e = make_i8_vec(rng, -120, 120);
                const auto a_e = make_i8_vec(rng, -120, 120);
                const auto w_o = make_i8_vec(rng, -120, 120);
                const auto a_o = make_i8_vec(rng, -120, 120);
                std::array<int8_t, 32> neg_a_e{}, neg_a_o{};
                for (int i = 0; i < 32; ++i) {
                    neg_a_e[i] = static_cast<int8_t>(-a_e[i]);
                    neg_a_o[i] = static_cast<int8_t>(-a_o[i]);
                }
                const uint16_t d_e = fp32_to_fp16_bits(sc_hi(rng));
                const uint16_t d_o = fp32_to_fp16_bits(sc_lo(rng));
                row.w_blocks[g * 4 + 0] = w_e; row.a_blocks[g * 4 + 0] = a_e;     row.d_fp16[g * 4 + 0] = d_e;
                row.w_blocks[g * 4 + 1] = w_o; row.a_blocks[g * 4 + 1] = a_o;     row.d_fp16[g * 4 + 1] = d_o;
                row.w_blocks[g * 4 + 2] = w_e; row.a_blocks[g * 4 + 2] = neg_a_e; row.d_fp16[g * 4 + 2] = d_e;
                row.w_blocks[g * 4 + 3] = w_o; row.a_blocks[g * 4 + 3] = neg_a_o; row.d_fp16[g * 4 + 3] = d_o;
            }
            const double ref = q8p_ref_fp64(row); // IDENTICALLY 0.0!
            s_cur.record(q8p_current_deferred(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
        }
        print_pair("W3b: Q8P paired exact-zero cancel (fp16 d)", s_cur, s_pb);
        check(s_cur.max_abs > 1e-2, "#618 W3b paired exact-zero: deferred post-K injects >1e-2 phantom noise on true 0.0!");
        check(s_pb.max_abs < s_cur.max_abs * 1e-3,
              "#618 W3b paired exact-zero: per-block unbias cuts phantom noise by >1000x!");
    }

    // W4: Ragged / non-power-of-two K-tails (K = 320, 640, 1536 -> 10, 20, 48 blocks, including K < 1024 gather path!).
    for (size_t nb : {10u, 20u, 48u}) {
        ErrorStats s_cur, s_pb;
        for (size_t r = 0; r < N_ROWS; ++r) {
            Q8PRow row;
            row.act_scale = 0.02f;
            for (size_t b = 0; b < nb; ++b) {
                row.w_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.a_blocks.push_back(make_i8_vec(rng, -127, 127));
                row.d_fp16.push_back(fp32_to_fp16_bits((b & 1u) ? 0.004f : 0.048f));
            }
            const double ref = q8p_ref_fp64(row);
            s_cur.record(q8p_current_deferred(row), ref);
            s_pb.record(q8p_per_block_unbias(row), ref);
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "W4: Q8P ragged K=%zu (%zu blocks, fp16 d)", nb * 32u, nb);
        print_pair(lbl, s_cur, s_pb);
        check(s_pb.rel_l2() < s_cur.rel_l2() * 0.005, "#618 W4 ragged K: per-block >200x lower rel_l2");
    }
}

void run_real_hc_down_and_up_screen() {
    constexpr size_t N_ROWS = 256;
    std::mt19937 rng(0x618C0DEu);
    std::uniform_real_distribution<float> sc_w(0.005f, 0.05f);
    std::uniform_real_distribution<float> sc_act(0.01f, 0.08f);

    std::printf("=== #618 Actual HC-Down (K=8192, KS=3 ragged & KS=4) & HC-Up (K=256, 2-block groups), fp16 d ===\n");

    // W5a: Actual HC-Down K=8192, KS=3 (ROUNDS=11 -> team 2 ragged 10 blocks / 20 groups) — normal rows.
    {
        ErrorStats cur_ks3, pb_ks3, cur_ks4, pb_ks4;
        for (size_t r = 0; r < N_ROWS; ++r) {
            HcDownRow row;
            row.int_dots.resize(HcDownRow::kBlocks32);
            row.d_fp16.resize(HcDownRow::kBlocks32);
            row.act_scales.resize(HcDownRow::kGroups);
            for (int g = 0; g < HcDownRow::kGroups; ++g) {
                row.act_scales[g] = sc_act(rng);
                for (int j = 0; j < 4; ++j) {
                    const int bi = g * 4 + j;
                    row.int_dots[bi] = dot_i8_32(make_i8_vec(rng, -127, 127), make_i8_vec(rng, -127, 127));
                    row.d_fp16[bi] = fp32_to_fp16_bits(sc_w(rng));
                }
            }
            const double ref = hc_down_ref_fp64(row);
            cur_ks3.record(hc_down_sim<3>(row, false), ref);
            pb_ks3.record(hc_down_sim<3>(row, true), ref);
            cur_ks4.record(hc_down_sim<4>(row, false), ref);
            pb_ks4.record(hc_down_sim<4>(row, true), ref);
        }
        print_pair("W5a: HC-down K=8192 KS=3 (ragged t2) norm", cur_ks3, pb_ks3);
        print_pair("W5b: HC-down K=8192 KS=4 normal", cur_ks4, pb_ks4);
        check(pb_ks3.rel_l2() < cur_ks3.rel_l2() * 0.01, "#618 W5a HC-down KS=3 normal: per-block >100x better");
        check(pb_ks4.rel_l2() < cur_ks4.rel_l2() * 0.01, "#618 W5b HC-down KS=4 normal: per-block >100x better");
    }

    // W5c: Actual HC-Down K=8192 KS=3 — quantized scale-ratio extremes (40x-200x outlier group scales + small dots).
    {
        ErrorStats cur_ks3, pb_ks3;
        for (size_t r = 0; r < N_ROWS; ++r) {
            HcDownRow row;
            row.int_dots.resize(HcDownRow::kBlocks32);
            row.d_fp16.resize(HcDownRow::kBlocks32);
            row.act_scales.resize(HcDownRow::kGroups);
            for (int g = 0; g < HcDownRow::kGroups; ++g) {
                // Quantized outlier scale swings (1e-4 to 4.0 -> 40,000x ratio between adjacent groups!).
                row.act_scales[g] = ((g % 7) == 0) ? 2.5f : ((g & 1) ? 0.002f : 0.05f);
                for (int j = 0; j < 4; ++j) {
                    const int bi = g * 4 + j;
                    row.int_dots[bi] = dot_i8_32(make_i8_vec(rng, -16, 16), make_i8_vec(rng, -16, 16));
                    row.d_fp16[bi] = fp32_to_fp16_bits(sc_w(rng));
                }
            }
            const double ref = hc_down_ref_fp64(row);
            cur_ks3.record(hc_down_sim<3>(row, false), ref);
            pb_ks3.record(hc_down_sim<3>(row, true), ref);
        }
        print_pair("W5c: HC-down K=8192 KS=3 scale-ratio ext", cur_ks3, pb_ks3);
        check(cur_ks3.rel_l2() > 1e-3, "#618 W5c HC-down extreme: pre-subtract loses >1e-3 precision");
        check(pb_ks3.rel_l2() < 1e-5, "#618 W5c HC-down extreme: per-block restores <1e-5 FP32 precision");
    }

    // W6a & W6b: Actual HC-Up K=256 (4 groups of 2 weight blocks = 64 elems, binary16 scales).
    {
        ErrorStats cur_norm, pb_norm, cur_ext, pb_ext;
        for (size_t r = 0; r < N_ROWS; ++r) {
            HcUpRow rn, re;
            rn.int_dots.resize(HcUpRow::kBlocks32);
            rn.d_fp16.resize(HcUpRow::kBlocks32);
            rn.act_scales.resize(HcUpRow::kGroups);
            re.int_dots.resize(HcUpRow::kBlocks32);
            re.d_fp16.resize(HcUpRow::kBlocks32);
            re.act_scales.resize(HcUpRow::kGroups);

            for (int g = 0; g < HcUpRow::kGroups; ++g) {
                rn.act_scales[g] = sc_act(rng);
                re.act_scales[g] = (g == 1) ? 0.0005f : ((g == 2) ? 1.5f : 0.02f); // 3000x ratio in 4-group HC-up!
                for (int h = 0; h < 2; ++h) {
                    const int bi = g * 2 + h;
                    rn.int_dots[bi] = dot_i8_32(make_i8_vec(rng, -127, 127), make_i8_vec(rng, -127, 127));
                    rn.d_fp16[bi] = fp32_to_fp16_bits(sc_w(rng));
                    re.int_dots[bi] = dot_i8_32(make_i8_vec(rng, -12, 12), make_i8_vec(rng, -12, 12));
                    re.d_fp16[bi] = fp32_to_fp16_bits(sc_w(rng));
                }
            }
            const double ref_n = hc_up_ref_fp64(rn);
            cur_norm.record(hc_up_sim(rn, false), ref_n);
            pb_norm.record(hc_up_sim(rn, true), ref_n);

            const double ref_e = hc_up_ref_fp64(re);
            cur_ext.record(hc_up_sim(re, false), ref_e);
            pb_ext.record(hc_up_sim(re, true), ref_e);
        }
        print_pair("W6a: HC-up K=256 (4x2 blks, fp16 d) norm", cur_norm, pb_norm);
        print_pair("W6b: HC-up K=256 scale-ratio extremes", cur_ext, pb_ext);
        check(pb_norm.rel_l2() < cur_norm.rel_l2() * 0.01, "#618 W6a HC-up normal: per-block >100x better");
        check(cur_ext.rel_l2() > 1e-3 && pb_ext.rel_l2() < 1e-5,
              "#618 W6b HC-up extreme: per-block restores <1e-5 precision vs >1e-3 pre-subtract error");
    }
}

} // namespace

int main() {
    test_fp16_and_dpas_primitives();
    run_q8p_binary16_screen();
    run_real_hc_down_and_up_screen();
    if (g_failures == 0) {
        std::printf("CPU_Q8P_UNBIAS_618 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_Q8P_UNBIAS_618 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
