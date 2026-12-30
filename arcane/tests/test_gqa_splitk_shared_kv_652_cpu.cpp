// Issue #652 Stage 1: Pure-host C++20 0-ULP mathematical reference proof for paired-row
// shared FP16 KV loads in GqaSplitKPartKernel + GqaSplitKMergeKernel (kernels/attention/xe2_gqa_splitk.hpp).
// Compiles directly against production sizing helpers with -DB70_SHARED_HOST_ONLY (ZERO GPU edits!).
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DB70_SHARED_HOST_ONLY -Iarcane/include
//       arcane/tests/test_gqa_splitk_shared_kv_652_cpu.cpp -o /tmp/test_gqa_splitk_shared_kv_652_cpu
//   /tmp/test_gqa_splitk_shared_kv_652_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "kernels/attention/xe2_gqa_splitk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace b70;

long long g_checks = 0;
long long g_failures = 0;

#define CHECK(expr)                                                           \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(expr)) {                                                        \
            ++g_failures;                                                     \
            if (g_failures <= 64) {                                           \
                std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);  \
            }                                                                 \
        }                                                                     \
    } while (0)

// Exact IEEE-754 binary16 <-> binary32 software helpers (round-to-nearest-even, full subnormal/Inf/NaN).
constexpr uint16_t kFp16QNaN = 0x7E00u;
constexpr uint16_t kFp16PosInf = 0x7C00u;
constexpr uint16_t kFp16NegInf = 0xFC00u;

uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) { // Inf or NaN
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    if (exp >= -14) {
        // Normal binary16 with round-to-nearest-even.
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t h_mant = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
            ++h_mant;
            if (h_mant == 0x400u) {
                return static_cast<uint16_t>(sign | (h_exp + 0x400u));
            }
        }
        return static_cast<uint16_t>(sign | h_exp | h_mant);
    }
    if (exp < -25) return static_cast<uint16_t>(sign); // Underflow -> +/-0
    // Subnormal binary16
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    uint32_t h_mant = mant >> shift;
    const uint32_t half_bit = uint32_t{1} << (shift - 1u);
    const uint32_t rem = mant & ((uint32_t{1} << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (h_mant & 1u))) ++h_mant;
    return static_cast<uint16_t>(sign | h_mant);
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        int32_t e = -14;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x03FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (mant << 13));
    }
    if (exp == 31) {
        const uint32_t f_mant = (mant == 0) ? 0u : (0x00400000u | (mant << 13));
        return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
    }
    const uint32_t f_exp = static_cast<uint32_t>(static_cast<int32_t>(exp) - 15 + 127) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

// Deterministic 16-lane subgroup binary-tree sum matching SG=16 hardware reduction order.
float sg16_reduce_sum(const std::array<float, 16>& lane_vals) noexcept {
    std::array<float, 8> s8{};
    for (int i = 0; i < 8; ++i) s8[i] = lane_vals[i] + lane_vals[i + 8];
    std::array<float, 4> s4{};
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    const float s2_0 = s4[0] + s4[2];
    const float s2_1 = s4[1] + s4[3];
    return s2_0 + s2_1;
}

struct RowSplitBounds {
    int64_t start = 0;
    int64_t end = 0;
    int row_splits = 0;
    int64_t k0 = 0;
    int64_t k1 = 0;
    bool active() const noexcept { return k0 < k1; }
};

RowSplitBounds compute_row_split_bounds(int pos0, int m, int sp, int n_heads, int hd, int swa_window) noexcept {
    RowSplitBounds b{};
    b.end = static_cast<int64_t>(pos0) + m + 1;
    b.start = (swa_window > 0 && b.end > swa_window) ? (b.end - swa_window) : 0;
    const int64_t row_len = b.end - b.start;
    const int row_len_i = row_len > std::numeric_limits<int>::max()
                              ? std::numeric_limits<int>::max()
                              : static_cast<int>(row_len);
    b.row_splits = detail::gqa_splitk_row_splits(row_len_i, n_heads, hd);
    const int64_t row_block = (b.row_splits > 0) ? ((row_len + b.row_splits - 1) / b.row_splits) : 0;
    b.k0 = b.start + static_cast<int64_t>(sp) * row_block;
    b.k1 = (sp < b.row_splits) ? std::min(b.end, b.k0 + row_block) : b.k0;
    return b;
}

struct SplitKRunStats {
    uint64_t kv_key_loads = 0;
    uint64_t max_key_index_loaded = 0;
    bool any_load = false;
};

// Exact host mirror of GqaSplitKMergeKernel<HD> (xe2_gqa_splitk.hpp:309-367).
void run_splitk_merge_host(const std::vector<float>& part_o,
                           const std::vector<float>& part_ms,
                           std::vector<float>& out,
                           int M, int n_heads, int hd, int n_splits) {
    out.assign(static_cast<size_t>(M) * n_heads * hd, 0.0f);
    const int chunks = hd / 128;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
            const float* ms = part_ms.data() + head_idx * n_splits * 2;
            const float* parts = part_o.data() + head_idx * n_splits * hd;

            float g_max = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < n_splits; ++s) {
                if (ms[s * 2 + 1] > 0.0f) g_max = std::max(g_max, ms[s * 2]);
            }
            float g_sum = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                if (ms[s * 2 + 1] > 0.0f) {
                    const float w = (ms[s * 2] == g_max) ? 1.0f : std::exp(ms[s * 2] - g_max);
                    g_sum += ms[s * 2 + 1] * w;
                }
            }
            const float inv = std::isnan(g_sum) ? g_sum : ((g_sum > 0.0f) ? 1.0f / g_sum : 0.0f);
            float* op = out.data() + head_idx * hd;
            for (int lane = 0; lane < 16; ++lane) {
                std::vector<float> acc(static_cast<size_t>(chunks) * 8u, 0.0f);
                for (int s = 0; s < n_splits; ++s) {
                    if (!(ms[s * 2 + 1] > 0.0f)) continue;
                    const float w = (ms[s * 2] == g_max) ? 1.0f : std::exp(ms[s * 2] - g_max);
                    for (int c = 0; c < chunks; ++c) {
                        for (int e = 0; e < 8; ++e) {
                            acc[c * 8 + e] += parts[static_cast<size_t>(s) * hd + c * 128 + lane * 8 + e] * w;
                        }
                    }
                }
                for (int c = 0; c < chunks; ++c) {
                    for (int e = 0; e < 8; ++e) {
                        op[c * 128 + lane * 8 + e] = acc[c * 8 + e] * inv;
                    }
                }
            }
        }
    }
}

// Reference: Independent per-row GqaSplitKPartKernel<false, HD> + GqaSplitKMergeKernel<HD>.
// Handles M=1..4 (and automatically falls back to per-row single-pass softmax when row_len < 128,
// mirroring xe2_ops.hpp:2729-2745 straddle handling).
SplitKRunStats run_independent_splitk_f16(
    const std::vector<float>& Q,
    const std::vector<uint16_t>& k_f16,
    const std::vector<uint16_t>& v_f16,
    std::vector<float>& out,
    int M, int pos0, int n_heads, int n_kv_heads, int hd, float scale, int swa_window) {
    SplitKRunStats stats{};
    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_dim = n_kv_heads * hd;
    const int chunks = hd / 128;

    // Exact match to xe2_ops.hpp:2729-2745: straddling 128 splits into independent M=1 calls;
    // rows with row_len < 128 run single-split online softmax with the exact same SG=16 layout.
    const int last = (swa_window > 0) ? std::min(pos0 + M, swa_window) : (pos0 + M);
    const int max_splits = std::max(1, detail::gqa_splitk_row_splits(last, n_heads, hd));
    const size_t heads = static_cast<size_t>(M) * n_heads;
    std::vector<float> part_o(heads * max_splits * hd, 0.0f);
    std::vector<float> part_ms(heads * max_splits * 2, 0.0f);

    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_heads; ++h) {
            const int kvh = h / gqa_ratio;
            const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
            const float* qp = Q.data() + head_idx * hd;

            for (int sp = 0; sp < max_splits; ++sp) {
                RowSplitBounds b = compute_row_split_bounds(pos0, m, sp, n_heads, hd, swa_window);
                if (b.row_splits == 0) {
                    // Fallback single-split path for row_len < 128 (e.g., 127)
                    b.k0 = (sp == 0) ? b.start : b.end;
                    b.k1 = (sp == 0) ? b.end : b.end;
                }
                const size_t part_idx = head_idx * max_splits + sp;
                float* po = part_o.data() + part_idx * hd;
                if (!b.active()) {
                    part_ms[part_idx * 2] = -1e38f;
                    part_ms[part_idx * 2 + 1] = 0.0f;
                    continue;
                }

                std::vector<float> acc(static_cast<size_t>(hd), 0.0f);
                std::vector<float> v_f32(static_cast<size_t>(hd), 0.0f);
                float max_s = -std::numeric_limits<float>::infinity();
                float sum_e = 0.0f;

                for (int64_t t = b.k0; t < b.k1; ++t) {
                    ++stats.kv_key_loads;
                    stats.max_key_index_loaded = stats.any_load
                        ? std::max(stats.max_key_index_loaded, static_cast<uint64_t>(t))
                        : static_cast<uint64_t>(t);
                    stats.any_load = true;

                    const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
                    std::array<float, 16> lane_dot{};
                    for (int lane = 0; lane < 16; ++lane) {
                        float dot = 0.0f;
                        for (int c = 0; c < chunks; ++c) {
                            const int d = c * 128 + lane * 8;
                            for (int e = 0; e < 8; ++e) {
                                const float kf = fp16_to_fp32(k_f16[kv_off + d + e]);
                                v_f32[d + e] = fp16_to_fp32(v_f16[kv_off + d + e]);
                                dot += qp[d + e] * kf;
                            }
                        }
                        lane_dot[lane] = dot;
                    }
                    const float score = sg16_reduce_sum(lane_dot) * scale;
                    const float new_max = std::max(score, max_s);
                    const float alpha = (sum_e > 0.0f)
                        ? ((max_s == new_max) ? 1.0f : std::exp(max_s - new_max))
                        : 0.0f;
                    const float beta = (score == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : ((score == new_max) ? 1.0f : std::exp(score - new_max));
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;
                    for (int d = 0; d < hd; ++d) {
                        acc[d] = (beta > 0.0f) ? (acc[d] * alpha + beta * v_f32[d]) : (acc[d] * alpha);
                    }
                }
                std::memcpy(po, acc.data(), static_cast<size_t>(hd) * sizeof(float));
                part_ms[part_idx * 2] = max_s;
                part_ms[part_idx * 2 + 1] = sum_e;
            }
        }
    }

    run_splitk_merge_host(part_o, part_ms, out, M, n_heads, hd, max_splits);
    return stats;
}

// Candidate (#652): Paired-row union-span shared FP16 KV load kernel + identical GqaSplitKMergeKernel<HD>.
// Pairs adjacent rows (2p, 2p+1) for M >= 2 while preserving exact per-row split counts, exact causal
// bounds [k0_r, k1_r), unpaired odd tails, and exact FP32 arithmetic ordering!
// `inject_bug_drop_causal_guard` is a negative-control switch used ONLY by the negative-control test.
SplitKRunStats run_paired_union_splitk_f16(
    const std::vector<float>& Q,
    const std::vector<uint16_t>& k_f16,
    const std::vector<uint16_t>& v_f16,
    std::vector<float>& out,
    int M, int pos0, int n_heads, int n_kv_heads, int hd, float scale, int swa_window,
    bool inject_bug_drop_causal_guard = false) {
    SplitKRunStats stats{};
    const int gqa_ratio = n_heads / n_kv_heads;
    const int kv_dim = n_kv_heads * hd;
    const int chunks = hd / 128;

    const int last = (swa_window > 0) ? std::min(pos0 + M, swa_window) : (pos0 + M);
    const int max_splits = std::max(1, detail::gqa_splitk_row_splits(last, n_heads, hd));
    const size_t heads = static_cast<size_t>(M) * n_heads;
    std::vector<float> part_o(heads * max_splits * hd, 0.0f);
    std::vector<float> part_ms(heads * max_splits * 2, 0.0f);

    // Process adjacent pairs (m0, m1 = m0 + 1); odd tail has has_pair = false.
    for (int m0 = 0; m0 < M; m0 += 2) {
        const bool has_pair = (m0 + 1 < M);
        const int m1 = has_pair ? (m0 + 1) : m0;

        for (int h = 0; h < n_heads; ++h) {
            const int kvh = h / gqa_ratio;
            const size_t head_idx0 = static_cast<size_t>(m0) * n_heads + h;
            const size_t head_idx1 = static_cast<size_t>(m1) * n_heads + h;
            const float* qp0 = Q.data() + head_idx0 * hd;
            const float* qp1 = Q.data() + head_idx1 * hd;

            for (int sp = 0; sp < max_splits; ++sp) {
                RowSplitBounds b0 = compute_row_split_bounds(pos0, m0, sp, n_heads, hd, swa_window);
                if (b0.row_splits == 0) {
                    b0.k0 = (sp == 0) ? b0.start : b0.end;
                    b0.k1 = (sp == 0) ? b0.end : b0.end;
                }
                RowSplitBounds b1{};
                if (has_pair) {
                    b1 = compute_row_split_bounds(pos0, m1, sp, n_heads, hd, swa_window);
                    if (b1.row_splits == 0) {
                        b1.k0 = (sp == 0) ? b1.start : b1.end;
                        b1.k1 = (sp == 0) ? b1.end : b1.end;
                    }
                }

                const bool act0 = b0.active();
                const bool act1 = has_pair && b1.active();
                const size_t pidx0 = head_idx0 * max_splits + sp;
                const size_t pidx1 = head_idx1 * max_splits + sp;

                if (!act0) {
                    part_ms[pidx0 * 2] = -1e38f;
                    part_ms[pidx0 * 2 + 1] = 0.0f;
                }
                if (has_pair && !act1) {
                    part_ms[pidx1 * 2] = -1e38f;
                    part_ms[pidx1 * 2 + 1] = 0.0f;
                }
                if (!act0 && !act1) continue;

                const int64_t u0 = (act0 && act1) ? std::min(b0.k0, b1.k0) : (act0 ? b0.k0 : b1.k0);
                const int64_t u1 = (act0 && act1) ? std::max(b0.k1, b1.k1) : (act0 ? b0.k1 : b1.k1);

                std::vector<float> acc0(static_cast<size_t>(hd), 0.0f);
                std::vector<float> acc1(static_cast<size_t>(hd), 0.0f);
                std::vector<float> k_f32(static_cast<size_t>(hd), 0.0f);
                std::vector<float> v_f32(static_cast<size_t>(hd), 0.0f);
                float max0 = -std::numeric_limits<float>::infinity(), sum0 = 0.0f;
                float max1 = -std::numeric_limits<float>::infinity(), sum1 = 0.0f;

                for (int64_t t = u0; t < u1; ++t) {
                    const bool in0 = act0 && (t >= b0.k0) && (inject_bug_drop_causal_guard ? true : (t < b0.k1));
                    const bool in1 = act1 && (t >= b1.k0) && (t < b1.k1);
                    if (!in0 && !in1) continue; // Disjoint gap at split-bucket transition -> 0 KV load!

                    // SHARED FP16 KV LOAD: load K[t, kvh] and V[t, kvh] ONCE for both rows!
                    ++stats.kv_key_loads;
                    stats.max_key_index_loaded = stats.any_load
                        ? std::max(stats.max_key_index_loaded, static_cast<uint64_t>(t))
                        : static_cast<uint64_t>(t);
                    stats.any_load = true;

                    const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
                    for (int d = 0; d < hd; ++d) {
                        k_f32[d] = fp16_to_fp32(k_f16[kv_off + d]);
                        v_f32[d] = fp16_to_fp32(v_f16[kv_off + d]);
                    }

                    if (in0) {
                        std::array<float, 16> lane_dot0{};
                        for (int lane = 0; lane < 16; ++lane) {
                            float dot = 0.0f;
                            for (int c = 0; c < chunks; ++c) {
                                const int d = c * 128 + lane * 8;
                                for (int e = 0; e < 8; ++e) dot += qp0[d + e] * k_f32[d + e];
                            }
                            lane_dot0[lane] = dot;
                        }
                        const float score0 = sg16_reduce_sum(lane_dot0) * scale;
                        const float nmax0 = std::max(score0, max0);
                        const float alpha0 = (sum0 > 0.0f)
                            ? ((max0 == nmax0) ? 1.0f : std::exp(max0 - nmax0))
                            : 0.0f;
                        const float beta0 = (score0 == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : ((score0 == nmax0) ? 1.0f : std::exp(score0 - nmax0));
                        sum0 = sum0 * alpha0 + beta0;
                        max0 = nmax0;
                        for (int d = 0; d < hd; ++d) {
                            acc0[d] = (beta0 > 0.0f) ? (acc0[d] * alpha0 + beta0 * v_f32[d]) : (acc0[d] * alpha0);
                        }
                    }

                    if (in1) {
                        std::array<float, 16> lane_dot1{};
                        for (int lane = 0; lane < 16; ++lane) {
                            float dot = 0.0f;
                            for (int c = 0; c < chunks; ++c) {
                                const int d = c * 128 + lane * 8;
                                for (int e = 0; e < 8; ++e) dot += qp1[d + e] * k_f32[d + e];
                            }
                            lane_dot1[lane] = dot;
                        }
                        const float score1 = sg16_reduce_sum(lane_dot1) * scale;
                        const float nmax1 = std::max(score1, max1);
                        const float alpha1 = (sum1 > 0.0f)
                            ? ((max1 == nmax1) ? 1.0f : std::exp(max1 - nmax1))
                            : 0.0f;
                        const float beta1 = (score1 == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : ((score1 == nmax1) ? 1.0f : std::exp(score1 - nmax1));
                        sum1 = sum1 * alpha1 + beta1;
                        max1 = nmax1;
                        for (int d = 0; d < hd; ++d) {
                            acc1[d] = (beta1 > 0.0f) ? (acc1[d] * alpha1 + beta1 * v_f32[d]) : (acc1[d] * alpha1);
                        }
                    }
                }

                if (act0) {
                    std::memcpy(part_o.data() + pidx0 * hd, acc0.data(), static_cast<size_t>(hd) * sizeof(float));
                    part_ms[pidx0 * 2] = max0;
                    part_ms[pidx0 * 2 + 1] = sum0;
                }
                if (act1) {
                    std::memcpy(part_o.data() + pidx1 * hd, acc1.data(), static_cast<size_t>(hd) * sizeof(float));
                    part_ms[pidx1 * 2] = max1;
                    part_ms[pidx1 * 2 + 1] = sum1;
                }
            }
        }
    }

    run_splitk_merge_host(part_o, part_ms, out, M, n_heads, hd, max_splits);
    return stats;
}

struct SplitMix64 {
    uint64_t s = 0x652FA57C0DE0001ull;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

bool bit_exact_equal(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool all_finite(const std::vector<float>& v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Builds a KV buffer of length `valid_end + extra_poison` where:
//   - [0, valid_start) (expired SWA prefix) is poisoned with alternating qNaN / +Inf / -Inf!
//   - [valid_start, valid_end) has deterministic finite FP16 values!
//   - [valid_end, valid_end + extra_poison) (future keys past causal bound!) is poisoned with qNaN / +Inf / -Inf!
void build_poisoned_kv_and_q(int M, int pos0, int n_heads, int n_kv_heads, int hd, int swa_window,
                             uint64_t seed,
                             std::vector<float>& Q,
                             std::vector<uint16_t>& k_f16,
                             std::vector<uint16_t>& v_f16) {
    SplitMix64 rng(seed);
    Q.resize(static_cast<size_t>(M) * n_heads * hd);
    for (float& x : Q) x = rng.uniform(-1.25f, 1.25f);

    const int valid_end = pos0 + M;
    const int valid_start = (swa_window > 0 && (pos0 + 1) > swa_window) ? (pos0 + 1 - swa_window) : 0;
    const int total_pos = valid_end + 16; // 16 poisoned future rows!
    const size_t kv_dim = static_cast<size_t>(n_kv_heads) * hd;

    k_f16.resize(static_cast<size_t>(total_pos) * kv_dim);
    v_f16.resize(static_cast<size_t>(total_pos) * kv_dim);

    const std::array<uint16_t, 3> poisons{kFp16QNaN, kFp16PosInf, kFp16NegInf};
    for (int t = 0; t < total_pos; ++t) {
        const bool is_poison = (t < valid_start) || (t >= valid_end);
        const size_t base = static_cast<size_t>(t) * kv_dim;
        if (is_poison) {
            for (size_t i = 0; i < kv_dim; ++i) {
                k_f16[base + i] = poisons[(t + i) % 3u];
                v_f16[base + i] = poisons[(t + i + 1u) % 3u];
            }
        } else {
            // Make boundary causal rows (t >= pos0) deliberately large-magnitude so any causal leak explodes!
            const float mag = (t >= pos0) ? 4.0f : 1.0f;
            for (size_t i = 0; i < kv_dim; ++i) {
                k_f16[base + i] = fp32_to_fp16(rng.uniform(-mag, mag));
                v_f16[base + i] = fp32_to_fp16(rng.uniform(-mag, mag));
            }
        }
    }
}

void test_fp16_codec_sanity() {
    CHECK(std::isnan(fp16_to_fp32(kFp16QNaN)));
    CHECK(std::isinf(fp16_to_fp32(kFp16PosInf)) && fp16_to_fp32(kFp16PosInf) > 0.0f);
    CHECK(std::isinf(fp16_to_fp32(kFp16NegInf)) && fp16_to_fp32(kFp16NegInf) < 0.0f);
    for (float x : {0.0f, -0.0f, 1.0f, -1.5f, 0.25f, 65504.0f, 6.103515625e-5f}) {
        const float rt = fp16_to_fp32(fp32_to_fp16(x));
        CHECK(std::bit_cast<uint32_t>(rt) == std::bit_cast<uint32_t>(x));
    }
}

// Core 0-ULP proof across M={1,2,3,4}, lengths {127, 128, 129, 4096}, split-bucket transitions,
// SWA shifts, Qwen3.5-4B / Qwen3.8-27B TP1 & TP2 / HD=128 geometries, and poisoned future rows!
void test_zero_ulp_matrix_and_poisoned_future_rows() {
    struct Case {
        const char* name;
        int n_heads;
        int n_kv_heads;
        int hd;
        int pos0;
        int swa_window;
    };

    const std::vector<Case> cases = {
        {"len_127_fallback",        16, 4, 256,  126,   0}, // row0=127 (straddles 128 for M>=2!)
        {"len_128_entry",           16, 4, 256,  127,   0}, // row0=128, row1=129, row2=130, row3=131
        {"len_129_after_entry",     16, 4, 256,  128,   0}, // row0=129..132
        {"bucket_191_to_192_q38",   24, 4, 256,  190,   0}, // Qwen3.8-27B TP1: splits transition 2 -> 3!
        {"bucket_255_to_256_tp2",   12, 2, 256,  254,   0}, // Qwen3.8-27B TP2: splits transition 3 -> 4!
        {"bucket_1023_to_1024_q38", 24, 4, 256, 1022,   0}, // Qwen3.8-27B TP1: splits transition 15 -> 16!
        {"swa_128_shift",           16, 4, 256,  200, 128}, // SWA=128: start_1 = start_0 + 1 AND end_1 = end_0 + 1!
        {"swa_256_shift_hd128",     16, 4, 128,  400, 256}, // HD=128 + SWA=256!
        {"len_4096_ceil_step_q35",  16, 4, 256, 4095,   0}, // Qwen3.5-4B @ 4096->4097 (row_block steps 128->129!)
        {"len_4097_steady_q35",     16, 4, 256, 4096,   0}, // Qwen3.5-4B @ 4097->4098 (steady row_block=129 -> ~2.00x!)
        {"len_4096_ceil_step_q38",  24, 4, 256, 4095,   0}, // Qwen3.8-27B TP1 @ 4K (32 splits)
    };

    uint64_t seed = 0x6520001ull;
    for (const auto& c : cases) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
        for (int M : {1, 2, 3, 4}) {
            std::vector<float> Q;
            std::vector<uint16_t> k_f16, v_f16;
            build_poisoned_kv_and_q(M, c.pos0, c.n_heads, c.n_kv_heads, c.hd, c.swa_window, ++seed, Q, k_f16, v_f16);

            std::vector<float> out_ind, out_pair;
            const auto st_ind = run_independent_splitk_f16(
                Q, k_f16, v_f16, out_ind, M, c.pos0, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window);
            const auto st_pair = run_paired_union_splitk_f16(
                Q, k_f16, v_f16, out_pair, M, c.pos0, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window);

            // 1. ZERO NaN/Inf leak from poisoned future/expired rows!
            CHECK(all_finite(out_ind));
            CHECK(all_finite(out_pair));
            CHECK(st_pair.max_key_index_loaded < static_cast<uint64_t>(c.pos0 + M));

            // 2. BIT-EXACT 0-ULP EQUALITY between independent and paired-row shared FP16 KV!
            CHECK(bit_exact_equal(out_ind, out_pair));

            // 3. Verify partial acceptance / M=1 serial invariance on prefix rows!
            if (M == 4 && !detail::gqa_splitk_straddles_128(c.pos0, M, c.swa_window)) {
                for (int acc_m : {1, 2, 3}) {
                    std::vector<float> Q_sub(Q.begin(), Q.begin() + static_cast<size_t>(acc_m) * c.n_heads * c.hd);
                    std::vector<float> out_sub;
                    (void)run_paired_union_splitk_f16(
                        Q_sub, k_f16, v_f16, out_sub, acc_m, c.pos0, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window);
                    const size_t prefix_floats = static_cast<size_t>(acc_m) * c.n_heads * c.hd;
                    CHECK(std::memcmp(out_sub.data(), out_pair.data(), prefix_floats * sizeof(float)) == 0);
                }
            }

            // 4. Verify KV load reduction for M >= 2 at 4K (both row_block ceiling-step and steady state)!
            if (c.pos0 == 4095) {
                // Ceiling-step boundary 4096->4097 (row_block 128->129 shifts split sp by sp keys: ~1.78x / 1.41x / 1.88x)
                const double ratio = static_cast<double>(st_ind.kv_key_loads) /
                                     static_cast<double>(st_pair.kv_key_loads);
                if (M == 1) CHECK(st_pair.kv_key_loads == st_ind.kv_key_loads);
                if (M == 2) CHECK(ratio > 1.75);
                if (M == 3) CHECK(ratio > 1.40);
                if (M == 4) CHECK(ratio > 1.85);
            } else if (c.pos0 == 4096) {
                // Steady-state 4097->4098 (31/32 steps share exact row_block -> ~2.00x / ~1.50x!)
                const double ratio = static_cast<double>(st_ind.kv_key_loads) /
                                     static_cast<double>(st_pair.kv_key_loads);
                if (M == 1) CHECK(st_pair.kv_key_loads == st_ind.kv_key_loads);
                if (M == 2 || M == 4) CHECK(ratio > 1.99);
                if (M == 3) CHECK(ratio > 1.49);
            }
        }
    }

    // Negative control: dropping row-0's causal bound `t < b0.k1` MUST fail equality immediately!
    {
        const int M = 2, pos0 = 128, n_heads = 16, n_kv_heads = 4, hd = 256;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> Q;
        std::vector<uint16_t> k_f16, v_f16;
        build_poisoned_kv_and_q(M, pos0, n_heads, n_kv_heads, hd, 0, 0xBAD0652ull, Q, k_f16, v_f16);
        std::vector<float> out_ind, out_bug;
        (void)run_independent_splitk_f16(Q, k_f16, v_f16, out_ind, M, pos0, n_heads, n_kv_heads, hd, scale, 0);
        (void)run_paired_union_splitk_f16(
            Q, k_f16, v_f16, out_bug, M, pos0, n_heads, n_kv_heads, hd, scale, 0,
            /*inject_bug_drop_causal_guard=*/true);
        CHECK(!bit_exact_equal(out_ind, out_bug));
    }
}

// Long-context 32,768-key proof (Qwen3.8-27B gqa_ratio=6, HD=256, 32 splits) covering BOTH the
// exact 32768->32769 row_block ceiling step (1024->1025) AND 32769->32770 steady state (~2.00x)!
void test_32k_long_context_zero_ulp_and_kv_savings() {
    const int n_heads = 6;
    const int n_kv_heads = 1;
    const int hd = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    CHECK(detail::gqa_splitk_row_splits(32768, n_heads, hd) == 32);

    for (int pos0 : {32767, 32768}) {
        std::vector<float> Q;
        std::vector<uint16_t> k_f16, v_f16;
        build_poisoned_kv_and_q(4, pos0, n_heads, n_kv_heads, hd, 0,
                                0x327680652ull + static_cast<uint64_t>(pos0), Q, k_f16, v_f16);

        for (int M : {1, 2, 3, 4}) {
            std::vector<float> Qm(Q.begin(), Q.begin() + static_cast<size_t>(M) * n_heads * hd);
            std::vector<float> out_ind, out_pair;
            const auto st_ind = run_independent_splitk_f16(
                Qm, k_f16, v_f16, out_ind, M, pos0, n_heads, n_kv_heads, hd, scale, 0);
            const auto st_pair = run_paired_union_splitk_f16(
                Qm, k_f16, v_f16, out_pair, M, pos0, n_heads, n_kv_heads, hd, scale, 0);

            CHECK(all_finite(out_ind) && all_finite(out_pair));
            CHECK(st_pair.max_key_index_loaded == static_cast<uint64_t>(pos0 + M - 1));
            CHECK(bit_exact_equal(out_ind, out_pair));

            const double ratio = static_cast<double>(st_ind.kv_key_loads) /
                                 static_cast<double>(st_pair.kv_key_loads);
            if (M == 1) CHECK(st_pair.kv_key_loads == st_ind.kv_key_loads);
            if (pos0 == 32767) {
                // Ceiling-step 32768->32769 (row_block 1024->1025): ~1.97x (M=2), ~1.48x (M=3), ~1.98x (M=4)
                if (M == 2 || M == 4) CHECK(ratio > 1.96);
                if (M == 3) CHECK(ratio > 1.48);
            } else {
                // Steady-state 32769->32770 (same row_block=1025): ~1.9999x (M=2,4), ~1.500x (M=3)
                if (M == 2 || M == 4) CHECK(ratio > 1.999);
                if (M == 3) CHECK(ratio > 1.499);
            }
        }
    }
}

} // namespace

int main() {
    test_fp16_codec_sanity();
    test_zero_ulp_matrix_and_poisoned_future_rows();
    test_32k_long_context_zero_ulp_and_kv_savings();

    std::printf("GQA_SPLITK_SHARED_KV_652_CPU %s checks=%lld failures=%lld\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
