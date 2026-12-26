// DSpark gate: MXFP4 expert banks, six-rank expert split, GGUF header, Markov +
// confidence head, target-tap concat, injected KV and block-uniform attention.
//
// CPU / CI (no SYCL):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I arcane/include/runtime
//       arcane/tests/test_dsv41_dspark_gpu.cpp -o /tmp/test_dsv41_dspark_cpu   (host-only is automatic)
// Card 5 (SYCL AOT):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O3 -std=c++20 -fp-model=precise -ffp-contract=off
//       -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror
//       -I arcane/include/runtime arcane/tests/test_dsv41_dspark_gpu.cpp -o /tmp/test_dsv41_dspark_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:5 /tmp/test_dsv41_dspark_gpu
// The real-checkpoint stage runs when the dspark GGUF exists (override the path with
// B70_DSPARK_GGUF); otherwise it prints an explicit SKIPPED line and the synthetic
// checks still decide the exit code. Host buffers are ordinary pageable vectors.
// A plain host compiler (no -fsycl) always gets the host-only build.
#if !defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
#define B70_SHARED_HOST_ONLY 1
#endif
#if __has_include("runtime/platform.hpp")
#include "runtime/platform.hpp"
#else
#include "../include/runtime/platform.hpp"
#endif
#include "../include/kernels/quant/xe2_dsv41_mxfp4.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mx = b70::dsv41_mxfp4;
namespace ds = b70::dsv41_dspark;

constexpr const char* kDefaultGguf =
    "/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1017-GGUF/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf";

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const char* name, const std::string& detail = {}) {
    if (ok) ++g_pass; else ++g_fail;
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : "  ", detail.c_str());
    std::fflush(stdout);
}

std::string fmt(const char* f, double a, double b = 0.0, double c = 0.0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), f, a, b, c);
    return buf;
}

struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (float(next() >> 40) * 0x1p-24f); }
    uint16_t bf16(float lo, float hi) { return uint16_t(std::bit_cast<uint32_t>(uniform(lo, hi)) >> 16); }
};

// ---- literal llama.cpp references -------------------------------------------------
struct RefBlockMxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(RefBlockMxfp4) == 17);
constexpr int8_t kRefKvaluesFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float ref_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) bits = 0x00200000 << x;
    else bits = (uint32_t)(x - 1) << 23;
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

void ref_dequantize_row_mxfp4(const RefBlockMxfp4* x, float* y, int64_t k) {
    static const int qk = 32;
    const int nb = int(k / qk);
    for (int i = 0; i < nb; i++) {
        const float d = ref_e8m0_to_fp32_half(x[i].e);
        for (int j = 0; j < qk / 2; ++j) {
            const int8_t x0 = kRefKvaluesFp4[x[i].qs[j] & 0x0F];
            const int8_t x1 = kRefKvaluesFp4[x[i].qs[j] >> 4];
            y[i * qk + j + 0] = x0 * d;
            y[i * qk + j + qk / 2] = x1 * d;
        }
    }
}

// OCP E2M1 decoded independently, then doubled (the kvalues convention).
int e2m1_doubled(int code) {
    const int sign = (code >> 3) & 1, ex = (code >> 1) & 3, man = code & 1;
    const double mag = ex == 0 ? man * 0.5 : (1.0 + man * 0.5) * std::ldexp(1.0, ex - 1);
    const int v = int(mag * 2.0);
    return sign ? -v : v;
}

std::vector<uint8_t> random_mxfp4(SplitMix64& rng, int N, int K, uint8_t e_lo, uint8_t e_hi) {
    std::vector<uint8_t> w(mx::row_bytes(K) * size_t(N));
    for (size_t b = 0; b < w.size(); b += mx::kBlockBytes) {
        w[b] = uint8_t(e_lo + rng.next() % uint64_t(e_hi - e_lo + 1));
        for (int j = 1; j < mx::kBlockBytes; ++j) w[b + size_t(j)] = uint8_t(rng.next());
    }
    return w;
}

std::vector<float> random_f32(SplitMix64& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = rng.uniform(lo, hi);
    return v;
}

// |y - exact| <= (adds + 1) * 2^-24 * sum|w x| for the fixed lane order.
bool check_mxfp4_vs_double(const std::vector<uint8_t>& w, const std::vector<float>& x, const std::vector<float>& y,
                           int N, int K, int M, double& worst) {
    std::vector<float> row(static_cast<size_t>(K));
    const double gamma = double(2 * (K / mx::kBlockElems) + 5) * 0x1p-24;
    worst = 0.0;
    bool ok = true;
    for (int n = 0; n < N; ++n) {
        mx::dequant_row_mxfp4(w.data() + size_t(n) * mx::row_bytes(K), row.data(), K);
        for (int m = 0; m < M; ++m) {
            double s = 0.0, a = 0.0;
            for (int k = 0; k < K; ++k) {
                const double p = double(row[size_t(k)]) * double(x[size_t(m) * K + k]);
                s += p;
                a += std::fabs(p);
            }
            const double err = std::fabs(double(y[size_t(m) * N + n]) - s);
            worst = std::max(worst, a > 0 ? err / a : err);
            if (err > gamma * a + 1e-30) ok = false;
        }
    }
    return ok;
}

// Independent Markov + confidence reference in double, following the oracle's chain
// so each step compares like with like. Argmax disagreements are only allowed when the
// two candidates are within tol in exact arithmetic.
struct MarkovRefResult {
    double col_err = 0.0, conf_err = 0.0;
    int near_ties = 0;
    bool ok = true;
};

MarkovRefResult markov_vs_double(int32_t anchor, int M, int V, int H, const float* base, const float* hc,
                                 const uint16_t* w1, const uint16_t* w2, const float* cp,
                                 const float* col, const float* conf, const int32_t* draft) {
    MarkovRefResult r;
    int32_t prev = anchor;
    std::vector<double> cd(static_cast<size_t>(V));
    for (int i = 0; i < M; ++i) {
        const uint16_t* w1p = w1 + size_t(prev) * ds::kMarkovRank;
        double best = -INFINITY;
        int32_t best_i = 0;
        for (int v = 0; v < V; ++v) {
            double s = 0.0, a = 0.0;
            for (int k = 0; k < ds::kMarkovRank; ++k) {
                const double p = double(ds::bf16_to_f32(w2[size_t(v) * ds::kMarkovRank + k])) * double(ds::bf16_to_f32(w1p[k]));
                s += p;
                a += std::fabs(p);
            }
            const double b = base[size_t(i) * V + v];
            cd[size_t(v)] = b + s;
            const double err = std::fabs(double(col[size_t(i) * V + v]) - cd[size_t(v)]);
            const double bound = 24.0 * 0x1p-24 * (a + std::fabs(b)) + 1e-30;
            r.col_err = std::max(r.col_err, err);
            if (err > bound) r.ok = false;
            if (cd[size_t(v)] >= best) {
                best = cd[size_t(v)];
                best_i = v;
            }
        }
        if (best_i != draft[i]) {
            if (std::fabs(cd[size_t(best_i)] - cd[size_t(draft[i])]) <= 1e-5) ++r.near_ties;
            else r.ok = false;
        }
        if (cp && conf) {
            double z = 0.0, a = 0.0;
            for (int k = 0; k < H + ds::kMarkovRank; ++k) {
                const double f = k < H ? double(hc[size_t(i) * H + k]) : double(ds::bf16_to_f32(w1p[k - H]));
                z += double(cp[k]) * f;
                a += std::fabs(double(cp[k]) * f);
            }
            const double sd = 1.0 / (1.0 + std::exp(-z));
            const double err = std::fabs(double(conf[i]) - sd);
            r.conf_err = std::max(r.conf_err, err);
            if (err > 0.25 * double(H / 16 + 32) * 0x1p-24 * a + 1e-6) r.ok = false;
        }
        prev = draft[i];
    }
    return r;
}

// ---- CPU stages -----------------------------------------------------------------
void cpu_e8m0_and_values() {
    bool all = true;
    for (int x = 0; x < 256; ++x) {
        const float got = mx::e8m0_to_fp32_half(uint8_t(x));
        const float lit = ref_e8m0_to_fp32_half(uint8_t(x));
        const float ldx = std::ldexp(1.0f, x - 128);
        if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(lit) ||
            std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(ldx))
            all = false;
    }
    check(all, "e8m0_to_fp32_half: all 256 codes == llama.cpp formula == 2^(x-128) (bitwise)");

    std::vector<uint8_t> blocks(mx::kBlockBytes * 4, 0x11);
    for (int b = 0; b < 4; ++b) blocks[size_t(b) * mx::kBlockBytes] = uint8_t(127 + b);
    bool ok_valid = mx::validate_mxfp4_scales(blocks.data(), 4) == 4;
    blocks[2 * mx::kBlockBytes] = 0xFF;
    bool threw = false;
    try {
        mx::validate_mxfp4_scales(blocks.data(), 4);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(ok_valid && threw, "validate_mxfp4_scales: accepts 0x7F..0x82, rejects NaN scale 0xFF");

    bool vals = true;
    for (int c = 0; c < 16; ++c) {
        if (mx::kValuesMxfp4[c] != kRefKvaluesFp4[c] || mx::kValuesMxfp4[c] != e2m1_doubled(c) ||
            mx::mxfp4_value(uint32_t(c)) != mx::kValuesMxfp4[c] ||
            std::bit_cast<uint32_t>(float(mx::mxfp4_value(uint32_t(c)))) != std::bit_cast<uint32_t>(float(kRefKvaluesFp4[c])))
            vals = false;
    }
    check(vals, "kValuesMxfp4: 16 codes == kvalues_fp4 == OCP E2M1 x2 == packed device decode");
    check(mx::row_bytes(5120) == 2720 && mx::row_bytes(2304) == 1224 && mx::kTypeMxfp4 == 39,
          "row_bytes: K=5120 -> 2720 B, K=2304 -> 1224 B (odd blocks unaligned)");
}

void cpu_dequant_and_matmul() {
    SplitMix64 rng{0xD5BA4C0FFEEULL};
    bool exact = true;
    for (int K : {2304, 5120}) {
        auto w = random_mxfp4(rng, 3, K, 0, 254);
        std::vector<float> a(static_cast<size_t>(K)), b(static_cast<size_t>(K));
        for (int r = 0; r < 3; ++r) {
            const uint8_t* row = w.data() + size_t(r) * mx::row_bytes(K);
            std::vector<RefBlockMxfp4> rb(static_cast<size_t>(K / 32));
            std::memcpy(rb.data(), row, mx::row_bytes(K));
            mx::dequant_row_mxfp4(row, a.data(), K);
            ref_dequantize_row_mxfp4(rb.data(), b.data(), K);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) exact = false;
        }
    }
    check(exact, "dequant_row_mxfp4 == llama.cpp dequantize_row_mxfp4 (low nibble j, high nibble j+16; all scales)");

    for (auto [N, K, M] : {std::array<int, 3>{48, 5120, 5}, std::array<int, 3>{40, 2304, 6}, std::array<int, 3>{17, 64, 1}}) {
        auto w = random_mxfp4(rng, N, K, 110, 135);
        auto x = random_f32(rng, size_t(M) * K, -1.0f, 1.0f);
        std::vector<float> y(size_t(M) * N);
        mx::matmul_mxfp4_cpu(w.data(), x.data(), y.data(), N, K, M);
        double worst = 0.0;
        const bool ok = check_mxfp4_vs_double(w, x, y, N, K, M, worst);
        check(ok, ("matmul_mxfp4_cpu vs double [N=" + std::to_string(N) + ", K=" + std::to_string(K) +
                   ", M=" + std::to_string(M) + "]").c_str(),
              fmt("worst rel err %.3g", worst));
    }
    bool threw = false;
    try {
        std::vector<uint8_t> w(17);
        std::vector<float> x(31), y(1);
        mx::matmul_mxfp4_cpu(w.data(), x.data(), y.data(), 1, 31, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "matmul_mxfp4_cpu rejects K % 32 != 0");
}

void cpu_partition() {
    int sum = 0;
    bool ok = true;
    std::array<int, ds::kRanks> seen{};
    for (int r = 0; r < ds::kRanks; ++r) {
        sum += ds::rank_expert_count(r);
        if (ds::rank_expert_begin(r) + ds::rank_expert_count(r) != ds::rank_expert_begin(r + 1)) ok = false;
    }
    for (int e = 0; e < ds::kExperts; ++e) {
        const int r = ds::rank_of_expert(e), l = ds::local_expert_index(e);
        if (r < 0 || r >= ds::kRanks || l < 0 || l >= ds::rank_expert_count(r) || ds::rank_expert_begin(r) + l != e) ok = false;
        ++seen[size_t(r)];
    }
    for (int r = 0; r < ds::kRanks; ++r)
        if (seen[size_t(r)] != ds::rank_expert_count(r)) ok = false;
    const bool counts = seen == std::array<int, 6>{22, 22, 21, 21, 21, 21};
    check(ok && counts && sum == 128 && ds::rank_expert_begin(2) == 44 && ds::local_expert_index(43) == 21,
          "expert partition 22/22/21/21/21/21: sum 128, every expert on one rank, local ids contiguous");
}

void cpu_argmax_and_concat() {
    const float a[] = {1.f, 3.f, 3.f, 2.f};
    const float b[] = {-INFINITY, -INFINITY, -INFINITY};
    const float c[] = {0.f, -0.f, -1.f};
    const float d[] = {5.f, 7.f, 1.f, 7.f, 6.f, 7.f, -2.f};
    check(ds::argmax_ggml(a, 4) == 2 && ds::argmax_ggml(b, 3) == 2 && ds::argmax_ggml(c, 3) == 1 && ds::argmax_ggml(d, 7) == 5,
          "argmax_ggml: last index of the maximum wins (ggml_vec_argmax_f32)");

    SplitMix64 rng{77};
    const int M = 5;
    auto t0 = random_f32(rng, size_t(M) * ds::kHidden, -3, 3), t1 = random_f32(rng, size_t(M) * ds::kHidden, -3, 3),
         t2 = random_f32(rng, size_t(M) * ds::kHidden, -3, 3);
    std::vector<float> out(size_t(M) * ds::kTapWidth);
    ds::concat_target_taps_cpu(t0.data(), t1.data(), t2.data(), out.data(), M);
    bool ok = true;
    for (int m = 0; m < M; ++m)
        for (int dd = 0; dd < ds::kHidden; ++dd) {
            const size_t o = size_t(m) * ds::kTapWidth;
            if (std::bit_cast<uint32_t>(out[o + size_t(dd)]) != std::bit_cast<uint32_t>(t0[size_t(m) * ds::kHidden + size_t(dd)]) ||
                std::bit_cast<uint32_t>(out[o + 5120 + size_t(dd)]) != std::bit_cast<uint32_t>(t1[size_t(m) * ds::kHidden + size_t(dd)]) ||
                std::bit_cast<uint32_t>(out[o + 10240 + size_t(dd)]) != std::bit_cast<uint32_t>(t2[size_t(m) * ds::kHidden + size_t(dd)]))
                ok = false;
        }
    check(ok, "concat_target_taps_cpu: [5, 3 x 5120] -> [5, 15360], taps 37/38/39 in order, bit-exact");
}

struct MarkovCase {
    int V = 0, H = ds::kHidden;
    int32_t anchor = 0;
    std::vector<float> base, hc, cp;
    std::vector<uint16_t> w1, w2;
};

MarkovCase synthetic_markov(uint64_t seed, int V, int M) {
    SplitMix64 rng{seed};
    MarkovCase c;
    c.V = V;
    c.anchor = int32_t(rng.next() % uint64_t(V));
    c.base = random_f32(rng, size_t(M) * V, -2.0f, 2.0f);
    c.hc = random_f32(rng, size_t(M) * c.H, -1.0f, 1.0f);
    c.cp = random_f32(rng, size_t(c.H + ds::kMarkovRank), -0.02f, 0.02f);
    c.w1.resize(size_t(V) * ds::kMarkovRank);
    c.w2.resize(size_t(V) * ds::kMarkovRank);
    for (auto& h : c.w1) h = rng.bf16(-0.25f, 0.25f);
    for (auto& h : c.w2) h = rng.bf16(-0.25f, 0.25f);
    return c;
}

void cpu_markov_chain() {
    const int V = 4099;
    MarkovCase c = synthetic_markov(0xA11CE, V, ds::kBlockSize);
    std::vector<float> col5(size_t(5) * V), conf5(5);
    std::vector<int32_t> draft5(5);
    ds::markov_head_cpu(c.anchor, 5, V, c.H, c.base.data(), c.hc.data(), c.w1.data(), c.w2.data(), c.cp.data(),
                        col5.data(), conf5.data(), draft5.data());
    for (int M = 1; M <= ds::kBlockSize; ++M) {
        std::vector<float> col(size_t(M) * V), conf(static_cast<size_t>(M));
        std::vector<int32_t> draft(static_cast<size_t>(M));
        ds::markov_head_cpu(c.anchor, M, V, c.H, c.base.data(), c.hc.data(), c.w1.data(), c.w2.data(), c.cp.data(),
                            col.data(), conf.data(), draft.data());
        const auto r = markov_vs_double(c.anchor, M, V, c.H, c.base.data(), c.hc.data(), c.w1.data(), c.w2.data(),
                                        c.cp.data(), col.data(), conf.data(), draft.data());
        const bool prefix = std::memcmp(col.data(), col5.data(), col.size() * sizeof(float)) == 0 &&
                            std::memcmp(conf.data(), conf5.data(), conf.size() * sizeof(float)) == 0 &&
                            std::equal(draft.begin(), draft.end(), draft5.begin());
        bool conf_range = true;
        for (float v : conf) conf_range = conf_range && v > 0.0f && v < 1.0f;
        check(r.ok && prefix && conf_range,
              ("markov+conf chain block_drafts=" + std::to_string(M) + " vs double, prefix of M=5").c_str(),
              fmt("col err %.3g, conf err %.3g, near ties %.0f", r.col_err, r.conf_err, r.near_ties));
    }
    std::printf("INFO synthetic chain anchor=%d drafts=%d,%d,%d,%d,%d conf0=%.6f\n", c.anchor, draft5[0], draft5[1],
                draft5[2], draft5[3], draft5[4], double(conf5[0]));

    bool threw = false;
    try {
        ds::markov_head_cpu(c.anchor, 6, V, c.H, c.base.data(), c.hc.data(), c.w1.data(), c.w2.data(), c.cp.data(),
                            col5.data(), conf5.data(), draft5.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "markov_head_cpu rejects block_drafts > dflash.block_size (5)");

    // Issue #358: CPU nonfinite contract cases (keeping argmax_ggml finite control distinct).
    const float nf_a[] = {9.f, std::numeric_limits<float>::quiet_NaN(), 1.f};
    const float nf_b[] = {9.f, std::numeric_limits<float>::quiet_NaN(), 1.f, std::numeric_limits<float>::quiet_NaN()};
    const float nf_tie[] = {3.f, 3.f, -1.f};
    const float nf_mask[] = {-INFINITY, -5.f, -INFINITY, -2.f, -INFINITY};
    const float nf_all_minf[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const float nf_pinf[] = {9.f, std::numeric_limits<float>::infinity(), 1.f};
    std::vector<float> nf_1027(1027, -INFINITY);
    nf_1027[3] = 90.f;
    nf_1027[1023] = std::numeric_limits<float>::quiet_NaN();
    nf_1027[1025] = 9.f;
    check(ds::argmax_markov_proposal(nf_a, 3) == ds::kInvalidProposal &&
              ds::argmax_markov_proposal(nf_b, 4) == ds::kInvalidProposal &&
              ds::argmax_markov_proposal(nf_1027.data(), 1027) == ds::kInvalidProposal &&
              ds::argmax_markov_proposal(nf_tie, 3) == 1 &&
              ds::argmax_markov_proposal(nf_mask, 5) == 3 &&
              ds::argmax_markov_proposal(nf_all_minf, 4) == ds::kInvalidProposal &&
              ds::argmax_markov_proposal(nf_pinf, 3) == ds::kInvalidProposal,
          "argmax_markov_proposal (#358): NaN/+inf/all-(-inf) -> -1, mixed -inf masks and finite ties preserved");
}

// ---- Mode 1 injection and Mode 2 block-uniform SWA --------------------------------
constexpr int kRingElems = ds::kSwa * ds::kHeadDim;
constexpr int kInjectPos = 127;
constexpr int kPositions[] = {0, 7, 127, 128, 300};
constexpr int kBlocks[] = {1, 2, 5};
constexpr int kInjections[] = {1, 5, 128, 129, 200};

// Scalar commit in token order, including all overwritten rows when M > 128.
std::vector<uint16_t> commit_reference(const std::vector<float>& kv, int pos0) {
    std::vector<uint16_t> ring(kRingElems, 0x7e00);
    for (size_t i = 0; i < kv.size(); ++i)
        ring[(size_t(pos0) * ds::kHeadDim + i) % kRingElems] = std::bit_cast<uint16_t>(static_cast<_Float16>(kv[i]));
    return ring;
}

struct AttentionCase {
    std::vector<uint16_t> ring;
    std::vector<float> query, kv, sinks, window, ref;

    AttentionCase(int pos, int B) {
        SplitMix64 rng{0x5a17u + uint64_t(pos * 7 + B)};
        auto past = random_f32(rng, size_t(pos) * ds::kHeadDim, -1, 1);
        ring = commit_reference(past, 0);
        query = random_f32(rng, size_t(B) * ds::kQDim, -2, 2);
        kv = random_f32(rng, size_t(B) * ds::kHeadDim, -1, 1);
        sinks = random_f32(rng, ds::kHeads, -1, 3);
        // Independent mask on absolute positions, without looking up the ring (dflash.cpp:98-102, n_swa=129).
        for (int t = 0; t < pos + B; ++t) {
            if (pos - t > 128) continue;
            const float* row = t < pos ? past.data() + t * 512 : kv.data() + (t - pos) * 512;
            for (int d = 0; d < 512; ++d) window.push_back(float(static_cast<_Float16>(row[d])));
        }
        ref.resize(query.size());
        ds::attend_dspark_block_cpu(ring.data(), query.data(), kv.data(), sinks.data(), pos, B, ref.data());
    }

    // Evaluate the definition in double, with direct sink normalization and
    // no subgroup reductions. Keep the prescribed FP32 angle recurrence.
    double max_error(int pos) const {
        double worst = 0;
        for (size_t off = 0; off < query.size(); off += 512) {
            double values[512]{};
            double denom = std::exp(double(sinks[off / 512 % 64]));
            for (size_t j = 0; j < window.size(); j += 512) {
                double dot = 0;
                for (int d = 0; d < 512; ++d) dot += double(query[off + d]) * window[j + d];
                const double weight = std::exp(dot / std::sqrt(512.0));
                denom += weight;
                for (int d = 0; d < 512; ++d) values[d] += weight * window[j + d];
            }
            float theta = float(pos + int(off / ds::kQDim));
            for (int d = 448; d < 512; d += 2) {
                const double c = std::cos(double(theta)), s = std::sin(double(theta));
                const double a = values[d], b = values[d + 1];
                values[d] = a * c + b * s;
                values[d + 1] = b * c - a * s;
                theta *= std::pow(10000.0f, -2.0f / 64);
            }
            for (int d = 0; d < 512; ++d) {
                if (!std::isfinite(ref[off + d])) return INFINITY;
                worst = std::max(worst, std::abs(ref[off + d] - values[d] / denom));
            }
        }
        return worst;
    }
};

template<class Fn>
bool rejects_argument(Fn&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void cpu_attention() {
    for (int M : kInjections) {
        SplitMix64 rng{uint64_t(M)};
        const auto kv = random_f32(rng, size_t(M) * ds::kHeadDim, -1, 1);
        const auto expected = commit_reference(kv, kInjectPos);
        std::vector<_Float16> ring(kRingElems, std::bit_cast<_Float16>(uint16_t(0x7e00)));
        const ds::detail::Injection injection(kInjectPos, M);
        // Reverse order exposes any dependence on overwriting an earlier row.
        for (size_t i = size_t(injection.retained) * ds::kHeadDim; i > 0; --i)
            injection.store(ring.data(), kv.data(), i - 1);
        check(injection.retained == std::min(M, 128) &&
                  !std::memcmp(ring.data(), expected.data(), kRingElems * sizeof(uint16_t)),
              "CPU injected KV vs serial FP16 commit", fmt("M=%.0f", M));
    }
    for (int pos : kPositions) for (int B : kBlocks) {
        const AttentionCase c(pos, B);
        const double error = c.max_error(pos);
        check(error < 2e-6, "CPU block attention vs scalar FP64",
              fmt("pos0=%.0f B=%.0f max_abs=%.3g", pos, B, error));
    }
    AttentionCase c(0, 1);
    auto attend = [&](int pos, int B, float* out) {
        ds::attend_dspark_block_cpu(c.ring.data(), c.query.data(), c.kv.data(), c.sinks.data(), pos, B, out);
    };
    check(rejects_argument([&] { attend(-1, 1, c.ref.data()); }) &&
          rejects_argument([&] { attend(INT32_MAX, 1, c.ref.data()); }) &&
          rejects_argument([&] { attend(0, 0, c.ref.data()); }) &&
          rejects_argument([&] { attend(0, ds::kBlockSize + 1, c.ref.data()); }) &&
          rejects_argument([&] { attend(0, 1, nullptr); }) &&
          rejects_argument([&] { attend(0, 1, c.query.data()); }),
          "CPU block attention rejects invalid positions, sizes and output buffers");
}

// ---- real checkpoint --------------------------------------------------------------
struct RealData {
    bool present = false;
    std::vector<uint16_t> w1, w2;
    std::vector<float> cp;
    std::vector<uint8_t> gate_e5;     // blk.0.ffn_gate_exps expert 5  [N=2304, K=5120]
    std::vector<uint8_t> down_e127;   // blk.2.ffn_down_exps expert 127 [N=5120, K=2304]
};

bool bf16_finite(uint16_t h) { return (h & 0x7F80u) != 0x7F80u; }

void cpu_real_checkpoint(RealData& rd) {
    const char* env = std::getenv("B70_DSPARK_GGUF");
    const std::filesystem::path p = env && *env ? env : kDefaultGguf;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) {
        std::printf("SKIPPED real dspark checkpoint stage: %s not present (synthetic checks still gate)\n", p.string().c_str());
        return;
    }
    const double t0 = b70::now_s();
    ds::DsparkWeights wts(p);
    const ds::DsparkHeader& h = wts.header();
    const double t_parse = b70::now_s() - t0;
    check(h.file_size == 7976914240ull && h.tensors.size() == 78 && h.n_kv == 57 && h.data_start == 5265728 &&
              h.alignment == 32 && h.count_mxfp4 == 9 && h.count_q8_0 == 25 && h.count_f32 == 42 && h.count_bf16 == 2 &&
              h.n_tokens == 129280 && h.n_merges == 127741,
          "real GGUF header: 57 KVs, 78 tensors (9 MXFP4 / 25 Q8_0 / 42 F32 / 2 BF16), data start 5265728",
          fmt("parse %.3f s", t_parse));
    uint64_t max_end = 0;
    for (const auto& t : h.tensors) max_end = std::max(max_end, t.file_offset + t.nbytes);
    check(max_end == h.file_size && h.tensor("markov_w1.weight").file_offset == 5265728ull + 7839245312ull &&
              h.tensor("blk.0.ffn_down_exps.weight").row_bytes == 1224 && h.tensor("blk.0.ffn_gate_exps.weight").row_bytes == 2720,
          "real GGUF tensor table: offsets, row_bytes and last tensor end == file size");

    // Sampled MXFP4 rows from all nine banks: first / middle / last expert, first / last row.
    size_t rows = 0, blocks = 0, nonfinite = 0, bad_scale = 0;
    for (int b = 0; b < 3; ++b)
        for (const char* kind : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const auto& t = h.tensor("blk." + std::to_string(b) + "." + kind + ".weight");
            const int K = int(t.ne[0]);
            const uint64_t per_expert = t.ne[1];
            std::vector<uint8_t> row(static_cast<size_t>(t.row_bytes));
            std::vector<float> deq(static_cast<size_t>(K));
            for (int e : {0, 63, 127})
                for (uint64_t r : {uint64_t(0), per_expert / 2 + 1, per_expert - 1}) {
                    wts.read_rows(t, uint64_t(e) * per_expert + r, 1, row.data(), row.size());
                    for (size_t o = 0; o < row.size(); o += mx::kBlockBytes) bad_scale += row[o] == 0xFF;
                    blocks += size_t(K / 32);
                    mx::dequant_row_mxfp4(row.data(), deq.data(), K);
                    for (float v : deq) nonfinite += !std::isfinite(v);
                    ++rows;
                }
        }
    check(bad_scale == 0 && nonfinite == 0 && rows == 81,
          "real MXFP4: 81 sampled rows over 9 banks, 0 NaN scales, 0 NaN/Inf values",
          fmt("%.0f blocks", double(blocks)));

    rd.w1.resize(size_t(ds::kVocab) * ds::kMarkovRank);
    rd.w2.resize(rd.w1.size());
    rd.cp.resize(size_t(ds::kConfIn));
    wts.read_tensor_bytes("markov_w1.weight", rd.w1.data(), rd.w1.size() * 2);
    wts.read_tensor_bytes("markov_w2.weight", rd.w2.data(), rd.w2.size() * 2);
    wts.read_tensor_bytes("conf_proj.weight", rd.cp.data(), rd.cp.size() * 4);
    size_t bad = 0;
    for (uint16_t v : rd.w1) bad += !bf16_finite(v);
    for (uint16_t v : rd.w2) bad += !bf16_finite(v);
    for (float v : rd.cp) bad += !std::isfinite(v);
    check(bad == 0, "real markov_w1 / markov_w2 (BF16 [256, 129280]) and conf_proj (F32 [5376, 1]): 0 NaN/Inf");

    const auto& gate0 = h.tensor("blk.0.ffn_gate_exps.weight");
    const auto& down2 = h.tensor("blk.2.ffn_down_exps.weight");
    rd.gate_e5.resize(size_t(ds::DsparkWeights::expert_bytes(gate0)));
    rd.down_e127.resize(size_t(ds::DsparkWeights::expert_bytes(down2)));
    wts.read_expert_slice(gate0, 5, rd.gate_e5.data(), rd.gate_e5.size());
    wts.read_expert_slice(down2, 127, rd.down_e127.data(), rd.down_e127.size());
    bool scales_ok = true;
    try {
        mx::validate_mxfp4_scales(rd.gate_e5.data(), rd.gate_e5.size() / mx::kBlockBytes, "gate e5");
        mx::validate_mxfp4_scales(rd.down_e127.data(), rd.down_e127.size() / mx::kBlockBytes, "down e127");
    } catch (const std::exception&) {
        scales_ok = false;
    }
    check(scales_ok && rd.gate_e5.size() == 2304u * 2720u && rd.down_e127.size() == 5120u * 1224u,
          "real expert slices (rank 0 local 5, rank 5 local 20): pread sizes and scales valid");

    // One chained Markov + confidence check on the real head weights.
    SplitMix64 rng{0x5EED};
    const int M = ds::kBlockSize;
    auto base = random_f32(rng, size_t(M) * ds::kVocab, -4.0f, 4.0f);
    auto hc = random_f32(rng, size_t(M) * ds::kHidden, -1.0f, 1.0f);
    const int32_t anchor = 1000;
    std::vector<float> col(size_t(M) * ds::kVocab), conf(static_cast<size_t>(M));
    std::vector<int32_t> draft(static_cast<size_t>(M));
    ds::markov_head_cpu(anchor, M, ds::kVocab, ds::kHidden, base.data(), hc.data(), rd.w1.data(), rd.w2.data(),
                        rd.cp.data(), col.data(), conf.data(), draft.data());
    const auto r = markov_vs_double(anchor, M, ds::kVocab, ds::kHidden, base.data(), hc.data(), rd.w1.data(),
                                    rd.w2.data(), rd.cp.data(), col.data(), conf.data(), draft.data());
    check(r.ok, "real-weight 5-step markov+conf chain vs double",
          fmt("col err %.3g, conf err %.3g, near ties %.0f", r.col_err, r.conf_err, r.near_ties));
    std::printf("INFO real chain anchor=%d drafts=%d,%d,%d,%d,%d conf=%.5f,%.5f,%.5f,%.5f,%.5f\n", anchor, draft[0],
                draft[1], draft[2], draft[3], draft[4], double(conf[0]), double(conf[1]), double(conf[2]),
                double(conf[3]), double(conf[4]));
    rd.present = true;
}

#ifndef B70_SHARED_HOST_ONLY
// ---- Card-5 GPU stages ------------------------------------------------------------
template <typename T>
struct Dev {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& qq, size_t count) : q(qq), p(sycl::malloc_device<T>(count, qq)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Dev(sycl::queue& qq, const std::vector<T>& h) : Dev(qq, h.size()) { up(h); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() {
        try { q.wait(); } catch (...) {}
        try { sycl::free(p, q); } catch (...) {}
    }
    void up(const std::vector<T>& h) { q.memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw(); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
        return h;
    }
    void poison() { q.memset(p, 0xff, n * sizeof(T)).wait_and_throw(); }
};

struct Diff {
    double max_abs = 0.0;
    size_t ulp_diff = 0;
};
Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(double(a[i]) - double(b[i]));
        if (!(e <= d.max_abs)) d.max_abs = std::isnan(e) ? INFINITY : e;
        d.ulp_diff += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]);
    }
    return d;
}

void gpu_mxfp4(sycl::queue& q, const std::vector<uint8_t>& w, int N, int K, const std::vector<int>& Ms, const char* tag,
               uint64_t seed) {
    SplitMix64 rng{seed};
    Dev<uint8_t> dw(q, w);
    for (int M : Ms) {
        auto x = random_f32(rng, size_t(M) * K, -1.0f, 1.0f);
        std::vector<float> ref(size_t(M) * N);
        mx::matmul_mxfp4_cpu(w.data(), x.data(), ref.data(), N, K, M);
        Dev<float> dx(q, x), dy(q, size_t(M) * N);
        dy.poison();
        mx::launch_mxfp4_gemm(q, dw.p, dx.p, dy.p, N, K, M).wait_and_throw();
        const auto got = dy.down();
        const Diff d = diff(got, ref);
        check(d.max_abs == 0.0 && d.ulp_diff == 0,
              (std::string("GPU mxfp4 ") + tag + " [K=" + std::to_string(K) + " -> N=" +
                                  std::to_string(N) + ", M=" + std::to_string(M) + "] 0-ULP").c_str(),
              fmt("max_abs %.3g, %.0f of %.0f values differ in bits", d.max_abs, double(d.ulp_diff), double(got.size())));
    }
}

void gpu_mxfp4_routed_hits_gpu_plan(sycl::queue& q) {
    SplitMix64 rng{0x41D5A4B2ULL};
    constexpr int kExperts = 22;
    constexpr int kM = 8;
    constexpr int kMaxHits = 24;
    constexpr int K = ds::kHidden;
    constexpr int FF = ds::kFfn;
    constexpr int E = ds::kHidden;
    constexpr float kClamp = 10.0f;

    const auto gate_w = random_mxfp4(rng, size_t(kExperts) * FF, K, 112, 134);
    const auto up_w = random_mxfp4(rng, size_t(kExperts) * FF, K, 113, 133);
    const auto down_w = random_mxfp4(rng, size_t(kExperts) * E, FF, 114, 132);
    const auto x_h = random_f32(rng, size_t(kM) * K, -1.0f, 1.0f);

    Dev<uint8_t> d_gate(q, gate_w), d_up(q, up_w), d_down(q, down_w);
    Dev<float> d_x(q, x_h);
    Dev<float> d_act_ref(q, size_t(kMaxHits) * FF), d_act(q, size_t(kMaxHits) * FF);
    Dev<float> d_out_ref(q, size_t(kMaxHits) * E), d_out(q, size_t(kMaxHits) * E);
    Dev<float> d_g1(q, FF), d_u1(q, FF), d_d1(q, E);
    Dev<b70::dsv41_ep::Dsv41Ep6GpuRankPlan36> d_plan(q, 1);

    const size_t gate_stride = size_t(FF) * mx::row_bytes(K);
    const size_t down_stride = size_t(E) * mx::row_bytes(FF);

    // Negative argument rejections.
    check(rejects_argument([&] {
              mx::launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(
                  q, d_gate.p, gate_stride, d_up.p, gate_stride, d_x.p, d_act.p, nullptr,
                  kMaxHits, kExperts, FF, K, kM, kClamp);
          }) && rejects_argument([&] {
              mx::launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(
                  q, d_gate.p, gate_stride, d_up.p, gate_stride, d_x.p, d_act.p, d_plan.p,
                  37, kExperts, FF, K, kM, kClamp);
          }) && rejects_argument([&] {
              mx::launch_mxfp4_routed_hits_down_scale_gpu_plan(
                  q, d_down.p, down_stride, d_act.p, d_out.p, nullptr, kMaxHits, kExperts, E, FF);
          }),
          "GPU mxfp4 routed gpu-plan rejects invalid args");

    for (int nh : {0, 1, 7, 15, 24}) {
        b70::dsv41_ep::Dsv41Ep6GpuRankPlan36 hp{};
        hp.n_hits = nh;
        hp.M = kM;
        for (int h = 0; h < nh; ++h) {
            hp.hit_tok[h] = static_cast<uint16_t>((h * 3) % kM);
            hp.hit_expert[h] = static_cast<uint16_t>((h * 5 + 1) % kExperts);
            hp.hit_weight[h] = (h % 5 == 0) ? -0.0f : float(1 + (h % 19)) / 13.0f;
        }
        q.memcpy(d_plan.p, &hp, sizeof(hp)).wait_and_throw();
        d_act.poison();
        d_out.poison();

        const int max_h = std::max(nh, 1);
        mx::launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(
            q, d_gate.p, gate_stride, d_up.p, gate_stride, d_x.p, d_act.p, d_plan.p,
            max_h, kExperts, FF, K, kM, kClamp);
        mx::launch_mxfp4_routed_hits_down_scale_gpu_plan(
            q, d_down.p, down_stride, d_act.p, d_out.p, d_plan.p, max_h, kExperts, E, FF);
        q.wait_and_throw();

        const auto got_act = d_act.down();
        const auto got_out = d_out.down();
        if (nh == 0) {
            bool clean = true;
            for (int i = 0; i < FF; ++i)
                if (std::bit_cast<uint32_t>(got_act[size_t(i)]) != UINT32_MAX) clean = false;
            for (int i = 0; i < E; ++i)
                if (std::bit_cast<uint32_t>(got_out[size_t(i)]) != UINT32_MAX) clean = false;
            check(clean, "GPU mxfp4 routed gpu-plan nh=0 leaves buffers untouched");
            continue;
        }

        std::vector<float> ref_act(size_t(nh) * FF), ref_out(size_t(nh) * E);
        for (int h = 0; h < nh; ++h) {
            const size_t le = size_t(hp.hit_expert[h]);
            const float* x_tok = d_x.p + size_t(hp.hit_tok[h]) * K;
            mx::launch_mxfp4_gemm(q, d_gate.p + le * gate_stride, x_tok, d_g1.p, FF, K, 1).wait_and_throw();
            mx::launch_mxfp4_gemm(q, d_up.p + le * gate_stride, x_tok, d_u1.p, FF, K, 1).wait_and_throw();
            q.parallel_for(sycl::nd_range<1>{size_t((FF + 127) / 128) * 128, 128},
                           [g = d_g1.p, u = d_u1.p, a = d_act_ref.p + size_t(h) * FF](sycl::nd_item<1> it) {
                               const int i = int(it.get_global_linear_id());
                               if (i >= FF) return;
                               const float gg = sycl::fmin(g[i], kClamp);
                               const float uu = sycl::fmax(-kClamp, sycl::fmin(u[i], kClamp));
                               a[i] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                           });
            mx::launch_mxfp4_gemm(q, d_down.p + le * down_stride, d_act_ref.p + size_t(h) * FF, d_d1.p, E, FF, 1);
            q.parallel_for(sycl::nd_range<1>{size_t((E + 127) / 128) * 128, 128},
                           [src = d_d1.p, dst = d_out_ref.p + size_t(h) * E, wt = hp.hit_weight[h]](sycl::nd_item<1> it) {
                               const int i = int(it.get_global_linear_id());
                               if (i >= E) return;
                               dst[i] = src[i] * wt;
                           });
        }
        q.wait_and_throw();
        const auto act_ref_h = d_act_ref.down();
        const auto out_ref_h = d_out_ref.down();
        std::copy_n(act_ref_h.begin(), ref_act.size(), ref_act.begin());
        std::copy_n(out_ref_h.begin(), ref_out.size(), ref_out.begin());
        std::vector<float> got_act_n(got_act.begin(), got_act.begin() + std::ptrdiff_t(ref_act.size()));
        std::vector<float> got_out_n(got_out.begin(), got_out.begin() + std::ptrdiff_t(ref_out.size()));
        const Diff da = diff(got_act_n, ref_act);
        const Diff do_ = diff(got_out_n, ref_out);
        check(da.max_abs == 0.0 && da.ulp_diff == 0 && do_.max_abs == 0.0 && do_.ulp_diff == 0,
              ("GPU mxfp4 routed gpu-plan nh=" + std::to_string(nh) + " 0-ULP").c_str(),
              fmt("act ulp %.0f, out ulp %.0f", double(da.ulp_diff), double(do_.ulp_diff)));
    }
}

void gpu_attention(sycl::queue& q) {
    Dev<sycl::half> ring(q, kRingElems);
    for (int M : kInjections) {
        SplitMix64 rng{uint64_t(M)};
        const auto kv = random_f32(rng, size_t(M) * ds::kHeadDim, -1, 1);
        const auto expected = commit_reference(kv, kInjectPos);
        const auto empty = commit_reference({}, 0);
        Dev<float> x(q, kv);
        q.memcpy(ring.p, empty.data(), kRingElems * sizeof(uint16_t)).wait_and_throw();
        ds::write_dspark_injected_kv(q, ring.p, x.p, kInjectPos, M);
        check(!std::memcmp(ring.down().data(), expected.data(), kRingElems * sizeof(uint16_t)),
              "GPU injected KV vs serial FP16 commit", fmt("M=%.0f", M));
    }
    for (int pos : kPositions) for (int B : kBlocks) {
        const AttentionCase c(pos, B);
        Dev<float> query(q, c.query), kv(q, c.kv), sinks(q, c.sinks), out(q, c.ref.size());
        Dev<sycl::half> scratch(q, size_t(ds::kSwa + B) * ds::kHeadDim);
        if (pos == 0 && B == 1) {
            sycl::queue unordered{q.get_device()};
            check(rejects_argument([&] {
                ds::attend_dspark_block(unordered, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p);
            }) && rejects_argument([&] {
                ds::write_dspark_injected_kv(unordered, ring.p, kv.p, pos, B);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, nullptr, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, -1, B, scratch.p, out.p);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, ds::kBlockSize + 1, scratch.p, out.p);
            }) && rejects_argument([&] {
                ds::write_dspark_injected_kv(q, ring.p, kv.p, pos, 0);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, query.p);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, kv.p);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, sinks.p);
            }) && rejects_argument([&] {
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, ring.p, out.p);
            }) && rejects_argument([&] {
                ds::write_dspark_injected_kv(q, ring.p, reinterpret_cast<const float*>(ring.p), pos, B);
            }), "GPU attention and injection reject invalid queues, nulls, ranges, and aliases");
            unordered.wait_and_throw();
        }
        out.poison();
        scratch.poison();
        q.memcpy(ring.p, c.ring.data(), kRingElems * sizeof(uint16_t)).wait_and_throw();
        ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p, false);
        const auto ref_split = out.down();
        out.poison();
        scratch.poison();
        ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p, true, false);
        const auto got_fused = out.down();
        const auto d = diff(got_fused, c.ref);
        const auto staged = scratch.down();
        bool exact = !std::memcmp(ring.down().data(), c.ring.data(), kRingElems * sizeof(uint16_t)) &&
                     !std::memcmp(got_fused.data(), ref_split.data(), got_fused.size() * sizeof(float));
        for (size_t i = 0; i < c.window.size(); ++i) exact &= float(staged[i]) == c.window[i];
        check(exact && d.max_abs <= 3e-6, "GPU block attention (#359 fused==split 0-ULP vs CPU, exact ring)",
              fmt("pos0=%.0f B=%.0f max_abs=%.3g", pos, B, d.max_abs));
    }
    // Issue #359: Card-5 whole-call latency A/B across B=5 at pos0=128 (anchors 126..129 covered).
    for (int pos : {126, 129}) {
        for (int B : {1, 3, 5}) {
            const AttentionCase c(pos, B);
            Dev<float> query(q, c.query), kv(q, c.kv), sinks(q, c.sinks), out(q, c.ref.size());
            Dev<sycl::half> scratch(q, size_t(ds::kSwa + B) * ds::kHeadDim);
            q.memcpy(ring.p, c.ring.data(), kRingElems * sizeof(uint16_t)).wait_and_throw();
            ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p, false);
            const auto a = out.down();
            out.poison();
            ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, pos, B, scratch.p, out.p, true, false);
            const auto b = out.down();
            check(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)),
                  "GPU block attention #359 boundary anchor 0-ULP fused==split",
                  fmt("pos0=%.0f B=%.0f", pos, B));
        }
    }
    {
        const AttentionCase c(128, 5);
        Dev<float> query(q, c.query), kv(q, c.kv), sinks(q, c.sinks), out(q, c.ref.size());
        Dev<sycl::half> scratch(q, size_t(ds::kSwa + 5) * ds::kHeadDim);
        q.memcpy(ring.p, c.ring.data(), kRingElems * sizeof(uint16_t)).wait_and_throw();
        auto bench = [&](bool fuse) {
            for (int i = 0; i < 10; ++i)
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, 128, 5, scratch.p, out.p, fuse);
            q.wait_and_throw();
            const double t0 = b70::now_s();
            for (int i = 0; i < 200; ++i)
                ds::attend_dspark_block(q, ring.p, query.p, kv.p, sinks.p, 128, 5, scratch.p, out.p, fuse);
            q.wait_and_throw();
            return (b70::now_s() - t0) * 1e3 / 200.0;
        };
        const double ms_split = bench(false);
        const double ms_fused = bench(true);
        std::printf("INFO #359 attend_dspark_block(pos=128, B=5): split=%.4f ms, fused=%.4f ms (%.3fx)\n",
                    ms_split, ms_fused, ms_split / std::max(ms_fused, 1e-6));
    }
}

void gpu_concat(sycl::queue& q) {
    SplitMix64 rng{91};
    const int M = 5;
    auto t0 = random_f32(rng, size_t(M) * ds::kHidden, -9, 9), t1 = random_f32(rng, size_t(M) * ds::kHidden, -9, 9),
         t2 = random_f32(rng, size_t(M) * ds::kHidden, -9, 9);
    std::vector<float> ref(size_t(M) * ds::kTapWidth);
    ds::concat_target_taps_cpu(t0.data(), t1.data(), t2.data(), ref.data(), M);
    Dev<float> a(q, t0), b(q, t1), c(q, t2), o(q, ref.size());
    o.poison();
    ds::launch_concat_target_taps(q, a.p, b.p, c.p, o.p, M).wait_and_throw();
    const auto got = o.down();
    check(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
          "GPU concat target taps [5, 3 x 5120] -> [5, 15360]: 0-ULP");
}

void gpu_markov(sycl::queue& q, int32_t anchor, int M, int V, const std::vector<float>& base, const std::vector<float>& hc,
                const std::vector<uint16_t>& w1, const std::vector<uint16_t>& w2, const std::vector<float>& cp,
                const char* tag) {
    std::vector<float> col(size_t(M) * V), conf(static_cast<size_t>(M));
    std::vector<int32_t> draft(static_cast<size_t>(M));
    ds::markov_head_cpu(anchor, M, V, ds::kHidden, base.data(), hc.data(), w1.data(), w2.data(), cp.data(), col.data(),
                        conf.data(), draft.data());
    Dev<float> dbase(q, base), dhc(q, hc), dcp(q, cp), dcol(q, col.size()), dconf(q, conf.size());
    Dev<uint16_t> dw1(q, w1), dw2(q, w2);
    Dev<int32_t> dtok(q, size_t(M) + 1);
    const int chunks = ds::markov_argmax_chunks(V);
    Dev<float> pv(q, size_t(chunks));
    Dev<int32_t> pi(q, size_t(chunks));
    dcol.poison();
    dconf.poison();
    dtok.poison();
    ds::MarkovDeviceArgs a;
    a.anchor = anchor;
    a.M = M;
    a.V = V;
    a.base = dbase.p;
    a.hc_out = dhc.p;
    a.w1 = dw1.p;
    a.w2 = dw2.p;
    a.conf_proj = dcp.p;
    a.col = dcol.p;
    a.conf = dconf.p;
    a.tok = dtok.p;
    a.part_val = pv.p;
    a.part_idx = pi.p;
    const double t0 = b70::now_s();
    ds::launch_markov_head(q, a).wait_and_throw();
    const double t1 = b70::now_s();
    const auto gcol = dcol.down();
    const auto gconf = dconf.down();
    const auto gtok = dtok.down();
    const Diff dc = diff(gcol, col), df = diff(gconf, conf);
    bool chain = gtok[0] == anchor;
    for (int i = 0; i < M; ++i) chain = chain && gtok[size_t(i) + 1] == draft[size_t(i)];
    check(dc.max_abs == 0.0 && dc.ulp_diff == 0 && df.max_abs <= 1e-4 && chain,
          (std::string("GPU markov+conf ") + tag + " M=" + std::to_string(M) + ", V=" + std::to_string(V) + " (0-ULP col)").c_str(),
          fmt("col max_abs %.3g (%.0f bit diffs), conf max_abs %.3g", dc.max_abs, double(dc.ulp_diff), df.max_abs) +
              fmt(", argmax chain identical, %.2f ms", (t1 - t0) * 1e3));
}

void gpu_markov_check_case(sycl::queue& q, int32_t anchor, int M, int V, const std::vector<float>& base,
                           const std::vector<float>& hc, const std::vector<uint16_t>& w1,
                           const std::vector<uint16_t>& w2, const std::vector<float>& cp,
                           const std::vector<int32_t>& want_drafts, const char* tag) {
    const size_t H = ds::kHidden;
    std::vector<float> col(size_t(M) * V), conf(static_cast<size_t>(M));
    std::vector<int32_t> draft(static_cast<size_t>(M));
    ds::markov_head_cpu(anchor, M, V, int(H), base.data(), hc.data(), w1.data(), w2.data(), cp.data(), col.data(),
                        conf.data(), draft.data());
    Dev<float> dbase(q, base), dhc(q, hc), dcp(q, cp), dcol(q, col.size()), dconf(q, conf.size());
    Dev<uint16_t> dw1(q, w1), dw2(q, w2);
    Dev<int32_t> dtok(q, size_t(M) + 1);
    const int chunks = ds::markov_argmax_chunks(V);
    Dev<float> pv(q, size_t(chunks));
    Dev<int32_t> pi(q, size_t(chunks));
    dcol.poison();
    dconf.poison();
    dtok.poison();
    ds::MarkovDeviceArgs a;
    a.anchor = anchor;
    a.M = M;
    a.V = V;
    a.H = int(H);
    a.base = dbase.p;
    a.hc_out = dhc.p;
    a.w1 = dw1.p;
    a.w2 = dw2.p;
    a.conf_proj = dcp.p;
    a.col = dcol.p;
    a.conf = dconf.p;
    a.tok = dtok.p;
    a.part_val = pv.p;
    a.part_idx = pi.p;
    ds::launch_markov_head(q, a).wait_and_throw();
    const auto gtok = dtok.down();
    const auto gconf = dconf.down();
    bool ok = gtok[0] == anchor && draft == want_drafts;
    for (int i = 0; i < M; ++i) ok = ok && (gtok[size_t(i) + 1] == draft[size_t(i)]);
    for (int i = 0; i < M; ++i) {
        if (std::isnan(conf[size_t(i)]) != std::isnan(gconf[size_t(i)])) ok = false;
    }
    check(ok, (std::string("GPU markov #358 ") + tag).c_str());
}

void gpu_markov_nonfinite(sycl::queue& q) {
    const uint16_t kBf16NaN = 0x7FC0u;
    const uint16_t kBf16One = 0x3F80u;
    auto make_zero_weights = [&](int V, int M) { return synthetic_markov(0x358ULL, V, M); };

    // 1. [9, NaN, 1] & [9, NaN, 1, NaN] in base logits
    {
        auto c = make_zero_weights(3, 2);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        c.base = {9.f, std::numeric_limits<float>::quiet_NaN(), 1.f, 2.f, 3.f, 4.f};
        gpu_markov_check_case(q, 0, 2, 3, c.base, c.hc, c.w1, c.w2, c.cp, {-1, -1}, "[9, NaN, 1] -> -1");
    }
    {
        auto c = make_zero_weights(4, 2);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        c.base = {9.f, std::numeric_limits<float>::quiet_NaN(), 1.f, std::numeric_limits<float>::quiet_NaN(),
                  1.f, 2.f, 3.f, 4.f};
        gpu_markov_check_case(q, 0, 2, 4, c.base, c.hc, c.w1, c.w2, c.cp, {-1, -1}, "[9, NaN, 1, NaN] -> -1");
    }
    // 2. 1027-entry 1023/1024 boundary: otherwise -inf, idx 3=90, 1023=NaN, 1025=9
    {
        const int V = 1027;
        auto c = make_zero_weights(V, 2);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        std::fill(c.base.begin(), c.base.end(), -INFINITY);
        c.base[3] = 90.f;
        c.base[1023] = std::numeric_limits<float>::quiet_NaN();
        c.base[1025] = 9.f;
        gpu_markov_check_case(q, 0, 2, V, c.base, c.hc, c.w1, c.w2, c.cp, {-1, -1}, "V=1027 idx 1023=NaN -> -1");
    }
    // 3. NaN created by corrected logit (finite base + w2 NaN at idx 1024)
    {
        const int V = 1030;
        auto c = make_zero_weights(V, 2);
        std::fill(c.w1.begin(), c.w1.end(), kBf16One);
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        c.w2[size_t(1024) * ds::kMarkovRank] = kBf16NaN;
        std::fill(c.base.begin(), c.base.end(), 1.f);
        c.base[1025] = 10.f;
        gpu_markov_check_case(q, 5, 2, V, c.base, c.hc, c.w1, c.w2, c.cp, {-1, -1},
                              "corrected-logit NaN at idx 1024 -> -1");
    }
    // 4. Mixed finite + -inf masks, all -inf, +inf, and tied finite [3, 3, -1]
    {
        const int V = 2051;
        auto c = make_zero_weights(V, 2);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        std::fill(c.base.begin(), c.base.end(), -INFINITY);
        c.base[5] = -3.f;
        c.base[2049] = -1.f;
        c.base[size_t(V) + 7] = 4.f;
        c.base[size_t(V) + 2050] = 4.f;
        gpu_markov_check_case(q, 0, 2, V, c.base, c.hc, c.w1, c.w2, c.cp, {2049, 2050},
                              "V=2051 mixed -inf masks + ties");
    }
    {
        const int V = 1030;
        auto c = make_zero_weights(V, 1);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        std::fill(c.base.begin(), c.base.end(), -INFINITY);
        gpu_markov_check_case(q, 0, 1, V, c.base, c.hc, c.w1, c.w2, c.cp, {-1}, "all -inf -> -1");
        c.base[1029] = std::numeric_limits<float>::infinity();
        gpu_markov_check_case(q, 0, 1, V, c.base, c.hc, c.w1, c.w2, c.cp, {-1}, "+inf -> -1");
    }
    {
        auto c = make_zero_weights(3, 1);
        std::fill(c.w1.begin(), c.w1.end(), uint16_t(0));
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        c.base = {3.f, 3.f, -1.f};
        gpu_markov_check_case(q, 0, 1, 3, c.base, c.hc, c.w1, c.w2, c.cp, {1}, "finite tie [3, 3, -1] -> 1");
    }
    // 5. Full vocab step-2 NaN after valid steps 0..1
    {
        auto c = make_zero_weights(ds::kVocab, 4);
        std::vector<float> col(size_t(4) * ds::kVocab), conf(4);
        std::vector<int32_t> draft(4);
        ds::markov_head_cpu(17, 2, ds::kVocab, ds::kHidden, c.base.data(), c.hc.data(), c.w1.data(), c.w2.data(),
                            c.cp.data(), col.data(), conf.data(), draft.data());
        c.base[size_t(2) * ds::kVocab + 1023] = std::numeric_limits<float>::quiet_NaN();
        gpu_markov_check_case(q, 17, 4, ds::kVocab, c.base, c.hc, c.w1, c.w2, c.cp,
                              {draft[0], draft[1], -1, -1}, "V=129280 step 2 NaN -> steps 2..3 invalid (-1)");
    }
}

int run_gpu(const RealData& rd) {
    const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!sel || std::string(sel) != "level_zero:5") {
        std::printf("FAIL GPU stage refused: run with ONEAPI_DEVICE_SELECTOR=level_zero:5 (Card 5 only)\n");
        return 1;
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("INFO device: %s (selector %s)\n", q.get_device().get_info<sycl::info::device::name>().c_str(), sel);

    SplitMix64 rng{0xB70C5ULL};
    const std::vector<int> Ms = {1, 2, 3, 4, 5, 6, 8, 16};
    gpu_mxfp4(q, random_mxfp4(rng, 2304, 5120, 110, 135), 2304, 5120, Ms, "synthetic", 11);
    gpu_mxfp4(q, random_mxfp4(rng, 5120, 2304, 110, 135), 5120, 2304, Ms, "synthetic", 12);
    if (rd.present) {
        gpu_mxfp4(q, rd.gate_e5, 2304, 5120, {1, 2, 5, 6}, "real blk.0 gate e5", 13);
        gpu_mxfp4(q, rd.down_e127, 5120, 2304, {1, 2, 5, 6}, "real blk.2 down e127", 14);
    } else {
        std::printf("SKIPPED GPU real-expert MXFP4 parity: checkpoint not present\n");
    }

    gpu_concat(q);
    gpu_attention(q);

    {
        MarkovCase c = synthetic_markov(0xC0FFEE, ds::kVocab, ds::kBlockSize);
        gpu_markov(q, c.anchor, 5, ds::kVocab, c.base, c.hc, c.w1, c.w2, c.cp, "synthetic");
        gpu_markov(q, c.anchor, 3, ds::kVocab, c.base, c.hc, c.w1, c.w2, c.cp, "synthetic");
        // Ties: zero w2 makes col == base; plant equal maxima across argmax chunks.
        std::fill(c.w2.begin(), c.w2.end(), uint16_t(0));
        for (int i = 0; i < 2; ++i)
            for (int k : {3, 1024, 77777, 129279 - 7 * i}) c.base[size_t(i) * ds::kVocab + size_t(k)] = 9.5f;
        gpu_markov(q, c.anchor, 2, ds::kVocab, c.base, c.hc, c.w1, c.w2, c.cp, "planted ties (last index wins)");
    }
    if (rd.present) {
        SplitMix64 r2{0x5EED};
        auto base = random_f32(r2, size_t(5) * ds::kVocab, -4.0f, 4.0f);
        auto hc = random_f32(r2, size_t(5) * ds::kHidden, -1.0f, 1.0f);
        gpu_markov(q, 1000, 5, ds::kVocab, base, hc, rd.w1, rd.w2, rd.cp, "real weights");
    } else {
        std::printf("SKIPPED GPU real-weight markov chain: checkpoint not present\n");
    }
    gpu_mxfp4_routed_hits_gpu_plan(q);
    gpu_markov_nonfinite(q);
    q.wait_and_throw();
    return 0;
}
#endif

}  // namespace

void cpu_gguf_negative() {
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        const size_t n = v.size();
        v.resize(n + 4);
        std::memcpy(v.data() + n, &x, 4);
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        const size_t n = v.size();
        v.resize(n + 8);
        std::memcpy(v.data() + n, &x, 8);
    };
    auto push_str = [&](std::vector<uint8_t>& v, std::string_view s) {
        push_u64(v, uint64_t(s.size()));
        v.insert(v.end(), s.begin(), s.end());
    };
    auto expect_fail = [](const std::vector<uint8_t>& buf, std::string_view sub) {
        try {
            (void)ds::DsparkHeader::parse_bytes(buf.data(), buf.size());
            return false;
        } catch (const std::runtime_error& e) {
            return std::string_view(e.what()).find(sub) != std::string_view::npos;
        }
    };
    std::vector<uint8_t> bad_magic;
    push_u32(bad_magic, 0x12345678u);
    std::vector<uint8_t> trunc_hdr;
    push_u32(trunc_hdr, 0x46554747u);
    push_u32(trunc_hdr, 3u);
    std::vector<uint8_t> empty_key;
    push_u32(empty_key, 0x46554747u);
    push_u32(empty_key, 3u);
    push_u64(empty_key, ds::kTensorCount);
    push_u64(empty_key, ds::kKvCount);
    push_str(empty_key, "");
    std::vector<uint8_t> dup_key;
    push_u32(dup_key, 0x46554747u);
    push_u32(dup_key, 3u);
    push_u64(dup_key, ds::kTensorCount);
    push_u64(dup_key, ds::kKvCount);
    push_str(dup_key, "general.alignment");
    push_u32(dup_key, 4u);
    push_u32(dup_key, 32u);
    push_str(dup_key, "general.alignment");
    check(expect_fail(bad_magic, "bad magic") && expect_fail(trunc_hdr, "past end") &&
              expect_fail(empty_key, "empty KV key") && expect_fail(dup_key, "duplicate KV key"),
          "DsparkHeader::parse_bytes rejects bad magic, truncated header, empty KV key, duplicate KV key");
}

int main() {
    try {
        cpu_e8m0_and_values();
        cpu_dequant_and_matmul();
        cpu_partition();
        cpu_argmax_and_concat();
        cpu_markov_chain();
        cpu_attention();
        cpu_gguf_negative();
        RealData rd;
        cpu_real_checkpoint(rd);
#ifndef B70_SHARED_HOST_ONLY
        if (run_gpu(rd) != 0) ++g_fail;
#else
        std::printf("INFO host-only build: GPU stages not compiled\n");
#endif
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("%s dspark gate: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
