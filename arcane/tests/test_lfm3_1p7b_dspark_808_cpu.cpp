// SPDX-License-Identifier: MIT-0
// Standalone C++20 CPU oracle for Issue #808:
//   LiquidAI/LFM3-1.7B-DSpark vs #716 (LFM2.5-24B-A2B-DSpark / lfm3_dspark_core.hpp).
//
// Zero SYCL dependency, zero edits to arcane/src/ or arcane/include/, zero weights required.
// Portable standard C++20 (compiles cleanly with -Werror on GCC/Clang ASan+UBSan and /W4 /WX on MSVC).
//
// Validates:
//   1. Parameterized DsparkConfig dispatch (#716 LFM2.5-24B-A2B vs #808 LFM3-1.7B-DSpark):
//      - taps {2,10,18,26,34} vs {2,6,10,18,22} (and 1-based GGUF target_layers encoding)
//      - 32Q/8KV x hd=64 (NeoX half-split RoPE, theta=1e7, scale=1/sqrt(64)=0.125, mask=125017)
//        vs 16Q/4KV x hd=128 (interleaved RoPE, theta=1e6, scale=1/sqrt(128), mask=124893)
//      - Exact parameter counts: 327,708,161 (#808) and 327,707,521 (#716), 62 tensors, BF16 size check.
//      - Fail-closed validation rejecting incompatible/malformed configs.
//   2. Full-context FP16 draft KV sizing (10,240 B/tok/seq: 20 MiB @ 2K, 320 MiB @ 32K, 1,280 MiB @ 128K),
//      non-SWA full-context attention retention (proving truncation to target SWA ring corrupts long-range
//      draft attention), and chunked 5-tap consumption (bounded 5-10 MiB scratch vs 640 MiB monolithic @ 32K,
//      bit-exact equivalence across 512-token boundary wraps).
//   3. Exact interleaved RoPE (theta=1e6, hd=128) vs NeoX half-split RoPE (theta=1e7, hd=64):
//      norm preservation, pos=0 identity, relative-position invariance, and non-equivalence guard,
//      plus causal GQA 16Q/4KV x hd=128 scaled dot-product attention verified against an FP64 oracle
//      (including causal future-token non-leakage and IEEE-754 binary16 KV storage round-trip).
//   4. Block-9 (anchor + 8 drafts) + rank-256 Markov + confidence head + target verification:
//      0-accept, partial-accept (1..7), all-8-accept, 512-boundary wrap, prefix resume, mid-round
//      cancellation, cross-request isolation, adversarial high-confidence wrong-draft rejection,
//      100% bit-exact Lossless greedy parity vs target-only (#794 guard), and #808 break-even round budget.
//
// Build & run (WSL/Linux):
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
//       -fno-sanitize-recover=all arcane/tests/test_lfm3_1p7b_dspark_808_cpu.cpp -o /tmp/test_lfm3_808_gcc
//   clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
//       -fno-sanitize-recover=all arcane/tests/test_lfm3_1p7b_dspark_808_cpu.cpp -o /tmp/test_lfm3_808_clang
// Build & run (Win11 MSVC):
//   cl /std:c++20 /EHsc /O2 /W4 /WX arcane\tests\test_lfm3_1p7b_dspark_808_cpu.cpp /Fe:test_lfm3_808_msvc.exe

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr int kLayers = 5;
constexpr int kTaps = 5;
constexpr int kBlock = 9;
constexpr int kRank = 256;
constexpr int kVocab = 128000;
constexpr int kContext = 131072;
constexpr float kRmsEps = 1e-5f;

enum class RopeLayout : uint8_t {
    NeoXHalfSplit = 0, // #716 LFM2.5-24B-A2B: pairs (i, i + hd/2)
    Interleaved   = 1, // #808 LFM3-1.7B-DSpark: pairs (2*i, 2*i + 1)
};

struct DsparkConfig {
    const char* name;
    int layers;
    std::array<int, kTaps> target_taps; // 0-based target layer indices
    int hidden;
    int ff;
    int head_dim;
    int n_q_heads;
    int n_kv_heads;
    RopeLayout rope_layout;
    float rope_theta;
    int block_size;
    int markov_rank;
    int vocab;
    int mask_token_id;
    int max_context;
    int target_layers_total; // for bounds-checking target_taps

    constexpr int gqa() const noexcept { return n_kv_heads > 0 ? (n_q_heads / n_kv_heads) : 0; }
    constexpr int kv_dim() const noexcept { return n_kv_heads * head_dim; }
    double attn_scale() const noexcept { return 1.0 / std::sqrt(static_cast<double>(head_dim)); }

    constexpr size_t draft_fp16_kv_bytes_per_token() const noexcept {
        // K + V in FP16 across all `layers` full-attention draft layers.
        return static_cast<size_t>(layers) * 2ULL * static_cast<size_t>(kv_dim()) * 2ULL;
    }

    constexpr size_t tap_fp16_bytes_per_token() const noexcept {
        return static_cast<size_t>(kTaps) * static_cast<size_t>(hidden) * 2ULL;
    }

    constexpr uint64_t total_parameters() const noexcept {
        const uint64_t e = static_cast<uint64_t>(hidden);
        const uint64_t kv = static_cast<uint64_t>(kv_dim());
        const uint64_t hd = static_cast<uint64_t>(head_dim);
        const uint64_t f = static_cast<uint64_t>(ff);
        const uint64_t r = static_cast<uint64_t>(markov_rank);
        const uint64_t v = static_cast<uint64_t>(vocab);
        const uint64_t per_layer =
            e               // attn_norm
            + e * e         // attn_q
            + e * kv        // attn_k
            + e * kv        // attn_v
            + hd            // attn_q_norm
            + hd            // attn_k_norm
            + e * e         // attn_output
            + e             // ffn_norm
            + e * f         // ffn_gate
            + e * f         // ffn_up
            + f * e;        // ffn_down
        return 1ULL                           // conf_proj.bias
               + (e + r)                      // conf_proj.weight
               + (static_cast<uint64_t>(kTaps) * e) * e // fc.weight
               + e                            // enc.output_norm.weight
               + static_cast<uint64_t>(layers) * per_layer
               + r * v                        // markov_w1.weight
               + r * v                        // markov_w2.weight
               + e;                           // output_norm.weight
    }

    bool validate(std::string* err = nullptr) const {
        auto fail = [&](const char* msg) {
            if (err) *err = msg;
            return false;
        };
        if (layers != kLayers) return fail("layers != 5");
        if (hidden <= 0 || ff <= 0 || head_dim <= 0 || (head_dim % 2) != 0) return fail("invalid dims");
        if (n_q_heads <= 0 || n_kv_heads <= 0) return fail("invalid heads");
        if (n_q_heads * head_dim != hidden) return fail("n_q_heads * head_dim != hidden");
        if ((n_q_heads % n_kv_heads) != 0) return fail("n_q_heads not divisible by n_kv_heads");
        if (!(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return fail("invalid rope_theta");
        if (block_size != kBlock || markov_rank != kRank) return fail("invalid block_size or rank");
        if (vocab <= 0 || mask_token_id < 0 || mask_token_id >= vocab) return fail("invalid vocab/mask");
        if (max_context <= 0) return fail("invalid max_context");
        for (size_t i = 0; i < target_taps.size(); ++i) {
            if (target_taps[i] < 0 || target_taps[i] >= target_layers_total) {
                return fail("tap index out of target layer range");
            }
            if (i > 0 && target_taps[i] <= target_taps[i - 1]) {
                return fail("target_taps not strictly increasing");
            }
        }
        return true;
    }
};

// #716 shipped baseline: LiquidAI/LFM2.5-24B-A2B-DSpark (matches arcane/src/models/lfm3_dspark_core.hpp)
constexpr DsparkConfig kLfm25_24B_Dspark{
    "LFM2.5-24B-A2B-DSpark",
    kLayers,
    {2, 10, 18, 26, 34},
    2048,
    6144,
    64,
    32,
    8,
    RopeLayout::NeoXHalfSplit,
    10000000.0f,
    kBlock,
    kRank,
    kVocab,
    125017,
    kContext,
    40,
};

// #808 target candidate: LiquidAI/LFM3-1.7B-DSpark (pinned commit c1e21ea78e)
constexpr DsparkConfig kLfm3_1p7B_Dspark{
    "LFM3-1.7B-DSpark",
    kLayers,
    {2, 6, 10, 18, 22},
    2048,
    6144,
    128,
    16,
    4,
    RopeLayout::Interleaved,
    1000000.0f,
    kBlock,
    kRank,
    kVocab,
    124893,
    kContext,
    24,
};

// Portable IEEE-754 binary16 (round-to-nearest-even) so GCC, Clang, and MSVC behave identically.
using Half = uint16_t;

Half float_to_half(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<Half>(sign | 0x7E00u); // qNaN
        return static_cast<Half>(sign | 0x7C00u);                // +/-Inf
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<Half>(sign | 0x7C00u); // overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<Half>(sign); // underflow -> signed zero
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t sub = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half_lsb = 1u << (shift - 1u);
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u) != 0u)) {
            sub += 1u;
        }
        return static_cast<Half>(sign | sub);
    }
    uint32_t h_exp = static_cast<uint32_t>(new_exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        h_mant += 1u;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp += 1u;
            if (h_exp >= 31u) return static_cast<Half>(sign | 0x7C00u);
        }
    }
    return static_cast<Half>(sign | (h_exp << 10) | h_mant);
}

float half_to_float(Half h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            e -= 1u;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 127u - 15u) << 23) | (mant << 13));
}

// Deterministic pseudo-random generator (SplitMix64) for reproducible synthetic weights/activations.
struct Rng {
    uint64_t state;
    explicit constexpr Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_unit() noexcept {
        const uint32_t bits = static_cast<uint32_t>(next_u64() >> 40); // 24 bits
        return (static_cast<float>(bits) / 16777216.0f) * 2.0f - 1.0f;
    }
};

// Apply parameterized RoPE (Interleaved for #808, NeoXHalfSplit for #716) to a single head vector.
void apply_rope_head(float* vec, int hd, int pos, float theta, RopeLayout layout) noexcept {
    const int half = hd / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(hd));
        const double angle = static_cast<double>(pos) * freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        if (layout == RopeLayout::Interleaved) {
            const float a = vec[2 * i];
            const float b = vec[2 * i + 1];
            vec[2 * i]     = a * c - b * s;
            vec[2 * i + 1] = a * s + b * c;
        } else {
            const float a = vec[i];
            const float b = vec[i + half];
            vec[i]        = a * c - b * s;
            vec[i + half] = a * s + b * c;
        }
    }
}

void rms_norm_row(float* x, const float* w, int n) noexcept {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(kRmsEps)));
    for (int i = 0; i < n; ++i) {
        x[i] = (x[i] * inv) * w[i];
    }
}

// Match lfm3_dspark_core.hpp Candidate::best tie-breaking & NaN/Inf poison semantics.
struct Candidate {
    float score;
    int32_t id;
};

constexpr Candidate best_candidate(Candidate a, Candidate b) noexcept {
    if (a.id < 0) return a;
    if (b.id < 0) return b;
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

Candidate argmax_deterministic(const std::vector<float>& logits) noexcept {
    Candidate best{-std::numeric_limits<float>::infinity(), static_cast<int32_t>(logits.size())};
    for (size_t i = 0; i < logits.size(); ++i) {
        const float s = logits[i];
        if (!std::isfinite(s)) {
            return Candidate{s, -1}; // poison row on non-finite score
        }
        best = best_candidate(best, Candidate{s, static_cast<int32_t>(i)});
    }
    return best;
}

// ---------------------------------------------------------------------------
// Test 1: Config dispatch, exact parameter counts, and fail-closed validation
// ---------------------------------------------------------------------------
void test_config_dispatch_and_schema() {
    std::string err;
    CHECK(kLfm25_24B_Dspark.validate(&err));
    CHECK(kLfm3_1p7B_Dspark.validate(&err));

    // Exact published parameter count for LiquidAI/LFM3-1.7B-DSpark (c1e21ea78e): 327,708,161
    static_assert(kLfm3_1p7B_Dspark.total_parameters() == 327708161ULL);
    static_assert(kLfm25_24B_Dspark.total_parameters() == 327707521ULL);
    // Difference is exactly 5 layers * 2 head-norms * (128 - 64) = 640 parameters!
    static_assert(kLfm3_1p7B_Dspark.total_parameters() - kLfm25_24B_Dspark.total_parameters() == 640ULL);

    // BF16 safetensors payload check against pinned card byte size (655,422,810 B total with JSON header).
    constexpr uint64_t kLfm3Bf16PayloadBytes = kLfm3_1p7B_Dspark.total_parameters() * 2ULL;
    constexpr uint64_t kPinnedSafetensorsBytes = 655422810ULL;
    static_assert(kLfm3Bf16PayloadBytes == 655416322ULL);
    static_assert(kPinnedSafetensorsBytes - kLfm3Bf16PayloadBytes == 6488ULL); // 6,488 B safetensors header

    // Geometry deltas between #716 and #808 (proving non-interchangeability).
    static_assert(kLfm3_1p7B_Dspark.head_dim == 128 && kLfm25_24B_Dspark.head_dim == 64);
    static_assert(kLfm3_1p7B_Dspark.n_q_heads == 16 && kLfm3_1p7B_Dspark.n_kv_heads == 4);
    static_assert(kLfm3_1p7B_Dspark.gqa() == 4 && kLfm25_24B_Dspark.gqa() == 4);
    static_assert(kLfm3_1p7B_Dspark.kv_dim() == 512 && kLfm25_24B_Dspark.kv_dim() == 512);
    static_assert(kLfm3_1p7B_Dspark.mask_token_id == 124893 && kLfm25_24B_Dspark.mask_token_id == 125017);
    static_assert(kLfm3_1p7B_Dspark.rope_layout == RopeLayout::Interleaved);
    static_assert(kLfm25_24B_Dspark.rope_layout == RopeLayout::NeoXHalfSplit);

    // GGUF 1-based target layer encoding check (`layer + 1`, matching lfm3_dspark_core.hpp:260).
    constexpr std::array<int, kTaps> kExpectedGguf808{3, 7, 11, 19, 23};
    constexpr std::array<int, kTaps> kExpectedGguf716{3, 11, 19, 27, 35};
    for (int i = 0; i < kTaps; ++i) {
        CHECK(kLfm3_1p7B_Dspark.target_taps[i] + 1 == kExpectedGguf808[i]);
        CHECK(kLfm25_24B_Dspark.target_taps[i] + 1 == kExpectedGguf716[i]);
    }
    CHECK(std::abs(kLfm3_1p7B_Dspark.attn_scale() - 1.0 / std::sqrt(128.0)) < 1e-12);
    CHECK(std::abs(kLfm25_24B_Dspark.attn_scale() - 0.125) < 1e-12);

    // Fail-closed validation checks: mixing #716 taps into 24-layer LFM3-1.7B MUST fail!
    {
        DsparkConfig bad = kLfm3_1p7B_Dspark;
        bad.target_taps = kLfm25_24B_Dspark.target_taps; // tap 26,34 >= 24 layers!
        CHECK(!bad.validate(&err));
    }
    {
        DsparkConfig bad = kLfm3_1p7B_Dspark;
        bad.head_dim = 64; // 16 * 64 != 2048
        CHECK(!bad.validate(&err));
    }
    {
        DsparkConfig bad = kLfm3_1p7B_Dspark;
        bad.target_taps = {2, 10, 10, 18, 22}; // duplicate tap
        CHECK(!bad.validate(&err));
    }
    {
        DsparkConfig bad = kLfm3_1p7B_Dspark;
        bad.mask_token_id = kVocab; // out of range
        CHECK(!bad.validate(&err));
    }

    // #808 First-decision break-even decode round budget: < 1000 * C / (1.10 * B) ms for 10% win.
    const auto breakeven_round_ms = [](double baseline_tok_s, double committed_per_round, double win_frac) {
        return (1000.0 * committed_per_round) / ((1.0 + win_frac) * baseline_tok_s);
    };
    const double b70_budget = breakeven_round_ms(112.42, 5.0, 0.10);
    CHECK(std::abs(b70_budget - 40.4328) < 0.01);
    std::printf("PASS test_config_dispatch_and_schema (params=%llu, budget@112.42/C=5=%.2fms)\n",
                static_cast<unsigned long long>(kLfm3_1p7B_Dspark.total_parameters()),
                b70_budget);
}

// ---------------------------------------------------------------------------
// Test 2: Full-context FP16 draft KV sizing, non-SWA retention, & chunked 5-tap consumption
// ---------------------------------------------------------------------------
void test_kv_sizing_non_swa_and_chunked_taps() {
    // Exact KV byte accounting for LFM3-1.7B-DSpark: 10,240 B/tok/seq -> 20 MiB @ 2K, 320 MiB @ 32K.
    static_assert(kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token() == 10240ULL);
    static_assert(kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token() * 2048ULL == 20ULL * kMiB);
    static_assert(kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token() * 32768ULL == 320ULL * kMiB);
    static_assert(kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token() * 131072ULL == 1280ULL * kMiB);

    // Naive full-prompt 5-tap FP16 storage @ 32K = 640 MiB vs bounded chunked 256/512 rows = 5/10 MiB.
    static_assert(kLfm3_1p7B_Dspark.tap_fp16_bytes_per_token() == 20480ULL);
    static_assert(kLfm3_1p7B_Dspark.tap_fp16_bytes_per_token() * 32768ULL == 640ULL * kMiB);
    static_assert(kLfm3_1p7B_Dspark.tap_fp16_bytes_per_token() * 256ULL == 5ULL * kMiB);
    static_assert(kLfm3_1p7B_Dspark.tap_fp16_bytes_per_token() * 512ULL == 10ULL * kMiB);

    // Chunked vs monolithic 5-tap projection + KV-cache population across the 512-token boundary.
    // Scaled hidden dimension (E=32, KV=8) keeps runtime < 5 ms under ASan+UBSan while exercising
    // exact chunk joins: 700 tokens = 256 + 256 + 188 (crossing 512 cleanly).
    constexpr int kSeqLen = 700;
    constexpr int kChunk = 256;
    constexpr int kE = 32;
    constexpr int kKv = 8;
    constexpr int kTapWidth = kTaps * kE;

    Rng rng(0x80800001ULL);
    std::vector<float> fc_w(static_cast<size_t>(kE) * kTapWidth);
    std::vector<float> wk(static_cast<size_t>(kKv) * kE);
    std::vector<float> wv(static_cast<size_t>(kKv) * kE);
    std::vector<float> enc_norm(kE, 1.0f);
    for (float& x : fc_w) x = rng.next_unit() * 0.05f;
    for (float& x : wk) x = rng.next_unit() * 0.1f;
    for (float& x : wv) x = rng.next_unit() * 0.1f;
    for (int i = 0; i < kE; ++i) enc_norm[i] = 0.9f + 0.2f * static_cast<float>(i) / static_cast<float>(kE);

    // Synthetic 5-tap stream for all 700 tokens.
    std::vector<float> full_taps(static_cast<size_t>(kSeqLen) * kTapWidth);
    for (float& x : full_taps) x = rng.next_unit();

    auto project_range = [&](const float* taps_in, int rows, int pos_offset,
                             std::vector<Half>& k_cache, std::vector<Half>& v_cache) {
        std::vector<float> h(kE);
        std::vector<float> k_row(kKv);
        std::vector<float> v_row(kKv);
        for (int r = 0; r < rows; ++r) {
            const float* t = taps_in + static_cast<size_t>(r) * kTapWidth;
            for (int o = 0; o < kE; ++o) {
                float acc = 0.0f;
                const float* wr = fc_w.data() + static_cast<size_t>(o) * kTapWidth;
                for (int i = 0; i < kTapWidth; ++i) acc = std::fma(t[i], wr[i], acc);
                h[o] = acc;
            }
            rms_norm_row(h.data(), enc_norm.data(), kE);
            for (int o = 0; o < kKv; ++o) {
                float ak = 0.0f, av = 0.0f;
                const float* wkr = wk.data() + static_cast<size_t>(o) * kE;
                const float* wvr = wv.data() + static_cast<size_t>(o) * kE;
                for (int i = 0; i < kE; ++i) {
                    ak = std::fma(h[i], wkr[i], ak);
                    av = std::fma(h[i], wvr[i], av);
                }
                k_row[o] = ak;
                v_row[o] = av;
            }
            apply_rope_head(k_row.data(), kKv, pos_offset + r, kLfm3_1p7B_Dspark.rope_theta, RopeLayout::Interleaved);
            const size_t dst = static_cast<size_t>(pos_offset + r) * kKv;
            for (int o = 0; o < kKv; ++o) {
                k_cache[dst + o] = float_to_half(k_row[o]);
                v_cache[dst + o] = float_to_half(v_row[o]);
            }
        }
    };

    std::vector<Half> mono_k(static_cast<size_t>(kSeqLen) * kKv);
    std::vector<Half> mono_v(static_cast<size_t>(kSeqLen) * kKv);
    project_range(full_taps.data(), kSeqLen, 0, mono_k, mono_v);

    std::vector<Half> chunk_k(static_cast<size_t>(kSeqLen) * kKv);
    std::vector<Half> chunk_v(static_cast<size_t>(kSeqLen) * kKv);
    std::vector<float> chunk_scratch(static_cast<size_t>(kChunk) * kTapWidth);
    size_t peak_scratch_elems = 0;
    for (int pos = 0; pos < kSeqLen; pos += kChunk) {
        const int rows = std::min(kChunk, kSeqLen - pos);
        std::copy_n(full_taps.data() + static_cast<size_t>(pos) * kTapWidth,
                    static_cast<size_t>(rows) * kTapWidth,
                    chunk_scratch.data());
        peak_scratch_elems = std::max(peak_scratch_elems, chunk_scratch.size());
        project_range(chunk_scratch.data(), rows, pos, chunk_k, chunk_v);
    }
    CHECK(peak_scratch_elems == static_cast<size_t>(kChunk) * kTapWidth);
    CHECK(mono_k == chunk_k);
    CHECK(mono_v == chunk_v);

    // Non-SWA full-context retention proof:
    // Target may have SWA window = 32, but DSpark draft layers are FULL attention.
    // Place a needle key at pos=3 (< 96 - 32) and verify full-context draft attention recovers it,
    // while SWA-truncated draft attention misses it completely.
    constexpr int kTotalCtx = 96;
    constexpr int kTargetSwaWindow = 32;
    constexpr int kNeedlePos = 3;
    constexpr int kHd = 128;
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHd));
    std::vector<float> q(kHd, 0.0f);
    std::vector<std::vector<float>> ks(kTotalCtx, std::vector<float>(kHd, 0.0f));
    std::vector<std::vector<float>> vs(kTotalCtx, std::vector<float>(kHd, 0.0f));
    q[0] = 12.0f;
    for (int t = 0; t < kTotalCtx; ++t) {
        ks[t][0] = (t == kNeedlePos) ? 12.0f : -2.0f;
        vs[t][0] = (t == kNeedlePos) ? 1.0f : 0.0f;
    }
    auto attend_from = [&](int start_pos) {
        double max_l = -std::numeric_limits<double>::infinity();
        std::vector<double> logits(static_cast<size_t>(kTotalCtx - start_pos));
        for (int t = start_pos; t < kTotalCtx; ++t) {
            double dot = 0.0;
            for (int d = 0; d < kHd; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(ks[t][d]);
            logits[static_cast<size_t>(t - start_pos)] = dot * scale;
            max_l = std::max(max_l, logits[static_cast<size_t>(t - start_pos)]);
        }
        double denom = 0.0;
        double out0 = 0.0;
        for (int t = start_pos; t < kTotalCtx; ++t) {
            const double w = std::exp(logits[static_cast<size_t>(t - start_pos)] - max_l);
            denom += w;
            out0 += w * static_cast<double>(vs[t][0]);
        }
        return out0 / denom;
    };
    const double full_ctx_out = attend_from(0);
    const double swa_trunc_out = attend_from(kTotalCtx - kTargetSwaWindow);
    CHECK(full_ctx_out > 0.99);
    CHECK(swa_trunc_out < 1e-6);

    std::printf("PASS test_kv_sizing_non_swa_and_chunked_taps (kv_per_tok=%zu B, 32K=%zu MiB, full=%.4f vs swa=%.4f)\n",
                kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token(),
                (kLfm3_1p7B_Dspark.draft_fp16_kv_bytes_per_token() * static_cast<size_t>(32768)) / kMiB,
                full_ctx_out,
                swa_trunc_out);
}

// ---------------------------------------------------------------------------
// Test 3: Interleaved RoPE (theta=1e6, hd=128) & GQA 16Q/4KV causal FP64 attention parity
// ---------------------------------------------------------------------------
void test_interleaved_rope_and_gqa_attention() {
    Rng rng(0x80800002ULL);

    // 3a. Verify BOTH Interleaved (hd=128, theta=1e6) and NeoXHalfSplit (hd=64, theta=1e7) invariants:
    //     pos=0 identity, L2 norm preservation, relative-position dot-product invariance, and non-equivalence.
    auto check_rope_invariants = [&](int hd, float theta, RopeLayout layout) {
        std::vector<float> q0(hd), k0(hd);
        for (int i = 0; i < hd; ++i) {
            q0[i] = rng.next_unit();
            k0[i] = rng.next_unit();
        }
        // pos=0 identity
        auto q_pos0 = q0;
        apply_rope_head(q_pos0.data(), hd, 0, theta, layout);
        for (int i = 0; i < hd; ++i) CHECK(std::abs(q_pos0[i] - q0[i]) < 1e-6f);

        // Norm preservation & relative-position dot invariance across large positions (e.g., 32,768)
        auto dot_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
            double s = 0.0;
            for (size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            return s;
        };
        const double q_norm0 = std::sqrt(dot_vec(q0, q0));
        auto q_ref = q0;
        auto k_ref = k0;
        apply_rope_head(q_ref.data(), hd, 17, theta, layout); // delta = +17
        apply_rope_head(k_ref.data(), hd, 0, theta, layout);
        const double ref_dot = dot_vec(q_ref, k_ref);

        for (int base_pos : {5, 512, 4096, 32768}) {
            auto q_p = q0;
            auto k_p = k0;
            apply_rope_head(q_p.data(), hd, base_pos + 17, theta, layout);
            apply_rope_head(k_p.data(), hd, base_pos, theta, layout);
            const double q_norm_p = std::sqrt(dot_vec(q_p, q_p));
            CHECK(std::abs(q_norm_p - q_norm0) < 1e-4);
            CHECK(std::abs(dot_vec(q_p, k_p) - ref_dot) < 1e-3);
        }
    };
    check_rope_invariants(128, 1000000.0f, RopeLayout::Interleaved);
    check_rope_invariants(64, 10000000.0f, RopeLayout::NeoXHalfSplit);

    // Guard against accidentally reusing #716 NeoX half-split RoPE kernel on #808 hd=128!
    {
        std::vector<float> v_inter(128), v_neox(128);
        for (int i = 0; i < 128; ++i) v_inter[i] = v_neox[i] = rng.next_unit();
        apply_rope_head(v_inter.data(), 128, 13, 1000000.0f, RopeLayout::Interleaved);
        apply_rope_head(v_neox.data(), 128, 13, 1000000.0f, RopeLayout::NeoXHalfSplit);
        double max_diff = 0.0;
        for (int i = 0; i < 128; ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<double>(v_inter[i]) - static_cast<double>(v_neox[i])));
        }
        CHECK(max_diff > 0.25);
    }

    // 3b. Exact causal GQA 16Q/4KV x hd=128 block-9 attention vs independent FP64 reference + FP16 KV round-trip.
    constexpr int kPast = 37;
    constexpr int kTotal = kPast + kBlock;
    constexpr int kNQ = kLfm3_1p7B_Dspark.n_q_heads;   // 16
    constexpr int kNKV = kLfm3_1p7B_Dspark.n_kv_heads; // 4
    constexpr int kGqa = kLfm3_1p7B_Dspark.gqa();      // 4
    constexpr int kHd = kLfm3_1p7B_Dspark.head_dim;    // 128
    const float scale_f32 = static_cast<float>(kLfm3_1p7B_Dspark.attn_scale());
    const double scale_f64 = kLfm3_1p7B_Dspark.attn_scale();

    std::vector<float> q(static_cast<size_t>(kBlock) * kNQ * kHd);
    std::vector<float> k_f32(static_cast<size_t>(kTotal) * kNKV * kHd);
    std::vector<float> v_f32(static_cast<size_t>(kTotal) * kNKV * kHd);
    std::vector<Half> k_f16(k_f32.size());
    std::vector<Half> v_f16(v_f32.size());
    for (float& x : q) x = rng.next_unit() * 0.5f;
    for (size_t i = 0; i < k_f32.size(); ++i) {
        k_f32[i] = rng.next_unit() * 0.5f;
        v_f32[i] = rng.next_unit() * 0.5f;
    }
    // Apply Interleaved RoPE to Q (positions kPast..kPast+kBlock-1) and K (positions 0..kTotal-1).
    for (int r = 0; r < kBlock; ++r) {
        for (int h = 0; h < kNQ; ++h) {
            apply_rope_head(q.data() + (static_cast<size_t>(r) * kNQ + h) * kHd,
                            kHd, kPast + r, kLfm3_1p7B_Dspark.rope_theta, RopeLayout::Interleaved);
        }
    }
    for (int t = 0; t < kTotal; ++t) {
        for (int kh = 0; kh < kNKV; ++kh) {
            apply_rope_head(k_f32.data() + (static_cast<size_t>(t) * kNKV + kh) * kHd,
                            kHd, t, kLfm3_1p7B_Dspark.rope_theta, RopeLayout::Interleaved);
        }
    }
    for (size_t i = 0; i < k_f32.size(); ++i) {
        k_f16[i] = float_to_half(k_f32[i]);
        v_f16[i] = float_to_half(v_f32[i]);
    }

    auto run_gqa_f32 = [&](const std::vector<Half>& kc, const std::vector<Half>& vc) {
        std::vector<float> out(static_cast<size_t>(kBlock) * kNQ * kHd, 0.0f);
        for (int r = 0; r < kBlock; ++r) {
            const int causal_len = kPast + r + 1;
            for (int h = 0; h < kNQ; ++h) {
                const int kh = h / kGqa;
                const float* qr = q.data() + (static_cast<size_t>(r) * kNQ + h) * kHd;
                std::vector<float> scores(static_cast<size_t>(causal_len));
                float max_s = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < causal_len; ++t) {
                    const Half* kr = kc.data() + (static_cast<size_t>(t) * kNKV + kh) * kHd;
                    float dot = 0.0f;
                    for (int d = 0; d < kHd; ++d) dot = std::fma(qr[d], half_to_float(kr[d]), dot);
                    scores[static_cast<size_t>(t)] = dot * scale_f32;
                    max_s = std::max(max_s, scores[static_cast<size_t>(t)]);
                }
                float denom = 0.0f;
                for (float& s : scores) {
                    s = std::exp(s - max_s);
                    denom += s;
                }
                float* dst = out.data() + (static_cast<size_t>(r) * kNQ + h) * kHd;
                for (int t = 0; t < causal_len; ++t) {
                    const float w = scores[static_cast<size_t>(t)] / denom;
                    const Half* vr = vc.data() + (static_cast<size_t>(t) * kNKV + kh) * kHd;
                    for (int d = 0; d < kHd; ++d) dst[d] = std::fma(w, half_to_float(vr[d]), dst[d]);
                }
            }
        }
        return out;
    };

    // Independent FP64 reference (on exact FP32 K/V before FP16 quantization)
    std::vector<double> ref_out(static_cast<size_t>(kBlock) * kNQ * kHd, 0.0);
    for (int r = 0; r < kBlock; ++r) {
        const int causal_len = kPast + r + 1;
        for (int h = 0; h < kNQ; ++h) {
            const int kh = h / kGqa;
            const float* qr = q.data() + (static_cast<size_t>(r) * kNQ + h) * kHd;
            std::vector<double> scores(static_cast<size_t>(causal_len));
            double max_s = -std::numeric_limits<double>::infinity();
            for (int t = 0; t < causal_len; ++t) {
                const float* kr = k_f32.data() + (static_cast<size_t>(t) * kNKV + kh) * kHd;
                double dot = 0.0;
                for (int d = 0; d < kHd; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                scores[static_cast<size_t>(t)] = dot * scale_f64;
                max_s = std::max(max_s, scores[static_cast<size_t>(t)]);
            }
            double denom = 0.0;
            for (double& s : scores) {
                s = std::exp(s - max_s);
                denom += s;
            }
            double* dst = ref_out.data() + (static_cast<size_t>(r) * kNQ + h) * kHd;
            for (int t = 0; t < causal_len; ++t) {
                const double w = scores[static_cast<size_t>(t)] / denom;
                const float* vr = v_f32.data() + (static_cast<size_t>(t) * kNKV + kh) * kHd;
                for (int d = 0; d < kHd; ++d) dst[d] += w * static_cast<double>(vr[d]);
            }
        }
    }

    const auto got_f16 = run_gqa_f32(k_f16, v_f16);
    double max_abs = 0.0;
    for (size_t i = 0; i < got_f16.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(static_cast<double>(got_f16[i]) - ref_out[i]));
    }
    CHECK(max_abs < 1.5e-3);

    // Causal non-leakage check: corrupting future positions (t = kPast + 4..kTotal-1) must change
    // rows r = 0..3 by EXACTLY 0.0!
    auto k_f16_corrupt = k_f16;
    auto v_f16_corrupt = v_f16;
    for (int t = kPast + 4; t < kTotal; ++t) {
        for (int i = 0; i < kNKV * kHd; ++i) {
            k_f16_corrupt[static_cast<size_t>(t) * kNKV * kHd + i] = float_to_half(99.0f);
            v_f16_corrupt[static_cast<size_t>(t) * kNKV * kHd + i] = float_to_half(-99.0f);
        }
    }
    const auto got_corrupt = run_gqa_f32(k_f16_corrupt, v_f16_corrupt);
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < kNQ * kHd; ++i) {
            const size_t idx = static_cast<size_t>(r) * kNQ * kHd + i;
            CHECK(got_corrupt[idx] == got_f16[idx]);
        }
    }

    std::printf("PASS test_interleaved_rope_and_gqa_attention (16Q/4KV x hd128, max_abs_vs_fp64=%.6f)\n", max_abs);
}

// ---------------------------------------------------------------------------
// Test 4: Block-9 Markov+Confidence, Acceptance/Rollback, Cancellation, Isolation & #794 Parity
// ---------------------------------------------------------------------------
struct RecurrentTargetSim {
    // Deterministic state machine combining token history (KV length) and a rolling short-conv/SWA
    // 4-tap recurrent state. Purely a function of committed prefix tokens!
    int kv_len = 0;
    std::array<uint64_t, 4> conv_ring{0, 0, 0, 0};
    uint64_t kv_digest = 0x123456789ABCDEF0ULL;

    struct Snapshot {
        int kv_len;
        std::array<uint64_t, 4> conv_ring;
        uint64_t kv_digest;
        bool operator==(const Snapshot&) const = default;
    };

    Snapshot snapshot() const noexcept { return {kv_len, conv_ring, kv_digest}; }
    void restore(const Snapshot& s) noexcept {
        kv_len = s.kv_len;
        conv_ring = s.conv_ring;
        kv_digest = s.kv_digest;
    }

    // Advance target state by 1 token and emit next greedy target token in [0, 64).
    int32_t step_and_predict(int32_t tok) noexcept {
        conv_ring[0] = conv_ring[1];
        conv_ring[1] = conv_ring[2];
        conv_ring[2] = conv_ring[3];
        conv_ring[3] = static_cast<uint64_t>(tok) * 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(kv_len + 1);
        kv_digest = (kv_digest * 1315423911ULL) ^ conv_ring[3] ^ (conv_ring[0] >> 7);
        kv_len += 1;
        // Deterministic logits over a 64-token toy vocab; argmax is always unique & exact.
        return static_cast<int32_t>((kv_digest ^ (conv_ring[1] >> 13) ^ (conv_ring[2] >> 5)) % 64ULL);
    }

    void prefill(const std::vector<int32_t>& prompt, int32_t& last_pred) noexcept {
        kv_len = 0;
        conv_ring = {0, 0, 0, 0};
        kv_digest = 0x123456789ABCDEF0ULL;
        last_pred = 0;
        for (int32_t t : prompt) last_pred = step_and_predict(t);
    }
};

struct DraftStateSim {
    int kv_len = 0;
    std::vector<int32_t> cached_tokens;
    int32_t last_anchor = -1;

    void reset() {
        kv_len = 0;
        cached_tokens.clear();
        last_anchor = -1;
    }
    void append(int32_t tok) {
        cached_tokens.push_back(tok);
        kv_len = static_cast<int>(cached_tokens.size());
    }
    void rollback_to(int len) {
        CHECK(len >= 0 && len <= kv_len);
        cached_tokens.resize(static_cast<size_t>(len));
        kv_len = len;
    }
};

void test_block9_markov_rollback_and_lossless_parity() {
    // 4a. Deterministic tie-breaking & NaN poison check (lfm3_dspark_core.hpp contract).
    {
        const std::vector<float> tied{1.0f, 3.5f, 3.5f, 2.0f};
        const auto win = argmax_deterministic(tied);
        CHECK(win.id == 1 && win.score == 3.5f); // lowest token ID wins ties!

        const std::vector<float> nan_row{1.0f, std::numeric_limits<float>::quiet_NaN(), 5.0f};
        const auto poisoned = argmax_deterministic(nan_row);
        CHECK(poisoned.id == -1);
    }

    // 4b. Low-rank Markov + confidence head calculation sanity (rank=256).
    {
        Rng rng(0x80800004ULL);
        constexpr int kToyVocab = 64;
        std::vector<float> w1(static_cast<size_t>(kToyVocab) * kRank);
        std::vector<float> w2(static_cast<size_t>(kToyVocab) * kRank);
        for (float& x : w1) x = rng.next_unit() * 0.1f;
        for (float& x : w2) x = rng.next_unit() * 0.1f;
        const int prev_tok = 7;
        std::vector<float> markov_logits(kToyVocab, 0.0f);
        for (int v = 0; v < kToyVocab; ++v) {
            float s = 0.0f;
            for (int r = 0; r < kRank; ++r) {
                s = std::fma(w1[static_cast<size_t>(prev_tok) * kRank + r],
                             w2[static_cast<size_t>(v) * kRank + r], s);
            }
            markov_logits[static_cast<size_t>(v)] = s;
        }
        const auto cand = argmax_deterministic(markov_logits);
        CHECK(cand.id >= 0 && cand.id < kToyVocab && std::isfinite(cand.score));
    }

    // 4c. Speculative verification harness exercising 0-accept, partial-accept (1..7), all-8-accept,
    //     adversarial wrong-high-confidence drafts (NEVER accepted on confidence alone!),
    //     512-token wrap, prefix resume, mid-round cancellation, and cross-request isolation.
    auto run_verified_round = [](RecurrentTargetSim& target,
                                 DraftStateSim& draft,
                                 int32_t anchor_tok,
                                 const std::array<int32_t, kBlock - 1>& proposed,
                                 const std::array<float, kBlock - 1>& confs,
                                 bool cancel_mid_round,
                                 std::vector<int32_t>& committed_out) -> int {
        const auto pre_target = target.snapshot();
        const int pre_draft_len = draft.kv_len;

        // Speculatively stage block-9 [anchor, d0..d7] into target & draft, recording post-step snapshots.
        std::array<RecurrentTargetSim::Snapshot, kBlock> step_snaps{};
        std::array<int32_t, kBlock> target_preds{};
        target_preds[0] = target.step_and_predict(anchor_tok);
        step_snaps[0] = target.snapshot();
        draft.append(anchor_tok);

        for (int i = 0; i < kBlock - 1; ++i) {
            // Confidence is metadata/early-stop only; NEVER skips target verification!
            (void)confs[static_cast<size_t>(i)];
            target_preds[static_cast<size_t>(i + 1)] = target.step_and_predict(proposed[static_cast<size_t>(i)]);
            step_snaps[static_cast<size_t>(i + 1)] = target.snapshot();
            draft.append(proposed[static_cast<size_t>(i)]);
        }

        if (cancel_mid_round) {
            target.restore(pre_target);
            draft.rollback_to(pre_draft_len);
            return 0;
        }

        // Exact Lossless verifier: compare each proposed[i] against target_preds[i].
        int accepted = 0;
        while (accepted < kBlock - 1 && proposed[static_cast<size_t>(accepted)] == target_preds[static_cast<size_t>(accepted)]) {
            committed_out.push_back(proposed[static_cast<size_t>(accepted)]);
            accepted += 1;
        }
        // Bonus token from target at `accepted` is ALWAYS committed (total committed = accepted + 1).
        const int32_t bonus_tok = target_preds[static_cast<size_t>(accepted)];
        committed_out.push_back(bonus_tok);

        // Roll back both target recurrent/KV state AND draft KV cache to exact accepted prefix!
        // Note: anchor + `accepted` draft tokens are now in KV (`pre_draft_len + 1 + accepted`);
        // `bonus_tok` becomes next round's anchor.
        target.restore(step_snaps[static_cast<size_t>(accepted)]);
        draft.rollback_to(pre_draft_len + 1 + accepted);
        CHECK(target.kv_len == pre_target.kv_len + 1 + accepted);
        CHECK(draft.kv_len == target.kv_len);
        return accepted;
    };

    // Baseline prompt of 507 tokens so generation wraps across the 512-token boundary!
    std::vector<int32_t> prompt(507);
    for (int i = 0; i < 507; ++i) prompt[static_cast<size_t>(i)] = (i * 17 + 3) % 64;

    // 1) Reference target-only greedy generation (48 tokens, crossing pos=512).
    RecurrentTargetSim ref_target;
    int32_t ref_next = 0;
    ref_target.prefill(prompt, ref_next);
    std::vector<int32_t> ref_gen;
    ref_gen.push_back(ref_next);
    while (ref_gen.size() < 48) {
        ref_next = ref_target.step_and_predict(ref_next);
        ref_gen.push_back(ref_next);
    }

    // 2) DSpark block-9 generation exercising exact 0-accept, partial-accept (1,3,5,7), all-8-accept,
    //    adversarial high-confidence wrong drafts (conf=0.9999!), and mid-round cancellation!
    RecurrentTargetSim spec_target;
    DraftStateSim spec_draft;
    int32_t spec_anchor = 0;
    spec_target.prefill(prompt, spec_anchor);
    for (int32_t t : prompt) spec_draft.append(t);

    std::vector<int32_t> spec_gen;
    spec_gen.push_back(spec_anchor);

    const std::array<int, 7> scripted_match_counts{0, 1, 3, 8, 5, 7, 0};
    size_t round_idx = 0;
    while (spec_gen.size() < ref_gen.size()) {
        // Build proposed block-9 drafts with scripted exact-match count against ref_gen,
        // intentionally assigning adversarial 0.9999 confidence even to wrong tokens!
        const int want_match = scripted_match_counts[round_idx % scripted_match_counts.size()];
        std::array<int32_t, kBlock - 1> proposed{};
        std::array<float, kBlock - 1> confs{};
        for (int i = 0; i < kBlock - 1; ++i) {
            const size_t ref_pos = spec_gen.size() + static_cast<size_t>(i);
            const int32_t truth = (ref_pos < ref_gen.size()) ? ref_gen[ref_pos] : 0;
            proposed[static_cast<size_t>(i)] = (i < want_match) ? truth : ((truth + 13) % 64);
            confs[static_cast<size_t>(i)] = 0.9999f; // adversarial confidence!
        }

        // First test mid-round cancellation on round 2 (crossing pos=512!): must leave state untouched!
        if (round_idx == 2) {
            const auto before_t = spec_target.snapshot();
            const int before_d = spec_draft.kv_len;
            std::vector<int32_t> cancel_out;
            const int acc_c = run_verified_round(spec_target, spec_draft, spec_anchor, proposed, confs, true, cancel_out);
            CHECK(acc_c == 0 && cancel_out.empty());
            CHECK(spec_target.snapshot() == before_t);
            CHECK(spec_draft.kv_len == before_d);
        }

        std::vector<int32_t> committed;
        const int acc = run_verified_round(spec_target, spec_draft, spec_anchor, proposed, confs, false, committed);
        if (spec_gen.size() + static_cast<size_t>(want_match) <= ref_gen.size()) {
            CHECK(acc == want_match);
        }
        for (int32_t tok : committed) {
            if (spec_gen.size() < ref_gen.size()) {
                spec_gen.push_back(tok);
            }
        }
        spec_anchor = committed.back();
        round_idx += 1;
    }

    // 100% bit-exact Lossless parity with target-only (#794 guard)!
    CHECK(spec_gen == ref_gen);
    CHECK(spec_target.kv_len > 512); // verified wrap past 512-token boundary

    // 3) Prefix resume + cross-request isolation check:
    //    Request B with a distinct prefix must reset draft state cleanly and produce its own exact tokens.
    DraftStateSim req_b_draft;
    RecurrentTargetSim req_b_target, req_b_ref;
    std::vector<int32_t> prompt_b(40);
    for (int i = 0; i < 40; ++i) prompt_b[static_cast<size_t>(i)] = (i * 7 + 5) % 64;
    // Contaminate req_b_draft with Request A's tokens first, then reset on new request.
    req_b_draft = spec_draft;
    CHECK(req_b_draft.kv_len > 500);
    req_b_draft.reset();
    CHECK(req_b_draft.kv_len == 0 && req_b_draft.cached_tokens.empty());

    int32_t b_anchor = 0, b_ref_next = 0;
    req_b_target.prefill(prompt_b, b_anchor);
    req_b_ref.prefill(prompt_b, b_ref_next);
    for (int32_t t : prompt_b) req_b_draft.append(t);
    CHECK(b_anchor == b_ref_next);

    // Prefix resume: restore first 20 tokens of prompt_b and advance remaining 20 -> identical snapshot!
    RecurrentTargetSim resume_target;
    int32_t resume_pred = 0;
    std::vector<int32_t> prefix_20(prompt_b.begin(), prompt_b.begin() + 20);
    resume_target.prefill(prefix_20, resume_pred);
    for (size_t i = 20; i < prompt_b.size(); ++i) {
        resume_pred = resume_target.step_and_predict(prompt_b[i]);
    }
    CHECK(resume_pred == b_anchor);
    CHECK(resume_target.snapshot() == req_b_target.snapshot());

    std::printf("PASS test_block9_markov_rollback_and_lossless_parity (tokens=%zu, final_kv=%d, 0/1/3/5/7/8 accept + cancel + wrap512 + isolation)\n",
                spec_gen.size(), spec_target.kv_len);
}

} // namespace

int main() {
    test_config_dispatch_and_schema();
    test_kv_sizing_non_swa_and_chunked_taps();
    test_interleaved_rope_and_gqa_attention();
    test_block9_markov_rollback_and_lossless_parity();
    std::printf("ALL #808 LFM3-1.7B DSpark CPU oracle checks PASSED.\n");
    return 0;
}
