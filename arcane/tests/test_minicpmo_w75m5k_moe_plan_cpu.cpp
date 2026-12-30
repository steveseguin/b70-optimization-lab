// Standalone C++20 CPU Golden Oracle & Unit Test for Wave 5 (W75M5K):
// MiniCPM-o 5.5 Thinker Visual Prefill MoE Grouping-Plan Reuse, Sparse/Full Tile Classification,
// Lossless Exact-Order Combine Parity, and GDN/MoE Traffic Accounting.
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
// 1. MiniCPM-o 5.5 Thinker Geometry Constants (from GGUF census & qwen35_graph.hpp)
// ============================================================================

inline constexpr int kThinkerLayers = 40;
inline constexpr int kGdnLayers = 30;
inline constexpr int kFullAttnLayers = 10;
inline constexpr int kHiddenDim = 2048;
inline constexpr int kNumExperts = 256;
inline constexpr int kTopK = 8;
inline constexpr int kMoeFf = 512;
inline constexpr int kShexpFf = 512;
inline constexpr int kGdnHk = 16;
inline constexpr int kGdnHv = 32;
inline constexpr int kGdnStateS = 128;
inline constexpr int kGdnQkDim = kGdnHk * kGdnStateS;          // 2048
inline constexpr int kGdnVDim = kGdnHv * kGdnStateS;           // 4096
inline constexpr int kGdnConvDim = 2 * kGdnQkDim + kGdnVDim;   // 8192
inline constexpr int kGdnXmxItemBytes = 2304;                  // xe2_gdn_xmx.hpp:150
static_assert(kGdnLayers + kFullAttnLayers == kThinkerLayers);
static_assert(kHiddenDim == 2048 && kMoeFf == 512 && kShexpFf == 512);

// Required visual prefill prompt lengths (1-slice overview 64..91 up to 9-chunk 1080p 597)
inline constexpr std::array<int, 9> kVisualPromptLengths = {
    64, 66, 85, 91, 256, 320, 444, 512, 597
};

// ============================================================================
// 2. Deterministic PRNG (SplitMix64)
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
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    float uniform_signed(float scale) noexcept {
        return static_cast<float>(2.0 * uniform01() - 1.0) * scale;
    }
};

// ============================================================================
// 3. Reusable MoE Expert-Grouping Plan (Built ONCE per layer, reused Gate/Up/Down/Combine)
// ============================================================================

enum class ExpertTileBucket : uint8_t {
    EMPTY = 0,        // c == 0
    SPARSE_VEC = 1,   // 1 <= c <= 4   (small-M vector/GEMV regime; MT=1 wastes 50%..87.5% DPAS slots)
    MEDIUM_TILE = 2,  // 5 <= c <= 15  (fits in a single MT=2 / 1..2 MT=1 GRF128 tile)
    FULL_TILE = 3     // c >= 16       (>= 1 full MT=2 m_tile=16 GRF128 tile)
};

inline constexpr ExpertTileBucket classify_expert_count(int c) noexcept {
    if (c <= 0) return ExpertTileBucket::EMPTY;
    if (c <= 4) return ExpertTileBucket::SPARSE_VEC;
    if (c <= 15) return ExpertTileBucket::MEDIUM_TILE;
    return ExpertTileBucket::FULL_TILE;
}

// Mirrors xe2_gemv.hpp:11335 moe_choose_mt (single-card / full expert span)
inline constexpr int xe2_choose_mt(int M, int top_k, int n_experts) noexcept {
    const int avg = (M * top_k) / (n_experts > 0 ? n_experts : 1);
    if (avg >= 32) return 4;
    if (avg >= 4) return 2;
    return 1;
}

// Mirrors xe2_gemv.hpp:11357 moe_max_tiles_bound
inline constexpr int xe2_max_tiles_bound(int total_pairs, int m_tile, int n_experts) noexcept {
    if (total_pairs <= 0 || m_tile <= 0 || n_experts <= 0) return 1;
    const int active_bound = (total_pairs < n_experts) ? total_pairs : n_experts;
    const int bound = active_bound + (total_pairs - active_bound) / m_tile;
    return bound > 1 ? bound : 1;
}

enum class PlanStatus : uint8_t {
    OK = 0,
    INVALID_ARGS = 1,
    EXPERT_OUT_OF_RANGE = 2,
    DUPLICATE_EXPERT_IN_TOKEN = 3,
    NON_FINITE_WEIGHT = 4
};

struct BucketSummary {
    int empty_experts = 0;
    int sparse_vec_experts = 0;
    int medium_tile_experts = 0;
    int full_tile_experts = 0;
    int sparse_vec_pairs = 0;
    int medium_tile_pairs = 0;
    int full_tile_pairs = 0;
    int max_expert_load = 0;
    int tiles_mt1 = 0;  // m_tile = 8
    int tiles_mt2 = 0;  // m_tile = 16
    int tiles_mt4 = 0;  // m_tile = 32
};

struct MoeGroupingPlan {
    int M = 0;
    int K = 0;
    int E = 0;
    int total_pairs = 0;

    std::vector<int32_t> expert_counts;     // [E]
    std::vector<int32_t> expert_offsets;    // [E + 1] exclusive prefix sum
    std::vector<int32_t> active_experts;    // experts with count > 0 in ascending order
    std::vector<int32_t> sorted_token_idx;  // [M * K] -> token m in [0, M)
    std::vector<int32_t> sorted_topk_slot;  // [M * K] -> slot k in [0, K)
    std::vector<int32_t> gather_slot_idx;   // [M * K] -> grouped pos in [0, M*K) (inverse map for k=0..K-1 combine)
    std::vector<float> topk_weights;        // [M * K] immutable copy of routing weights
    std::vector<ExpertTileBucket> buckets;  // [E]
    BucketSummary summary{};
};

PlanStatus build_moe_grouping_plan(
    const int32_t* topk_expert_ids,
    const float* topk_weights,
    int M, int K, int E,
    MoeGroupingPlan& plan
) {
    plan = MoeGroupingPlan{};
    if (!topk_expert_ids || !topk_weights || M <= 0 || K <= 0 || E <= 0 || K > E) {
        return PlanStatus::INVALID_ARGS;
    }
    const int64_t pairs64 = static_cast<int64_t>(M) * static_cast<int64_t>(K);
    if (pairs64 > std::numeric_limits<int>::max()) {
        return PlanStatus::INVALID_ARGS;
    }
    const int total_pairs = static_cast<int>(pairs64);

    // 1. Validate inputs: finite weights, expert bounds, and strict uniqueness of K experts per token
    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    std::vector<int32_t> seen_stamp(static_cast<size_t>(E), -1);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const float w = topk_weights[base + static_cast<size_t>(k)];
            if (!std::isfinite(w)) {
                return PlanStatus::NON_FINITE_WEIGHT;
            }
            const int32_t eid = topk_expert_ids[base + static_cast<size_t>(k)];
            if (eid < 0 || eid >= E) {
                return PlanStatus::EXPERT_OUT_OF_RANGE;
            }
            if (seen_stamp[static_cast<size_t>(eid)] == m) {
                return PlanStatus::DUPLICATE_EXPERT_IN_TOKEN;
            }
            seen_stamp[static_cast<size_t>(eid)] = m;
            ++counts[static_cast<size_t>(eid)];
        }
    }

    // 2. Exclusive prefix sum, active expert list, and per-expert tile bucket classification
    plan.M = M;
    plan.K = K;
    plan.E = E;
    plan.total_pairs = total_pairs;
    plan.expert_counts = std::move(counts);
    plan.expert_offsets.resize(static_cast<size_t>(E) + 1u, 0);
    plan.buckets.resize(static_cast<size_t>(E), ExpertTileBucket::EMPTY);
    plan.active_experts.reserve(static_cast<size_t>(E));

    int32_t acc = 0;
    for (int e = 0; e < E; ++e) {
        const int32_t c = plan.expert_counts[static_cast<size_t>(e)];
        plan.expert_offsets[static_cast<size_t>(e)] = acc;
        acc += c;
        const ExpertTileBucket b = classify_expert_count(c);
        plan.buckets[static_cast<size_t>(e)] = b;
        if (c > plan.summary.max_expert_load) plan.summary.max_expert_load = c;
        switch (b) {
            case ExpertTileBucket::EMPTY:
                ++plan.summary.empty_experts;
                break;
            case ExpertTileBucket::SPARSE_VEC:
                ++plan.summary.sparse_vec_experts;
                plan.summary.sparse_vec_pairs += c;
                plan.active_experts.push_back(e);
                break;
            case ExpertTileBucket::MEDIUM_TILE:
                ++plan.summary.medium_tile_experts;
                plan.summary.medium_tile_pairs += c;
                plan.active_experts.push_back(e);
                break;
            case ExpertTileBucket::FULL_TILE:
                ++plan.summary.full_tile_experts;
                plan.summary.full_tile_pairs += c;
                plan.active_experts.push_back(e);
                break;
        }
        if (c > 0) {
            plan.summary.tiles_mt1 += (c + 7) / 8;
            plan.summary.tiles_mt2 += (c + 15) / 16;
            plan.summary.tiles_mt4 += (c + 31) / 32;
        }
    }
    plan.expert_offsets[static_cast<size_t>(E)] = acc;

    // 3. Deterministic scatter into expert-grouped order + exact inverse gather map
    plan.sorted_token_idx.resize(static_cast<size_t>(total_pairs), -1);
    plan.sorted_topk_slot.resize(static_cast<size_t>(total_pairs), -1);
    plan.gather_slot_idx.resize(static_cast<size_t>(total_pairs), -1);
    plan.topk_weights.assign(topk_weights, topk_weights + static_cast<size_t>(total_pairs));

    std::vector<int32_t> cursor(plan.expert_offsets.begin(), plan.expert_offsets.begin() + E);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const size_t slot = base + static_cast<size_t>(k);
            const int32_t eid = topk_expert_ids[slot];
            const int32_t pos = cursor[static_cast<size_t>(eid)]++;
            plan.sorted_token_idx[static_cast<size_t>(pos)] = m;
            plan.sorted_topk_slot[static_cast<size_t>(pos)] = k;
            plan.gather_slot_idx[slot] = pos;
        }
    }
    return PlanStatus::OK;
}

// Strict structural invariant audit: zero aliasing, exact bijection, bucket sums == E & M*K.
void verify_plan_invariants(const MoeGroupingPlan& plan, const int32_t* exp_ids) {
    const int M = plan.M;
    const int K = plan.K;
    const int E = plan.E;
    const int total = M * K;
    CHECK(plan.total_pairs == total);
    CHECK(static_cast<int>(plan.expert_counts.size()) == E);
    CHECK(static_cast<int>(plan.expert_offsets.size()) == E + 1);
    CHECK(plan.expert_offsets[0] == 0);
    CHECK(plan.expert_offsets[static_cast<size_t>(E)] == total);

    // Bucket counts sum to E, active experts match non-empty, grouped tokens sum to M*K
    const auto& s = plan.summary;
    CHECK(s.empty_experts + s.sparse_vec_experts + s.medium_tile_experts + s.full_tile_experts == E);
    CHECK(s.sparse_vec_experts + s.medium_tile_experts + s.full_tile_experts ==
          static_cast<int>(plan.active_experts.size()));
    CHECK(s.sparse_vec_pairs + s.medium_tile_pairs + s.full_tile_pairs == total);

    // Verify xe2_max_tiles_bound holds for all MT choices
    CHECK(s.tiles_mt1 <= xe2_max_tiles_bound(total, 8, E));
    CHECK(s.tiles_mt2 <= xe2_max_tiles_bound(total, 16, E));
    CHECK(s.tiles_mt4 <= xe2_max_tiles_bound(total, 32, E));

    // Zero cross-token / cross-expert aliasing & exact bijection
    std::vector<uint8_t> visited_slot(static_cast<size_t>(total), 0u);
    std::vector<uint8_t> visited_pos(static_cast<size_t>(total), 0u);
    int active_idx = 0;
    for (int e = 0; e < E; ++e) {
        const int32_t beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int32_t end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        CHECK(end - beg == plan.expert_counts[static_cast<size_t>(e)]);
        if (end > beg) {
            CHECK(plan.active_experts[static_cast<size_t>(active_idx)] == e);
            ++active_idx;
        }
        for (int32_t pos = beg; pos < end; ++pos) {
            CHECK(pos >= 0 && pos < total);
            CHECK(visited_pos[static_cast<size_t>(pos)] == 0u);
            visited_pos[static_cast<size_t>(pos)] = 1u;

            const int32_t m = plan.sorted_token_idx[static_cast<size_t>(pos)];
            const int32_t k = plan.sorted_topk_slot[static_cast<size_t>(pos)];
            CHECK(m >= 0 && m < M);
            CHECK(k >= 0 && k < K);
            const size_t slot = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k);
            CHECK(visited_slot[slot] == 0u);
            visited_slot[slot] = 1u;

            // Exact expert ownership & exact scatter/gather inverse
            CHECK(exp_ids[slot] == e);
            CHECK(plan.gather_slot_idx[slot] == pos);
        }
    }
    CHECK(active_idx == static_cast<int>(plan.active_experts.size()));
    for (int i = 0; i < total; ++i) {
        CHECK(visited_slot[static_cast<size_t>(i)] == 1u);
        CHECK(visited_pos[static_cast<size_t>(i)] == 1u);
    }
}

// ============================================================================
// 4. Routing Generators (Uniform & Skewed Zipf/Power-Law Visual Routing)
// ============================================================================

void generate_routing_uniform(Rng& rng, int M, int K, int E,
                              std::vector<int32_t>& ids, std::vector<float>& wts) {
    ids.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    wts.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<int32_t> pool(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) pool[static_cast<size_t>(e)] = e;

    for (int m = 0; m < M; ++m) {
        // Partial Fisher-Yates for K distinct experts
        float sum = 0.0f;
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const int j = k + static_cast<int>(rng.next_u64() % static_cast<uint64_t>(E - k));
            std::swap(pool[static_cast<size_t>(k)], pool[static_cast<size_t>(j)]);
            ids[base + static_cast<size_t>(k)] = pool[static_cast<size_t>(k)];
            const float w = 0.05f + static_cast<float>(rng.uniform01());
            wts[base + static_cast<size_t>(k)] = w;
            sum += w;
        }
        const float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) wts[base + static_cast<size_t>(k)] *= inv;
    }
}

void generate_routing_zipf(Rng& rng, int M, int K, int E,
                           std::vector<int32_t>& ids, std::vector<float>& wts) {
    // Power-law visual expert skew: p(e) ~ 1 / (e + 4)^1.15
    std::vector<double> cdf(static_cast<size_t>(E), 0.0);
    double total = 0.0;
    for (int e = 0; e < E; ++e) {
        total += 1.0 / std::pow(static_cast<double>(e + 4), 1.15);
        cdf[static_cast<size_t>(e)] = total;
    }
    for (double& v : cdf) v /= total;

    ids.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    wts.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<int32_t> stamp(static_cast<size_t>(E), -1);

    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int32_t chosen = -1;
            for (int tries = 0; tries < 64; ++tries) {
                const double u = rng.uniform01();
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                const int32_t cand = static_cast<int32_t>(
                    std::min<std::ptrdiff_t>(it - cdf.begin(), static_cast<std::ptrdiff_t>(E - 1)));
                if (stamp[static_cast<size_t>(cand)] != m) {
                    chosen = cand;
                    break;
                }
            }
            if (chosen < 0) {
                for (int e = 0; e < E; ++e) {
                    if (stamp[static_cast<size_t>(e)] != m) {
                        chosen = e;
                        break;
                    }
                }
            }
            stamp[static_cast<size_t>(chosen)] = m;
            ids[base + static_cast<size_t>(k)] = chosen;
            const float w = 0.05f + static_cast<float>(rng.uniform01());
            wts[base + static_cast<size_t>(k)] = w;
            sum += w;
        }
        const float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) wts[base + static_cast<size_t>(k)] *= inv;
    }
}

// ============================================================================
// 5. Bit-Exact MoE FFN Parity: Plan-Reused Grouped (Gate+Up+Down+Combine) vs Ungrouped Reference
// ============================================================================

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float dot_exact_order(const float* a, const float* b, int len) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < len; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

// Ungrouped reference: evaluates each (m, k) slot directly, sums k = 0..K-1 in strict ascending order.
void moe_ffn_ungrouped_ref(
    const float* X,            // [M, D]
    const int32_t* exp_ids,    // [M, K]
    const float* exp_wts,      // [M, K]
    const float* W_gate,       // [E, FF, D]
    const float* W_up,         // [E, FF, D]
    const float* W_down,       // [E, D, FF]
    float* out,                // [M, D]
    int M, int K, int D, int FF,
    bool add_to_out
) {
    std::vector<float> act(static_cast<size_t>(FF));
    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
        float* om = out + static_cast<size_t>(m) * static_cast<size_t>(D);
        std::vector<float> sum(static_cast<size_t>(D), 0.0f);

        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const int32_t e = exp_ids[base + static_cast<size_t>(k)];
            const float wt = exp_wts[base + static_cast<size_t>(k)];
            const float* wg = W_gate + static_cast<size_t>(e) * static_cast<size_t>(FF) * static_cast<size_t>(D);
            const float* wu = W_up + static_cast<size_t>(e) * static_cast<size_t>(FF) * static_cast<size_t>(D);
            const float* wd = W_down + static_cast<size_t>(e) * static_cast<size_t>(D) * static_cast<size_t>(FF);

            for (int f = 0; f < FF; ++f) {
                const float g = dot_exact_order(xm, wg + static_cast<size_t>(f) * static_cast<size_t>(D), D);
                const float u = dot_exact_order(xm, wu + static_cast<size_t>(f) * static_cast<size_t>(D), D);
                act[static_cast<size_t>(f)] = silu_f32(g) * u;
            }
            for (int d = 0; d < D; ++d) {
                const float dn = dot_exact_order(act.data(), wd + static_cast<size_t>(d) * static_cast<size_t>(FF), FF);
                sum[static_cast<size_t>(d)] += wt * dn;
            }
        }
        for (int d = 0; d < D; ++d) {
            if (add_to_out) om[d] += sum[static_cast<size_t>(d)];
            else            om[d] = sum[static_cast<size_t>(d)];
        }
    }
}

// Grouped FFN reusing ONE immutable MoeGroupingPlan across gate, up, down, AND combine!
// Dispatches each active expert via its classified tile bucket (SPARSE_VEC / MEDIUM_TILE / FULL_TILE)
// while preserving identical per-expert K-reduction order and strict k=0..K-1 combine order.
void moe_ffn_reused_plan(
    const MoeGroupingPlan& plan,
    const float* X,            // [M, D]
    const float* W_gate,       // [E, FF, D]
    const float* W_up,         // [E, FF, D]
    const float* W_down,       // [E, D, FF]
    float* out,                // [M, D]
    int D, int FF,
    bool add_to_out
) {
    const size_t pairs = static_cast<size_t>(plan.total_pairs);
    std::vector<float> gate_grp(pairs * static_cast<size_t>(FF), 0.0f);
    std::vector<float> up_grp(pairs * static_cast<size_t>(FF), 0.0f);
    std::vector<float> act_grp(pairs * static_cast<size_t>(FF), 0.0f);
    std::vector<float> down_grp(pairs * static_cast<size_t>(D), 0.0f);

    // Stage 1: Gate projection (reusing plan.active_experts, expert_offsets, sorted_token_idx)
    for (int32_t e : plan.active_experts) {
        const int32_t beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int32_t end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        const float* wg = W_gate + static_cast<size_t>(e) * static_cast<size_t>(FF) * static_cast<size_t>(D);
        // Tile step models bucketized dispatch (1/4 for SPARSE_VEC, 8 for MEDIUM_TILE, 16 for FULL_TILE)
        const int32_t step = (plan.buckets[static_cast<size_t>(e)] == ExpertTileBucket::FULL_TILE) ? 16
                           : (plan.buckets[static_cast<size_t>(e)] == ExpertTileBucket::MEDIUM_TILE) ? 8 : 4;
        for (int32_t t0 = beg; t0 < end; t0 += step) {
            const int32_t t1 = std::min(end, t0 + step);
            for (int32_t pos = t0; pos < t1; ++pos) {
                const int32_t m = plan.sorted_token_idx[static_cast<size_t>(pos)];
                const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
                float* gm = gate_grp.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
                for (int f = 0; f < FF; ++f) {
                    gm[f] = dot_exact_order(xm, wg + static_cast<size_t>(f) * static_cast<size_t>(D), D);
                }
            }
        }
    }

    // Stage 2: Up projection (reusing the EXACT same immutable plan!)
    for (int32_t e : plan.active_experts) {
        const int32_t beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int32_t end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        const float* wu = W_up + static_cast<size_t>(e) * static_cast<size_t>(FF) * static_cast<size_t>(D);
        for (int32_t pos = beg; pos < end; ++pos) {
            const int32_t m = plan.sorted_token_idx[static_cast<size_t>(pos)];
            const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
            float* um = up_grp.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
            for (int f = 0; f < FF; ++f) {
                um[f] = dot_exact_order(xm, wu + static_cast<size_t>(f) * static_cast<size_t>(D), D);
            }
        }
    }

    // Stage 3: Grouped SwiGLU in-place in grouped order (zero scatter/re-gather roundtrip!)
    for (size_t i = 0; i < pairs * static_cast<size_t>(FF); ++i) {
        act_grp[i] = silu_f32(gate_grp[i]) * up_grp[i];
    }

    // Stage 4: Down projection (reusing the EXACT same immutable plan!)
    for (int32_t e : plan.active_experts) {
        const int32_t beg = plan.expert_offsets[static_cast<size_t>(e)];
        const int32_t end = plan.expert_offsets[static_cast<size_t>(e) + 1u];
        const float* wd = W_down + static_cast<size_t>(e) * static_cast<size_t>(D) * static_cast<size_t>(FF);
        for (int32_t pos = beg; pos < end; ++pos) {
            const float* am = act_grp.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
            float* dm = down_grp.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                dm[d] = dot_exact_order(am, wd + static_cast<size_t>(d) * static_cast<size_t>(FF), FF);
            }
        }
    }

    // Stage 5: Deterministic weighted combine in strict ascending k = 0..K-1 order via plan.gather_slot_idx
    for (int m = 0; m < plan.M; ++m) {
        float* om = out + static_cast<size_t>(m) * static_cast<size_t>(D);
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(plan.K);
        for (int d = 0; d < D; ++d) {
            float sum = 0.0f;
            for (int k = 0; k < plan.K; ++k) {
                const int32_t pos = plan.gather_slot_idx[base + static_cast<size_t>(k)];
                const float wt = plan.topk_weights[base + static_cast<size_t>(k)];
                sum += wt * down_grp[static_cast<size_t>(pos) * static_cast<size_t>(D) + static_cast<size_t>(d)];
            }
            if (add_to_out) om[d] += sum;
            else            om[d] = sum;
        }
    }
}

// ============================================================================
// 6. Test Suites
// ============================================================================

void run_occupancy_and_parity_suite() {
    std::printf("=== [1] MiniCPM-o 5.5 Thinker MoE Visual Prefill Occupancy & Plan-Reuse Parity "
                "(L=%d=%dGDN+%dFA, D=%d, E=%d, K=%d, FF=%d, ShFF=%d) ===\n",
                kThinkerLayers, kGdnLayers, kFullAttnLayers, kHiddenDim, kNumExperts, kTopK, kMoeFf, kShexpFf);

    // Compact inner dims for fast ASan+UBSan bit-exact FFN verification across all 9 lengths x 2 regimes
    constexpr int kTestD = 32;
    constexpr int kTestFF = 16;
    Rng w_rng(0x5737354D354B0001ULL);
    std::vector<float> W_gate(static_cast<size_t>(kNumExperts) * kTestFF * kTestD);
    std::vector<float> W_up(static_cast<size_t>(kNumExperts) * kTestFF * kTestD);
    std::vector<float> W_down(static_cast<size_t>(kNumExperts) * kTestD * kTestFF);
    for (float& v : W_gate) v = w_rng.uniform_signed(0.25f);
    for (float& v : W_up) v = w_rng.uniform_signed(0.25f);
    for (float& v : W_down) v = w_rng.uniform_signed(0.25f);

    for (int mode = 0; mode < 2; ++mode) {
        const bool zipf = (mode == 1);
        std::printf("\n  --- Routing Regime: %s ---\n",
                    zipf ? "Skewed Zipf/Power-Law Visual Experts (p(e) ~ 1/(e+4)^1.15)"
                         : "Uniform Distinct Top-8 Routing (E=256, K=8)");
        std::printf("  %4s | %6s | %5s | %5s %5s %5s %5s | %5s | %3s %4s %4s %4s | %s\n",
                    "M", "M*K", "avg", "EMPTY", "VEC", "MED", "FULL", "maxC",
                    "MT", "tMT1", "tMT2", "tMT4", "bit_exact");

        for (size_t idx = 0; idx < kVisualPromptLengths.size(); ++idx) {
            const int M = kVisualPromptLengths[idx];
            Rng rng(0xB70550000000ULL + static_cast<uint64_t>(mode) * 1000ULL + static_cast<uint64_t>(M) * 31ULL);

            std::vector<int32_t> exp_ids;
            std::vector<float> exp_wts;
            if (zipf) generate_routing_zipf(rng, M, kTopK, kNumExperts, exp_ids, exp_wts);
            else      generate_routing_uniform(rng, M, kTopK, kNumExperts, exp_ids, exp_wts);

            MoeGroupingPlan plan;
            const PlanStatus st = build_moe_grouping_plan(exp_ids.data(), exp_wts.data(), M, kTopK, kNumExperts, plan);
            CHECK(st == PlanStatus::OK);
            verify_plan_invariants(plan, exp_ids.data());

            // Verify bit-exact parity (both overwrite and residual add_to_out) reusing the EXACT same plan
            std::vector<float> X(static_cast<size_t>(M) * kTestD);
            std::vector<float> residual(static_cast<size_t>(M) * kTestD);
            for (float& v : X) v = rng.uniform_signed(1.0f);
            for (float& v : residual) v = rng.uniform_signed(0.5f);

            std::vector<float> ref_ow(static_cast<size_t>(M) * kTestD, 0.0f);
            std::vector<float> grp_ow(static_cast<size_t>(M) * kTestD, 0.0f);
            moe_ffn_ungrouped_ref(X.data(), exp_ids.data(), exp_wts.data(),
                                  W_gate.data(), W_up.data(), W_down.data(),
                                  ref_ow.data(), M, kTopK, kTestD, kTestFF, false);
            moe_ffn_reused_plan(plan, X.data(), W_gate.data(), W_up.data(), W_down.data(),
                                grp_ow.data(), kTestD, kTestFF, false);
            const bool exact_ow = (std::memcmp(ref_ow.data(), grp_ow.data(), ref_ow.size() * sizeof(float)) == 0);
            CHECK(exact_ow);

            std::vector<float> ref_add = residual;
            std::vector<float> grp_add = residual;
            moe_ffn_ungrouped_ref(X.data(), exp_ids.data(), exp_wts.data(),
                                  W_gate.data(), W_up.data(), W_down.data(),
                                  ref_add.data(), M, kTopK, kTestD, kTestFF, true);
            moe_ffn_reused_plan(plan, X.data(), W_gate.data(), W_up.data(), W_down.data(),
                                grp_add.data(), kTestD, kTestFF, true);
            const bool exact_add = (std::memcmp(ref_add.data(), grp_add.data(), ref_add.size() * sizeof(float)) == 0);
            CHECK(exact_add);

            // Regime-specific occupancy assertions
            const auto& s = plan.summary;
            if (!zipf && M <= 91) {
                // Visual overview / tail chunks (64..91): majority of active experts are SPARSE_VEC (1..4)!
                CHECK(s.sparse_vec_experts > s.medium_tile_experts + s.full_tile_experts);
            }
            if (zipf && M >= 256) {
                // Skewed visual routing creates BOTH hot FULL_TILE experts AND many SPARSE_VEC/EMPTY experts simultaneously!
                CHECK(s.full_tile_experts >= 25);
                CHECK(s.max_expert_load >= 100);
                CHECK(s.sparse_vec_experts + s.empty_experts >= 50);
            }

            const double avg = static_cast<double>(M * kTopK) / static_cast<double>(kNumExperts);
            const int chosen_mt = xe2_choose_mt(M, kTopK, kNumExperts);
            std::printf("  %4d | %6d | %5.2f | %5d %5d %5d %5d | %5d | MT=%d %4d %4d %4d | %s\n",
                        M, M * kTopK, avg,
                        s.empty_experts, s.sparse_vec_experts, s.medium_tile_experts, s.full_tile_experts,
                        s.max_expert_load, chosen_mt, s.tiles_mt1, s.tiles_mt2, s.tiles_mt4,
                        (exact_ow && exact_add) ? "0-diff" : "MISMATCH");
        }
    }
    std::printf("\n");
}

void run_adversarial_edge_cases() {
    std::printf("=== [2] Adversarial & Boundary Edge-Case Verification ===\n");
    constexpr int kTestD = 32;
    constexpr int kTestFF = 16;
    Rng rng(0xED6E0001ULL);
    std::vector<float> W_gate(static_cast<size_t>(kNumExperts) * kTestFF * kTestD);
    std::vector<float> W_up(static_cast<size_t>(kNumExperts) * kTestFF * kTestD);
    std::vector<float> W_down(static_cast<size_t>(kNumExperts) * kTestD * kTestFF);
    for (float& v : W_gate) v = rng.uniform_signed(0.25f);
    for (float& v : W_up) v = rng.uniform_signed(0.25f);
    for (float& v : W_down) v = rng.uniform_signed(0.25f);

    // 2a. M=1 single-token decode (exact 8 active experts, all SPARSE_VEC, 248 EMPTY)
    {
        std::vector<int32_t> ids = {3, 17, 42, 99, 128, 200, 254, 255};
        std::vector<float> wts = {0.2f, 0.15f, 0.15f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        MoeGroupingPlan plan;
        CHECK(build_moe_grouping_plan(ids.data(), wts.data(), 1, kTopK, kNumExperts, plan) == PlanStatus::OK);
        verify_plan_invariants(plan, ids.data());
        CHECK(plan.summary.empty_experts == 248);
        CHECK(plan.summary.sparse_vec_experts == 8);
        CHECK(plan.summary.medium_tile_experts == 0);
        CHECK(plan.summary.full_tile_experts == 0);
        CHECK(plan.summary.max_expert_load == 1);

        std::vector<float> X(kTestD), ref_out(kTestD, 0.0f), grp_out(kTestD, 0.0f);
        for (float& v : X) v = rng.uniform_signed(1.0f);
        moe_ffn_ungrouped_ref(X.data(), ids.data(), wts.data(), W_gate.data(), W_up.data(), W_down.data(),
                              ref_out.data(), 1, kTopK, kTestD, kTestFF, false);
        moe_ffn_reused_plan(plan, X.data(), W_gate.data(), W_up.data(), W_down.data(),
                            grp_out.data(), kTestD, kTestFF, false);
        CHECK(std::memcmp(ref_out.data(), grp_out.data(), ref_out.size() * sizeof(float)) == 0);
    }

    // 2b. Extreme skew: all M=64 tokens route to the exact same 8 experts (load=64 each -> FULL_TILE=8, EMPTY=248)
    {
        constexpr int M = 64;
        std::vector<int32_t> ids(static_cast<size_t>(M) * kTopK);
        std::vector<float> wts(static_cast<size_t>(M) * kTopK);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < kTopK; ++k) {
                ids[static_cast<size_t>(m) * kTopK + static_cast<size_t>(k)] = k * 31;  // 0, 31, ..., 217
                wts[static_cast<size_t>(m) * kTopK + static_cast<size_t>(k)] = 0.125f;
            }
        }
        MoeGroupingPlan plan;
        CHECK(build_moe_grouping_plan(ids.data(), wts.data(), M, kTopK, kNumExperts, plan) == PlanStatus::OK);
        verify_plan_invariants(plan, ids.data());
        CHECK(plan.summary.empty_experts == 248);
        CHECK(plan.summary.full_tile_experts == 8);
        CHECK(plan.summary.max_expert_load == 64);
        CHECK(plan.summary.tiles_mt2 == 8 * 4);  // 64 / 16 = 4 tiles per hot expert

        std::vector<float> X(static_cast<size_t>(M) * kTestD), ref_out(static_cast<size_t>(M) * kTestD, 0.0f),
            grp_out(static_cast<size_t>(M) * kTestD, 0.0f);
        for (float& v : X) v = rng.uniform_signed(1.0f);
        moe_ffn_ungrouped_ref(X.data(), ids.data(), wts.data(), W_gate.data(), W_up.data(), W_down.data(),
                              ref_out.data(), M, kTopK, kTestD, kTestFF, false);
        moe_ffn_reused_plan(plan, X.data(), W_gate.data(), W_up.data(), W_down.data(),
                            grp_out.data(), kTestD, kTestFF, false);
        CHECK(std::memcmp(ref_out.data(), grp_out.data(), ref_out.size() * sizeof(float)) == 0);
    }

    // 2c. Zero-weight guard: all weights == 0.0f -> exact 0.0f output, bit-exact match
    {
        constexpr int M = 8;
        std::vector<int32_t> ids(static_cast<size_t>(M) * kTopK);
        std::vector<float> wts(static_cast<size_t>(M) * kTopK, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kTopK; ++k)
                ids[static_cast<size_t>(m) * kTopK + static_cast<size_t>(k)] = (m * 7 + k) % kNumExperts;
        MoeGroupingPlan plan;
        CHECK(build_moe_grouping_plan(ids.data(), wts.data(), M, kTopK, kNumExperts, plan) == PlanStatus::OK);
        verify_plan_invariants(plan, ids.data());
        std::vector<float> X(static_cast<size_t>(M) * kTestD, 1.25f);
        std::vector<float> ref_out(static_cast<size_t>(M) * kTestD, -1.0f);
        std::vector<float> grp_out(static_cast<size_t>(M) * kTestD, -1.0f);
        moe_ffn_ungrouped_ref(X.data(), ids.data(), wts.data(), W_gate.data(), W_up.data(), W_down.data(),
                              ref_out.data(), M, kTopK, kTestD, kTestFF, false);
        moe_ffn_reused_plan(plan, X.data(), W_gate.data(), W_up.data(), W_down.data(),
                            grp_out.data(), kTestD, kTestFF, false);
        CHECK(std::memcmp(ref_out.data(), grp_out.data(), ref_out.size() * sizeof(float)) == 0);
        for (float v : grp_out) CHECK(v == 0.0f);
    }

    // 2d. Duplicate expert in same token MUST be rejected
    {
        std::vector<int32_t> bad_ids = {0, 1, 2, 3, 4, 5, 6, 3};  // duplicate 3
        std::vector<float> wts(kTopK, 0.125f);
        MoeGroupingPlan plan;
        CHECK(build_moe_grouping_plan(bad_ids.data(), wts.data(), 1, kTopK, kNumExperts, plan) ==
              PlanStatus::DUPLICATE_EXPERT_IN_TOKEN);
    }

    // 2e. Out-of-range expert ID and non-finite weight MUST be rejected
    {
        std::vector<int32_t> oob_ids = {0, 1, 2, 3, 4, 5, 6, 256};
        std::vector<float> wts(kTopK, 0.125f);
        MoeGroupingPlan plan;
        CHECK(build_moe_grouping_plan(oob_ids.data(), wts.data(), 1, kTopK, kNumExperts, plan) ==
              PlanStatus::EXPERT_OUT_OF_RANGE);

        std::vector<int32_t> ok_ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> nan_wts = {0.1f, 0.1f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        CHECK(build_moe_grouping_plan(ok_ids.data(), nan_wts.data(), 1, kTopK, kNumExperts, plan) ==
              PlanStatus::NON_FINITE_WEIGHT);
    }
    std::printf("  -> M=1, all-on-same-8 (M=64), zero-weight, duplicate-expert, OOB, NaN-weight guards: PASS\n\n");
}

void run_gdn_and_moe_traffic_accounting() {
    std::printf("=== [3] Analytic GDN (30L) & MoE (40L) Intermediate Traffic Accounting Across Visual Lengths ===\n");
    // Per GDN layer (H_k=16, H_v=32, S=128, qk_dim=2048, v_dim=4096, conv_dim=8192):
    //   State R+W per chunk: 2 * (3*8192 + 32*128*128) * 4 B = 4,390,912 B (~4.1875 MiB/layer)
    //   Unfused per-token intermediate traffic (Lossless SLM128 path):
    //     proj write (qkv+z+ab):        (8192 + 4096 + 64) * 4 = 49,408 B
    //     gdn_beta_g (ab R + gb W):     (64 + 64) * 4          =    512 B
    //     conv1d_silu_split (qkv R + q,k,v W): (8192 + 8192)*4 = 65,536 B
    //     head_l2_norm Q+K (R+W):       2 * (2048 + 2048) * 4  = 32,768 B  <-- fusable into conv1d_silu_split!
    //     gdn_core (q,k,v,g,b R + out W): (8192 + 64 + 4096)*4 = 49,408 B
    //     gated_rmsnorm_silu (out+z R + norm W): (3 * 4096)*4  = 49,152 B
    //     ssm_out (norm R):             4096 * 4               = 16,384 B
    //     Total unfused per-token (Lossless) = 263,168 B/tok/layer
    //     Balanced GDN_XMX adds prep Q,K,g,b R (16,640 B/tok) + scratch W+R (2 * ceil(M/16)*32*2304 B)
    //   MoE 2-stage scatter/regather avoided by grouping-plan reuse:
    //     2 * M * top_k * moe_ff * 4 B = M * 32,768 B/layer (40 layers -> M * 1,310,720 B = 1.25 MiB * M!)
    constexpr uint64_t kStateRWPerLayerPerChunk = 2ULL * (3ULL * kGdnConvDim + static_cast<uint64_t>(kGdnHv) * kGdnStateS * kGdnStateS) * 4ULL;
    constexpr uint64_t kGdnUnfusedPerTok = (8192ULL + 4096ULL + 64ULL + 128ULL + 16384ULL + 8192ULL + 12352ULL + 12288ULL + 4096ULL) * 4ULL;
    constexpr uint64_t kL2NormSavePerTok = 2ULL * (2048ULL + 2048ULL) * 4ULL;  // 32,768 B/tok/layer
    CHECK(kStateRWPerLayerPerChunk == 4390912ULL);
    CHECK(kGdnUnfusedPerTok == 263168ULL);
    CHECK(kL2NormSavePerTok == 32768ULL);

    std::printf("  %4s | %6s | %9s %9s | %9s | %9s | %10s\n",
                "M", "chunks", "GDN_LL_MB", "GDN_BL_MB", "L2Fus_MB", "GDN_scrMB", "MoE_scatMB");
    for (int M : kVisualPromptLengths) {
        const uint64_t chunks_ll = static_cast<uint64_t>((M + 255) / 256);
        const uint64_t chunks_bl = static_cast<uint64_t>((M + 511) / 512);
        const uint64_t gdn_ll_b = static_cast<uint64_t>(kGdnLayers) *
                                  (static_cast<uint64_t>(M) * kGdnUnfusedPerTok + chunks_ll * kStateRWPerLayerPerChunk);
        const uint64_t gdn_scr_1l = static_cast<uint64_t>((M + 15) / 16) * kGdnHv * kGdnXmxItemBytes;
        const uint64_t gdn_bl_extra = static_cast<uint64_t>(M) * (4096ULL + 64ULL) * 4ULL + 2ULL * gdn_scr_1l;
        const uint64_t gdn_bl_b = static_cast<uint64_t>(kGdnLayers) *
                                  (static_cast<uint64_t>(M) * kGdnUnfusedPerTok + gdn_bl_extra +
                                   chunks_bl * kStateRWPerLayerPerChunk);
        const uint64_t l2_save_b = static_cast<uint64_t>(kGdnLayers) * static_cast<uint64_t>(M) * kL2NormSavePerTok;
        const uint64_t moe_scat_b = static_cast<uint64_t>(kThinkerLayers) * 2ULL * static_cast<uint64_t>(M) *
                                    kTopK * kMoeFf * 4ULL;
        CHECK(gdn_ll_b > l2_save_b);
        CHECK(moe_scat_b == static_cast<uint64_t>(M) * 1310720ULL);

        constexpr double kMiB = 1024.0 * 1024.0;
        std::printf("  %4d | %2llu/%-3llu | %9.2f %9.2f | %9.2f | %9.2f | %10.2f\n",
                    M,
                    static_cast<unsigned long long>(chunks_ll),
                    static_cast<unsigned long long>(chunks_bl),
                    static_cast<double>(gdn_ll_b) / kMiB,
                    static_cast<double>(gdn_bl_b) / kMiB,
                    static_cast<double>(l2_save_b) / kMiB,
                    static_cast<double>(gdn_scr_1l * kGdnLayers) / kMiB,
                    static_cast<double>(moe_scat_b) / kMiB);
    }
    std::printf("\n");
}

}  // namespace

int main() {
    run_occupancy_and_parity_suite();
    run_adversarial_edge_cases();
    run_gdn_and_moe_traffic_accounting();

    if (g_failures == 0) {
        std::printf("PASS checks=%d failures=0\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
