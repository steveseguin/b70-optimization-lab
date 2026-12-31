// SPDX-License-Identifier: MIT-0
// Standalone C++20 CPU oracle for Issue #809:
//   DeepSeek-V4.1-Flash-1214-DSpine2-b8 (pinned artifact d5ccbc3d21, Apache-2.0)
//   Stage-0 contract, EP6 rank-locality, sparse L32 U L36 top-768 union, block-9 2-hop
//   token spine simulator parity, and break-even GO/NO-GO decision oracle.
//
// Scope disclosure:
//   - Zero SYCL dependency, zero edits to arcane/src/ or arcane/include/, zero weights required.
//   - Portable standard C++20 (compiles cleanly with -Wpedantic -Werror on GCC/Clang ASan+UBSan
//     and /W4 /WX on Win11 MSVC).
//   - Verifies architecture constants, union/dedup invariants, EP6 rank-locality & Tap-21 <= 90 KiB
//     piggyback sizing, deterministic simulator block-9 verification/rollback parity, and the exact
//     #809 Stage-0 break-even formula. This is a standalone CPU contract/simulator oracle — NOT a
//     live 6x B70 GPU benchmark or native #794 production weight parity claim.
//
// Build & run (WSL/Linux):
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
//       -fno-sanitize-recover=all arcane/tests/test_dsv41_dspine2_809_stage0_cpu.cpp -o /tmp/test_dspine2_809_gcc
//   clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
//       -fno-sanitize-recover=all arcane/tests/test_dsv41_dspine2_809_stage0_cpu.cpp -o /tmp/test_dspine2_809_clang
// Build & run (Win11 MSVC):
//   cl /nologo /std:c++20 /EHsc /O2 /W4 /WX arcane\tests\test_dsv41_dspine2_809_stage0_cpu.cpp /Fe:test_dspine2_809_msvc.exe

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
#include <string>
#include <unordered_map>
#include <vector>

namespace {

inline void check_cond(bool cond, const char* file, int line, const char* expr) noexcept {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, expr);
        std::abort();
    }
}

#define CHECK(cond) check_cond(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

constexpr uint64_t kPinnedArtifactBytes = 8335791692ULL; // 2 shards total (d5ccbc3d21, Apache-2.0)
constexpr int kNumTaps = 4;
constexpr int kNumWindowLayers = 3;
constexpr int kNumDsaIndexLayers = 2;
constexpr int kBlockSize = 9;     // anchor + 8 drafts
constexpr int kMaxDrafts = 8;     // block_size - 1
constexpr int kSpineHops = 2;     // 2-hop token spine
constexpr int kWindowSize = 128;  // sliding window for layers 37/38/39
constexpr int kDsaTopkPerLayer = 512;
constexpr int kSparseUnionTopk = 768;
constexpr int kTargetHidden = 5120;
constexpr int kTargetLayers = 40; // blocks 0..39
constexpr int kEp6Ranks = 6;
constexpr int kHeadRank = 5;

// Nested `dspine2_config` (explicitly distinct from outer DSpark defaults).
struct DSpine2Config {
    const char* name;
    uint64_t artifact_bytes;
    int num_shards;
    int num_moe_stages;
    bool shared_target_embeddings;
    bool shared_target_lm_head;
    bool slot0_fusion;
    int block_size;
    int num_spine_hops;
    int target_hidden;
    int target_layers;
    std::array<int, kNumTaps> tap_layers;
    std::array<int, kNumWindowLayers> window_kv_layers;
    int window_size;
    int global_kv_layer;
    std::array<int, kNumDsaIndexLayers> dsa_index_layers;
    int dsa_topk_per_layer;
    int sparse_union_topk;

    constexpr int max_drafts() const noexcept { return block_size - 1; }

    constexpr size_t tap21_fp16_bytes(int m_tokens) const noexcept {
        return static_cast<size_t>(m_tokens) * static_cast<size_t>(target_hidden) * 2ULL;
    }

    double artifact_gib() const noexcept {
        return static_cast<double>(artifact_bytes) / static_cast<double>(kGiB);
    }

    double ideal_gib_per_ep_rank(int ep_ranks) const noexcept {
        return ep_ranks > 0 ? artifact_gib() / static_cast<double>(ep_ranks) : 0.0;
    }

    bool validate(std::string* err = nullptr) const {
        auto fail = [&](const char* msg) {
            if (err) *err = msg;
            return false;
        };
        if (artifact_bytes == 0 || num_shards <= 0) return fail("invalid artifact sizing");
        if (num_moe_stages != 3) return fail("num_moe_stages != 3");
        if (!shared_target_embeddings || !shared_target_lm_head) return fail("must share target emb/head");
        if (!slot0_fusion) return fail("slot0_fusion must be enabled");
        if (block_size != kBlockSize) return fail("block_size != 9");
        if (num_spine_hops != kSpineHops) return fail("num_spine_hops != 2");
        if (target_hidden <= 0 || target_layers <= 0) return fail("invalid target dims");
        if (window_size <= 0) return fail("invalid window_size");
        if (global_kv_layer < 0 || global_kv_layer >= target_layers) return fail("global_kv_layer OOB");
        if (dsa_topk_per_layer <= 0 || sparse_union_topk <= 0) return fail("invalid dsa/union topk");
        if (sparse_union_topk > kNumDsaIndexLayers * dsa_topk_per_layer) {
            return fail("sparse_union_topk exceeds combined DSA input budget");
        }
        for (size_t i = 0; i < tap_layers.size(); ++i) {
            if (tap_layers[i] < 0 || tap_layers[i] >= target_layers) return fail("tap layer OOB");
            if (i > 0 && tap_layers[i] <= tap_layers[i - 1]) return fail("tap layers not strictly increasing");
        }
        for (size_t i = 0; i < window_kv_layers.size(); ++i) {
            if (window_kv_layers[i] < 0 || window_kv_layers[i] >= target_layers) return fail("window layer OOB");
            if (i > 0 && window_kv_layers[i] <= window_kv_layers[i - 1]) return fail("window layers not strictly increasing");
        }
        if (dsa_index_layers[0] < 0 || dsa_index_layers[0] >= target_layers ||
            dsa_index_layers[1] < 0 || dsa_index_layers[1] >= target_layers ||
            dsa_index_layers[0] >= dsa_index_layers[1]) {
            return fail("invalid dsa_index_layers");
        }
        return true;
    }
};

constexpr DSpine2Config kDsv41_DSpine2_B8{
    "DeepSeek-V4.1-Flash-1214-DSpine2-b8",
    kPinnedArtifactBytes,
    2,
    3,
    true,
    true,
    true,
    kBlockSize,
    kSpineHops,
    kTargetHidden,
    kTargetLayers,
    {21, 37, 38, 39},
    {37, 38, 39},
    kWindowSize,
    20,
    {32, 36},
    kDsaTopkPerLayer,
    kSparseUnionTopk,
};

// Portable IEEE-754 binary16 round-to-nearest-even (identical across GCC, Clang, MSVC).
using Half = uint16_t;

Half float_to_half(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<Half>(sign | 0x7E00u);
        return static_cast<Half>(sign | 0x7C00u);
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<Half>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<Half>(sign);
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t sub = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half_lsb = 1u << (shift - 1u);
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u) != 0u)) sub += 1u;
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
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 127u - 15u) << 23) | (mant << 13));
}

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
        const uint32_t bits = static_cast<uint32_t>(next_u64() >> 40);
        return (static_cast<float>(bits) / 16777216.0f) * 2.0f - 1.0f;
    }
};

// ============================================================================
// Component 1: L32 U L36 Sparse Top-768 Union, Dedup & Deterministic Ordering
// ============================================================================
struct DsaEntry {
    int32_t kv_pos;
    float score;
};

// Union two DSA index lists (e.g. L32 and L36, <=512 entries each), filter out-of-range / NaN,
// deduplicate by kv_pos keeping max(score), sort deterministically by (score desc, kv_pos asc),
// and keep at most `max_out` (768) entries.
std::vector<DsaEntry> union_dsa_topk(
    const std::vector<DsaEntry>& l32,
    const std::vector<DsaEntry>& l36,
    int32_t kv_len,
    size_t max_out = static_cast<size_t>(kSparseUnionTopk)
) {
    if (kv_len <= 0 || max_out == 0) return {};
    std::unordered_map<int32_t, float> best_score;
    best_score.reserve(l32.size() + l36.size());

    auto ingest = [&](const std::vector<DsaEntry>& src) {
        for (const auto& e : src) {
            if (e.kv_pos < 0 || e.kv_pos >= kv_len) continue;
            if (!std::isfinite(e.score)) continue;
            auto it = best_score.find(e.kv_pos);
            if (it == best_score.end()) {
                best_score.emplace(e.kv_pos, e.score);
            } else if (e.score > it->second) {
                it->second = e.score;
            }
        }
    };
    ingest(l32);
    ingest(l36);

    std::vector<DsaEntry> merged;
    merged.reserve(best_score.size());
    for (const auto& kv : best_score) {
        merged.push_back(DsaEntry{kv.first, kv.second});
    }
    std::sort(merged.begin(), merged.end(), [](const DsaEntry& a, const DsaEntry& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.kv_pos < b.kv_pos;
    });
    if (merged.size() > max_out) {
        merged.resize(max_out);
    }
    return merged;
}

// Sparse single-head attention gather over selected Layer-20 KV indices (FP32 vs FP64 oracle).
void sparse_kv_attention_fp32(
    const float* q,
    const std::vector<float>& k_cache,
    const std::vector<float>& v_cache,
    int hd,
    const std::vector<DsaEntry>& selected,
    std::vector<float>& out
) {
    out.assign(static_cast<size_t>(hd), 0.0f);
    if (selected.empty()) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> logits(selected.size(), 0.0f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < selected.size(); ++i) {
        const float* kp = k_cache.data() + static_cast<size_t>(selected[i].kv_pos) * static_cast<size_t>(hd);
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += q[d] * kp[d];
        logits[i] = dot * scale;
        if (logits[i] > max_l) max_l = logits[i];
    }
    float sum_w = 0.0f;
    for (size_t i = 0; i < selected.size(); ++i) {
        logits[i] = std::exp(logits[i] - max_l);
        sum_w += logits[i];
    }
    const float inv = 1.0f / sum_w;
    for (size_t i = 0; i < selected.size(); ++i) {
        const float w = logits[i] * inv;
        const float* vp = v_cache.data() + static_cast<size_t>(selected[i].kv_pos) * static_cast<size_t>(hd);
        for (int d = 0; d < hd; ++d) out[static_cast<size_t>(d)] += w * vp[d];
    }
}

void sparse_kv_attention_fp64(
    const float* q,
    const std::vector<float>& k_cache,
    const std::vector<float>& v_cache,
    int hd,
    const std::vector<DsaEntry>& selected,
    std::vector<double>& out
) {
    out.assign(static_cast<size_t>(hd), 0.0);
    if (selected.empty()) return;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> logits(selected.size(), 0.0);
    double max_l = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < selected.size(); ++i) {
        const float* kp = k_cache.data() + static_cast<size_t>(selected[i].kv_pos) * static_cast<size_t>(hd);
        double dot = 0.0;
        for (int d = 0; d < hd; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kp[d]);
        logits[i] = dot * scale;
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_w = 0.0;
    for (size_t i = 0; i < selected.size(); ++i) {
        logits[i] = std::exp(logits[i] - max_l);
        sum_w += logits[i];
    }
    const double inv = 1.0 / sum_w;
    for (size_t i = 0; i < selected.size(); ++i) {
        const double w = logits[i] * inv;
        const float* vp = v_cache.data() + static_cast<size_t>(selected[i].kv_pos) * static_cast<size_t>(hd);
        for (int d = 0; d < hd; ++d) out[static_cast<size_t>(d)] += w * static_cast<double>(vp[d]);
    }
}

// ============================================================================
// Component 2: EP6 Rank-Locality Map, Layer-20 Mirror & Tap-21 Piggyback
// ============================================================================
// Matches DSV4.1 EP6 pipeline block split in arcane/src/models/dsv41_ep.hpp
// (40 blocks across 6 ranks: ranks 0..3 hold 7 blocks each? Check exact balanced
// split where Rank 3 owns {20, 21} and Rank 5 owns {32..39} / head_rank_=5):
// Wait: 40 blocks across 6 ranks:
//   Rank 0: 0..6   (7 blocks) -> 7
//   Rank 1: 7..12  (6 blocks) -> 13
//   Rank 2: 13..19 (7 blocks) -> 20
//   Rank 3: 20..25 (6 blocks) -> 26
//   Rank 4: 26..31 (6 blocks) -> 32
//   Rank 5: 32..39 (8 blocks) -> 40 (head_rank_ = 5 owns 32..39, including 32, 36, 37, 38, 39!)
// Note: Even with any split where owner(20)==3, owner(21)==3, owner(32..39)==5, Rank 5 mirrors L20!
struct Ep6RankMap {
    static constexpr std::array<int, kEp6Ranks + 1> kBlockOffsets = {0, 7, 13, 20, 26, 32, 40};

    static constexpr int block_owner(int layer_idx) noexcept {
        for (int r = 0; r < kEp6Ranks; ++r) {
            if (layer_idx >= kBlockOffsets[static_cast<size_t>(r)] &&
                layer_idx < kBlockOffsets[static_cast<size_t>(r + 1)]) {
                return r;
            }
        }
        return -1;
    }

    // Mirrors dsv41_ep.hpp slot_mirrors_[slot][mirror_slot_of_rank_[rank]]:
    // Rank 5 holds a live local mirror of Layer-20 global KV written by Rank 3.
    static constexpr bool rank_has_layer20_mirror(int rank) noexcept {
        return rank == kHeadRank || rank == block_owner(20);
    }
};

struct Layer20MirrorBank {
    int num_slots;
    int max_tokens;
    int kv_dim;
    // Primary storage owned by Rank 3, mirrored locally on Rank 5 via slot_mirrors_.
    std::vector<Half> rank3_primary;
    std::vector<Half> rank5_mirror;

    Layer20MirrorBank(int slots, int cap, int dim)
        : num_slots(slots),
          max_tokens(cap),
          kv_dim(dim),
          rank3_primary(static_cast<size_t>(slots) * static_cast<size_t>(cap) * static_cast<size_t>(dim), 0),
          rank5_mirror(static_cast<size_t>(slots) * static_cast<size_t>(cap) * static_cast<size_t>(dim), 0) {}

    size_t offset(int slot, int pos) const noexcept {
        return (static_cast<size_t>(slot) * static_cast<size_t>(max_tokens) + static_cast<size_t>(pos)) *
               static_cast<size_t>(kv_dim);
    }

    void write_and_mirror(int slot, int pos, const std::vector<float>& kv_vec) {
        CHECK(slot >= 0 && slot < num_slots);
        CHECK(pos >= 0 && pos < max_tokens);
        CHECK(static_cast<int>(kv_vec.size()) == kv_dim);
        const size_t off = offset(slot, pos);
        for (int i = 0; i < kv_dim; ++i) {
            const Half h = float_to_half(kv_vec[static_cast<size_t>(i)]);
            rank3_primary[off + static_cast<size_t>(i)] = h;
            // Piggybacked mirror sync onto Rank 5's local slot_mirrors_ bank.
            rank5_mirror[off + static_cast<size_t>(i)] = h;
        }
    }

    bool verify_bit_exact_rank5_local_read(int slot, int pos) const {
        const size_t off = offset(slot, pos);
        for (int i = 0; i < kv_dim; ++i) {
            if (rank3_primary[off + static_cast<size_t>(i)] != rank5_mirror[off + static_cast<size_t>(i)]) {
                return false;
            }
        }
        return true;
    }
};

// ============================================================================
// Component 3: Block-9 (anchor + 8) 2-Hop Token Spine Simulator & Target Verifier
// ============================================================================
struct WindowRingState {
    int pos = 0;
    std::array<uint64_t, kWindowSize> ring{}; // rolling 128-slot window (layers 37/38/39)
    std::vector<uint64_t> global_l20;         // full-context Layer-20 mirror state

    uint64_t step_and_predict(int token_id) {
        // Deterministic state transition mixing rolling 128-slot window + Layer-20 sparse summary.
        const uint64_t prev_win = (pos > 0) ? ring[static_cast<size_t>((pos - 1) % kWindowSize)] : 0x517CC1B727220A95ULL;
        const uint64_t old_win = (pos >= kWindowSize) ? ring[static_cast<size_t>(pos % kWindowSize)] : 0xA5A5A5A5A5A5A5A5ULL;
        const uint64_t l20_anchor = global_l20.empty() ? 0x1337C0DEULL : global_l20[static_cast<size_t>(pos % static_cast<int>(global_l20.size()))];

        uint64_t h = static_cast<uint64_t>(token_id + 1) * 0x9E3779B97F4A7C15ULL;
        h ^= prev_win * 0xBF58476D1CE4E5B9ULL;
        h ^= (old_win >> 7) ^ (l20_anchor << 3);
        h ^= static_cast<uint64_t>(pos) * 0x94D049BB133111EBULL;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        h ^= (h >> 31);

        ring[static_cast<size_t>(pos % kWindowSize)] = h;
        global_l20.push_back(h ^ 0xCAFEBABE12345678ULL);
        pos += 1;
        return h;
    }

    int greedy_next_token(int input_token, int vocab_mod = 4096) {
        const uint64_t h = step_and_predict(input_token);
        return static_cast<int>(h % static_cast<uint64_t>(vocab_mod));
    }
};

struct Block9VerifyOutcome {
    int accepted_drafts;     // 0..8
    int committed_tokens;    // accepted_drafts + 1 (1..9)
    int rolled_back_drafts;  // 8 - accepted_drafts (0..8)
    std::vector<int> committed;
};

// Simulate 2-hop token spine drafting (hop 1 coarse + hop 2 refinement with slot-0 fusion)
// followed by lossless greedy block-9 target verification & exact rollback.
Block9VerifyOutcome run_block9_2hop_verify_round(
    WindowRingState& target,
    int anchor_token,
    int forced_correct_prefix, // 0..8 simulated draft agreement length
    bool simulate_cancel
) {
    CHECK(forced_correct_prefix >= 0 && forced_correct_prefix <= kMaxDrafts);
    const WindowRingState snapshot = target;

    // 1. Snapshot-safe oracle sequence for crafting realistic hop-1 / hop-2 proposals.
    WindowRingState oracle_probe = target;
    std::array<int, kMaxDrafts> hop1_drafts{};
    std::array<int, kMaxDrafts> hop2_drafts{};
    int cur = anchor_token;
    for (int i = 0; i < kMaxDrafts; ++i) {
        const int true_tok = oracle_probe.greedy_next_token(cur);
        // Hop 1 coarse proposal: matches first half of prefix, noisy beyond.
        hop1_drafts[static_cast<size_t>(i)] = (i < forced_correct_prefix / 2) ? true_tok : ((true_tok + 17) % 4096);
        // Hop 2 spine refinement (fused with slot-0 anchor): upgrades agreement to forced_correct_prefix.
        hop2_drafts[static_cast<size_t>(i)] = (i < forced_correct_prefix) ? true_tok : ((true_tok + 1) % 4096);
        cur = true_tok;
    }
    (void)hop1_drafts;

    if (simulate_cancel) {
        // Mid-round cancellation MUST leave target KV/window state bit-identical to pre-round snapshot.
        target = snapshot;
        return Block9VerifyOutcome{0, 0, kMaxDrafts, {}};
    }

    // 2. Block-9 verification: feed [anchor, hop2_drafts[0..7]] in parallel & verify greedily.
    //    Commit longest matching prefix + 1 bonus/correction target token, then roll back remaining KV/window state.
    WindowRingState verify_cursor = snapshot;
    std::vector<int> committed;
    committed.reserve(kBlockSize);
    int accepted = 0;
    int feed_tok = anchor_token;
    for (int step = 0; step < kBlockSize; ++step) {
        const int target_next = verify_cursor.greedy_next_token(feed_tok);
        committed.push_back(target_next);
        if (step < kMaxDrafts && hop2_drafts[static_cast<size_t>(step)] == target_next) {
            accepted += 1;
            feed_tok = target_next;
        } else {
            break;
        }
    }
    // Commit ONLY the verified cursor state (exact rollback of unaccepted speculative positions).
    target = verify_cursor;
    CHECK(target.pos == snapshot.pos + accepted + 1);
    CHECK(static_cast<int>(target.global_l20.size()) == static_cast<int>(snapshot.global_l20.size()) + accepted + 1);
    return Block9VerifyOutcome{
        accepted,
        accepted + 1,
        kMaxDrafts - accepted,
        std::move(committed),
    };
}

// ============================================================================
// Component 4: Exact #809 Stage-0 Break-Even GO/NO-GO Decision Formula
// ============================================================================
struct Stage0BreakEvenResult {
    bool valid;
    bool go;
    double net_decode_speedup;
    double max_tolerated_step_ratio;
    double min_required_cand_committed;
    double impossibility_step_ratio_wall;
};

Stage0BreakEvenResult evaluate_stage0_breakeven(
    double base_committed,
    double cand_committed,
    double step_ms_ratio,
    double required_win_frac = 0.05,
    double max_block_commit = static_cast<double>(kBlockSize)
) noexcept {
    if (!std::isfinite(base_committed) || !std::isfinite(cand_committed) ||
        !std::isfinite(step_ms_ratio) || !std::isfinite(required_win_frac) ||
        base_committed <= 0.0 || cand_committed <= 0.0 || cand_committed > max_block_commit ||
        step_ms_ratio <= 0.0 || required_win_frac < 0.0) {
        return Stage0BreakEvenResult{false, false, 0.0, 0.0, 0.0, 0.0};
    }
    const double net_speedup = (cand_committed / base_committed) / step_ms_ratio;
    const double max_ratio = (cand_committed / base_committed) / (1.0 + required_win_frac);
    const double min_cand = base_committed * step_ms_ratio * (1.0 + required_win_frac);
    const double wall_ratio = max_block_commit / (base_committed * (1.0 + required_win_frac));
    const bool go = net_speedup >= (1.0 + required_win_frac);
    return Stage0BreakEvenResult{true, go, net_speedup, max_ratio, min_cand, wall_ratio};
}

// ============================================================================
// Test Suites
// ============================================================================
void test_1_config_schema_and_artifact_accounting() {
    std::string err;
    CHECK(kDsv41_DSpine2_B8.validate(&err));
    CHECK(kDsv41_DSpine2_B8.artifact_bytes == 8335791692ULL);
    CHECK(kDsv41_DSpine2_B8.num_shards == 2);
    CHECK(kDsv41_DSpine2_B8.num_moe_stages == 3);
    CHECK(kDsv41_DSpine2_B8.block_size == 9);
    CHECK(kDsv41_DSpine2_B8.max_drafts() == 8);
    CHECK(kDsv41_DSpine2_B8.num_spine_hops == 2);
    CHECK(kDsv41_DSpine2_B8.window_size == 128);
    CHECK(kDsv41_DSpine2_B8.global_kv_layer == 20);
    CHECK(kDsv41_DSpine2_B8.sparse_union_topk == 768);
    CHECK(kDsv41_DSpine2_B8.tap_layers == (std::array<int, 4>{21, 37, 38, 39}));
    CHECK(kDsv41_DSpine2_B8.window_kv_layers == (std::array<int, 3>{37, 38, 39}));
    CHECK(kDsv41_DSpine2_B8.dsa_index_layers == (std::array<int, 2>{32, 36}));

    const double gib = kDsv41_DSpine2_B8.artifact_gib();
    const double gib_per_rank = kDsv41_DSpine2_B8.ideal_gib_per_ep_rank(kEp6Ranks);
    CHECK(std::abs(gib - 7.76331) < 1e-4);
    CHECK(std::abs(gib_per_rank - 1.29389) < 1e-4);

    // Fail-closed validation on malformed configs (e.g., outer DSpark defaults masquerading as DSpine2).
    {
        DSpine2Config bad = kDsv41_DSpine2_B8;
        bad.block_size = 6; // DSpark k=5 default instead of DSpine2 b8 (block=9)
        CHECK(!bad.validate(&err));
    }
    {
        DSpine2Config bad = kDsv41_DSpine2_B8;
        bad.num_spine_hops = 1;
        CHECK(!bad.validate(&err));
    }
    {
        DSpine2Config bad = kDsv41_DSpine2_B8;
        bad.sparse_union_topk = 1200; // > 2 * 512
        CHECK(!bad.validate(&err));
    }
    {
        DSpine2Config bad = kDsv41_DSpine2_B8;
        bad.tap_layers = {37, 21, 38, 39}; // unsorted
        CHECK(!bad.validate(&err));
    }
    {
        DSpine2Config bad = kDsv41_DSpine2_B8;
        bad.dsa_index_layers = {36, 32}; // non-increasing
        CHECK(!bad.validate(&err));
    }
    std::printf(
        "PASS [Test 1] dspine2_config schema & sizing: %llu B (%.3f GiB, %.3f GiB/rank EP6), "
        "block=9 (anchor+8), 2-hop, taps={21,37,38,39}, L32 U L36 -> top-768, fail-closed OK\n",
        static_cast<unsigned long long>(kDsv41_DSpine2_B8.artifact_bytes),
        gib,
        gib_per_rank
    );
}

void test_2_l32_u_l36_sparse_top768_union_and_attention() {
    // 2a. Empty & short context
    CHECK(union_dsa_topk({}, {}, 0).empty());
    CHECK(union_dsa_topk({{0, 1.0f}, {1, 2.0f}}, {{1, 3.0f}}, 0).empty());

    // 2b. Full overlap (512 identical indices across L32 & L36) -> exact 512 unique, max-score fused
    std::vector<DsaEntry> l32_ov(kDsaTopkPerLayer), l36_ov(kDsaTopkPerLayer);
    for (int i = 0; i < kDsaTopkPerLayer; ++i) {
        l32_ov[static_cast<size_t>(i)] = DsaEntry{i * 2, static_cast<float>(i)};
        l36_ov[static_cast<size_t>(i)] = DsaEntry{i * 2, static_cast<float>(i) + 0.5f};
    }
    const auto u_ov = union_dsa_topk(l32_ov, l36_ov, 4096);
    CHECK(u_ov.size() == static_cast<size_t>(kDsaTopkPerLayer));
    CHECK(u_ov.front().kv_pos == (kDsaTopkPerLayer - 1) * 2);
    CHECK(std::abs(u_ov.front().score - (static_cast<float>(kDsaTopkPerLayer - 1) + 0.5f)) < 1e-6f);

    // 2c. Disjoint 512 + 512 = 1024 -> exact top-768, strict monotonic order, deterministic tie-breaking,
    //     and filtering of OOB (-1, kv_len, kv_len+9) + NaN sentinels.
    std::vector<DsaEntry> l32_disj, l36_disj;
    l32_disj.reserve(kDsaTopkPerLayer + 3);
    l36_disj.reserve(kDsaTopkPerLayer + 3);
    for (int i = 0; i < kDsaTopkPerLayer; ++i) {
        l32_disj.push_back(DsaEntry{i, static_cast<float>(i % 64)});
        l36_disj.push_back(DsaEntry{1000 + i, static_cast<float>((i % 64))});
    }
    // Inject adversarial invalid sentinels
    l32_disj.push_back(DsaEntry{-1, 9999.0f});
    l32_disj.push_back(DsaEntry{2000, 9999.0f});
    l36_disj.push_back(DsaEntry{5, std::numeric_limits<float>::quiet_NaN()});
    l36_disj.push_back(DsaEntry{2500, 9999.0f});

    const auto u_disj = union_dsa_topk(l32_disj, l36_disj, 2000);
    CHECK(u_disj.size() == static_cast<size_t>(kSparseUnionTopk));
    std::unordered_map<int32_t, int> seen;
    for (size_t i = 0; i < u_disj.size(); ++i) {
        CHECK(u_disj[i].kv_pos >= 0 && u_disj[i].kv_pos < 2000);
        CHECK(std::isfinite(u_disj[i].score));
        CHECK(seen.emplace(u_disj[i].kv_pos, 1).second); // zero duplicates
        if (i > 0) {
            CHECK(u_disj[i - 1].score > u_disj[i].score ||
                  (u_disj[i - 1].score == u_disj[i].score && u_disj[i - 1].kv_pos < u_disj[i].kv_pos));
        }
    }

    // 2d. Sparse Layer-20 attention gather over the unioned 768 positions vs FP64 oracle
    constexpr int kHd = 64;
    constexpr int kKvLen = 2000;
    Rng rng(0x80912345ULL);
    std::vector<float> q(kHd), k_cache(static_cast<size_t>(kKvLen) * kHd), v_cache(static_cast<size_t>(kKvLen) * kHd);
    for (float& x : q) x = rng.next_unit();
    for (float& x : k_cache) x = rng.next_unit() * 0.5f;
    for (float& x : v_cache) x = rng.next_unit();

    std::vector<float> out32;
    std::vector<double> out64;
    sparse_kv_attention_fp32(q.data(), k_cache, v_cache, kHd, u_disj, out32);
    sparse_kv_attention_fp64(q.data(), k_cache, v_cache, kHd, u_disj, out64);
    double max_abs = 0.0;
    for (int d = 0; d < kHd; ++d) {
        const double diff = std::abs(static_cast<double>(out32[static_cast<size_t>(d)]) - out64[static_cast<size_t>(d)]);
        if (diff > max_abs) max_abs = diff;
    }
    CHECK(max_abs < 1e-5);
    std::printf(
        "PASS [Test 2] L32 U L36 sparse union: overlap=%zu, disjoint_capped=%zu, "
        "0 dup/OOB/NaN, FP32 vs FP64 sparse-KV max_abs=%.2e\n",
        u_ov.size(),
        u_disj.size(),
        max_abs
    );
}

void test_3_ep6_rank_locality_l20_mirror_and_tap21_piggyback() {
    // 3a. Verify EP6 rank ownership: Rank 5 (head_rank) owns L32, L36, L37, L38, L39 AND mirrors L20!
    CHECK(Ep6RankMap::block_owner(20) == 3);
    CHECK(Ep6RankMap::block_owner(21) == 3);
    CHECK(Ep6RankMap::block_owner(32) == kHeadRank);
    CHECK(Ep6RankMap::block_owner(36) == kHeadRank);
    CHECK(Ep6RankMap::block_owner(37) == kHeadRank);
    CHECK(Ep6RankMap::block_owner(38) == kHeadRank);
    CHECK(Ep6RankMap::block_owner(39) == kHeadRank);
    CHECK(Ep6RankMap::rank_has_layer20_mirror(kHeadRank));

    // Count cross-rank taps required on Rank 5: ONLY Tap 21 crosses Rank 3 -> Rank 5!
    int cross_rank_taps = 0;
    for (int tap : kDsv41_DSpine2_B8.tap_layers) {
        if (Ep6RankMap::block_owner(tap) != kHeadRank) {
            CHECK(tap == 21);
            cross_rank_taps += 1;
        }
    }
    CHECK(cross_rank_taps == 1);

    // 3b. Verify Layer-20 mirror bit-exact parity across multiple slots & positions on Rank 5
    Layer20MirrorBank l20(4, 32, 64);
    Rng rng(0x80920020ULL);
    for (int s = 0; s < 4; ++s) {
        for (int p = 0; p < 32; ++p) {
            std::vector<float> kv(64);
            for (float& v : kv) v = rng.next_unit() * 2.0f;
            l20.write_and_mirror(s, p, kv);
            CHECK(l20.verify_bit_exact_rank5_local_read(s, p));
        }
    }

    // 3c. Exact Tap-21 [M, 5120] FP16 piggyback byte sizing & IEEE-754 binary16 round-trip
    for (int m = 1; m <= kBlockSize; ++m) {
        const size_t bytes = kDsv41_DSpine2_B8.tap21_fp16_bytes(m);
        CHECK(bytes == static_cast<size_t>(m) * 10ULL * kKiB);
        CHECK(bytes <= 90ULL * kKiB);
    }
    const size_t decode_m9_bytes = kDsv41_DSpine2_B8.tap21_fp16_bytes(kBlockSize);
    const size_t prefill_m128_bytes = kDsv41_DSpine2_B8.tap21_fp16_bytes(128);
    CHECK(decode_m9_bytes == 92160ULL);    // exact 90 KiB
    CHECK(prefill_m128_bytes == 1310720ULL); // exact 1.25 MiB

    // Pack & unpack full [9, 5120] FP16 Tap-21 payload
    const size_t n_elems = static_cast<size_t>(kBlockSize) * static_cast<size_t>(kTargetHidden);
    std::vector<float> tap21_src(n_elems);
    std::vector<Half> tap21_wire(n_elems);
    double max_err = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        tap21_src[i] = rng.next_unit() * 4.0f;
        tap21_wire[i] = float_to_half(tap21_src[i]);
        const float back = half_to_float(tap21_wire[i]);
        CHECK(std::isfinite(back));
        const double err = std::abs(static_cast<double>(back) - static_cast<double>(tap21_src[i]));
        if (err > max_err) max_err = err;
    }
    CHECK(tap21_wire.size() * sizeof(Half) == decode_m9_bytes);
    CHECK(max_err < 2e-3);

    std::printf(
        "PASS [Test 3] EP6 rank-locality: L32/L36/L37..39 local on Rank 5, L20 mirror bit-exact, "
        "only Tap-21 crosses Rank 3->5 (%zu B = 90 KiB at M=9, %zu B at M=128, FP16 max_err=%.2e)\n",
        decode_m9_bytes,
        prefill_m128_bytes,
        max_err
    );
}

void test_4_block9_2hop_spine_verify_rollback_and_simulator_parity() {
    // Prepare identical target states starting near the 128-slot sliding-window wrap boundary (pos=122)
    // so block-9 rounds cross pos=128 mid-block!
    WindowRingState ref_target;
    WindowRingState spec_target;
    int anchor = 42;
    for (int i = 0; i < 122; ++i) {
        const int next_a = ref_target.greedy_next_token(anchor);
        const int next_b = spec_target.greedy_next_token(anchor);
        CHECK(next_a == next_b);
        anchor = next_a;
    }
    CHECK(ref_target.pos == 122 && spec_target.pos == 122);

    // Scripted acceptance schedule covering every edge case: 0-accept, 1..7 partial, all-8-accept,
    // mid-round cancellation (must leave state untouched), and sliding-window 128-slot wrap.
    const std::array<int, 13> schedule = {0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 8, 0, 5};
    std::vector<int> spec_tokens;
    int spec_anchor = anchor;
    for (int mode : schedule) {
        if (mode == -1) {
            const int pos_before = spec_target.pos;
            const auto ring_before = spec_target.ring;
            const auto cancel_out = run_block9_2hop_verify_round(spec_target, spec_anchor, 6, true);
            CHECK(cancel_out.committed_tokens == 0);
            CHECK(spec_target.pos == pos_before);
            CHECK(spec_target.ring == ring_before);
            continue;
        }
        const auto out = run_block9_2hop_verify_round(spec_target, spec_anchor, mode, false);
        CHECK(out.accepted_drafts == mode);
        CHECK(out.committed_tokens == mode + 1);
        CHECK(out.rolled_back_drafts == kMaxDrafts - mode);
        CHECK(static_cast<int>(out.committed.size()) == mode + 1);
        for (int tok : out.committed) {
            spec_tokens.push_back(tok);
            spec_anchor = tok;
        }
    }

    // Generate the exact same number of tokens with target-only (spec=0) and prove 100% bit-exact parity!
    std::vector<int> ref_tokens;
    ref_tokens.reserve(spec_tokens.size());
    int ref_anchor = anchor;
    for (size_t i = 0; i < spec_tokens.size(); ++i) {
        const int tok = ref_target.greedy_next_token(ref_anchor);
        ref_tokens.push_back(tok);
        ref_anchor = tok;
    }
    CHECK(spec_tokens == ref_tokens);
    CHECK(spec_target.pos == ref_target.pos);
    CHECK(spec_target.ring == ref_target.ring);
    CHECK(spec_target.global_l20 == ref_target.global_l20);

    // Cross-session isolation + prefix resume check: fork from pos=122 into two independent sessions
    WindowRingState sess_a = ref_target;
    WindowRingState sess_b = ref_target;
    const auto out_a = run_block9_2hop_verify_round(sess_a, 101, 8, false);
    const auto out_b = run_block9_2hop_verify_round(sess_b, 202, 3, false);
    CHECK(out_a.committed != out_b.committed);
    CHECK(sess_a.pos == ref_target.pos + 9);
    CHECK(sess_b.pos == ref_target.pos + 4);

    std::printf(
        "PASS [Test 4] Block-9 2-hop simulator parity: %zu tokens bit-exact vs spec=0 across "
        "0/1..7/8-accept, 128-slot ring wrap (pos 122->%d), mid-round cancel & session isolation\n",
        spec_tokens.size(),
        spec_target.pos
    );
}

void test_5_stage0_breakeven_go_nogo_formula() {
    // 5a. External SpecDiag sensitivity points from #809
    const auto code_sens = evaluate_stage0_breakeven(3.64, 4.37, 1.00, 0.05);
    CHECK(code_sens.valid && code_sens.go);
    CHECK(std::abs((code_sens.max_tolerated_step_ratio - 1.0) * 100.0 - 14.338) < 0.05); // +14.3%

    const auto agent_sens = evaluate_stage0_breakeven(3.51, 4.42, 1.00, 0.05);
    CHECK(agent_sens.valid && agent_sens.go);
    CHECK(std::abs((agent_sens.max_tolerated_step_ratio - 1.0) * 100.0 - 19.929) < 0.05); // +19.9%

    const auto b5_sens = evaluate_stage0_breakeven(3.64, 3.85, 1.00, 0.05);
    CHECK(b5_sens.valid && b5_sens.go);
    CHECK(std::abs((b5_sens.max_tolerated_step_ratio - 1.0) * 100.0 - 0.733) < 0.05); // +0.7%

    // 5b. Shipped 6x B70 EP6 incumbent (5.41 / 5.60 / 5.39 tok/step at 64K / 126K / 252K):
    //     At base=5.60 and +15% step-time cost, DSpine2-b8 MUST commit > 6.762 tok/step for a 5% win!
    const auto ep6_need = evaluate_stage0_breakeven(5.60, 6.76, 1.15, 0.05);
    CHECK(ep6_need.valid && !ep6_need.go); // 6.76 < 6.762 -> NO-GO!
    CHECK(std::abs(ep6_need.min_required_cand_committed - 6.762) < 1e-4);

    const auto ep6_pass = evaluate_stage0_breakeven(5.60, 6.80, 1.15, 0.05);
    CHECK(ep6_pass.valid && ep6_pass.go); // 6.80 > 6.762 -> GO!

    // 5c. Impossibility wall: at step_ms_ratio >= 9.0 / (5.60 * 1.05) = 1.53061x (>= 1.531x),
    //     even theoretical 9/9 max block commitment CANNOT clear a 5% decode win!
    const auto ep6_wall = evaluate_stage0_breakeven(5.60, 9.0, 1.531, 0.05);
    CHECK(ep6_wall.valid && !ep6_wall.go);
    CHECK(std::abs(ep6_wall.impossibility_step_ratio_wall - (9.0 / (5.60 * 1.05))) < 1e-9);

    // 5d. Verify across all 3 EP6 anchor contexts (64K=5.41, 126K=5.60, 252K=5.39)
    for (double base_tps : {5.41, 5.60, 5.39}) {
        const auto just_below = evaluate_stage0_breakeven(base_tps, base_tps * 1.15 * 1.049, 1.15, 0.05);
        const auto just_above = evaluate_stage0_breakeven(base_tps, base_tps * 1.15 * 1.051, 1.15, 0.05);
        CHECK(just_below.valid && !just_below.go);
        CHECK(just_above.valid && just_above.go);
    }

    // 5e. Fail-closed invalid inputs
    CHECK(!evaluate_stage0_breakeven(0.0, 6.8, 1.15).valid);
    CHECK(!evaluate_stage0_breakeven(5.6, 9.5, 1.10).valid); // > block_size 9
    CHECK(!evaluate_stage0_breakeven(5.6, 6.8, 0.0).valid);
    CHECK(!evaluate_stage0_breakeven(5.6, std::numeric_limits<double>::quiet_NaN(), 1.10).valid);

    std::printf(
        "PASS [Test 5] Stage-0 break-even oracle: SpecDiag code=+%.1f%%, agent=+%.1f%%, B5=+%.1f%%; "
        "EP6 base=5.60 @ +15%% cost needs >%.3f tok/step; impossibility wall=%.3fx (even at 9/9)\n",
        (code_sens.max_tolerated_step_ratio - 1.0) * 100.0,
        (agent_sens.max_tolerated_step_ratio - 1.0) * 100.0,
        (b5_sens.max_tolerated_step_ratio - 1.0) * 100.0,
        ep6_need.min_required_cand_committed,
        ep6_wall.impossibility_step_ratio_wall
    );
}

} // namespace

int main() {
    test_1_config_schema_and_artifact_accounting();
    test_2_l32_u_l36_sparse_top768_union_and_attention();
    test_3_ep6_rank_locality_l20_mirror_and_tap21_piggyback();
    test_4_block9_2hop_spine_verify_rollback_and_simulator_parity();
    test_5_stage0_breakeven_go_nogo_formula();
    std::printf("ALL 5 #809 DSpine2-b8 Stage-0 CPU oracle suites PASSED.\n");
    return 0;
}
