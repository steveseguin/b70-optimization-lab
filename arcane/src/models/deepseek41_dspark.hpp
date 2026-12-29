#pragma once
// models/deepseek41_dspark.hpp — DSpark block drafter for DeepSeek-V4.1-Flash on six Arc Pro B70 (EP6).
// Wave-17J Track B. Reference: llama.cpp b12588-dsv41 (2026-11-08) src/models/dflash.cpp graph_dsv41 and
// build_dspark_markov_head; device kernels and the GGUF parser are Track A's (deepseek41_dspark_core.hpp,
// xe2_dsv41_mxfp4.hpp, xe2_dsv41_hc.hpp, xe2_dsv41_moe.hpp, dsv41_ep.hpp).
//
// Part of deepseek41_graph.hpp: include ONLY from there (after namespace dsv41_graph_detail, whose ScaleWeights32,
// launch_dsv41_scale_rows_f32, project_dense, project_attn_out_dense and mem_available_mib this file reuses).
//
// Placement. Every rank holds its 22/22/21/21/21/21 slice of the 128 MXFP4 or IQ2_XXS experts of all three stages. Everything
// else (fc, norms, attention, HC, router, shared expert, Markov head, the three FP16 rings, block scratch) lives on
// rank 5 next to the target head, whose output.weight the drafter shares (never copies). Block rows are embedded
// with the target's token_embd on rank 4 and handed to rank 5 through the EP6 communicator.
//
// Two modes (dflash.cpp graph_dsv41):
//   inject_taps  taps = HC means at the input of target blocks 37 / 38 / 39 (on rank 5, [n, 5120] each) ->
//                fc -> RMS(enc.output_norm) -> per stage wkv -> RMS(attn_kv_a_norm) -> RoPE (ratio 0, base 10000,
//                no YaRN) -> FP16 ring slot pos % 128. Only the last 128 rows can survive, so only those are computed.
//   draft_block  rows [anchor, mask 128799 x (k - 1)] at positions pos0 .. pos0 + k - 1 (k = --spec, llama's n_max),
//                single-pass HC (identity pre-mix at stage 0), non-causal attention over the anchor's ring window plus
//                every block key (attend_dspark_block, never writes a ring), MoE top-3 of 128 + shared expert. The
//                final collapse uses the last FFN pre (no hc_head): conf_proj reads it raw, the target output.weight
//                reads RMS(dspark output_norm). Markov head: col = logits + W2 . W1[prev], prev_0 = anchor, draft i
//                from row i (sample_from_anchor), argmax ties to the last index.
//
// Wave-30C (B70_DSV41_DSPARK_TP_HEAD, default on): on the P2P six-card layout with a Q6_K target head, ranks 0..4 also
// hold 21504 rows each of output.weight and markov_w2, and the target head pass, the Markov columns and their argmax run
// on all six cards (deepseek41_dspark_core.hpp, tp_head). Same bits as the rank-5 path, which stays the fallback.
//
// Drafts are proposals only: the target verifies every token, so the drafter can never change the output. Its own
// arithmetic still runs under VerifyScope(row_invariant) so proposals do not depend on how the prompt was chunked.
//
// The release file's RMS / HC epsilons, Sinkhorn iterations (1e-20 / 1e-6 / 20) and SwiGLU limits (10 / 10 for every
// stage) equal the target's; Track A's DsparkHeader does not parse them, so the graph passes the target values and
// kSwigluClamp is fixed at 10.
//
// Host memory (15 GiB host): one 16 MiB pageable stage per loader thread, every copy waited before the stage is
// reused, page cache dropped per chunk and once more per tensor after all six readers finish. No pinned memory.

#include "../../include/runtime/deepseek41_speed_cone.hpp"
#include "deepseek41_verify_width.hpp"
#include "dsv41_plan_config.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace b70::dsv41_dspark {

// Offload-aware draft width (Wave-22V, regimes Wave-23I). With routed experts partly outside VRAM every verified
// draft row costs Tier-1 / Tier-2 expert traffic, so the drafter proposes only surer tokens. vram_frac is the share
// of the routed-expert bytes in Tier 0:
//   [0.99, 1] or NaN or < 0   unchanged (offload off: 0.50 / 0.30, cum_p_min 0, min_nd 1)
//   [0.65, 0.99)  moderate    lossless 0.55 balanced 0.55 cum_p_min 0    min_nd 1   (4x UD-IQ2_XXS, 0.667)
//   [0.50, 0.65)  heavy-mid   lossless 0.55 balanced 0.55 cum_p_min 0.55 min_nd 0   (6x UD-Q3_K_XL, 0.585)
//   [0, 0.50)     tight       lossless 0.75 balanced 0.75 cum_p_min 0    min_nd 0   (4x UD-Q3_K_XL, 0.369)
// From the Wave-23I Phase-0 solo-GPU ABBA (ctx 8192, DSpark Q8_0, 0-ULP lossless) on the three named splits; the
// band edges between them are policy, not measurements. Wave-23J moved the heavy-mid / moderate edge from 0.62 to
// 0.65: the smaller staging banks and the .xeh-aware probation return VRAM to Tier 0, which is expected to lift
// 6x UD-Q3_K_XL to a share of about 0.625 (a planning estimate, not a live measurement); that split stays in the
// heavy-mid band it was measured in. min_nd 0 lets a block propose nothing, so the target runs the anchor alone
// (M = 1) instead of verifying a draft it would likely reject.
// B70_DSV41_OFFLOAD_{LOSSLESS,BALANCED,CUM}_PMIN and B70_DSV41_OFFLOAD_MIN_ND (0..5) replace a band's values. Each
// knob yields independently to its explicit drafter setting: B70_DSV41_DSPARK_PMIN / _LOSSLESS_PMIN keep the
// lossless / balanced cutoffs, B70_DSV41_DSPARK_CUM_PMIN keeps cum_p_min, B70_DSV41_DSPARK_MIN_ND (or
// B70_MTP_MIN_ND) keeps min_nd; a kept knob's offload variable is not read. B70_DSV41_OFFLOAD_AUTO_PMIN=0 turns all
// of it off. The speed cutoff is never changed; cum_p_min and min_nd are drafter-wide, as their DSPARK variables
// are. The target still verifies every proposed token, so only the speed changes, never the output.
inline constexpr int kOffloadMaxMinNd = 5;   // == kBlockSize; checked in DeepSeek41DsparkDrafter

struct OffloadRegime {
    float lossless, balanced, cum_p_min;
    int min_nd;
};

// The band for a vram_frac in [0, 0.99); see resolve_offload_pmin for the rest.
inline OffloadRegime offload_regime(float vram_frac) noexcept {
    if (vram_frac < 0.50f) return {0.75f, 0.75f, 0.0f, 0};
    if (vram_frac < 0.65f) return {0.55f, 0.55f, 0.55f, 0};
    return {0.55f, 0.55f, 0.0f, 1};
}

struct OffloadPMin {
    bool active = false;                       // some knob below is applied
    bool set_cutoffs = false, set_cum_p_min = false, set_min_nd = false;
    float lossless = 0.0f, balanced = 0.0f;    // valid when set_cutoffs
    float cum_p_min = 0.0f;                    // valid when set_cum_p_min
    int min_nd = 1;                            // valid when set_min_nd
};

inline OffloadPMin resolve_offload_pmin(float vram_frac, bool auto_on, bool user_cutoffs,
                                        const char* lossless_env = nullptr, const char* balanced_env = nullptr,
                                        const char* cum_env = nullptr, const char* min_nd_env = nullptr,
                                        bool user_cum_p_min = false, bool user_min_nd = false) {
    OffloadPMin r;
    // NaN, negative (not a share) or a full Tier 0: unchanged, and no offload variable is read.
    if (!auto_on || !(vram_frac >= 0.0f && vram_frac < 0.99f)) return r;
    const auto set = [](const char* s) { return (s && *s) ? s : nullptr; };   // empty = unset
    const OffloadRegime band = offload_regime(vram_frac);
    if (!user_cutoffs) {
        r.lossless = dsv41_verify_width::parse_confidence_cutoff(
            set(lossless_env), band.lossless, "DeepSeek41: B70_DSV41_OFFLOAD_LOSSLESS_PMIN must be in [0, 1]");
        r.balanced = dsv41_verify_width::parse_confidence_cutoff(
            set(balanced_env), band.balanced, "DeepSeek41: B70_DSV41_OFFLOAD_BALANCED_PMIN must be in [0, 1]");
        r.set_cutoffs = true;
    }
    if (!user_cum_p_min) {
        r.cum_p_min = dsv41_verify_width::parse_cum_p_min(
            set(cum_env), band.cum_p_min, "DeepSeek41: B70_DSV41_OFFLOAD_CUM_PMIN must be in [0, 1]");
        r.set_cum_p_min = true;
    }
    if (!user_min_nd) {
        r.min_nd = dsv41_verify_width::parse_min_nd(
            set(min_nd_env), band.min_nd, kOffloadMaxMinNd,
            "DeepSeek41: B70_DSV41_OFFLOAD_MIN_ND must be an integer in [0, 5]");
        r.set_min_nd = true;
    }
    r.active = r.set_cutoffs || r.set_cum_p_min || r.set_min_nd;
    return r;
}

// Host-only accounting, shared by the drafter and its standalone CPU tests.
// Cutoffs are resolved once at attach. Even equal cutoffs have distinct mode buckets.
template<int MaxDepth>
class ConfidenceStats {
public:
    struct Counts {
        uint64_t draft_calls = 0, observations = 0, proposed = 0, verified = 0, accepted = 0;
        std::array<double, MaxDepth> conf_sum{};
        std::array<uint64_t, MaxDepth> samples{}, verified_by_pos{}, accepted_by_pos{};
        // Widths include zero (empty draft or accepted prefix) and the full block.
        std::array<uint64_t, MaxDepth + 1> hist{}, verified_hist{}, acc_hist{};
    };

    ConfidenceStats(int depth, bool enabled,
                    const char* p_min = std::getenv("B70_DSV41_DSPARK_PMIN"),
                    const char* lossless_p_min = std::getenv("B70_DSV41_DSPARK_LOSSLESS_PMIN"),
                    const char* speed_p_min = std::getenv("B70_DSV41_DSPARK_SPEED_PMIN"))
        : depth_(depth), enabled_(enabled),
          user_cutoffs_((p_min && *p_min) || lossless_p_min != nullptr),
          balanced_cutoff_(dsv41_verify_width::resolve_p_min_for_mode(true, p_min, lossless_p_min)),
          lossless_cutoff_(dsv41_verify_width::resolve_p_min_for_mode(false, p_min, lossless_p_min)),
          speed_cutoff_(
              (speed_p_min && *speed_p_min)
                  ? dsv41_verify_width::parse_confidence_cutoff(
                        speed_p_min, dsv41_speed_cone::kDsparkPMinSpeed,
                        "DeepSeek41: B70_DSV41_DSPARK_SPEED_PMIN must be in [0, 1]")
                  : ((p_min && *p_min) ? dsv41_verify_width::resolve_p_min_for_mode(true, p_min, lossless_p_min)
                                       : dsv41_speed_cone::kDsparkPMinSpeed)) {
        if (depth < 1 || depth > MaxDepth) throw std::invalid_argument("DSpark: invalid confidence depth");
    }

    // The graph calls this only on attach or after a successful layout transition.
    void set_quality_mode(int mode) noexcept { mode_ = (mode == 2) ? 2 : (mode == 1 ? 1 : 0); }
    // Wave-22V: B70_DSV41_DSPARK_PMIN or B70_DSV41_DSPARK_LOSSLESS_PMIN was set (offload-aware cutoffs stay off).
    bool user_cutoffs() const noexcept { return user_cutoffs_; }
    // Wave-22V: replaces the lossless and balanced cutoffs at attach (offload-aware); the speed cutoff is kept.
    void set_base_cutoffs(float lossless, float balanced) noexcept {
        lossless_cutoff_ = lossless;
        balanced_cutoff_ = balanced;
    }
    void set_balanced_mode(bool balanced) noexcept { set_quality_mode(balanced ? 1 : 0); }
    bool enabled() const noexcept { return enabled_; }
    float cutoff_for_mode(int mode) const noexcept {
        return mode == 2 ? speed_cutoff_ : (mode == 1 ? balanced_cutoff_ : lossless_cutoff_);
    }
    float cutoff(bool balanced) const noexcept { return cutoff_for_mode(balanced ? 1 : 0); }
    float effective_p_min() const noexcept { return cutoff_for_mode(mode_); }
    const Counts& lifetime() const noexcept { return lifetime_; }
    const Counts& mode_counts(int m) const noexcept { return modes_[size_t(std::clamp(m, 0, 2))]; }
    const Counts& mode(bool balanced) const noexcept { return modes_[balanced ? 1 : 0]; }

    // Sample the full pre-cutoff tail. Rejected blocks count as width zero with no samples.
    void observe_draft(int proposed, int sampled, const float* scores) noexcept {
        if (!enabled_ || proposed < 0 || proposed > sampled || sampled > depth_ || (sampled && !scores)) return;
        // Keep lifetime floating-point sums in their original order across mode changes.
        for (Counts* c : {&lifetime_, &modes_[size_t(mode_)]}) {
            ++c->draft_calls;
            c->proposed += uint64_t(proposed);
            ++c->hist[size_t(proposed)];
            for (int i = 0; i < sampled; ++i) {
                c->conf_sum[size_t(i)] += scores[i];
                ++c->samples[size_t(i)];
            }
        }
    }

    // A skipped verify has no observation. A JSON cap can leave just the anchor (0, 0).
    void observe_accepted(int verified, int accepted) noexcept {
        if (!enabled_ || verified < 0 || verified > depth_ || accepted < 0 || accepted > verified) return;
        for (Counts* c : {&lifetime_, &modes_[size_t(mode_)]}) {
            ++c->observations;
            c->verified += uint64_t(verified);
            c->accepted += uint64_t(accepted);
            ++c->verified_hist[size_t(verified)];
            ++c->acc_hist[size_t(accepted)];
            for (int i = 0; i < verified; ++i) {
                ++c->verified_by_pos[size_t(i)];
                if (i < accepted) ++c->accepted_by_pos[size_t(i)];
            }
        }
    }

    void print(std::FILE* out = stderr) const noexcept {
        if (!enabled_ || !lifetime_.draft_calls) return;
        // Preserve the original record byte-for-byte for existing receipt parsers.
        std::fprintf(out, "[DeepSeek41] DSpark conf_stats: drafts=%llu", ull(lifetime_.draft_calls));
        print_details(out, lifetime_, false);
        static constexpr const char* kModeNames[3] = {"lossless", "balanced", "speed"};
        for (int m : {0, 1, 2}) {
            const Counts& c = mode_counts(m);
            if (!c.draft_calls && !c.observations) continue;
            char value[32]{};
            std::to_chars(value, value + sizeof(value) - 1, cutoff_for_mode(m));
            std::fprintf(out, "[DeepSeek41] DSpark conf_stats_mode: mode=%s cutoff=%s draft_calls=%llu"
                         " proposed=%llu verified=%llu accepted=%llu", kModeNames[m],
                         value, ull(c.draft_calls), ull(c.proposed), ull(c.verified), ull(c.accepted));
            print_details(out, c, true);
        }
    }

private:
    static unsigned long long ull(uint64_t n) noexcept { return static_cast<unsigned long long>(n); }

    void print_details(std::FILE* out, const Counts& c, bool per_mode) const noexcept {
        std::fprintf(out, " observations=%llu mean_conf=", ull(c.observations));
        for (int i = 0; i < depth_; ++i) {
            if (i) std::fputc(',', out);
            const auto count = c.samples[size_t(i)];
            if (count) std::fprintf(out, "%.4f", c.conf_sum[size_t(i)] / double(count));
            else std::fputc('-', out);
        }
        const auto print_counts = [out](const char* name, const auto& counts, int size) {
            std::fprintf(out, " %s=", name);
            for (int i = 0; i < size; ++i)
                std::fprintf(out, "%s%llu", i ? "," : "", ull(counts[size_t(i)]));
        };
        print_counts("samples", c.samples, depth_);
        print_counts(per_mode ? "verified_by_pos" : "verified", c.verified_by_pos, depth_);
        print_counts(per_mode ? "accepted_by_pos" : "accepted", c.accepted_by_pos, depth_);
        print_counts("proposed_hist", c.hist, depth_ + 1);
        if (per_mode) print_counts("verified_hist", c.verified_hist, depth_ + 1);
        print_counts("accepted_hist", c.acc_hist, depth_ + 1);
        std::fputc('\n', out);
    }

    const int depth_;
    const bool enabled_;
    const bool user_cutoffs_;
    float balanced_cutoff_, lossless_cutoff_;
    const float speed_cutoff_;
    int mode_ = 0;
    Counts lifetime_{};
    std::array<Counts, 3> modes_{};
};

} // namespace b70::dsv41_dspark

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_DSV41_DSPARK_FROM_GRAPH
#error "deepseek41_dspark.hpp is part of deepseek41_graph.hpp; include that header instead"
#endif

#include "deepseek41_dspark_core.hpp"
#include "deepseek41_moe_hits.hpp"
#include "iquant_lut_cache.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <memory>
#include <unordered_set>

namespace b70 {

class DeepSeek41DsparkDrafter {
public:
    using Header = dsv41_dspark::DsparkHeader;
    using DTensor = dsv41_dspark::DsparkTensorInfo;   // not b70::TensorInfo

    static constexpr int kRanks = dsv41_graph_detail::kRanks;   // the measured EP6 layout
    static constexpr int kMaxRanks = dsv41_ep::kMaxEpRanks;      // Wave-22U: 1..8 cards
    static constexpr int kOwner = dsv41_ep::kHeadOwnerRank;      // EP6 owner; owner_rank_ at run time
    static constexpr int kEmbdRank = dsv41_ep::kEmbdOwnerRank;   // EP6 lookup rank; embd_rank_ at run time
    static constexpr int kStages = dsv41_dspark::kStages;
    static constexpr int kBlockMax = dsv41_dspark::kBlockSize;
    using ConfidenceStats = dsv41_dspark::ConfidenceStats<kBlockMax>;
    static constexpr int kTopK = dsv41_dspark::kExpertsUsed;
    static constexpr int kInjectMax = dsv41_dspark::kSwa;
    static constexpr float kSwigluClamp = 10.0f;
    static constexpr size_t kStageBytes = size_t{16} << 20;
    static constexpr int kTpVocab = 129280, kTpEmbd = 5120;   // the only head the Wave-30C split is measured for
    static_assert(dsv41_dspark::kTpHeadOwnerBase + dsv41_dspark::kTpHeadOwnerVocab == kTpVocab &&
                  dsv41_dspark::kTpHeadPeers == kOwner && dsv41_dspark::kTpHeadPeers + 1 == kRanks);

    // Geometry shared with the target graph and the EP6 communicator.
    static_assert(dsv41_dspark::kHidden == dsv41_graph_detail::kEmbd && dsv41_dspark::kFfn == dsv41_graph_detail::kFf);
    static_assert(dsv41_dspark::kVocab == dsv41_graph_detail::kVocab && dsv41_dspark::kSwa == dsv41_graph_detail::kSwa);
    static_assert(dsv41_dspark::kHeads == dsv41_graph_detail::kHeads &&
                  dsv41_dspark::kHeadDim == dsv41_graph_detail::kHeadDim &&
                  dsv41_dspark::kQLora == dsv41_graph_detail::kQLora && dsv41_dspark::kQDim == dsv41_graph_detail::kQDim);
    static_assert(dsv41_dspark::kOGroups == dsv41_graph_detail::kOGroups &&
                  dsv41_dspark::kOLora == dsv41_graph_detail::kOLora &&
                  dsv41_dspark::kOGroupIn == dsv41_graph_detail::kOGroupIn &&
                  dsv41_dspark::kOCat == dsv41_graph_detail::kOCat);
    static_assert(dsv41_dspark::kExperts == dsv41_ep::kDsparkTotalExperts && kTopK == dsv41_ep::kDsparkTopK);
    static_assert(dsv41_dspark::kRankExperts == dsv41_ep::kDsparkRankExperts);
    static_assert(dsv41_dspark::kTargetLayers[0] == 37 && dsv41_dspark::kTargetLayers[1] == 38 &&
                  dsv41_dspark::kTargetLayers[2] == 39);
    static_assert(dsv41_ep::block_owner(37) == kOwner && dsv41_ep::block_owner(39) == kOwner,
                  "the target taps must be produced on the drafter's card");
    static_assert(kMaxRanks >= kRanks && dsv41_dspark::kMaxRanks == kMaxRanks);
    static_assert(dsv41_dspark::kOffloadMaxMinNd == kBlockMax, "B70_DSV41_OFFLOAD_MIN_ND range is the block size");
    static_assert(GGML_F32 == dsv41_dspark::kGgmlF32 && GGML_Q8_0 == dsv41_dspark::kGgmlQ8_0 &&
                  GGML_Q6_K == dsv41_dspark::kGgmlQ6_K && GGML_IQ2_XXS == dsv41_dspark::kGgmlIQ2_XXS &&
                  GGML_BF16 == dsv41_dspark::kGgmlBF16);
    static_assert(kBlockMax * kTopK <= kDsv41HitPackMax);
    static_assert(kBlockMax < 8, "InlineTokens8 carries the whole block");
    static_assert(kBlockMax * kTopK <= 32, "ScaleWeights32 carries every routed hit of one rank");

    struct Stats {
        uint64_t drafts = 0, proposed = 0, rejected_nonfinite = 0, inject_calls = 0, inject_rows = 0, hits = 0;
        double draft_s = 0.0, inject_s = 0.0;
    };

    // Parse the header and check every tensor the drafter places (name, type, shape: all 78) before any target
    // weight is read. Throws on any mismatch.
    static Header validate_file(const std::string& path) {
        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(path, ec))
            throw std::invalid_argument("DSpark: draft file is not a regular file: " + path);
        Header h = Header::parse(std::filesystem::path(path));
        std::unordered_set<std::string> used;
        const auto weights = dsv41_dspark::build_dspark_plan(h);
        for (int r = 0; r < kRanks; ++r) {
            Arena a;
            a.used = &used;
            Layout lay;
            plan(r, h, weights, RankRoles{}, a, lay, kInjectMax);
        }
        for (const DTensor& t : h.tensors)
            if (!used.count(t.name)) throw std::invalid_argument("DSpark: unexpected tensor " + t.name + " in " + path);
        return h;
    }

    // Device bytes rank `rank` allocates (weights + scratch), counted by the same planner that allocates them,
    // plus slack for allocator granularity.
    static size_t estimate_vram_bytes(int rank, const Header& h, int max_inject_rows = kInjectMax) {
        if (rank < 0 || rank >= kRanks) throw std::out_of_range("DSpark: rank outside [0, 6)");
        return estimate_vram_bytes(rank, h, dsv41_ep::Dsv41PlacementPlan::make_ep6_compat(), false, max_inject_rows);
    }

    // Wave-22U: the same count for any 1..8-rank placement. embed_host keeps the target's token_embd in host
    // RAM: the owner then holds a [kBlockMax, row] stage of raw rows instead of receiving a handoff.
    // tp_head: with the Wave-30C head shards (tp_head_plannable() and the caller's own conditions hold).
    static size_t estimate_vram_bytes(int rank, const Header& h, const dsv41_ep::Dsv41PlacementPlan& ep_plan,
                                      bool embed_host = false, int max_inject_rows = kInjectMax, bool tp_head = false) {
        if (rank < 0 || rank >= ep_plan.n_ranks) throw std::out_of_range("DSpark: rank outside the placement plan");
        if (max_inject_rows < 1 || max_inject_rows > kInjectMax)
            throw std::invalid_argument("DSpark: injected rows must be 1..128");
        Arena a;
        Layout lay;
        plan(rank, h, dsv41_dspark::build_dspark_plan(h, ep_plan), roles_for(ep_plan, embed_host, tp_head), a, lay,
             kInjectMax);
        // The raw IQ path shares a per-context LUT with the target. Budget even a cold cache.
        return a.bytes + (h.count_iq2_xxs ? sizeof(iquant_detail::DeviceLut) : 0) + (size_t{4} << 20);
    }

    // Wave-30C: may the head run on six cards? B70_DSV41_DSPARK_TP_HEAD=0 turns it off. The caller adds that no rank
    // offloads experts; the constructor also needs every P2P edge.
    static bool tp_head_plannable(const dsv41_ep::Dsv41PlacementPlan& ep_plan, bool embed_host, const DevWeight& head) {
        const char* s = std::getenv("B70_DSV41_DSPARK_TP_HEAD");
        return !(s && std::strcmp(s, "0") == 0) && ep_plan.n_ranks == kRanks && ep_plan.matches_ep6() && !embed_host &&
               head.type == GGML_Q6_K && head.N == kTpVocab && head.K == kTpEmbd &&
               head.row_bytes == ggml_row_bytes(GGML_Q6_K, kTpEmbd) &&
               b70::env_flag("B70_DSV41_DSPARK_FAST_MARKOV", true);
    }

    // block_rows = k (1..5): the drafter runs k block rows and proposes at most k tokens per step.
    DeepSeek41DsparkDrafter(std::vector<DeviceContext>& devs, dsv41_ep::Dsv41Ep6Comm& comm, const Header& header,
                            int block_rows, const DevWeight& tok_embd, const DevWeight& output_w, float rms_eps,
                            float hc_eps, int hc_iters, bool row_invariant)
        : DeepSeek41DsparkDrafter(devs, &comm, nullptr, dsv41_ep::Dsv41PlacementPlan::make_ep6_compat(), header,
                                  block_rows, tok_embd, output_w, rms_eps, hc_eps, hc_iters, row_invariant) {}

    // Wave-22U: any 1..8-rank placement. comm6 (non-null) drives the measured six-card layout unchanged;
    // otherwise commn carries the routed experts and the embedding handoff. The drafter runs on
    // ep_plan.lm_head_owner, which must own target blocks 37..39 (the taps). tok_embd_host != nullptr is
    // --embed-host: tok_embd.ptr is null and the owner reads raw rows from the GGUF file instead.
    DeepSeek41DsparkDrafter(std::vector<DeviceContext>& devs, dsv41_ep::Dsv41Ep6Comm* comm6,
                            dsv41_ep::Dsv41EpComm* commn, const dsv41_ep::Dsv41PlacementPlan& ep_plan,
                            const Header& header, int block_rows, const DevWeight& tok_embd,
                            const DevWeight& output_w, float rms_eps, float hc_eps, int hc_iters,
                            bool row_invariant, const b70::TensorInfo* tok_embd_host = nullptr, bool tp_head = false)
        : devs_(devs), comm6_(comm6), commn_(commn), ep_plan_(ep_plan), header_(header), B_(block_rows),
          tok_embd_(tok_embd), output_w_(output_w), rms_eps_(rms_eps), hc_eps_(hc_eps), hc_iters_(hc_iters),
          row_invariant_(row_invariant), w_scale_(float(header.expert_weights_scale)) {
        using namespace dsv41_graph_detail;
        std::string err;
        if (!ep_plan_.validate(&err)) throw std::invalid_argument("DSpark: invalid placement plan: " + err);
        n_ranks_ = ep_plan_.n_ranks;
        embed_host_ = tok_embd_host != nullptr;
        roles_ = roles_for(ep_plan_, embed_host_, tp_head && comm6_ && tp_head_plannable(ep_plan_, embed_host_, output_w_));
        owner_rank_ = roles_.owner;
        embd_rank_ = roles_.embd;
        if (devs_.size() != size_t(n_ranks_))
            throw std::invalid_argument("DSpark: needs one target card per placement rank");
        if (comm6_ ? (commn_ || !ep_plan_.matches_ep6() || embed_host_) : !commn_)
            throw std::invalid_argument("DSpark: EP6 communicator only for the six-card layout, EP-N otherwise");
        if (commn_ && commn_->n_ranks() != n_ranks_)
            throw std::invalid_argument("DSpark: communicator rank count differs from the placement plan");
        for (int il : dsv41_dspark::kTargetLayers)
            if (ep_plan_.block_owner_of(il) != owner_rank_)
                throw std::invalid_argument("DSpark: the target taps must be produced on the drafter's card");
        if (B_ < 1 || B_ > kBlockMax) throw std::invalid_argument("DSpark: block rows (--spec) must be 1..5");
        if ((!tok_embd_.ptr && !embed_host_) || tok_embd_.K != kEmbd || !output_w_.ptr || output_w_.K != kEmbd ||
            output_w_.N != kVocab)
            throw std::invalid_argument("DSpark: target token_embd / output.weight not loaded");
        if (embed_host_) {
            tok_embd_host_ = *tok_embd_host;
            embd_row_bytes_ = ggml_row_bytes(tok_embd_.type, kEmbd);
            if (!tok_embd_host_.file_ptr || !tok_embd_host_.host_ptr || tok_embd_host_.type != tok_embd_.type ||
                tok_embd_host_.ne[0] != uint64_t(kEmbd) || tok_embd_host_.ne[1] < uint64_t(kVocab) ||
                embd_row_bytes_ > size_t(kEmbd) * sizeof(float) ||
                tok_embd_host_.nbytes != embd_row_bytes_ * size_t(tok_embd_host_.ne[1]))
                throw std::invalid_argument("DSpark: invalid host token_embd for --embed-host");
        }
        if (!(rms_eps_ > 0.0f) || !(hc_eps_ > 0.0f) || hc_iters_ < 1 || !(w_scale_ > 0.0f))
            throw std::invalid_argument("DSpark: invalid RMS / HC epsilon, Sinkhorn iterations or weight scale");
        min_nd_ = read_min_nd();
        user_min_nd_ = dsv41_verify_width::min_nd_user_set(std::getenv("B70_DSV41_DSPARK_MIN_ND"),
                                                           std::getenv("B70_MTP_MIN_ND"));
        tail_from_ = dsv41_verify_width::parse_tail_from(std::getenv("B70_DSV41_DSPARK_TAIL_FROM"), B_);
        tail_p_min_ = dsv41_verify_width::parse_tail_p_min(std::getenv("B70_DSV41_DSPARK_TAIL_PMIN"));
        const char* cum_env = std::getenv("B70_DSV41_DSPARK_CUM_PMIN");
        cum_p_min_ = dsv41_verify_width::parse_cum_p_min(cum_env);
        user_cum_p_min_ = cum_env != nullptr;   // an empty value was rejected just above
        test_reject_every_ = read_test_reject_every();
        const double t0 = now_s();
        try {
            const auto weights = comm6_ ? dsv41_dspark::build_dspark_plan(header_)
                                        : dsv41_dspark::build_dspark_plan(header_, ep_plan_);
            std::array<std::vector<Upload>, kMaxRanks> jobs;
            for (int r = 0; r < n_ranks_; ++r) {
                Arena a;
                a.q = &devs_[size_t(r)].q;
                a.owned = &owned_[size_t(r)];
                a.jobs = &jobs[size_t(r)];
                plan(r, header_, weights, roles_, a, L_, kInjectMax);
                bytes_[size_t(r)] = a.bytes;
            }
            // Resolve the LUT before any rank can be waiting for a peer in the GPU route.
            if (header_.count_iq2_xxs)
                for (auto& dev : devs_)
                    if (!iquant_detail::device_lut(dev.q)) throw std::bad_alloc();
            load(jobs);
            if (roles_.tp_head) connect_tp_head();
            if (embed_host_) stage_mask_rows();
            auto& q = devs_[size_t(owner_rank_)].q;
            reset(q);
            q.wait_and_throw();
            host_packet_.resize(dsv41_ep::ep6_router_packet_bytes(size_t(kBlockMax) * kTopK));
            if (b70::env_flag("B70_DSV41_PINNED_READBACK", true)) {
                packet_pinned_ = sycl::malloc_host<std::byte>(host_packet_.size(), q);
                if (!packet_pinned_) throw std::bad_alloc();
            }
        } catch (...) {
            free();
            throw;
        }
        live_ = true;
        size_t peers = 0;
        for (int r = 0; r < n_ranks_; ++r) peers = r == owner_rank_ ? peers : std::max(peers, bytes_[size_t(r)]);
        char conf_options[96]{};
        if (tail_p_min_ > 0.0f || conf_stats_enabled())
            std::snprintf(conf_options, sizeof(conf_options), " tail_from=%d tail_p_min=%.6g conf_stats=%d",
                          tail_from_, double(tail_p_min_), int(conf_stats_enabled()));
        if (cum_p_min_ > 0.0f) {
            const auto used = std::strlen(conf_options);
            std::snprintf(conf_options + used, sizeof(conf_options) - used, " cum_p_min=%.6g", double(cum_p_min_));
        }
        // The engine can apply the requested mode after graph construction.
        std::fprintf(stderr, "[DeepSeek41] DSpark %s: k=%d p_min_balanced=%.3f p_min_lossless=%.3f p_min_speed=%.3f min_nd=%d%s | "
                     "rank %d %.3f GiB, other ranks <= %.3f GiB | %.1f s | MemAvailable %lld MiB\n",
                     header_.path.filename().string().c_str(), B_, double(confidence_.cutoff(true)),
                     double(confidence_.cutoff(false)), double(confidence_.cutoff_for_mode(2)),
                     min_nd_, conf_options, owner_rank_, double(bytes_[size_t(owner_rank_)]) / double(1ull << 30),
                     double(peers) / double(1ull << 30), now_s() - t0, mem_available_mib());
    }

    ~DeepSeek41DsparkDrafter() {
        confidence_.print();
        print_prof();
        free();
    }
    DeepSeek41DsparkDrafter(const DeepSeek41DsparkDrafter&) = delete;
    DeepSeek41DsparkDrafter& operator=(const DeepSeek41DsparkDrafter&) = delete;

    // Releases every drafter allocation (idempotent). Call while the DeviceContexts and the communicator are alive.
    void free() noexcept {
        live_ = false;
        tp_head_live_ = false;
        tp_link_.reset();   // drains all six queues before it unmaps and frees the exported regions
        release_q8p_shadow();
        for (int r = 0; r < kMaxRanks && size_t(r) < devs_.size(); ++r) {
            auto& owned = owned_[size_t(r)];
            const bool owns_packet = r == owner_rank_ && packet_pinned_;
            if (owned.empty() && !owns_packet) continue;
            auto& q = devs_[size_t(r)].q;
            try { q.wait(); } catch (...) {}
            if (owns_packet) {
                try { sycl::free(packet_pinned_, q); } catch (...) {}
                packet_pinned_ = nullptr;
            }
            for (void* p : owned) {
                try { sycl::free(p, q); } catch (...) {}
            }
            owned.clear();
        }
        L_ = {};
        bytes_ = {};
    }

    size_t vram_bytes() const noexcept {
        // The graph adds this to DeviceContext::total_vram_bytes. The optional
        // shadow is in that counter, while these allocations match estimate_vram_bytes().
        size_t b = 0;
        for (size_t v : bytes_) b += v;
        return b;
    }
    int block_rows() const noexcept { return B_; }
    void set_quality_mode(int mode) noexcept { confidence_.set_quality_mode(mode); }
    // Wave-22V: vram_frac is the share of the target's routed-expert bytes kept in VRAM (Tier 0; 1 = no offload).
    // Wave-23I: also sets cum_p_min and min_nd per offload band. See dsv41_dspark::resolve_offload_pmin. Call at
    // attach, before the first draft. Returns whether any knob changed hands to the offload policy.
    bool set_offload_vram_fraction(float vram_frac) {
        const auto r = dsv41_dspark::resolve_offload_pmin(
            vram_frac, b70::env_flag("B70_DSV41_OFFLOAD_AUTO_PMIN", true), confidence_.user_cutoffs(),
            std::getenv("B70_DSV41_OFFLOAD_LOSSLESS_PMIN"), std::getenv("B70_DSV41_OFFLOAD_BALANCED_PMIN"),
            std::getenv("B70_DSV41_OFFLOAD_CUM_PMIN"), std::getenv("B70_DSV41_OFFLOAD_MIN_ND"), user_cum_p_min_,
            user_min_nd_);
        if (!r.active) return false;
        if (r.set_cutoffs) confidence_.set_base_cutoffs(r.lossless, r.balanced);
        if (r.set_cum_p_min) cum_p_min_ = r.cum_p_min;
        if (r.set_min_nd) min_nd_ = r.min_nd;
        std::fprintf(stderr, "[DeepSeek41] DSpark offload-aware p_min: Tier-0 share %.3f -> lossless %.9g balanced %.9g "
                     "cum_p_min %.9g min_nd %d%s%s%s (B70_DSV41_OFFLOAD_AUTO_PMIN=0 disables)\n", double(vram_frac),
                     double(confidence_.cutoff(false)), double(confidence_.cutoff(true)), double(cum_p_min_), min_nd_,
                     r.set_cutoffs ? "" : " [user p_min]", r.set_cum_p_min ? "" : " [user cum_p_min]",
                     r.set_min_nd ? "" : " [user min_nd]");
        return true;
    }
    void set_balanced_mode(bool balanced) noexcept { confidence_.set_balanced_mode(balanced); }
    float effective_p_min() const noexcept { return confidence_.effective_p_min(); }
    float p_min() const noexcept { return effective_p_min(); }
    int tail_from() const noexcept { return tail_from_; }
    float tail_p_min() const noexcept { return tail_p_min_; }
    bool conf_stats_enabled() const noexcept { return confidence_.enabled(); }
    const ConfidenceStats& confidence_stats() const noexcept { return confidence_; }
    const Stats& stats() const noexcept { return stats_; }

    // The verifier can shorten the draft again (verify cap, JSON plan). Only
    // count widths reported by the target, excluding the anchor and bonus token.
    void observe_accepted(int nd_verified, int accepted) noexcept {
        confidence_.observe_accepted(nd_verified, accepted);
    }

    bool dense_xmx() const noexcept { return dense_xmx_; }
    bool fast_dense_enabled() const noexcept { return fast_dense_; }
    bool q8p_shadow_active() const noexcept { return q8p_shadow_buf_ != nullptr; }
    bool fast_markov_enabled() const noexcept { return fast_markov_; }
    // Wave-30C: shards reserved (sizes estimate_vram_bytes), and the six-card path actually in use.
    bool tp_head_planned() const noexcept { return roles_.tp_head; }
    bool tp_head_enabled() const noexcept { return tp_head_live_; }
    // Wave-30D DICE (B70_DSV41_DDTREE_DICE): draft_tree also ranks deeper siblings and the first siblings' next tokens.
    // It needs the six-card head; while that is off, draft_tree is Wave-22D's.
    void set_dice(bool on, float min_gain) noexcept {
        dice_ = on;
        dice_min_gain_ = min_gain;
    }
    // Bytes on the drafter's card outside DeviceContext::alloc_dev, this drafter's own included. The graph refreshes
    // it before set_dense_xmx, so the optional Q8P shadow respects the VRAM cap.
    void set_untracked_vram(size_t bytes) noexcept { graph_untracked_vram_ = bytes; }
    bool dice_enabled() const noexcept { return dice_ && tp_head_live_; }
    void set_dense_xmx(bool packed, const DevWeight& head_w) noexcept {
        dense_xmx_ = packed;
        output_w_ = head_w;
        if (!packed) {
            release_q8p_shadow();
            return;
        }
#ifndef B70_XE_LPG
        if (live_ && q8p_enabled_ && !q8p_shadow_buf_ && header_.count_bf16 > dsv41_dspark::kCountBF16) {
            // The graph has already converted the target in place. Failure to
            // create an optional drafter shadow must leave that switch intact.
            try {
                build_q8p_shadow();
            } catch (const std::exception& e) {
                release_q8p_shadow();
                std::fprintf(stderr, "[DeepSeek41] DSpark Q8P SKIPPED: %s, using BF16\n", e.what());
            } catch (...) {
                release_q8p_shadow();
                std::fprintf(stderr, "[DeepSeek41] DSpark Q8P SKIPPED: unknown error, using BF16\n");
            }
        }
        warm_tp_head();
#endif
    }

    // Q8_0 becomes planar, Q6_K keeps its type tag but switches to/from XMX tiles.
    // Visit each wo_a group independently in both directions. BF16 originals stay intact.
    template <class Visit>
    void for_each_dense_unit(Visit&& visit) {
        visit_projections(L_.fc, L_.stage, [&](DevWeight& w, int groups) {
            if (w.type != GGML_Q8_0 && w.type != GGML_Q8_0_P && w.type != GGML_Q6_K) return;
            const int rows = w.N / groups;
            for (int g = 0; g < groups; ++g)
                visit(w, w.ptr + size_t(g) * rows * w.row_bytes, rows, g + 1 == groups);
        });
    }

    // Rank r's Wave-30C slice of the target head. It has to follow every repack of the drafter's head, so it is visited
    // whenever it exists, also after the six-card path was switched off.
    template <class Visit>
    void for_each_tp_head_unit(int r, Visit&& visit) {
        DevWeight& w = L_.rank[size_t(r)].tp_head_w;
        if (roles_.tp_head && tp_head_copied_ && w.ptr) visit(w, w.ptr, w.N, true);
    }

    // Stage s's injected-KV ring ([128, 512] FP16 on rank 5, slot = pos % 128), for the target's host prefix cache.
    // nullptr outside [0, kStages) or after free().
    sycl::half* stage_ring(int s) const noexcept {
        return (s >= 0 && s < kStages) ? L_.stage[size_t(s)].ring : nullptr;
    }

    // A new sequence zeros the three rings. Lifetime and per-mode statistics span sequences.
    void reset(sycl::queue& q5) {
        for (const Stage& st : L_.stage)
            if (st.ring) q5.memset(st.ring, 0, size_t(dsv41_dspark::kSwa) * dsv41_dspark::kHeadDim * sizeof(sycl::half));
    }

    // Taps t0 / t1 / t2: [n, 5120] FP32 on rank 5 for positions pos0 .. pos0 + n - 1. Enqueued on rank 5's queue;
    // the caller waits. Rows before the last 128 cannot survive in a 128-slot ring and are skipped.
    void inject_taps(const float* t0, const float* t1, const float* t2, int pos0, int n) {
        using namespace dsv41_graph_detail;
        if (!live_) throw std::logic_error("DSpark: drafter released");
        if (n <= 0) return;
        if (!t0 || !t1 || !t2 || pos0 < 0) throw std::invalid_argument("DSpark: invalid injection");
        if (n > kInjectMax) {
            const size_t skip = size_t(n - kInjectMax) * kEmbd;
            t0 += skip;
            t1 += skip;
            t2 += skip;
            pos0 += n - kInjectMax;
            n = kInjectMax;
        }
        const double t = now_s();
        prof_begin();
        VerifyScope scope(row_invariant_);
        auto& q = devs_[size_t(owner_rank_)].q;
        dsv41_dspark::launch_concat_target_taps(q, t0, t1, t2, L_.taps_cat, n, kEmbd);
        if (n == 8 && !verify_mode_on())
            project_dense(q, q8p_shadow_buf_ ? L_.q8p_fc : L_.fc, L_.taps_cat, L_.inp_g_raw, n, dense_xmx_);
        else
            project_dspark(q, q8p_shadow_buf_ ? L_.q8p_fc : L_.fc, L_.taps_cat, L_.inp_g_raw, n);
        dsv41_attn::rms_norm_f32(q, L_.inp_g_raw, L_.enc_norm, L_.inp_g, n, kEmbd, rms_eps_);
        for (const Stage& st : active_stages()) {
            project_dspark(q, st.wkv, L_.inp_g, L_.inj_kv_raw, n);
            dsv41_attn::rms_norm_f32(q, L_.inj_kv_raw, st.kv_norm, L_.inj_kv, n, kHeadDim, rms_eps_);
            dsv41_attn::rope_last64_inplace_f32(q, L_.inj_kv, pos0, nullptr, n, 1, kHeadDim, 0, true);
            dsv41_dspark::write_dspark_injected_kv(q, st.ring, L_.inj_kv, pos0, n);
        }
        prof_lap(kProfEmbedTap);
        ++stats_.inject_calls;
        stats_.inject_rows += uint64_t(n);
        stats_.inject_s += now_s() - t;
    }

    // Up to nd (1..k) proposals for the tokens after `anchor`, the target's next input at position pos0. Waits for
    // its readback; never writes a ring. After min_nd_ proposals, stop at the first row that fails
    // the base, tail or cumulative confidence cutoff. Returns 0..nd: with min_nd_ 0 (Wave-23I offload bands) a weak
    // row 0 gives an empty draft and the graph verifies the anchor alone (spec_empty), as for a rejected block.
    // want_alt (Wave-22D DDTree): also reduce the second-best token of Markov rows 0..1 on the card
    // (ArgmaxExcluding*) into host_tc_.alt, optionally with its full-row softmax probability.
    // want_dice (Wave-30D, with want_alt): fill host_tc_'s dice fields and conf instead; last_dice_ says whether that
    // happened. When a card times out, the block is redone on rank 5 with the plain siblings.
    int draft_block(int32_t anchor, int nd, int pos0, int32_t* out, bool want_alt = false,
                    bool want_alt_prob = false, bool want_dice = false) {
        using namespace dsv41_graph_detail;
        if (!live_) throw std::logic_error("DSpark: drafter released");
        if (!out || nd < 1 || nd > B_ || anchor < 0 || anchor >= kVocab || pos0 < 0)
            throw std::invalid_argument("DSpark: invalid draft request");
        const double t0 = now_s();
        prof_begin();
        VerifyScope scope(row_invariant_);
        auto& q = devs_[size_t(owner_rank_)].q;
        embed_block(anchor);
        prof_lap(kProfEmbedTap);
        for (int s = 0; s < kStages; ++s) run_stage(s, pos0);
        // The peers read the head input from the owner's exported region.
        float* const head_in = tp_head_live_ ? tp_link_->head_in() : L_.head_in;
        dsv41_hc::launch_dsv41_hc_collapse_and_rmsnorm(q, L_.streams, L_.pre_prev, L_.out_norm, L_.hc_out, head_in,
                                                       uint32_t(B_), dsv41_hc::D, rms_eps_, fast_hc_);
        prof_lap(kProfDense);
        const dsv41_verify_width::VerifyWidthPolicy policy{
            effective_p_min(), min_nd_, tail_from_, tail_p_min_, nd, cum_p_min_};
        const bool need_conf = policy.needs_confidence(conf_stats_enabled());
        const bool dice = want_dice && want_alt && tp_head_live_;
        const bool run_conf = need_conf || dice;
        last_dice_ = false;
        dsv41_dspark::MarkovDeviceArgs a;
        a.anchor = anchor;
        a.M = nd;
        a.V = kVocab;
        a.H = kEmbd;
        a.base = L_.base_logits;
        a.hc_out = run_conf ? L_.hc_out : nullptr;
        a.w1 = L_.markov_w1;
        a.w2 = L_.markov_w2;
        a.conf_proj = run_conf ? L_.conf_proj : nullptr;
        a.col = L_.col_logits;
        a.conf = run_conf ? tok_conf_conf() : nullptr;
        a.tok = tok_conf_tok();
        a.part_val = L_.part_val;
        a.part_idx = L_.part_idx;
        a.alt_tok = want_alt ? tok_conf_alt() : nullptr;
        if (want_alt && want_alt_prob) {
            a.part_sum = L_.part_sum;
            a.alt_prob = tok_conf_alt_prob();
        }
        last_has_conf_ = need_conf;
        const size_t tc_bytes = a.alt_prob ? offsetof(TokConf, dice_alt) : offsetof(TokConf, alt_prob);
        if (tp_head_live_ && draft_tp_head(a, dice ? sizeof(host_tc_) : tc_bytes, dice)) {
            last_dice_ = dice;
        } else {
            project_head(q, output_w_.ptr, kVocab, head_in, L_.base_logits, nd);
            prof_lap(kProfHead);
            dsv41_dspark::launch_markov_head(q, a, fast_markov_);
            prof_lap(kProfMarkov);
            q.wait_and_throw();   // NEO 26.44: drain before pageable D2H copy
            q.memcpy(&host_tc_, L_.tok_conf, tc_bytes).wait_and_throw();
            prof_lap(kProfD2h);
        }
        if (comm6_) comm6_->wait_gpu_route_pending();
        if (test_reject_every_ > 0 && ((stats_.drafts + 1) % test_reject_every_) == 0)
            host_tc_.tok[1] = dsv41_dspark::kInvalidProposal;
        for (int i = 0; i < nd; ++i) {
            const int32_t t = host_tc_.tok[i + 1];
            const bool bad_tok = (t < 0 || t >= kVocab);
            const bool bad_conf = need_conf && !(host_tc_.conf[i] >= 0.0f && host_tc_.conf[i] <= 1.0f);
            if (bad_tok || bad_conf) {
                ++stats_.drafts;
                ++stats_.rejected_nonfinite;
                confidence_.observe_draft(0, 0, nullptr);
                stats_.draft_s += now_s() - t0;
                return 0;
            }
        }
        const int n = dsv41_verify_width::select_verify_proposals(
            need_conf ? host_tc_.conf : nullptr, nd, policy);
        std::copy_n(host_tc_.tok + 1, n, out);
        confidence_.observe_draft(n, nd, host_tc_.conf);
        ++stats_.drafts;
        stats_.proposed += uint64_t(n);
        stats_.draft_s += now_s() - t0;
        return n;
    }

    // Wave-22D DDTree (opt-in): draft_block's spine plus up to kTreeBranchDepths second-best siblings, reduced on the
    // card by ArgmaxExcluding* over the same Markov rows 0..1 (no column-logit readback). The sigmoid confidence
    // band [min_conf, max_conf) and the runner-up softmax floor are independent. tree_branch <= 1
    // is exactly draft_block's chain. node_cap bounds the drafts the tree carries. Returns tree.M - 1.
    // With DICE on (set_dice) and the six-card head live, build_dspark_dice_tree takes the place of the band and floor.
    int draft_tree(int32_t anchor, int nd, int pos0, int node_cap, int tree_branch,
                   dsv41_dspark::DsparkTreeProposal& tree, int32_t* chain_out = nullptr, int* n_chain_out = nullptr,
                   float max_conf = dsv41_dspark::kTreeMaxConfDefault,
                   float min_conf = dsv41_dspark::kTreeMinConfDefault,
                   float min_alt_prob = dsv41_dspark::kTreeMinAltProbDefault) {
        using namespace dsv41_graph_detail;
        std::array<int32_t, kBlockMax> chain{};
        if (nd < 1 || nd > B_ || nd > kBlockMax) throw std::invalid_argument("DSpark: invalid tree request");
        const bool want_alt = tree_branch >= 2 && node_cap > 0 && std::isfinite(min_alt_prob) && min_alt_prob <= 1.0f;
        const bool want_alt_prob = want_alt && min_alt_prob > 0.0f;
        const int n_block = draft_block(anchor, nd, pos0, chain.data(), want_alt, want_alt_prob, dice_);
        if (chain_out) std::copy_n(chain.data(), n_block, chain_out);
        if (n_chain_out) *n_chain_out = n_block;
        const int n = std::min(n_block, std::max(0, node_cap));
        if (last_dice_) {
            tree = dsv41_dspark::build_dspark_dice_tree(
                anchor, chain.data(), n, host_tc_.conf, host_tc_.dice_alt, host_tc_.dice_alt_prob,
                std::min(nd, dsv41_dspark::kDiceAltDepths), host_tc_.child, host_tc_.child_conf,
                std::min(nd - 1, dsv41_dspark::kDiceChildren), std::max(0, node_cap), dice_min_gain_, kVocab);
            return tree.M - 1;
        }
        const int n_alt = want_alt ? std::min(n, dsv41_dspark::kTreeBranchDepths) : 0;
        tree = dsv41_dspark::build_dspark_tree(anchor, chain.data(), n, host_tc_.alt, n_alt, std::max(0, node_cap),
                                               tree_branch, kVocab, last_has_conf_ ? host_tc_.conf : nullptr,
                                               max_conf, min_conf, want_alt_prob ? host_tc_.alt_prob : nullptr, min_alt_prob);
        return tree.M - 1;
    }

private:
    // ---- Wave-30E (#638): B70_DSV41_DSPARK_PROF=1 ------------------------------------------------------------------
    // Wall time per part of the drafter, every queue drained at each boundary, so the parts no longer overlap and the
    // drafter runs slower than without it. Off: one bool test per boundary. embed_tap is the block's embedding and the
    // injection of accepted taps; d2h_sync the readback alone.
    enum ProfPart { kProfEmbedTap, kProfDense, kProfHead, kProfMarkov, kProfDice, kProfD2h, kProfParts };
    void prof_drain() {
        for (int r = 0; r < n_ranks_; ++r) devs_[size_t(r)].q.wait_and_throw();
        prof_t_ = now_s();
    }
    void prof_begin() {
        if (prof_on_) prof_drain();
    }
    void prof_lap(ProfPart part) {
        if (!prof_on_) return;
        const double t = prof_t_;
        prof_drain();
        prof_add(part, prof_t_ - t);
    }
    void prof_add(ProfPart part, double s) noexcept {
        prof_s_[size_t(part)] += s;
        ++prof_n_[size_t(part)];
    }
    void print_prof() const noexcept {
        if (!prof_on_) return;
        static const char* names[kProfParts] = {"embed_tap", "dense_layers", "head_in_gemv", "markov_chain",
                                                "dice_children", "d2h_sync"};
        char line[512];
        size_t at = 0;
        for (int p = 0; p < kProfParts; ++p) {
            const int n = std::snprintf(line + at, sizeof(line) - at, " %s=%.3fms/%llu", names[p],
                                        prof_s_[size_t(p)] * 1e3, (unsigned long long)prof_n_[size_t(p)]);
            if (n < 0 || size_t(n) >= sizeof(line) - at) break;
            at += size_t(n);
        }
        std::fprintf(stderr, "[DSPARK_PROF]%s | drafts=%llu inject_calls=%llu (queues drained per part)\n", line,
                     (unsigned long long)stats_.drafts, (unsigned long long)stats_.inject_calls);
    }

    // ---- layout ---------------------------------------------------------------------------------------------------
    struct ExpertSlice {
        uint32_t type = 0;
        const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;   // one expert
        int count = 0;
    };
    struct Stage {
        float *attn_norm = nullptr, *attn_sinks = nullptr, *q_a_norm = nullptr, *kv_norm = nullptr;
        float* ffn_norm = nullptr;
        DevWeight wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down;
        float *hc_attn_fn = nullptr, *hc_attn_base = nullptr, *hc_attn_scale = nullptr;
        float *hc_ffn_fn = nullptr, *hc_ffn_base = nullptr, *hc_ffn_scale = nullptr;
        float *router = nullptr, *exp_probs_b = nullptr;
        sycl::half* ring = nullptr;   // [128, 512] FP16, slot = pos % 128
    };
    struct RankBufs {
        std::array<ExpertSlice, kStages> experts{};
        float *ex_g = nullptr, *ex_u = nullptr, *ex_a = nullptr;   // one routed-expert row [2304]
        float* ex_a_batch = nullptr;                              // GPU-plan routed activations [15, 2304]
        float* embd = nullptr;                                    // [5, 5120]: lookup on rank 4, received on rank 5
        // Wave-30C, ranks 0..4 only: rows [r * 21504, + 21504) of output.weight (GGUF or XMX layout, as the drafter's
        // head) and of markov_w2, plus the shard's scratch.
        DevWeight tp_head_w;
        uint16_t* tp_markov_w2 = nullptr;
        dsv41_dspark::tp_head::PeerBufs tp{};
    };
    struct Layout {
        std::array<RankBufs, kMaxRanks> rank{};
        std::array<Stage, kStages> stage{};
        DevWeight fc;
        DevWeight q8p_fc;
        std::array<Stage, kStages> q8p_stage{};
        float *enc_norm = nullptr, *out_norm = nullptr, *conf_proj = nullptr;
        const uint16_t *markov_w1 = nullptr, *markov_w2 = nullptr;   // raw BF16 bits [129280, 256]
        // Injection scratch, [128, ...].
        float *taps_cat = nullptr, *inp_g_raw = nullptr, *inp_g = nullptr, *inj_kv_raw = nullptr, *inj_kv = nullptr;
        // Block scratch, [5, ...].
        float *streams = nullptr, *pre_prev = nullptr;
        float *pre_a = nullptr, *post_a = nullptr, *comb_a = nullptr, *pre_f = nullptr, *post_f = nullptr;
        float* comb_f = nullptr;
        float *cur = nullptr, *qa = nullptr, *qr = nullptr, *q = nullptr, *kv_raw = nullptr, *kv = nullptr;
        float *attn = nullptr, *grp_in = nullptr, *grp_out = nullptr, *cat = nullptr, *attn_out = nullptr;
        sycl::half* win_scratch = nullptr;                          // [(128 + 5) * 512]
        float* router_logits = nullptr;
        std::byte* route_packet = nullptr;                          // [int32 ids | float weights], 5 x 3 slots
        float *sh_g = nullptr, *sh_u = nullptr, *sh_a = nullptr, *sh_out = nullptr, *moe_out = nullptr;
        float *hc_out = nullptr, *head_in = nullptr, *base_logits = nullptr, *col_logits = nullptr;
        std::byte* tok_conf = nullptr;                              // device mirror of TokConf
        float *part_val = nullptr, *part_sum = nullptr;
        int32_t* part_idx = nullptr;
        uint8_t* embd_stage = nullptr;  // --embed-host: [kBlockMax, token_embd row] raw rows on the owner
    };

    // Wave-22U: where the drafter runs (owner = the target head / tap rank) and where its anchor embedding is
    // looked up. The defaults are the EP6 layout.
    struct RankRoles {
        int owner = kOwner;
        int embd = kEmbdRank;
        bool embed_host = false;
        bool tp_head = false;   // Wave-30C
    };
    static RankRoles roles_for(const dsv41_ep::Dsv41PlacementPlan& p, bool embed_host, bool tp_head = false) {
        RankRoles r;
        r.owner = p.lm_head_owner;
        r.embd = embed_host ? p.lm_head_owner : p.embd_owner;
        r.embed_host = embed_host;
        r.tp_head = tp_head;
        return r;
    }

    const std::array<Stage, kStages>& active_stages() const noexcept {
        return q8p_shadow_buf_ ? L_.q8p_stage : L_.stage;
    }

    template <class Visit>
    static void visit_projections(DevWeight& fc, std::array<Stage, kStages>& stages, Visit visit) {
        visit(fc, 1);
        for (Stage& st : stages) {
            for (DevWeight* w : {&st.wq_a, &st.wq_b, &st.wkv, &st.wo_b, &st.sh_gate, &st.sh_up, &st.sh_down})
                visit(*w, 1);
            visit(st.wo_a, dsv41_graph_detail::kOGroups);
        }
    }

#ifndef B70_XE_LPG
    void build_q8p_shadow() {
        size_t bytes = 0;
        visit_projections(L_.fc, L_.stage, [&](const DevWeight& w, int) {
            if (w.type == GGML_BF16) bytes += size_t(w.N) * ggml_row_bytes(GGML_Q8_0_P, w.K);
        });
        if (!bytes) return;
        auto& d = devs_[size_t(owner_rank_)];
        const size_t avail = d.effective_free_mem(std::max(graph_untracked_vram_, bytes_[size_t(owner_rank_)]));
        const size_t spare = std::max<size_t>(size_t{1} << 30, d.reserve_bytes());
        if (avail < bytes + spare) {
            std::fprintf(stderr, "[DeepSeek41] DSpark Q8P SKIPPED: rank %d free %zu MiB, need %zu MiB + %zu MiB\n",
                         owner_rank_, avail >> 20, bytes >> 20, spare >> 20);
            return;
        }
        // Register once on the owning device so log_rank_vram and total_vram_bytes
        // both see the live shadow without changing the static arena estimate.
        d.allocs.reserve(d.allocs.size() + 1);
        q8p_shadow_buf_ = d.alloc_dev<uint8_t>(bytes);
        q8p_shadow_bytes_ = bytes;
        L_.q8p_fc = L_.fc;
        L_.q8p_stage = L_.stage;  // share all rings, norms, router and existing planar weights
        uint8_t* next = q8p_shadow_buf_;
        visit_projections(L_.q8p_fc, L_.q8p_stage, [&](DevWeight& w, int groups) {
            if (w.type != GGML_BF16) return;
            const int rows = w.N / groups;
            const size_t rb = ggml_row_bytes(GGML_Q8_0_P, w.K);
            // wo_a has eight independent [qs | scales] planes, exactly as in the 1017 repack.
            for (int g = 0; g < groups; ++g) {
                const size_t row = size_t(g) * rows;
                dsv41_prefill_fast::launch_bf16_to_q8p(d.q, w.ptr + row * w.row_bytes, next + row * rb, rows, w.K);
            }
            w.ptr = next;
            w.type = GGML_Q8_0_P;
            w.row_bytes = rb;
            w.nbytes = w.expert_bytes = size_t(w.N) * rb;
            next += w.nbytes;
        });
        d.q.wait_and_throw();
        std::fprintf(stderr, "[DeepSeek41] DSpark BF16 -> Q8P shadow: rank %d, %zu MiB\n", owner_rank_, bytes >> 20);
    }
#endif

    void release_q8p_shadow() noexcept {
        if (!q8p_shadow_buf_) return;
        if (size_t(owner_rank_) < devs_.size()) {
            auto& d = devs_[size_t(owner_rank_)];
            try {
                d.q.wait();
                const auto it = std::find(d.allocs.begin(), d.allocs.end(), q8p_shadow_buf_);
                if (it != d.allocs.end()) {
                    sycl::free(q8p_shadow_buf_, d.ctx);
                    d.allocs.erase(it);
                    d.total_vram_bytes -= q8p_shadow_bytes_;
                }
            } catch (const std::exception& e) {
                // DeviceContext retains ownership if the drain or free failed.
                std::fprintf(stderr, "[DeepSeek41] WARN: DSpark Q8P shadow release: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "[DeepSeek41] WARN: DSpark Q8P shadow release: unknown error\n");
            }
        }
        q8p_shadow_buf_ = nullptr;
        q8p_shadow_bytes_ = 0;
        L_.q8p_fc = {};
        L_.q8p_stage = {};
    }

    struct Upload {
        const DTensor* t = nullptr;
        uint64_t src_off = 0;   // tensor-relative
        uint8_t* dst = nullptr;
        size_t nbytes = 0;
    };

    // One rank's planner: counts bytes, and with a queue also allocates and records the uploads.
    struct Arena {
        sycl::queue* q = nullptr;
        std::vector<void*>* owned = nullptr;
        std::vector<Upload>* jobs = nullptr;
        std::unordered_set<std::string>* used = nullptr;
        size_t bytes = 0;

        template <class T>
        T* take(size_t count) {
            const size_t nb = dsv41_graph_detail::round_up(std::max<size_t>(count, 1) * sizeof(T), 256);
            bytes += nb;
            if (!q) return nullptr;
            owned->reserve(owned->size() + 1);
            // Rounding the size alone is insufficient for the 64 B 2D-load
            // contract of head_in, base_logits and the grouped projections.
            void* p = sycl::aligned_alloc_device(256, nb, *q);
            if (!p)
                throw std::runtime_error("DSpark: device allocation of " + std::to_string(nb >> 20) + " MiB failed");
            owned->push_back(p);
            return static_cast<T*>(p);
        }
    };

    // One pageable copy. Only a positive DDTree floor needs alt_prob, and only DICE the fields after it: it uses its own
    // four-row sibling arrays, so the block that is copied without it keeps its 60 bytes.
    struct TokConf {
        int32_t tok[kBlockMax + 1];
        float conf[kBlockMax];
        int32_t alt[dsv41_dspark::kTreeBranchDepths];
        float alt_prob[dsv41_dspark::kTreeBranchDepths];
        int32_t dice_alt[dsv41_dspark::kDiceAltDepths];
        float dice_alt_prob[dsv41_dspark::kDiceAltDepths];
        int32_t child[dsv41_dspark::kDiceChildren];
        float child_conf[dsv41_dspark::kDiceChildren];
    };
    static_assert(offsetof(TokConf, dice_alt) == (kBlockMax + 1) * sizeof(int32_t) + kBlockMax * sizeof(float) +
                                         dsv41_dspark::kTreeBranchDepths * (sizeof(int32_t) + sizeof(float)));
    static_assert(sizeof(TokConf) == offsetof(TokConf, dice_alt) + (dsv41_dspark::kDiceAltDepths + dsv41_dspark::kDiceChildren) *
                                                                       (sizeof(int32_t) + sizeof(float)));
    int32_t* tok_conf_tok() const { return reinterpret_cast<int32_t*>(L_.tok_conf); }
    float* tok_conf_conf() const { return reinterpret_cast<float*>(L_.tok_conf + offsetof(TokConf, conf)); }
    int32_t* tok_conf_alt() const { return reinterpret_cast<int32_t*>(L_.tok_conf + offsetof(TokConf, alt)); }
    float* tok_conf_alt_prob() const { return reinterpret_cast<float*>(L_.tok_conf + offsetof(TokConf, alt_prob)); }
    int32_t* tok_conf_dice_alt() const { return reinterpret_cast<int32_t*>(L_.tok_conf + offsetof(TokConf, dice_alt)); }
    float* tok_conf_dice_alt_prob() const {
        return reinterpret_cast<float*>(L_.tok_conf + offsetof(TokConf, dice_alt_prob));
    }
    int32_t* tok_conf_child() const { return reinterpret_cast<int32_t*>(L_.tok_conf + offsetof(TokConf, child)); }
    float* tok_conf_child_conf() const { return reinterpret_cast<float*>(L_.tok_conf + offsetof(TokConf, child_conf)); }

    // ---- planner (count, validate, allocate) -----------------------------------------------------------------------
    static const DTensor& need(const Header& h, Arena& a, const std::string& name, uint32_t type,
                               std::initializer_list<uint64_t> ne) {
        const DTensor& t = h.tensor(name);
        std::array<uint64_t, 4> want{1, 1, 1, 1};
        std::copy(ne.begin(), ne.end(), want.begin());
        if (t.type != type || t.ne != want) {
            std::string got = "[", exp = "[";
            for (int i = 0; i < 4; ++i) {
                got += (i ? ", " : "") + std::to_string(t.ne[size_t(i)]);
                exp += (i ? ", " : "") + std::to_string(want[size_t(i)]);
            }
            throw std::invalid_argument("DSpark: " + name + " is type " + std::to_string(t.type) + " " + got +
                                        "], expected type " + std::to_string(type) + " " + exp + "]");
        }
        if (a.used) a.used->insert(name);
        return t;
    }

    static uint8_t* upload(Arena& a, const DTensor& t, uint64_t src_off, size_t nbytes) {
        if (src_off > t.nbytes || nbytes > t.nbytes - src_off)
            throw std::invalid_argument("DSpark: upload range outside " + t.name);
        uint8_t* p = a.take<uint8_t>(nbytes);
        if (a.q) a.jobs->push_back(Upload{&t, src_off, p, nbytes});
        return p;
    }

    // Preserve the GGUF layout until sync_dense_xmx_layout converts the complete projection set.
    static DevWeight load_dense(Arena& a, const Header& h, const std::string& name, int K, int N) {
        const uint32_t type = h.tensor(name).type;
        if (type != GGML_Q8_0 && type != GGML_BF16 && type != GGML_Q6_K)
            throw std::invalid_argument("DSpark: unsupported dense type for " + name);
        const DTensor& t = need(h, a, name, type, {uint64_t(K), uint64_t(N)});
        if (t.row_bytes != ggml_row_bytes(type, K) || t.nbytes != t.row_bytes * uint64_t(N))
            throw std::invalid_argument("DSpark: dense size mismatch for " + name);
        DevWeight w;
        w.type = type;
        w.K = K;
        w.N = N;
        w.n_experts = 1;
        w.row_bytes = size_t(t.row_bytes);
        w.expert_bytes = w.row_bytes * size_t(N);
        w.nbytes = size_t(t.nbytes);
        w.ptr = upload(a, t, 0, w.nbytes);
        return w;
    }

    static float* load_f32(Arena& a, const Header& h, const std::string& name, std::initializer_list<uint64_t> ne) {
        const DTensor& t = need(h, a, name, GGML_F32, ne);
        return reinterpret_cast<float*>(upload(a, t, 0, size_t(t.nbytes)));
    }

    static const uint16_t* load_bf16(Arena& a, const Header& h, const std::string& name) {
        const DTensor& t = need(h, a, name, GGML_BF16, {uint64_t(dsv41_dspark::kMarkovRank), uint64_t(dsv41_dspark::kVocab)});
        return reinterpret_cast<const uint16_t*>(upload(a, t, 0, size_t(t.nbytes)));
    }

    // Experts [slices[r].offset / expert_bytes, + slices[r].count) of stage s: one contiguous range per bank
    // (the EP6 partition 22/22/21/21/21/21 on six cards). A rank with no DSpark expert keeps null banks.
    static ExpertSlice load_expert_slices(Arena& a, const Header& h, const dsv41_dspark::DsparkPlan& weights,
                                          int s, int r) {
        using namespace dsv41_graph_detail;
        const std::string p = "blk." + std::to_string(s) + ".";
        const auto& slice = weights.slices[size_t(r)];
        ExpertSlice e;
        e.type = weights.expert_type;
        e.count = slice.count;
        const auto bank = [&](const char* name, int K, int N, const uint8_t*& ptr, size_t& eb) {
            const DTensor& t = need(h, a, p + name, e.type,
                                    {uint64_t(K), uint64_t(N), uint64_t(dsv41_dspark::kExperts)});
            eb = size_t(weights.expert_bytes);
            const size_t row = e.type == GGML_IQ2_XXS ? iquant_detail::row_bytes(e.type, K)
                                                       : dsv41_mxfp4::row_bytes(K);
            if (eb != row * size_t(N))
                throw std::invalid_argument("DSpark: expert size mismatch for " + t.name);
            ptr = slice.count > 0 ? upload(a, t, slice.offset, size_t(slice.bytes)) : nullptr;
        };
        bank("ffn_gate_exps.weight", kEmbd, kFf, e.gate, e.gate_bytes);
        bank("ffn_up_exps.weight", kEmbd, kFf, e.up, e.up_bytes);
        bank("ffn_down_exps.weight", kFf, kEmbd, e.down, e.down_bytes);
        return e;
    }

    static void plan_stage(Arena& a, const Header& h, int s, Stage& st) {
        using namespace dsv41_graph_detail;
        const std::string p = "blk." + std::to_string(s) + ".";
        const auto F = [&](const char* name, std::initializer_list<uint64_t> ne) { return load_f32(a, h, p + name, ne); };
        const auto Q = [&](const char* name, int K, int N) { return load_dense(a, h, p + name, K, N); };
        st.attn_norm = F("attn_norm.weight", {kEmbd});
        st.attn_sinks = F("attn_sinks.weight", {kHeads});
        st.wq_a = Q("attn_q_a.weight", kEmbd, kQLora);
        st.q_a_norm = F("attn_q_a_norm.weight", {kQLora});
        st.wq_b = Q("attn_q_b.weight", kQLora, kQDim);
        st.wkv = Q("attn_kv.weight", kEmbd, kHeadDim);
        st.kv_norm = F("attn_kv_a_norm.weight", {kHeadDim});
        // attn_output_a runs as eight contiguous [4096 -> 1024] groups: every group start must stay 4-byte aligned.
        st.wo_a = Q("attn_output_a.weight", kOGroupIn, kOCat);
        if ((size_t(kOLora) * st.wo_a.row_bytes) & 3u)
            throw std::invalid_argument("DSpark: attn_output_a group offset is not 4-byte aligned");
        st.wo_b = Q("attn_output_b.weight", kOCat, kEmbd);
        st.hc_attn_fn = F("hc_attn_fn.weight", {kStream, kMix});
        st.hc_attn_base = F("hc_attn_base.weight", {kMix});
        st.hc_attn_scale = F("hc_attn_scale.weight", {3});
        st.hc_ffn_fn = F("hc_ffn_fn.weight", {kStream, kMix});
        st.hc_ffn_base = F("hc_ffn_base.weight", {kMix});
        st.hc_ffn_scale = F("hc_ffn_scale.weight", {3});
        st.ffn_norm = F("ffn_norm.weight", {kEmbd});
        st.router = F("ffn_gate_inp.weight", {kEmbd, uint64_t(dsv41_dspark::kExperts)});
        st.exp_probs_b = F("exp_probs_b.bias", {uint64_t(dsv41_dspark::kExperts)});
        st.sh_gate = Q("ffn_gate_shexp.weight", kEmbd, kFf);
        st.sh_up = Q("ffn_up_shexp.weight", kEmbd, kFf);
        st.sh_down = Q("ffn_down_shexp.weight", kFf, kEmbd);
        st.ring = a.take<sycl::half>(size_t(dsv41_dspark::kSwa) * kHeadDim);
    }

    // Everything rank r holds, in upload order. The same code counts (preflight), validates and allocates.
    // EP6 roles and the 22/22/21/21/21/21 split give exactly the six-card arena.
    static void plan(int r, const Header& h, const dsv41_dspark::DsparkPlan& weights, const RankRoles& roles, Arena& a,
                     Layout& L, int inject_rows) {
        using namespace dsv41_graph_detail;
        if (r < 0 || r >= kMaxRanks || (weights.n_ranks && r >= weights.n_ranks))
            throw std::out_of_range("DSpark: rank outside the expert split");
        RankBufs& rb = L.rank[size_t(r)];
        for (int s = 0; s < kStages; ++s) rb.experts[size_t(s)] = load_expert_slices(a, h, weights, s, r);
        rb.ex_g = a.take<float>(kFf);
        rb.ex_u = a.take<float>(kFf);
        rb.ex_a = a.take<float>(kFf);
        rb.ex_a_batch = a.take<float>(size_t(kBlockMax * kTopK) * kFf);
        if (r == roles.embd || r == roles.owner) rb.embd = a.take<float>(size_t(kBlockMax) * kEmbd);
        if (roles.tp_head) a.bytes += dsv41_dspark::tp_head::kRegionBytes;   // allocated by tp_head::Link
        if (r != roles.owner) {
            if (roles.tp_head) plan_tp_head(a, rb);
            return;
        }

        L.fc = load_dense(a, h, "fc.weight", dsv41_dspark::kTapWidth, kEmbd);
        L.enc_norm = load_f32(a, h, "enc.output_norm.weight", {kEmbd});
        L.out_norm = load_f32(a, h, "output_norm.weight", {kEmbd});
        L.conf_proj = load_f32(a, h, "conf_proj.weight", {uint64_t(dsv41_dspark::kConfIn), 1});
        L.markov_w1 = load_bf16(a, h, "markov_w1.weight");
        L.markov_w2 = load_bf16(a, h, "markov_w2.weight");
        for (int s = 0; s < kStages; ++s) plan_stage(a, h, s, L.stage[size_t(s)]);

        const size_t n = size_t(inject_rows), B = size_t(kBlockMax);
        const auto F = [&](size_t count) { return a.take<float>(count); };
        L.taps_cat = F(n * dsv41_dspark::kTapWidth);
        L.inp_g_raw = F(n * kEmbd);
        L.inp_g = F(n * kEmbd);
        L.inj_kv_raw = F(n * kHeadDim);
        L.inj_kv = F(n * kHeadDim);
        L.streams = F(B * kStream);
        L.pre_prev = F(B * kHc);
        L.pre_a = F(B * kHc);
        L.post_a = F(B * kHc);
        L.comb_a = F(B * kHc * kHc);
        L.pre_f = F(B * kHc);
        L.post_f = F(B * kHc);
        L.comb_f = F(B * kHc * kHc);
        L.cur = F(B * kEmbd);
        L.qa = F(B * kQLora);
        L.qr = F(B * kQLora);
        L.q = F(B * kQDim);
        L.kv_raw = F(B * kHeadDim);
        L.kv = F(B * kHeadDim);
        L.win_scratch = a.take<sycl::half>((size_t(dsv41_dspark::kSwa) + B) * kHeadDim);
        L.attn = F(B * kQDim);
        L.grp_in = F(B * kOGroupIn);
        L.grp_out = F(B * kOLora);
        L.cat = F(B * kOCat);
        L.attn_out = F(B * kEmbd);
        L.router_logits = F(B * dsv41_dspark::kExperts);
        L.route_packet = a.take<std::byte>(dsv41_ep::ep6_router_packet_bytes(B * kTopK));
        L.sh_g = F(B * kFf);
        L.sh_u = F(B * kFf);
        L.sh_a = F(B * kFf);
        L.sh_out = F(B * kEmbd);
        L.moe_out = F(B * kEmbd);
        L.hc_out = F(B * kEmbd);
        L.head_in = F(B * kEmbd);
        L.base_logits = F(B * kVocab);
        L.col_logits = F(B * kVocab);
        L.tok_conf = a.take<std::byte>(sizeof(TokConf));
        const size_t chunks = size_t(dsv41_dspark::markov_argmax_chunks(kVocab));
        L.part_val = F(2 * chunks);
        L.part_sum = L.part_val ? L.part_val + chunks : nullptr;
        L.part_idx = a.take<int32_t>(chunks);
        // Sized for the widest embeddable row (F32), so the estimate does not depend on the target's type.
        if (roles.embed_host) L.embd_stage = a.take<uint8_t>(B * kEmbd * sizeof(float));
    }

    // Wave-30C, ranks 0..4: filled from the owner's tensors by connect_tp_head.
    static void plan_tp_head(Arena& a, RankBufs& rb) {
        using namespace dsv41_dspark;
        constexpr size_t V = size_t(kTpHeadPeerVocab), B = size_t(kBlockMax), C = size_t(kTpHeadPeerChunks);
        DevWeight& w = rb.tp_head_w;
        w.type = GGML_Q6_K;
        w.K = kTpEmbd;
        w.N = kTpHeadPeerVocab;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(GGML_Q6_K, kTpEmbd);
        w.nbytes = w.expert_bytes = V * w.row_bytes;
        w.ptr = a.take<uint8_t>(w.nbytes);
        rb.tp_markov_w2 = a.take<uint16_t>(V * kMarkovRank);
        rb.tp.w2 = rb.tp_markov_w2;
        rb.tp.head_in = a.take<float>(B * kTpEmbd);
        rb.tp.base = a.take<float>(B * V);
        rb.tp.col = a.take<float>(B * V);
        rb.tp.pv = a.take<float>(C);
        rb.tp.ps = a.take<float>(C);
        rb.tp.pi = a.take<int32_t>(C);
        static_assert(kBlockMax == kBlockSize);
        rb.tp.msg = a.take<tp_head::Msg>(size_t(tp_head::kMsgSlots));
    }

    // Wave-30C: map the exported regions, then copy each peer's rows out of the owner's output.weight (GGUF layout: no
    // repack has run yet) and markov_w2. Pageable, 16 MiB at a time, each copy waited before the next. Without a full set
    // of P2P edges the reserved shards stay unused and rank 5 runs the head alone.
    void connect_tp_head() {
        using namespace dsv41_dspark;
        for (auto& d : devs_) d.q.wait_and_throw();
        std::string why;
        if (comm6_->p2p_edge_count() < kRanks * (kRanks - 1)) {
            why = "EP6 has staged edges";
        } else {
            std::array<sycl::queue*, kRanks> queues{};
            for (int r = 0; r < kRanks; ++r) queues[size_t(r)] = &devs_[size_t(r)].q;
            tp_link_ = std::make_unique<tp_head::Link>(queues, comm6_->gpu_mailbox_ready());
            if (!tp_link_->ok()) why = tp_link_->why();
        }
        if (!why.empty()) {
            tp_link_.reset();
            std::fprintf(stderr, "[DeepSeek41] DSpark TP head off: %s; rank %d runs the head alone\n", why.c_str(),
                         owner_rank_);
            return;
        }
        PageAlignedBuffer<uint8_t> stage;
        stage.resize(kStageBytes);
        auto& qo = devs_[size_t(owner_rank_)].q;
        const auto copy = [&](sycl::queue& q, void* dst, const void* src, size_t bytes) {
            for (size_t off = 0; off < bytes; off += kStageBytes) {
                const size_t n = std::min(kStageBytes, bytes - off);
                qo.memcpy(stage.data(), static_cast<const uint8_t*>(src) + off, n).wait_and_throw();
                q.memcpy(static_cast<uint8_t*>(dst) + off, stage.data(), n).wait_and_throw();
            }
        };
        for (int r = 0; r < kTpHeadPeers; ++r) {
            RankBufs& rb = L_.rank[size_t(r)];
            auto& q = devs_[size_t(r)].q;
            const size_t row0 = size_t(r) * kTpHeadPeerVocab;
            copy(q, rb.tp_head_w.ptr, output_w_.ptr + row0 * output_w_.row_bytes, rb.tp_head_w.nbytes);
            copy(q, rb.tp_markov_w2, L_.markov_w2 + row0 * kMarkovRank,
                 size_t(kTpHeadPeerVocab) * kMarkovRank * sizeof(uint16_t));
        }
        tp_head_copied_ = true;
        tp_head_live_ = true;
    }

    // ---- loading ---------------------------------------------------------------------------------------------------
    static int read_min_nd() {
        const char* name = "B70_DSV41_DSPARK_MIN_ND";
        const char* s = std::getenv(name);
        if (!s || !*s) {
            name = "B70_MTP_MIN_ND";
            s = std::getenv(name);
        }
        if (!s || !*s) return 1;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end != '\0' || v < 0)
            throw std::invalid_argument(std::string("DSpark: ") + name + " must be a non-negative integer, got " + s);
        return v > kBlockMax ? kBlockMax : static_cast<int>(v);
    }

    static uint64_t read_test_reject_every() {
        const long long n = env_int("B70_DSV41_DSPARK_TEST_REJECT_EVERY", 0);
        if (n < 0)
            throw std::invalid_argument("DSpark: B70_DSV41_DSPARK_TEST_REJECT_EVERY must be >= 0");
        return uint64_t(n);
    }

    static void check_memory(const DTensor& t, int rank) {
        const long long avail = dsv41_graph_detail::mem_available_mib();
        static const long long floor_mib = env_int("B70_DSV41_MIN_MEMAVAIL_MB", 1024);
#if defined(__linux__)
        if (avail < 0) throw std::runtime_error("DSpark: failed to read MemAvailable during upload");
#endif
        if (avail >= 0 && avail < floor_mib)
            throw std::runtime_error("DSpark: host MemAvailable " + std::to_string(avail) + " MiB fell below " +
                                     std::to_string(floor_mib) + " MiB while loading " + t.name + " on rank " +
                                     std::to_string(rank));
    }

    // Whole blocks per pageable chunk so scale validation never reads across a staging boundary.
    static bool upload_staged(const MappedFile& file, const Upload& u, PageAlignedBuffer<uint8_t>& stage,
                              sycl::queue& q, const std::atomic<bool>& cancel) {
        uint64_t elems = 0, block = 0;
        if (!dsv41_dspark::type_block(u.t->type, elems, block) || stage.count < block ||
            u.src_off % block || u.nbytes % block)
            throw std::invalid_argument("DSpark: invalid upload block range for " + u.t->name);
        const size_t cap = stage.count / block * block;
        const uint64_t base = u.t->file_offset + u.src_off;
        if (base > file.size || u.nbytes > file.size - base)
            throw std::runtime_error("DSpark: " + u.t->name + " extends past the end of the file");
        for (size_t off = 0; off < u.nbytes; off += cap) {
            if (cancel.load(std::memory_order_relaxed)) return false;
            const size_t n = std::min(cap, u.nbytes - off);
            file.read_at(stage.data(), n, base + off);
            if (u.t->type == dsv41_dspark::kGgmlMxfp4)
                dsv41_mxfp4::validate_mxfp4_scales(stage.data(), n / block, u.t->name.c_str());
            else if (u.t->type == GGML_IQ2_XXS || u.t->type == GGML_Q6_K)
                dsv41_dspark::validate_mre_scales(u.t->type, stage.data(), n, u.t->name);
            q.memcpy(u.dst + off, stage.data(), n);
            q.wait_and_throw();
            file.release_pages(file.data + base + off, n);
        }
        return true;
    }

    void load(const std::array<std::vector<Upload>, kMaxRanks>& jobs) {
        MappedFile file(header_.path.string(), true);
        if (uint64_t(file.size) != header_.file_size)
            throw std::runtime_error("DSpark: " + header_.path.string() + " changed size since it was validated");
        std::atomic<bool> cancel{false};
        std::array<std::exception_ptr, kMaxRanks> errors{};
        std::array<std::thread, kMaxRanks> workers;
        std::exception_ptr failure;
        try {
            for (int r = 0; r < n_ranks_; ++r) {
                workers[size_t(r)] = std::thread([&, r] {
                    // The stage outlives every copy from it: the catch drains the queue first.
                    PageAlignedBuffer<uint8_t> stage;
                    auto& q = devs_[size_t(r)].q;
                    try {
                        stage.resize(kStageBytes);
                        for (const Upload& u : jobs[size_t(r)]) {
                            if (!upload_staged(file, u, stage, q, cancel)) return;
                            check_memory(*u.t, r);
                        }
                    } catch (...) {
                        errors[size_t(r)] = std::current_exception();
                        cancel = true;
                        try { q.wait(); } catch (...) {}
                    }
                });
            }
        } catch (...) {
            failure = std::current_exception();
            cancel = true;
        }
        for (auto& w : workers)
            if (w.joinable()) w.join();
        for (const auto& e : errors)
            if (!failure && e) failure = e;
        for (auto& d : devs_) {
            try { d.q.wait_and_throw(); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        // Several ranks read each expert bank: drop every tensor's page cache once all readers are done.
        for (const DTensor& t : header_.tensors) file.release_pages(file.data + t.file_offset, size_t(t.nbytes));
        if (failure) std::rethrow_exception(failure);
    }

    // ---- block forward (rank 5 unless noted) ------------------------------------------------------------------------
    void embed_block(int32_t anchor) {
        using namespace dsv41_graph_detail;
        InlineTokens8 in{};
        in.ids[0] = anchor;
        for (int i = 1; i < B_; ++i) in.ids[i] = dsv41_dspark::kMaskToken;
        float* dst = L_.rank[size_t(owner_rank_)].embd;
        if (embed_host_) {
            // --embed-host: stage rows 1..k-1 hold the mask row since construction; refresh row 0 with the
            // anchor's raw bytes and look up rows 0..k-1 of the stage (the same dequant as the full table).
            auto& q = devs_[size_t(owner_rank_)].q;
            read_host_embd_rows(tok_embd_host_, embd_row_bytes_, &anchor, 1, embd_host_rows_.data());
            q.memcpy(L_.embd_stage, embd_host_rows_.data(), embd_row_bytes_);
            q.wait_and_throw();  // pageable source
            InlineTokens8 rows{};
            for (int i = 0; i < B_; ++i) rows.ids[i] = i;
            launch_embed_lookup(q, tok_embd_.type, L_.embd_stage, nullptr, dst, B_, kEmbd, 1.0f, rows);
        } else if (comm6_) {
            float* src = L_.rank[size_t(kEmbdRank)].embd;
            launch_embed_lookup(devs_[size_t(kEmbdRank)].q, tok_embd_.type, tok_embd_.ptr, nullptr, src, B_, kEmbd,
                                1.0f, in);
            comm6_->handoff_embedding(kEmbdRank, kOwner, src, dst, B_);
        } else if (embd_rank_ == owner_rank_) {
            // One card holds both: look up in place (the communicator rejects a same-buffer handoff).
            launch_embed_lookup(devs_[size_t(owner_rank_)].q, tok_embd_.type, tok_embd_.ptr, nullptr, dst, B_, kEmbd,
                                1.0f, in);
        } else {
            float* src = L_.rank[size_t(embd_rank_)].embd;
            launch_embed_lookup(devs_[size_t(embd_rank_)].q, tok_embd_.type, tok_embd_.ptr, nullptr, src, B_, kEmbd,
                                1.0f, in);
            commn_->handoff_embedding(embd_rank_, owner_rank_, src, dst, B_);
        }
        // Four replica streams and the identity pre (stage 0 collapses to copy 0, as in llama's hc_init).
        dsv41_hc::launch_dsv41_hc_init_replicate(devs_[size_t(owner_rank_)].q, dst, L_.streams, L_.pre_prev,
                                                 uint32_t(B_));
    }

    // --embed-host: rows 1..kBlockMax-1 of the stage hold kMaskToken's raw row for the drafter's lifetime.
    void stage_mask_rows() {
        embd_host_rows_.assign(size_t(kBlockMax) * embd_row_bytes_, 0);
        const int32_t mask = dsv41_dspark::kMaskToken;
        dsv41_graph_detail::read_host_embd_rows(tok_embd_host_, embd_row_bytes_, &mask, 1,
                                                embd_host_rows_.data() + embd_row_bytes_);
        for (int i = 2; i < kBlockMax; ++i)
            std::memcpy(embd_host_rows_.data() + size_t(i) * embd_row_bytes_,
                        embd_host_rows_.data() + embd_row_bytes_, embd_row_bytes_);
        auto& q = devs_[size_t(owner_rank_)].q;
        q.memcpy(L_.embd_stage + embd_row_bytes_, embd_host_rows_.data() + embd_row_bytes_,
                 size_t(kBlockMax - 1) * embd_row_bytes_);
        q.wait_and_throw();  // pageable source
    }

    // Rows [0, N) of the target head at w: all kVocab of them, or one card's slice.
    void project_head(sycl::queue& q, uint8_t* w, int N, const float* x, float* y, int nd) {
        using namespace dsv41_graph_detail;
        if (dense_xmx_ && output_w_.type == GGML_Q5_K && fast_q5k_decode_ &&
            dsv41_prefill_fast::try_launch_dsv41_q5k_decode(q, w, x, y, nd, N, kEmbd, q5k_decode_exact_order_))
            return;
        if (!dense_xmx_ && lossless_q6k_mr_ && output_w_.type == GGML_Q6_K &&
            verify_chunk_cap(nd, kVerifyChunkMax) == nd && output_w_.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
            dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(q, w, x, y, nd, N, kEmbd))
            return;
        if (dense_xmx_ && N != kVocab) {
            // The XMX launcher picks its K split, hence its sum order, from the row count: ask for the full head's.
            if (!dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(q, output_w_.type, w, x, y, N, kEmbd, nd, nullptr, false,
                                                               nullptr, kVocab, ::b70::kernel_plan::dense_dpas_plan(nd),
                                                               ::b70::prof_emit))
                throw std::runtime_error("DSpark: cannot dispatch the packed head slice");
            return;
        }
        DevWeight head = output_w_;
        head.ptr = w;
        head.N = N;
        head.nbytes = head.expert_bytes = size_t(N) * head.row_bytes;
        project_dense(q, head, x, y, nd, dense_xmx_);
    }

#ifndef B70_XE_LPG
    // Wave-43A: load the packed head kernel on all six cards once, or the first Balanced draft pays for it (~0.1 s). The
    // graph calls set_dense_xmx after every rank's slice is repacked. Head input and logits are scratch between blocks.
    void warm_tp_head() noexcept {
        const char* env = std::getenv("B70_DSV41_DSPARK_WARMUP");
        if (!live_ || !tp_head_live_ || !dense_xmx_ || tp_head_warm_ || (env && std::strcmp(env, "0") == 0)) return;
        tp_head_warm_ = true;
        const double t0 = now_s();
        const char* failed = nullptr;
        try {
            VerifyScope scope(row_invariant_);   // as draft_block: it selects the K split
            for (int r = 0; r < kRanks; ++r) {
                const RankBufs& rb = L_.rank[size_t(r)];
                auto& q = devs_[size_t(r)].q;
                if (r == owner_rank_) {
                    q.memset(L_.head_in, 0, size_t(B_) * kTpEmbd * sizeof(float));
                    project_head(q, output_w_.ptr + size_t(dsv41_dspark::kTpHeadOwnerBase) * output_w_.row_bytes,
                                 dsv41_dspark::kTpHeadOwnerVocab, L_.head_in, L_.base_logits, B_);
                } else {
                    q.memset(rb.tp.head_in, 0, size_t(B_) * kTpEmbd * sizeof(float));
                    project_head(q, rb.tp_head_w.ptr, rb.tp_head_w.N, rb.tp.head_in, rb.tp.base, B_);
                }
            }
        } catch (...) { failed = "submit"; }
        for (auto& d : devs_) {
            try { d.q.wait_and_throw(); } catch (...) { failed = "drain"; }
        }
        std::fprintf(stderr, "[DeepSeek41] DSpark head warmup %s%s in %.1f ms\n", failed ? "FAILED: " : "done",
                     failed ? failed : "", (now_s() - t0) * 1e3);
    }
#endif

    // Wave-30C: the head pass and the Markov chain of `a` on six cards, up to host_tc_. False when a card never answered:
    // the six-card path is off from then on and the caller redoes the block on rank 5 (head_in is still in place).
    // dice (Wave-30D): siblings and children go to the dice fields; a.alt_tok and a.alt_prob stay the fallback's.
    bool draft_tp_head(const dsv41_dspark::MarkovDeviceArgs& a, size_t tc_bytes, bool dice) {
        using namespace dsv41_dspark;
        auto& q = devs_[size_t(owner_rank_)].q;
        tp_head::Args t;
        t.anchor = a.anchor;
        t.M = a.M;
        for (int r = 0; r < kTpHeadPeers; ++r) t.peer[size_t(r)] = L_.rank[size_t(r)].tp;
        t.w1 = a.w1;
        t.w2 = a.w2 + size_t(kTpHeadOwnerBase) * kMarkovRank;
        t.base = L_.base_logits;
        t.col = a.col;
        t.pv = a.part_val;
        t.pi = a.part_idx;
        t.ps = L_.part_sum;
        t.tok = a.tok;
        t.hc_out = a.hc_out;
        t.conf_proj = a.conf_proj;
        t.conf = a.conf;
        t.alt_tok = a.alt_tok;
        t.alt_prob = a.alt_prob;
        if (dice) {
            t.dice = true;
            t.alt_tok = tok_conf_dice_alt();
            t.alt_prob = tok_conf_dice_alt_prob();
            t.child_tok = tok_conf_child();
            t.child_conf = tok_conf_child_conf();
        }
        double prof_s[3]{};
        if (prof_on_) t.prof_s = prof_s;
        tp_head::launch(*tp_link_, t, [&](int r, sycl::queue& qr, const float* x, float* y, int rows) {
            uint8_t* w = r == owner_rank_ ? output_w_.ptr + size_t(kTpHeadOwnerBase) * output_w_.row_bytes
                                          : L_.rank[size_t(r)].tp_head_w.ptr;
            project_head(qr, w, rows, x, y, a.M);
        });
        tp_link_->drain();   // before the pageable readback, and so that no peer still reads the exported regions
        if (prof_on_) {
            prof_add(kProfHead, prof_s[0]);
            prof_add(kProfMarkov, prof_s[1]);
            if (dice) prof_add(kProfDice, prof_s[2]);
            prof_t_ = now_s();
        }
        q.memcpy(&host_tc_, L_.tok_conf, tc_bytes).wait_and_throw();
        prof_lap(kProfD2h);
        if (std::find(host_tc_.tok + 1, host_tc_.tok + a.M + 1, tp_head::kTpHeadTimeout) == host_tc_.tok + a.M + 1)
            return true;
        tp_head_live_ = false;
        std::fprintf(stderr, "[DeepSeek41] WARN: DSpark TP head timed out waiting for a card; rank %d runs the head "
                     "alone from now on\n", owner_rank_);
        return false;
    }

    // Both entry points hold VerifyScope(row_invariant_). Leave narrower
    // verify chunks and unsupported shapes (including standalone KV) to project_dense.
    bool can_fuse_dense(int M) const noexcept {
        return fast_dense_ && M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M;
    }

    void project_dspark(sycl::queue& q, const DevWeight& w, const float* x, float* y, int M) {
        if (!dense_xmx_ && can_fuse_dense(M)) {
            if (lossless_q6k_mr_ && w.type == GGML_Q6_K && w.row_bytes == ggml_row_bytes(GGML_Q6_K, w.K) &&
                dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(q, w.ptr, x, y, M, w.N, w.K))
                return;
            if (lossless_q8_mr_ && w.type == GGML_Q8_0 && w.row_bytes == ggml_row_bytes(GGML_Q8_0, w.K) &&
                dsv41_lossless_q8_0::try_launch_dsv41_lossless_multirow_q8_0(q, w.ptr, x, y, M, w.N, w.K, 0,
                                                                             b70::kernel_plan::dsv41_plan()))
                return;
        }
        dsv41_graph_detail::project_dense(q, w, x, y, M, dense_xmx_);
    }

    // plan_stage and load_dense pin all stage dimensions and GGUF row sizes.
    bool try_dual_qkv(sycl::queue& q, const Stage& st) {
        using namespace dsv41_graph_detail;
        const auto& a = st.wq_a;
        const auto& kv = st.wkv;
        if (!can_fuse_dense(B_) || a.type != kv.type) return false;
        if (dense_xmx_)
            return a.type == GGML_Q8_0_P && dsv41_unsloth_bal::try_launch_q8p_dual_qkv(
                q, a.type, kv.type, a.ptr, kv.ptr, L_.cur, L_.qa, L_.kv_raw, B_, kQLora, kHeadDim, kEmbd);
        if (a.type == GGML_Q6_K)
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_dual_qkv_q6k(
                q, a.ptr, kv.ptr, L_.cur, L_.qa, L_.kv_raw, B_, 0, b70::kernel_plan::dsv41_plan());
        // Wave-22F: fused dual QKV preserves GemvMR (wq_a) and GemvKPar WG_SG=8 (wkv) FP32 order 0-ULP.
        return lossless_q8_dual_qkv_ && a.type == GGML_Q8_0 &&
               dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_qkv_q8_0(
                   q, a.ptr, kv.ptr, L_.cur, L_.qa, L_.kv_raw, B_, 0, b70::kernel_plan::dsv41_plan());
    }

    bool try_strided_woa(sycl::queue& q, const DevWeight& w) {
        using namespace dsv41_graph_detail;
        if (!can_fuse_dense(B_)) return false;
        if (dense_xmx_) {
            if (w.type == GGML_Q8_0_P)
                return dsv41_unsloth_bal::try_launch_q8p_strided_wo_a(
                    q, w.type, w.ptr, L_.attn, L_.cat, B_, kOLora, kOGroupIn, kOGroups);
            return w.type == GGML_Q6_K && dsv41_unsloth_bal::try_launch_q6k_xmx_strided_wo_a(
                q, w.type, w.ptr, L_.attn, L_.cat, B_, kOLora, kOGroupIn, kOGroups);
        }
        if (w.type == GGML_Q6_K)
            return dsv41_lossless_q6k::launch_dsv41_lossless_strided_woa_1launch_q6k(
                q, w.ptr, L_.attn, L_.cat, B_, b70::kernel_plan::dsv41_plan());
        return lossless_q8_mr_ && w.type == GGML_Q8_0 &&
               dsv41_lossless_q8_0::launch_dsv41_lossless_strided_woa_1launch_q8_0(
                   q, w.ptr, L_.attn, L_.cat, B_, b70::kernel_plan::dsv41_plan());
    }

    void attention(const Stage& st, int pos0) {
        using namespace dsv41_graph_detail;
        auto& q = devs_[size_t(owner_rank_)].q;
        const bool dual = try_dual_qkv(q, st);
        const bool fused = fast_dense_ && dsv41_attn::detail::valid_qkv_norm_rope_io(
            L_.qa, st.q_a_norm, L_.qr, L_.kv_raw, st.kv_norm, L_.kv, B_, pos0, 0, rms_eps_, nullptr, nullptr);
        if (!dual) project_dspark(q, st.wq_a, L_.cur, L_.qa, B_);
        if (fused) {
            if (!dual) project_dspark(q, st.wkv, L_.cur, L_.kv_raw, B_);
            dsv41_attn::launch_dsv41_qa_kv_norm_rope(
                q, L_.qa, st.q_a_norm, L_.qr, L_.kv_raw, st.kv_norm, L_.kv, B_, pos0, 0, rms_eps_, nullptr, nullptr);
        } else {
            dsv41_attn::rms_norm_f32(q, L_.qa, st.q_a_norm, L_.qr, B_, kQLora, rms_eps_);
        }
        // Wave-30F: wo_a overwrites cat only after the in-order queue has finished with the [B, 64] RoPE table.
        const bool q_roped = wqb_rope_ && dense_xmx_ && can_fuse_dense(B_) && st.wq_b.type == GGML_Q8_0_P &&
            dsv41_unsloth_bal::try_launch_q8p_wqb_rope(q, st.wq_b.type, st.wq_b.ptr, L_.qr, L_.q, L_.cat, B_, pos0, 0,
                                                       st.wq_b.N, st.wq_b.K);
        if (!q_roped) {
            project_dspark(q, st.wq_b, L_.qr, L_.q, B_);
            dsv41_attn::rope_last64_inplace_f32(q, L_.q, pos0, nullptr, B_, kHeads, kHeadDim, 0, true);
        }
        if (!fused) {
            if (!dual) project_dspark(q, st.wkv, L_.cur, L_.kv_raw, B_);
            dsv41_attn::rms_norm_f32(q, L_.kv_raw, st.kv_norm, L_.kv, B_, kHeadDim, rms_eps_);
            dsv41_attn::rope_last64_inplace_f32(q, L_.kv, pos0, nullptr, B_, 1, kHeadDim, 0, true);
        }
        dsv41_dspark::attend_dspark_block(q, st.ring, L_.q, L_.kv, st.attn_sinks, pos0, B_, L_.win_scratch, L_.attn);
        bool woa_done = try_strided_woa(q, st.wo_a);
#ifndef B70_XE_LPG
        if (!woa_done && dense_xmx_ && st.wo_a.type == GGML_Q8_0_P)
            woa_done = dsv41_prefill_fast::try_launch_q8p_grouped_wo_a(q, st.wo_a.ptr, L_.attn, L_.cat, B_);
#endif
        if (woa_done) {
            project_dspark(q, st.wo_b, L_.cat, L_.attn_out, B_);
            return;
        }
        project_attn_out_dense(q, st.wo_a, st.wo_b, L_.attn, L_.grp_in, L_.grp_out, L_.cat, L_.attn_out,
                               B_, dense_xmx_);
    }

    // Both EP paths keep IQ2_XXS in GGUF layout in both modes. The raw hit kernels preserve
    // the per-row FP32 dot order and apply the route weight once, after down.
    void run_local_experts(int s, int rank, const dsv41_ep::EpRankHit* hits, int n, const float* x, float* out) {
        using namespace dsv41_graph_detail;
        auto& q = devs_[size_t(rank)].q;
        const RankBufs& rb = L_.rank[size_t(rank)];
        const ExpertSlice& e = rb.experts[size_t(s)];
        if (n < 1 || n > B_ * kTopK) throw std::runtime_error("DSpark: invalid routed hit count");
        ScaleWeights32 small{};
        for (int j = 0; j < n; ++j) {
            const auto& h = hits[j];
            if (h.local_expert < 0 || h.local_expert >= e.count || h.token_idx < 0 || h.token_idx >= B_ ||
                !std::isfinite(h.weight))
                throw std::runtime_error("DSpark: invalid routed hit at stage " + std::to_string(s));
            small.w[j] = h.weight;
        }
        if (e.type == GGML_IQ2_XXS) {
            Dsv41HitPack36 pack{};
            for (int j = 0; j < n; ++j) {
                pack.local_expert[j] = uint16_t(hits[j].local_expert);
                pack.token_idx[j] = uint16_t(hits[j].token_idx);
                pack.weight[j] = hits[j].weight;
            }
            launch_dsv41_routed_hits_gate_up_clamp(q, e.type, e.gate, e.gate_bytes, e.up, e.up_bytes,
                x, rb.ex_a_batch, pack, n, B_, e.count, kFf, kEmbd, kSwigluClamp);
            launch_dsv41_routed_hits_down_scale(q, e.type, e.down, e.down_bytes, rb.ex_a_batch, out,
                pack, n, e.count, kEmbd, kFf);
            return;
        }
        for (int j = 0; j < n; ++j) {
            const size_t le = size_t(hits[j].local_expert);
            const float* xt = x + size_t(hits[j].token_idx) * kEmbd;
            dsv41_mxfp4::launch_mxfp4_gemm(q, e.gate + le * e.gate_bytes, xt, rb.ex_g, kFf, kEmbd, 1);
            dsv41_mxfp4::launch_mxfp4_gemm(q, e.up + le * e.up_bytes, xt, rb.ex_u, kFf, kEmbd, 1);
            dsv41::launch_dsv41_swiglu_clamp(q, rb.ex_g, rb.ex_u, rb.ex_a, size_t(kFf), kSwigluClamp);
            dsv41_mxfp4::launch_mxfp4_gemm(q, e.down + le * e.down_bytes, rb.ex_a, out + size_t(j) * kEmbd, kEmbd,
                                           kFf, 1);
        }
        launch_dsv41_scale_rows_f32(q, out, n, small, nullptr);
    }

    bool try_dual_shexp(sycl::queue& q, const Stage& st) {
        using namespace dsv41_graph_detail;
        const auto& gate = st.sh_gate;
        const auto& up = st.sh_up;
        if (!can_fuse_dense(B_) || gate.type != up.type) return false;
        if (dense_xmx_)
            return gate.type == GGML_Q8_0_P && dsv41_unsloth_bal::try_launch_q8p_dual_shexp_swiglu(
                q, gate.type, up.type, gate.ptr, up.ptr, L_.cur, L_.sh_a, kSwigluClamp, B_, kFf, kEmbd);
        return lossless_q8_mr_ && gate.type == GGML_Q8_0 &&
               dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_shexp_q8_0(
                   q, gate.ptr, up.ptr, L_.cur, L_.sh_a, kSwigluClamp, B_, kFf, kEmbd);
    }

    void ffn(int s) {
        using namespace dsv41_graph_detail;
        const Stage& st = active_stages()[size_t(s)];
        auto& q = devs_[size_t(owner_rank_)].q;
        const size_t slots = size_t(B_) * kTopK;
        auto* ids = reinterpret_cast<int32_t*>(L_.route_packet);
        auto* w = reinterpret_cast<float*>(L_.route_packet + dsv41_ep::ep6_router_id_bytes(slots));
        // FP32 router logits, sqrt(softplus) top-3 of 128 (+ exp_probs_b for selection), normalized, x 1.5.
        dsv41_attn::matmul_f32_f32acc(q, st.router, L_.cur, L_.router_logits, B_, dsv41_dspark::kExperts, kEmbd,
                                      nullptr, b70::env_flag("B70_DSV41_FAST_F32_MATMUL", true), fast_f32_gemm_);
        dsv41::launch_dsv41_route_topk(q, L_.router_logits, st.exp_probs_b, ids, w, B_, dsv41_dspark::kExperts,
                                       kTopK, w_scale_, 1e-20f);
        const auto read_packet = [&] {
            if (packet_pinned_) {
                dsv41_ep::read_ep6_router_packet_pinned(q, L_.route_packet, packet_pinned_, host_ids_.data(),
                                                        host_w_.data(), slots);
            } else {
                dsv41_ep::read_ep6_router_packet(q, L_.route_packet, host_packet_.data(), host_ids_.data(),
                                                 host_w_.data(), slots);
            }
        };
        const auto shared = [&] {
            if (!try_dual_shexp(q, st)) {
                project_dense(q, st.sh_gate, L_.cur, L_.sh_g, B_, dense_xmx_);
                project_dense(q, st.sh_up, L_.cur, L_.sh_u, B_, dense_xmx_);
                dsv41::launch_dsv41_swiglu_clamp(q, L_.sh_g, L_.sh_u, L_.sh_a, size_t(B_) * kFf, kSwigluClamp);
            }
            project_dspark(q, st.sh_down, L_.sh_a, L_.sh_out, B_);
        };
        if (!comm6_) {
            // EP-N: the shared expert finishes before the combine reads it (same queue, same order of sums).
            read_packet();
            // Wave-23G: shared() runs inside the exchange after norm_x left the owner (on_owner_after_fanout), so
            // it overlaps the peers' routed experts; it is still enqueued on q before the owner's combine.
            const auto plan = commn_->exchange_dspark(
                owner_rank_, B_, L_.cur, host_ids_.data(), host_w_.data(),
                [&](int rank, const dsv41_ep::EpRankHit* hits, int n, const float* x, float* out) {
                    run_local_experts(s, rank, hits, n, x, out);
                },
                L_.sh_out, L_.moe_out, shared);
            stats_.hits += plan.total_hits();
            return;
        }
        auto& comm_ = *comm6_;
        const bool overlap = comm_.overlap_enabled();
        if (comm_.can_gpu_route_dspark_ep6(B_)) {
            comm_.exchange_dspark_ep6_gpu(
                kOwner, B_, L_.cur, ids, w,
                [&](int rank, const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan, const float* xr, float* outr,
                    int max_hits) {
                    auto& qr = devs_[size_t(rank)].q;
                    const RankBufs& rb = L_.rank[size_t(rank)];
                    const ExpertSlice& e = rb.experts[size_t(s)];
                    if (max_hits != B_ * kTopK) throw std::runtime_error("DSpark: invalid GPU hit capacity");
                    if (e.type == GGML_IQ2_XXS) {
                        launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                            qr, e.type, e.gate, e.gate_bytes, e.up, e.up_bytes, xr, rb.ex_a_batch,
                            d_plan, max_hits, B_, e.count, kFf, kEmbd, kSwigluClamp);
                        launch_dsv41_routed_hits_down_scale_gpu_plan(
                            qr, e.type, e.down, e.down_bytes, rb.ex_a_batch, outr,
                            d_plan, max_hits, e.count, kEmbd, kFf);
                        return;
                    }
                    dsv41_mxfp4::launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(
                        qr, e.gate, e.gate_bytes, e.up, e.up_bytes, xr, rb.ex_a_batch, d_plan, max_hits, e.count,
                        kFf, kEmbd, B_, kSwigluClamp, b70::kernel_plan::dsv41_plan().dspark_fast_mxfp4);
                    dsv41_mxfp4::launch_mxfp4_routed_hits_down_scale_gpu_plan(
                        qr, e.down, e.down_bytes, rb.ex_a_batch, outr, d_plan, max_hits, e.count, kEmbd, kFf,
                        b70::kernel_plan::dsv41_plan().dspark_fast_mxfp4);
                },
                L_.sh_out, L_.moe_out, shared);
            stats_.hits += size_t(B_) * kTopK;
            return;
        }
        comm_.try_enqueue_preexport_x(kOwner, L_.cur, B_);
        read_packet();
        if (!overlap) shared();
        const auto plan = comm_.exchange_dspark_ep6(
            kOwner, B_, L_.cur, host_ids_.data(), host_w_.data(),
            [&](int rank, const dsv41_ep::EpRankHit* hits, int n, const float* x, float* out) {
                run_local_experts(s, rank, hits, n, x, out);
            },
            L_.sh_out, L_.moe_out, [&] { if (overlap) shared(); });
        stats_.hits += plan.total_hits();
    }

    // Same single-pass HC as a target block: attention collapses with the lagged pre (identity at stage 0), the FFN
    // with this stage's attention pre; the next stage (or the head) lags on this stage's FFN pre.
    void run_stage(int s, int pos0) {
        using namespace dsv41_graph_detail;
        const Stage& st = active_stages()[size_t(s)];
        auto& q = devs_[size_t(owner_rank_)].q;
        const uint32_t m = uint32_t(B_);
        const bool hc_single_pass = fast_dense_ && dense_xmx_ && fast_hc_ && hc_dpas_mix_;
        dsv41_hc::launch_dsv41_hc_mix_sinkhorn(q, L_.streams, st.hc_attn_fn, st.hc_attn_scale, st.hc_attn_base,
                                               L_.pre_a, L_.post_a, L_.comb_a, m, dsv41_hc::D, hc_eps_, hc_iters_,
                                               fast_hc_, hc_single_pass);
        dsv41_hc::launch_dsv41_hc_collapse_rmsnorm(q, L_.streams, L_.pre_prev, st.attn_norm, L_.cur, m, dsv41_hc::D,
                                                   rms_eps_, fast_hc_);
        attention(st, pos0);
        if (fast_dense_) {
            dsv41_hc::launch_dsv41_hc_post_combine_collapse_rmsnorm(
                q, L_.attn_out, L_.streams, L_.post_a, L_.comb_a, L_.pre_a, st.ffn_norm,
                L_.streams, L_.cur, m, dsv41_hc::D, rms_eps_, fast_hc_);
        } else {
            dsv41_hc::launch_dsv41_hc_post_combine(q, L_.attn_out, L_.streams, L_.post_a, L_.comb_a, L_.streams, m,
                                                   dsv41_hc::D, fast_hc_);
        }
        // Attention consumed the lagged pre. Its storage is free for the next stage.
        dsv41_hc::launch_dsv41_hc_mix_sinkhorn(q, L_.streams, st.hc_ffn_fn, st.hc_ffn_scale, st.hc_ffn_base,
                                               fast_dense_ ? L_.pre_prev : L_.pre_f, L_.post_f, L_.comb_f, m,
                                               dsv41_hc::D, hc_eps_, hc_iters_, fast_hc_, hc_single_pass);
        if (!fast_dense_)
            dsv41_hc::launch_dsv41_hc_collapse_rmsnorm(q, L_.streams, L_.pre_a, st.ffn_norm, L_.cur, m,
                                                       dsv41_hc::D, rms_eps_, fast_hc_);
        ffn(s);
        dsv41_hc::launch_dsv41_hc_post_combine(q, L_.moe_out, L_.streams, L_.post_f, L_.comb_f, L_.streams, m,
                                               dsv41_hc::D, fast_hc_);
        if (!fast_dense_) q.memcpy(L_.pre_prev, L_.pre_f, size_t(B_) * kHc * sizeof(float));
    }

    // ---- state -----------------------------------------------------------------------------------------------------
    std::vector<DeviceContext>& devs_;
    dsv41_ep::Dsv41Ep6Comm* comm6_ = nullptr;   // the measured six-card layout
    dsv41_ep::Dsv41EpComm* commn_ = nullptr;    // Wave-22U: every other placement
    dsv41_ep::Dsv41PlacementPlan ep_plan_{};
    int n_ranks_ = kRanks;
    int owner_rank_ = kOwner, embd_rank_ = kEmbdRank;
    RankRoles roles_{};
    bool embed_host_ = false;
    b70::TensorInfo tok_embd_host_{};        // --embed-host: the target's token_embd in its GGUF file
    size_t embd_row_bytes_ = 0;
    std::vector<uint8_t> embd_host_rows_;    // pageable [kBlockMax, row] raw rows
    Header header_;   // Upload::t points into header_.tensors
    int B_ = kBlockMax;
    bool last_has_conf_ = false;   // Wave-22D: host_tc_.conf is valid for the last draft_block
    bool dice_ = false, last_dice_ = false;   // Wave-30D: requested, and host_tc_'s dice fields valid for the last block
    float dice_min_gain_ = dsv41_dspark::kDiceMinGainDefault;
    DevWeight tok_embd_, output_w_;   // the target's, on ranks 4 and 5 (EP6); ptr null with --embed-host
    float rms_eps_ = 1e-20f, hc_eps_ = 1e-6f;
    int hc_iters_ = 20;
    bool row_invariant_ = true;
    bool dense_xmx_ = false;
    bool fast_dense_ = b70::env_flag("B70_DSV41_DSPARK_FAST_DENSE", true);
    bool hc_dpas_mix_ = b70::env_flag("B70_DSV41_HC_DPAS_MIX", true);
    bool lossless_q8_mr_ = b70::env_flag("B70_DSV41_LOSSLESS_Q8_MR", true);
    // Wave-30F: equal bits, but only 1.01x on Card 4 (its RoPE table is a launch of its own), so opt-in like the target's
    // B70_DSV41_Q8P_WQB_ROPE_DEC.
    bool wqb_rope_ = b70::env_flag("B70_DSV41_DSPARK_WQB_ROPE", false);
    bool lossless_q8_dual_qkv_ = b70::env_flag("B70_DSV41_LOSSLESS_Q8_DUAL_QKV", true);
    bool fast_q5k_decode_ = b70::env_flag("B70_DSV41_FAST_Q5K_DECODE", true);
    bool lossless_q6k_mr_ = b70::env_flag("B70_DSV41_LOSSLESS_Q6K_MR", true);
    bool q5k_decode_exact_order_ = b70::env_flag("B70_DSV41_Q5K_DECODE_EXACT_ORDER", false);
#ifndef B70_XE_LPG
    bool q8p_enabled_ = b70::env_flag("B70_DSV41_DSPARK_Q8P", true);
#endif
    bool fast_markov_ = b70::env_flag("B70_DSV41_DSPARK_FAST_MARKOV", true);
    const bool prof_on_ = b70::env_flag("B70_DSV41_DSPARK_PROF", false);
    double prof_t_ = 0.0;
    std::array<double, kProfParts> prof_s_{};
    std::array<uint64_t, kProfParts> prof_n_{};
    std::unique_ptr<dsv41_dspark::tp_head::Link> tp_link_;   // Wave-30C
    bool tp_head_copied_ = false;
    bool tp_head_live_ = false;
#ifndef B70_XE_LPG
    bool tp_head_warm_ = false;   // Wave-43A
#endif
    uint8_t* q8p_shadow_buf_ = nullptr;
    size_t q8p_shadow_bytes_ = 0;
    size_t graph_untracked_vram_ = 0;   // set_untracked_vram
    bool fast_hc_ = b70::env_flag("B70_DSV41_FAST_HC", true);
    bool fast_f32_gemm_ = b70::env_flag("B70_DSV41_FAST_F32_GEMM", true);
    float w_scale_ = 1.5f;
    ConfidenceStats confidence_{B_, env_flag("B70_DSV41_DSPARK_CONF_STATS", false)};
    int min_nd_ = 1;
    int tail_from_ = 3;
    float tail_p_min_ = 0.0f;
    float cum_p_min_ = 0.0f;
    bool user_min_nd_ = false, user_cum_p_min_ = false;   // Wave-23I: the offload policy leaves these alone
    uint64_t test_reject_every_ = 0;
    bool live_ = false;
    Layout L_{};
    std::array<std::vector<void*>, kMaxRanks> owned_{};
    std::array<size_t, kMaxRanks> bytes_{};
    std::vector<std::byte> host_packet_;
    std::byte* packet_pinned_ = nullptr;
    std::array<int32_t, size_t(kBlockMax) * kTopK> host_ids_{};
    std::array<float, size_t(kBlockMax) * kTopK> host_w_{};
    TokConf host_tc_{};
    Stats stats_{};
};

} // namespace b70
#endif // B70_SHARED_HOST_ONLY
