#pragma once
// models/model_graph.hpp — Thin common interface implemented by every architecture graph
// (single-sequence prefill/decode + optional wide-batch B<=32 multi-sequence decode).

#include "xe2_sampler.hpp"
#include "json_schema_mask.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// Wave-10C: ModelGraph::add_picture's default (no image encoder attached). The serve loop answers it with
// "@@ERR no_vision"; every other add_picture failure is a bad request (std::invalid_argument) or a failure.
struct NoVisionError : std::runtime_error {
    NoVisionError() : std::runtime_error("vision encoder not loaded") {}
};

struct PrefillCacheStats {
    size_t restored = 0;
    size_t evaluated = 0;
    double restore_ms = 0.0;
    double keep_ms = 0.0;
};

// Row 0 predicts from the committed prefix. Row m predicts *after* its
// ancestors and ver_toks[m]. The root input has already been emitted.
// Build on the sampling rank only. No draft ever steps the live cursor.
struct JsonVerifyPlan {
    uint32_t mask_bits = 0, mask_words = 0;
    json_schema::Mask masks;
    std::vector<uint8_t> valid;

    int rows() const noexcept { return static_cast<int>(valid.size()); }
    std::span<const uint32_t> row(int m) const {
        if (m < 0 || m >= rows()) throw std::out_of_range("json mask: verify row");
        return std::span<const uint32_t>(masks).subspan(size_t(m) * mask_words, mask_words);
    }

    static bool mask_has_bit(const json_schema::Mask& mask) noexcept {
        for (uint32_t w : mask) if (w) return true;
        return false;
    }

    JsonVerifyPlan() = default;
    JsonVerifyPlan(json_schema::Engine& root, uint32_t bits, int count)
        : mask_bits(bits), mask_words(sampler::mask_words(bits)) {
        if (count < 1) throw std::invalid_argument("json mask: invalid verify width");
        if (root.stopped()) return;
        const auto& m0 = root.allowed_mask();
        if (!mask_has_bit(m0)) return;
        sampler::validate_sampler_extent(uint32_t(count), mask_words, sizeof(uint32_t));
        masks.reserve(size_t(count) * mask_words);
        valid.reserve(count);
        append(m0, true);
    }

    // Before launching a linear verify, use rows() as M (zero if stopped).
    // Keep the correction row immediately before the first illegal/stop draft.
    void chain(const json_schema::Engine& root, const int32_t* ver_toks, int M) {
        if (!rows() || M == 1) return;
        auto cursor = root;
        for (int m = 1; m < M; ++m) {
            if (!cursor.step(ver_toks[m]) || cursor.stopped()) break;
            const auto& mask = cursor.allowed_mask();
            if (!mask_has_bit(mask)) break;
            append(mask, true);
        }
    }

    // Preserve the graph's row numbering for a tree. Exact acceptance cannot
    // enter a rejected edge and ends at a stop. Descendants get a harmless
    // root mask, never an allowed_mask() call on a stopped engine.
    template<class Parent>
    void tree(const json_schema::Engine& root, const int32_t* ver_toks, int M, Parent parent) {
        if (!rows()) return;
        std::vector<int> path;
        for (int m = 1; m < M; ++m) {
            path.clear();
            for (int i = m; i > 0; ) {
                path.push_back(i);
                const int p = parent(i);
                if (p < 0 || p >= i) throw std::invalid_argument("json mask: invalid tree parent");
                i = p;
            }
            auto cursor = root;
            bool ok = true;
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                if (!cursor.step(ver_toks[*it]) || cursor.stopped()) { ok = false; break; }
            }
            const json_schema::Mask* next_mask = nullptr;
            if (ok) {
                next_mask = &cursor.allowed_mask();
                if (!mask_has_bit(*next_mask)) ok = false;
            }
            if (ok) append(*next_mask, true);
            else {
                const size_t offset = masks.size();
                masks.resize(offset + mask_words);
                std::copy_n(masks.begin(), mask_words, masks.begin() + offset);
                valid.push_back(false);
            }
        }
    }

private:
    void append(const json_schema::Mask& mask, bool reachable) {
        if (mask.size() != mask_words) throw std::logic_error("json mask: vocabulary width mismatch");
        masks.insert(masks.end(), mask.begin(), mask.end());
        valid.push_back(reachable);
    }
};

class ModelGraph {
public:
    virtual ~ModelGraph() = default;

    // ---- Wave-10B sampling (shared/xe2_sampler.hpp). Default SamplingParams{} = greedy: every graph keeps
    // its exact argmax path unless sampling_active() (temperature > 0, repetition penalty or bans).
    // A graph returns true only once its logits paths honour sampling_active(); others refuse non-greedy S.
    virtual bool supports_sampling() const { return false; }
    // Graphs opt in only after wiring every target head (including verify).
    // Default graphs stay inactive and complete. Passing nullptr is J reset.
    virtual bool supports_json_schema() const { return false; }
    virtual bool json_active() const { return json_engine_ != nullptr; }
    virtual bool json_complete() const {
        return !json_engine_ || json_engine_->stopped() || json_engine_->accepting();
    }
    virtual void set_json_mode(std::unique_ptr<json_schema::Engine> engine, uint32_t mask_bits = 0) {
        if (engine && (!supports_json_schema() || !mask_bits))
            throw std::invalid_argument("json mask: unsupported graph or empty vocabulary");
        json_mask_bits_ = engine ? mask_bits : 0;
        json_engine_ = std::move(engine);
    }
    bool logits_selection_active() const { return sampling_active() || json_active(); }
    void json_reset() { if (json_engine_) json_engine_->reset(); }
    // The worker calls this once per emitted token, including EOS, after
    // selection/verification. F and rejected or unrequested drafts never commit.
    void json_commit(int32_t token) {
        if (json_engine_ && (token < 0 || !json_engine_->step(uint32_t(token)))) throw sampler::JsonDeadEnd();
    }
    JsonVerifyPlan json_verify_plan(const int32_t* ver_toks, int M) const {
        if (!json_engine_) return {};
        JsonVerifyPlan plan(*json_engine_, json_mask_bits_, M);
        plan.chain(*json_engine_, ver_toks, M);
        return plan;
    }
    template<class Parent>
    JsonVerifyPlan json_tree_plan(const int32_t* ver_toks, int M, Parent parent) const {
        if (!json_engine_) return {};
        JsonVerifyPlan plan(*json_engine_, json_mask_bits_, M);
        plan.tree(*json_engine_, ver_toks, M, parent);
        return plan;
    }
    virtual bool supports_vision() const { return false; }
    virtual bool supports_video() const { return false; }
    // Wave-10C model-agnostic pictures (serve `I <key> <w> <h> <rgb file>`): encode an 8-bit RGB file (w x h, rows
    // top first) with the graph's image encoder and register its rows; `reply` gets the "@@IMG ..." line. A graph
    // with an encoder overrides both; prompt ids >= vocab are accepted only where is_picture() says so.
    virtual void add_picture(int /*key*/, int /*w*/, int /*h*/, const std::string& /*rgb_path*/, std::string& /*reply*/) {
        throw NoVisionError();
    }
    virtual void add_video(int /*key*/, int /*n_frames*/, int /*w*/, int /*h*/,
                           const std::string& /*rgb_path*/, std::string& /*reply*/) {
        throw NoVisionError();
    }
    virtual bool is_picture(int32_t /*tok*/) const noexcept { return false; }
    virtual void set_sampling(const sampler::SamplingParams& p) {
        sampling_ = p;
        sampling_.banned_tokens = nullptr;   // not owned; the serve protocol carries no ban list
        sampling_.n_banned = 0;
    }
    virtual const sampler::SamplingParams& get_sampling() const { return sampling_; }
    static bool sampling_needed(const sampler::SamplingParams& p) noexcept {
        return !p.is_greedy() || p.has_rep() || (p.banned_tokens && p.n_banned > 0);
    }
    bool sampling_active() const noexcept { return sampling_needed(sampling_); }
    // Tokens fed to the model in this sequence (prompt + committed generation), maintained by
    // UniversalEngine only while sampling_active(); the repetition window is its tail.
    std::vector<int32_t> sampling_history;
    void sampling_history_append(const int32_t* t, size_t n) {
        if (!sampling_active() || !t || !n) return;
        sampling_history.insert(sampling_history.end(), t, t + n);
        const int32_t last_n = sampling_.repetition_last_n;
        if (last_n >= 0 && sampling_history.size() > 2 * static_cast<size_t>(last_n) + 4096)
            sampling_history.erase(sampling_history.begin(),
                                   sampling_history.end() - static_cast<std::ptrdiff_t>(last_n));
    }
    // Penalty window for one verify row: history tail + that row's draft ancestors (in order).
    std::vector<int32_t> sampling_row_history(const int32_t* anc = nullptr, size_t n_anc = 0) const {
        std::vector<int32_t> h;
        if (!sampling_.has_rep()) return h;
        const int32_t last_n = sampling_.repetition_last_n;
        const size_t keep = last_n < 0 ? sampling_history.size()
                                       : std::min(sampling_history.size(), static_cast<size_t>(last_n));
        h.assign(sampling_history.end() - static_cast<std::ptrdiff_t>(keep), sampling_history.end());
        if (anc && n_anc) h.insert(h.end(), anc, anc + n_anc);
        return h;
    }
    virtual void reset() = 0;
    virtual int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) = 0;
    virtual int current_pos() const = 0;
    virtual size_t total_vram_bytes() const = 0;
    virtual int max_prefill_chunk() const { return 256; }
    // Hint from prefill() that at least `n_future_tokens` more prompt tokens will be fed
    // immediately before any generation/draft step; graphs with finite drafter KV windows
    // (e.g. Qwen4 DFlash-2) may skip populating drafter context rows outside that window.
    virtual void set_prefill_future_tokens(int /*n_future_tokens*/) {}
    // Optional graph-managed prompt prefill with host-RAM prefix reuse and request-end state keep.
    virtual void set_serve_mode(bool /*serve*/) {}
    virtual bool supports_host_prefill() const { return false; }
    virtual int32_t prefill_tokens(const int32_t* /*tokens*/, size_t /*n*/, int /*max_chunk*/) { return -1; }
    virtual PrefillCacheStats last_prefill_stats() const { return {}; }
    virtual void finish_request() {}

    // Optional built-in Multi-Token Prediction (MTP) speculative decoding (e.g. Qwen4 blk.40)
    virtual bool supports_mtp() const { return false; }
    virtual int mtp_draft_count() const { return 0; }
    virtual bool mtp_is_adaptive() const { return false; }
    virtual float mtp_tau_step() const { return 0.0f; }
    virtual float mtp_tau_cum() const { return 0.0f; }
    virtual bool supports_prompt_lookup() const { return false; }
    // Speculative-decode kind ("mtp", "dflash2", "lookup", "none") and per-request acceptance stats on stderr.
    virtual const char* spec_kind() const { return supports_mtp() ? "mtp" : "none"; }
    virtual void set_spec_stats(bool /*on*/) {}
    virtual bool set_runtime_option(const std::string& /*key*/, int /*val*/) { return false; }
    // Wave-8E quality/speed mode (0 lossless, 1 balanced, 2 speed; see shared/dispatch_m.hpp).
    // speed_topk / speed_delta are the speed-mode settings (< 0 keeps the stored value; speed_topk 0 =
    // every expert); they become active only in mode 2. The KV format is fixed at allocation, so graphs
    // without MoE pruning or speculative decoding accept lossless and balanced and refuse speed.
    virtual bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) {
        return mode == 0 || mode == 1;
    }
    virtual int active_moe_top_k() const { return 0; }        // 0 = the model's own expert count
    virtual float active_speed_delta() const { return 0.0f; } // 0 = exact greedy acceptance
    // Wave-8G: TP decode allreduce wire currently in force ("f32" everywhere except Qwen4's BF16 wire).
    virtual const char* decode_wire_active() const { return "f32"; }
    virtual void decode_step_mtp(
        int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
        int* out_drafted = nullptr, int* out_accepted = nullptr,
        const std::vector<int32_t>* /*stop_ids*/ = nullptr
    ) {
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0) {
            out_tokens.clear();
            return;
        }
        out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
    }

    // Wide-batch concurrent multi-sequence decode (B <= 32 sequences with independent KV slots & positions).
    // Linear projections batch across M = B (engaging Xe2 XMX DPAS for B >= 8!).
    virtual bool supports_wide_batch() const { return false; }
    virtual int max_wide_slots() const { return 1; }
    virtual int slot_ctx_limit() const { return 0; }
    virtual void forward_wide_batch(
        const int32_t* /*tokens*/,
        const int32_t* /*slots*/,
        const int32_t* /*pos_arr*/,
        int /*B*/,
        int32_t* /*out_next_tokens*/
    ) {
        throw std::runtime_error("Wide-batch multi-sequence decode not implemented for this graph");
    }
    // Wave-14A (#128 arm A): needs_logits[b] == 0 marks a row whose next token is discarded (a non-final prompt
    // row). A graph may skip its head when no row needs logits and then writes -1 for every row. nullptr = all
    // rows need logits. The default ignores the mask, so every graph keeps its exact W behaviour.
    virtual bool supports_wide_mask() const { return false; }
    virtual void forward_wide_batch_masked(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                                           int B, const uint8_t* needs_logits, int32_t* out_tokens) {
        (void)needs_logits;
        forward_wide_batch(tokens, slots, pos_arr, B, out_tokens);
    }
    // Wave-14A (#128 arm B): feed M contiguous prompt tokens [pos0, pos0 + M) to one wide slot without touching
    // any other slot. Returns the next token after the last row when compute_logits, else -1.
    virtual bool supports_slot_prefill() const noexcept { return false; }
    virtual int32_t prefill_slot_chunk(int /*slot*/, int /*pos0*/, const int32_t* /*tokens*/, int /*M*/,
                                       bool /*compute_logits*/) {
        throw std::runtime_error("slot prefill unsupported");
    }
    virtual bool supports_wide_mtp() const { return false; }
    // Each output row contains the verified continuation for its input slot.
    // The optional counts are totals across this call's slots.
    virtual void forward_wide_batch_mtp(
        const int32_t* /*cur_tokens*/, const int32_t* /*slots*/, const int32_t* /*pos_arr*/,
        const int32_t* /*max_new_arr*/, int /*B*/, std::vector<std::vector<int32_t>>& /*out_tokens*/,
        int* /*out_drafted*/ = nullptr, int* /*out_accepted*/ = nullptr
    ) {
        throw std::runtime_error("Wide-batch MTP not implemented for this graph");
    }

protected:
    sampler::SamplingParams sampling_{};
    std::unique_ptr<json_schema::Engine> json_engine_;
    uint32_t json_mask_bits_ = 0;
#if defined(B70_SAMPLER_HAS_SYCL)
    // Call inside the graph's rank-0 try/abort region when peers are waiting.
    // A single final prompt/decode row borrows the cached mask without copying.
    // Verify heads can sample all rows at once or one row at a time.
    void sample_target_rows_tp(const std::vector<sampler::RankLogits>& ranks, uint32_t M, const uint64_t* abs_pos,
                               const std::vector<std::vector<int32_t>>& hist, uint32_t* out,
                               const JsonVerifyPlan* plan = nullptr, uint32_t first = 0) {
        if (!json_active()) {
            sampler::sample_rows_tp(ranks, M, sampling_, abs_pos, hist, out, &sampler_scratch_);
            return;
        }
        if (json_engine_->stopped()) throw sampler::JsonDeadEnd();
        const uint32_t words = sampler::mask_words(json_mask_bits_);
        std::span<const uint32_t> masks;
        if (plan) {
            if (plan->mask_bits != json_mask_bits_ || uint64_t(first) + M > uint32_t(plan->rows()))
                throw std::invalid_argument("json mask: verify plan does not cover target rows");
            masks = std::span<const uint32_t>(plan->masks).subspan(size_t(first) * words);
        } else {
            if (M != 1 || first) throw std::invalid_argument("json mask: missing verify plan");
            masks = json_engine_->allowed_mask();
        }
        sampler::apply_mask_and_sample_rows_tp(ranks, M, sampling_, abs_pos, hist, masks, words, json_mask_bits_,
                                                out, &sampler_scratch_);
    }
    // Pick for one full-vocab logits row on one queue (logits are penalized in place).
    // pos_after = sequence length after this row's token, so the row samples at abs_pos = pos_after - 1.
    int32_t sample_last_row_1rank(sycl::queue& q, float* logits, int vocab, int pos_after,
                                  const JsonVerifyPlan* plan = nullptr, uint32_t row = 0) {
        const uint64_t pos = static_cast<uint64_t>(std::max(pos_after - 1, 0));
        const std::vector<std::vector<int32_t>> hist{sampling_row_history()};
        uint32_t tok = 0;
        sample_target_rows_tp({{&q, logits, static_cast<uint32_t>(vocab), 0}}, 1, &pos, hist, &tok, plan, row);
        return tok == sampler::kNoToken ? 0 : static_cast<int32_t>(tok);
    }
    // Wave-10C: grow-only device scratch for every sampled step of this graph (no per-step malloc/free). Each rank
    // entry holds a queue handle, so destruction after the derived graph's queues is safe; a graph may call
    // release_sampler_scratch() earlier (e.g. before tearing down its own device state).
    sampler::SamplerScratch sampler_scratch_;
    void release_sampler_scratch() noexcept { sampler_scratch_.release(); }
#endif
};

} // namespace b70
