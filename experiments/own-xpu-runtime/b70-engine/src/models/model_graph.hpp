#pragma once
// models/model_graph.hpp — Thin common interface implemented by every architecture graph
// (single-sequence prefill/decode + optional wide-batch B<=32 multi-sequence decode).

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct PrefillCacheStats {
    size_t restored = 0;
    size_t evaluated = 0;
    double restore_ms = 0.0;
    double keep_ms = 0.0;
};

class ModelGraph {
public:
    virtual ~ModelGraph() = default;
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
    // Speculative-decode kind ("mtp", "dflash2", "none") and per-request acceptance stats on stderr (Wave-8B).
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
};

} // namespace b70
