#pragma once

// Host-only C++17 policy, scratch-budget guard, and decode-first layer-slice state machine
// for K1 (`--prefill-layer-slice`). Zero SYCL, zero Level Zero, zero getenv().
// Stash sizing includes h_residual (max_tau_p * active_streams * hidden_dim * elem_bytes)
// plus d_token_ids / d_positions / d_pos_mask (3 * max_tau_p * 4 B) and optional PLE stash,
// capped at <= 12 MiB (12,582,912 B) with checked size_t arithmetic. Callers can pass a
// tighter cap to validate_slice_scratch, but never bypass the 12 MiB hard gate.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace b70::prefill_slice {

constexpr size_t kMaxSliceScratchBytes = 12u * 1024u * 1024u; // 12 MiB hard gate
constexpr uint32_t kSliceTileTokens = 64u;                    // Xe2 DPAS 64-row M-tile

struct PrefillWatermarks {
    uint32_t committed_pos = 0;
    uint32_t staging_pos = 0;
    uint32_t swa_head_commit = 0;
    uint32_t alloc_blocks_pre = 0;
    bool has_gdn_ckpt = false;
    bool gdn_dirty = false;
};

enum class Phase : uint8_t { Idle, MidLayers, Aborting };

struct SliceScratchSpec {
    size_t max_tau_p = 0;
    size_t active_streams = 1; // 1 standard, C_hc for hyper-connected (e.g. qwen4exp = 4)
    size_t hidden_dim = 0;
    size_t elem_bytes = 4;     // 4 for live float* d_x, 2 for BF16/FP16 stash
    size_t ple_dim = 0;        // optional Gemma-4 PLE stash per row
    size_t ple_elem_bytes = 2;
};

inline bool compute_slice_scratch_bytes(const SliceScratchSpec& s, size_t& out_bytes) noexcept {
    auto mul_checked = [](size_t a, size_t b, size_t& r) -> bool {
        if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) return false;
        r = a * b;
        return true;
    };
    auto add_checked = [](size_t a, size_t b, size_t& r) -> bool {
        if (b > (std::numeric_limits<size_t>::max)() - a) return false;
        r = a + b;
        return true;
    };
    if (s.max_tau_p == 0 || s.active_streams == 0 || s.hidden_dim == 0 ||
        (s.elem_bytes != 2 && s.elem_bytes != 4) ||
        (s.ple_dim > 0 && (s.ple_elem_bytes != 2 && s.ple_elem_bytes != 4))) {
        return false;
    }
    size_t h_elems = 0, h_bytes = 0, meta_bytes = 0, ple_elems = 0, ple_bytes = 0, total = 0;
    if (!mul_checked(s.max_tau_p, s.active_streams, h_elems)) return false;
    if (!mul_checked(h_elems, s.hidden_dim, h_elems)) return false;
    if (!mul_checked(h_elems, s.elem_bytes, h_bytes)) return false;
    if (!mul_checked(s.max_tau_p, 3u * sizeof(uint32_t), meta_bytes)) return false;
    if (s.ple_dim > 0) {
        if (!mul_checked(s.max_tau_p, s.ple_dim, ple_elems)) return false;
        if (!mul_checked(ple_elems, s.ple_elem_bytes, ple_bytes)) return false;
    }
    if (!add_checked(h_bytes, meta_bytes, total)) return false;
    if (!add_checked(total, ple_bytes, total)) return false;
    out_bytes = total;
    return true;
}

inline bool validate_slice_scratch(const SliceScratchSpec& s, size_t& out_bytes,
                                   size_t cap = kMaxSliceScratchBytes) noexcept {
    if (!compute_slice_scratch_bytes(s, out_bytes)) return false;
    const size_t hard_limit = std::min(cap, kMaxSliceScratchBytes);
    return out_bytes <= hard_limit;
}

// cli_k: -1 auto, 0 off, >0 explicit layer-slice width.
inline uint32_t select_prefill_layer_slice(int cli_k, size_t active_decoders,
                                           uint32_t prefill_ctx_len, bool arch_slice_safe) noexcept {
    if (!arch_slice_safe) return 0u;
    if (cli_k >= 0) return static_cast<uint32_t>(cli_k);
    if (active_decoders == 0) return 0u;
    return (prefill_ctx_len >= 4096u) ? 2u : 4u;
}

inline uint32_t snap_chunk_tokens(uint32_t remaining, uint32_t r_decode_rows,
                                 uint32_t tau_budget, size_t active_decoders,
                                 uint32_t ctx_len) noexcept {
    uint64_t tb = static_cast<uint64_t>(tau_budget);
    if (active_decoders == 0 && ctx_len > 8192u && tb < 2048u) tb = 2048u;
    const uint64_t avail = (tb > r_decode_rows) ? (tb - static_cast<uint64_t>(r_decode_rows))
                                               : static_cast<uint64_t>(kSliceTileTokens);
    const uint64_t cap = (std::max)(static_cast<uint64_t>(kSliceTileTokens),
                                    avail & ~static_cast<uint64_t>(kSliceTileTokens - 1u));
    const uint64_t out = (std::min)(static_cast<uint64_t>(remaining), cap);
    return static_cast<uint32_t>(out);
}

struct SliceStepPlan {
    bool run_slice = false;
    bool last_slice = false;
    uint32_t l_start = 0;
    uint32_t l_end = 0;
};

// Decode-first layer-slice state machine + dual-watermark abort bookkeeping.
// Caller owns GPU execution and slot state; this object owns legal phase transitions,
// watermark commits, GDN dirty tracking and monotonic layer progress.
// Lifecycle per slice:
//   1. plan_slice_after_decode(): pure plan (records pending plan; next_layer/gdn_dirty unchanged).
//   2. begin_slice_execution(): BEFORE touching GPU/recurrent state, conservatively sets
//      wm.gdn_dirty = true and pre-reserves progress_layers so ack is non-throwing.
//   3. ack_slice_executed(): ONLY after full slice completion advances next_layer and appends
//      to progress_layers. If execution fails midway, wm.gdn_dirty is already true so abort
//      restores/invalidates the recurrent checkpoint, and next_layer was never advanced.
// Model identity (model_has_gdn at begin(), num_layers at begin()/first plan) is bound for
// the duration of one prefill: inconsistent later arguments are rejected without mutating state.
struct PrefillSliceController {
    Phase phase = Phase::Idle;
    uint32_t next_layer = 0;
    uint32_t valid_toks = 0;
    uint32_t tau_p = 0;
    bool cancel_req = false;
    bool allow_gdn_ckpt = false;
    PrefillWatermarks wm{};
    std::vector<uint32_t> progress_layers;

    // Allocated scratch token-row capacity (0 = caller did not declare a row limit).
    uint32_t max_tau_p_capacity = 0;

    bool configure_scratch(const SliceScratchSpec& spec) noexcept {
        size_t bytes = 0;
        if (!validate_slice_scratch(spec, bytes)) return false;
        scratch_spec_ = spec;
        has_scratch_spec_ = true;
        max_tau_p_capacity = spec.max_tau_p > (std::numeric_limits<uint32_t>::max)()
                                 ? (std::numeric_limits<uint32_t>::max)()
                                 : static_cast<uint32_t>(spec.max_tau_p);
        return true;
    }

    bool begin(uint32_t start_pos, uint32_t n_valid_toks, uint32_t tile_pad,
               uint32_t swa_head_commit, uint32_t alloc_blocks_pre,
               bool save_gdn_ckpt, bool model_has_gdn) {
        if (phase != Phase::Idle || n_valid_toks == 0) return false;
        const uint64_t n64 = static_cast<uint64_t>(n_valid_toks);
        const uint64_t pad = static_cast<uint64_t>((std::max)(1u, tile_pad));
        const uint64_t tau64 = ((n64 + pad - 1ULL) / pad) * pad;
        if (tau64 == 0 || tau64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        const uint64_t end64 = static_cast<uint64_t>(start_pos) + n64;
        if (end64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) return false;
        const uint32_t tau32 = static_cast<uint32_t>(tau64);
        if (max_tau_p_capacity != 0 && tau32 > max_tau_p_capacity) return false;
        if (has_scratch_spec_) {
            SliceScratchSpec s = scratch_spec_;
            s.max_tau_p = tau32;
            size_t bytes = 0;
            if (!validate_slice_scratch(s, bytes)) return false;
        }

        // All validation passed: mutate controller state once.
        valid_toks = n_valid_toks;
        tau_p = tau32;
        next_layer = 0;
        cancel_req = false;
        allow_gdn_ckpt = save_gdn_ckpt;
        has_pending_plan_ = false;
        slice_execution_started_ = false;
        pending_plan_ = SliceStepPlan{};
        planned_num_layers_ = 0;
        has_bound_model_ = true;
        bound_model_has_gdn_ = model_has_gdn;
        has_bound_num_layers_ = false;
        bound_num_layers_ = 0;

        wm.committed_pos = start_pos;
        wm.staging_pos = static_cast<uint32_t>(end64);
        wm.swa_head_commit = swa_head_commit;
        wm.alloc_blocks_pre = alloc_blocks_pre;
        wm.has_gdn_ckpt = save_gdn_ckpt && model_has_gdn;
        wm.gdn_dirty = false;

        phase = Phase::MidLayers;
        progress_layers.clear();
        return true;
    }

    void request_cancel() noexcept { cancel_req = true; }

    // Call at tick entry before decode. Returns true when an immediate pre-decode abort
    // transition was entered (caller must run abort cleanup then call finish_abort()).
    bool poll_abort_before_decode() noexcept {
        if (phase == Phase::MidLayers && cancel_req) {
            phase = Phase::Aborting;
            has_pending_plan_ = false;
            slice_execution_started_ = false;
            pending_plan_ = SliceStepPlan{};
            return true;
        }
        return false;
    }

    // Call AFTER decode work has run on this tick (decode-first priority).
    // Plans [l_start, l_end) WITHOUT mutating next_layer / wm.gdn_dirty / progress_layers;
    // caller must call begin_slice_execution() before GPU execution, then ack_slice_executed().
    SliceStepPlan plan_slice_after_decode(uint32_t num_layers, int cli_k,
                                          size_t active_decoders, uint32_t ctx_len,
                                          bool arch_slice_safe, bool model_has_gdn) {
        SliceStepPlan plan{};
        if (phase != Phase::MidLayers || cancel_req || num_layers == 0 || has_pending_plan_) return plan;
        // Reject model-identity mismatches WITHOUT overwriting num_layers or touching gdn_dirty.
        if (has_bound_model_ && model_has_gdn != bound_model_has_gdn_) return plan;
        if (has_bound_num_layers_ && num_layers != bound_num_layers_) return plan;
        const uint32_t K = select_prefill_layer_slice(cli_k, active_decoders, ctx_len, arch_slice_safe);
        const uint32_t l_start = (std::min)(next_layer, num_layers);
        const uint32_t l_end = (K == 0u) ? num_layers
                                         : (K >= num_layers - l_start ? num_layers : l_start + K);
        if (l_start >= l_end) return plan;

        // Reserve worst-case slice count storage BEFORE execution so ack never allocates.
        try {
            if (progress_layers.capacity() < static_cast<size_t>(num_layers)) {
                progress_layers.reserve(static_cast<size_t>(num_layers));
            }
        } catch (...) {
            return SliceStepPlan{};
        }
        if (!has_bound_model_) {
            has_bound_model_ = true;
            bound_model_has_gdn_ = model_has_gdn;
        }
        if (!has_bound_num_layers_) {
            has_bound_num_layers_ = true;
            bound_num_layers_ = num_layers;
        }
        plan.run_slice = true;
        plan.l_start = l_start;
        plan.l_end = l_end;
        plan.last_slice = (l_end == num_layers);
        pending_plan_ = plan;
        pending_model_has_gdn_ = model_has_gdn;
        planned_num_layers_ = num_layers;
        has_pending_plan_ = true;
        slice_execution_started_ = false;
        return plan;
    }

    // Call IMMEDIATELY BEFORE GPU/recurrent slice execution. Non-throwing; marks gdn_dirty
    // conservatively up front so a mid-slice failure triggers checkpoint restore/invalidation.
    bool begin_slice_execution() noexcept {
        if (phase != Phase::MidLayers || !has_pending_plan_ || slice_execution_started_) return false;
        if (progress_layers.capacity() < progress_layers.size() + 1u) {
            try {
                progress_layers.reserve(progress_layers.size() + 16u);
            } catch (...) {
                return false;
            }
        }
        slice_execution_started_ = true;
        wm.gdn_dirty = true;
        return true;
    }

    // Call ONLY AFTER the full planned slice completed successfully. Non-throwing and
    // transactional: storage was reserved in plan/begin_slice_execution before execution.
    bool ack_slice_executed() noexcept {
        if (phase != Phase::MidLayers || !has_pending_plan_ || !slice_execution_started_) return false;
        if (progress_layers.capacity() < progress_layers.size() + 1u) return false;
        progress_layers.push_back(pending_plan_.l_end);
        next_layer = pending_plan_.l_end;
        wm.gdn_dirty = pending_model_has_gdn_;
        has_pending_plan_ = false;
        slice_execution_started_ = false;
        pending_plan_ = SliceStepPlan{};
        return true;
    }

    // Commit staging watermark ONLY for a fully executed, non-cancelled prefill in MidLayers.
    bool complete_prefill() noexcept {
        if (phase != Phase::MidLayers || cancel_req || has_pending_plan_ ||
            planned_num_layers_ == 0 || next_layer < planned_num_layers_) {
            return false;
        }
        wm.committed_pos = wm.staging_pos;
        wm.gdn_dirty = false;
        next_layer = 0;
        valid_toks = 0;
        tau_p = 0;
        cancel_req = false;
        planned_num_layers_ = 0;
        slice_execution_started_ = false;
        phase = Phase::Idle;
        return true;
    }

    // Reset volatile staging bookkeeping after caller restored/invalidated slot state.
    void finish_abort() noexcept {
        wm.staging_pos = wm.committed_pos;
        wm.gdn_dirty = false;
        next_layer = 0;
        valid_toks = 0;
        tau_p = 0;
        cancel_req = false;
        has_pending_plan_ = false;
        slice_execution_started_ = false;
        pending_plan_ = SliceStepPlan{};
        planned_num_layers_ = 0;
        phase = Phase::Idle;
    }

private:
    bool has_pending_plan_ = false;
    bool slice_execution_started_ = false;
    bool pending_model_has_gdn_ = false;
    bool has_bound_model_ = false;
    bool bound_model_has_gdn_ = false;
    bool has_bound_num_layers_ = false;
    uint32_t bound_num_layers_ = 0;
    SliceStepPlan pending_plan_{};
    uint32_t planned_num_layers_ = 0;
    bool has_scratch_spec_ = false;
    SliceScratchSpec scratch_spec_{};
};

// Roll back block-allocation growth made for staging KV pages, without underflowing
// aggregate pool counters.
inline void release_uncommitted_blocks(uint32_t& slot_blocks, uint32_t& used_blocks,
                                       uint32_t committed_blocks) noexcept {
    if (slot_blocks > committed_blocks) {
        const uint32_t delta = slot_blocks - committed_blocks;
        used_blocks = (used_blocks >= delta) ? (used_blocks - delta) : 0u;
        slot_blocks = committed_blocks;
    }
}

} // namespace b70::prefill_slice
