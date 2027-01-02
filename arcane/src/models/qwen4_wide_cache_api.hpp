#pragma once
#include <cstdint>

namespace b70 {

class ModelGraphBase;
struct WidePrefixRestoreResult {
    int restored = 0;
    int lcp_target = 0;
    bool supported = false;
};

bool qwen4_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept;
WidePrefixRestoreResult qwen4_restore_wide_slot_prefix(
    ModelGraphBase* g, int slot, const int32_t* tokens, int n, int lcp_hint);

// Serve `WCS` / `WCA` (K1 phase 2, B70_PREFILL_LAYER_SLICE=N): a WC chunk in steps of N trunk layers, the first of which goes on through
// the last per-layer-embedding layer. Each call runs the next slice and waits for it, so W / WN / WM may run on other slots before the
// next one. Every call repeats slot, pos0, M and compute_logits; tokens may be null from the second call on, otherwise they must be the
// same too. Until out.done the slot counts pos0 rows.
struct Qwen4PrefillSliceStepResult {
    bool done = false;
    int32_t next_token = -1;   // done and compute_logits only
    int next_layer = 0;        // layers run so far
    int total_layers = 0;
    bool refused = false;      // nothing has changed: the session and an active slice go on. refused_msg (NUL-terminated) says why
    char refused_msg[192] = {};
};
bool qwen4_supports_prefill_slice(const ModelGraphBase* g) noexcept;
// False: not supported, and nothing has changed. An exception drops the chunk: the slot is back at pos0. W / WN / WM / WC / WR / F that
// meet an active slice throw std::invalid_argument starting with kQwen4ActiveSliceText, before they change anything.
inline constexpr char kQwen4ActiveSliceText[] = "Qwen4: slot has an active prefill slice";
bool qwen4_prefill_slot_slice_step(ModelGraphBase* g, int slot, int pos0, const int32_t* tokens, int M, bool compute_logits,
                                   Qwen4PrefillSliceStepResult& out);
// Drops the active chunk and puts its slot back to pos0 rows, recurrent state included. False: there was none.
bool qwen4_abort_prefill_slot_slice(ModelGraphBase* g) noexcept;
// Same as qwen4_abort_prefill_slot_slice(), plus sets *rollback_failed = true when recurrent-state restore failed and caller must R.
bool qwen4_abort_prefill_slot_slice_checked(ModelGraphBase* g, bool* rollback_failed) noexcept;
bool qwen4_has_active_prefill_slice(const ModelGraphBase* g) noexcept;

} // namespace b70
