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

} // namespace b70
