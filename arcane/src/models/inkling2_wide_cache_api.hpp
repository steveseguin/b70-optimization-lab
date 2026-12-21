#pragma once
#include <cstdint>

namespace b70 {

class ModelGraphBase;

bool inkling2_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept;
bool inkling2_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                       int lcp_hint, int& out_restored, int& out_lcp_target);

} // namespace b70
