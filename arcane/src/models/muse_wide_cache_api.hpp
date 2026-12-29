#pragma once
// Wave-P1B: what the CLI needs of a Muse graph with --slots 2..16 beyond ModelGraphBase. Any other graph, and any on Xe-LPG, supports neither.
#include <cstdint>

namespace b70 {

class ModelGraphBase;
namespace sampler { struct SamplingParams; }

// Serve `WR`. False: not supported, and nothing has changed.
bool muse_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept;
bool muse_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                   int lcp_hint, int& out_restored, int& out_lcp_target);

// Serve `WS`. The setters throw where the first one is false.
bool muse_supports_wide_sampling(const ModelGraphBase* g) noexcept;
void muse_set_slot_sampling(ModelGraphBase* g, int slot, const sampler::SamplingParams& p);
void muse_reset_slot_sampling(ModelGraphBase* g, int slot);

} // namespace b70
