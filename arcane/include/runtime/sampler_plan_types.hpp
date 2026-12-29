// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/sampler_plan_types.hpp — plain option values handed to the TP sampler.
// Env-free and SYCL-free, so kernel headers may include it. Defaults are the values an unset environment
// gives; runtime/sampler_plan_config.hpp fills this struct from the ARCANE_* variables.

#include <cstdint>

namespace b70 {

struct SamplerPlan {
    bool tp_bound_topk_candidates = true;    // ARCANE_TP_BOUND_TOPK_CANDIDATES: cap local candidates at min(top_k, kMaxCand)
    bool tp_batch_bisect = true;             // ARCANE_TP_BATCH_BISECT: batch contiguous unresolved rows in bisection probes
    bool tp_narrow_bisect = true;            // ARCANE_TP_NARROW_BISECT: bisect over the live global token-ID span only
    uint32_t sparse_mask_max = 256u;         // ARCANE_SPARSE_MASK_MAX: sparse gather cutoff (0 disables; read per call)
    bool json_mask_rank_local = false;       // ARCANE_JSON_MASK_RANK_LOCAL: slice single-row masks per rank ("1" only)
    bool tp_defer_penalty_wait = true;       // ARCANE_TP_DEFER_PENALTY_WAIT: drain rep-penalty/ban queues at row-max wait
};

} // namespace b70
