// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/sampler_plan_config.hpp — host-side parsing of the ARCANE_* sampler options.
// Kernel headers under kernels/ never include this file; callers pass SamplerPlan as an argument.
//
// Each reader keeps the lifetime and spelling rules of the former readers in xe2_sampler.hpp:
//   latched  : read once per process, at the first call (static const)
//   per call : read again on every call (ARCANE_SPARSE_MASK_MAX only, so tests may toggle it between launches)

#include "sampler_plan_types.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace b70 {

// ARCANE_TP_BOUND_TOPK_CANDIDATES, latched. Default on; "0" or "false" turn it off.
inline bool tp_bound_topk_candidates_enabled() noexcept {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_BOUND_TOPK_CANDIDATES");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// ARCANE_TP_BATCH_BISECT, latched. Default on.
inline bool tp_batch_bisect_enabled() noexcept {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_BATCH_BISECT");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// ARCANE_TP_NARROW_BISECT, latched. Default on.
inline bool tp_narrow_bisect_enabled() noexcept {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_NARROW_BISECT");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// ARCANE_SPARSE_MASK_MAX, per call (NOT latched). Unset/empty -> 256; "false"/"off" -> 0;
// base-10 strtol with full consumption and v > 0 -> min(v, 1024); anything else -> 0.
inline uint32_t sparse_mask_max_env() noexcept {
    const char* value = std::getenv("ARCANE_SPARSE_MASK_MAX");
    if (!value || !value[0]) return 256u;
    if (std::strcmp(value, "false") == 0 || std::strcmp(value, "off") == 0) return 0u;
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (!end || *end != '\0' || v <= 0) return 0u;
    return v > 1024 ? 1024u : uint32_t(v);
}

// ARCANE_JSON_MASK_RANK_LOCAL, latched. Strict "1" only.
inline bool json_mask_rank_local_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("ARCANE_JSON_MASK_RANK_LOCAL");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// ARCANE_TP_DEFER_PENALTY_WAIT, latched. Default on.
inline bool tp_defer_penalty_wait_enabled() noexcept {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_DEFER_PENALTY_WAIT");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// Assemble a SamplerPlan from the six readers. sparse_mask_max_env() is evaluated fresh on every call;
// the other five keep their latched values.
inline SamplerPlan sampler_plan() noexcept {
    SamplerPlan plan;
    plan.tp_bound_topk_candidates = tp_bound_topk_candidates_enabled();
    plan.tp_batch_bisect = tp_batch_bisect_enabled();
    plan.tp_narrow_bisect = tp_narrow_bisect_enabled();
    plan.sparse_mask_max = sparse_mask_max_env();
    plan.json_mask_rank_local = json_mask_rank_local_enabled();
    plan.tp_defer_penalty_wait = tp_defer_penalty_wait_enabled();
    return plan;
}

} // namespace b70
