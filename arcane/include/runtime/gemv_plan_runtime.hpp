// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/gemv_plan_runtime.hpp — SYCL-aware helper returning GemvPlan with process pools attached.
// Keeps kernel_plan_config.hpp SYCL-free for host-only CPU tests.

#ifndef B70_SHARED_HOST_ONLY
#include "iq3s_gu_stats_sink.hpp"
#include "kernel_plan_config.hpp"
#include "moe_scratch_pool.hpp"
#include "xebit4_scratch_pool.hpp"
#include "xmx_scratch_pool.hpp"

namespace b70::kernel_plan {

inline GemvPlan gemv_runtime_plan() noexcept {
    GemvPlan p = gemv_plan();
    p.xmx_pool = &xmx_scratch_pool();
    p.moe_pool = &moe_scratch_pool();
    p.xebit4_pool = &xebit4_scratch_pool();
    p.iq3s_gu_stats = iq3s_gu_stats_sink();
    return p;
}

} // namespace b70::kernel_plan
#endif
