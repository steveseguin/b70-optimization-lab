// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/iq3s_gu_stats_sink.hpp — process-wide owner of the IQ3_S gate/up reader counters (B70_IQ3S_GU_STATS=1).
// Callers hand the pointer to the launchers' out_stats argument; the object prints its report at process exit.

#include "xe2_iquant_gguf.hpp"

namespace b70 {

// Null unless B70_IQ3S_GU_STATS=1 (read once per process).
inline iquant_detail::iq3s_gu_stats* iq3s_gu_stats_sink() {
    if (!iquant_detail::iq3s_gu_stats::enabled()) return nullptr;
    static iquant_detail::iq3s_gu_stats stats;
    return &stats;
}

} // namespace b70
