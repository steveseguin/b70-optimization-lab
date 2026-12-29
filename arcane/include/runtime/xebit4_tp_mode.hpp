// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xebit4_tp_mode.hpp — process-wide switch that keeps XeBit4 ESIMD work-groups at 8 threads or fewer on
// tensor-parallel runs. The graph sets it once at load; the kernel launchers only read it. SYCL-free.

#include "platform.hpp"

#include <atomic>
#include <cstdlib>

namespace b70 {

// Multi-GPU TP>1 flag: on legacy NEO 26.22 (build 38646), Intel Level Zero's per-thread Indirect
// Object Heap (IOH) takes a driver-global pthread_rwlock_wrlock on ESIMD (simd_size=1) launches
// with WG>=16..64. Keeping ESIMD WG<=8 on TP>1 cuts 4-GPU barrier skew by 8-10x on NEO 26.22.
// On NEO >= 26.44.40734.8 (all selected TP devices passing l0_driver_at_least_neo_26_44), this cap
// is lifted automatically (running the same fast TP=1 kernel families; MTP=0 == MTP == DFlash-2 ==
// P2P == Host remains 100% bit-exact). Set B70_MULTI_GPU_WG_CAP=1 to force legacy 26.22 reduction order.
inline std::atomic<bool>& xebit4_multi_gpu_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline void xebit4_set_multi_gpu(bool multi_gpu, bool driver_wg_cap_fixed = false) noexcept {
    const char* env_cap = std::getenv("B70_MULTI_GPU_WG_CAP");
    if (env_cap && env_cap[0] != '\0') {
        if (!env_flag("B70_MULTI_GPU_WG_CAP", true)) multi_gpu = false;
    } else if (driver_wg_cap_fixed) {
        multi_gpu = false;
    }
    xebit4_multi_gpu_flag().store(multi_gpu, std::memory_order_relaxed);
}
inline bool xebit4_is_multi_gpu() noexcept {
    return xebit4_multi_gpu_flag().load(std::memory_order_relaxed);
}

} // namespace b70
