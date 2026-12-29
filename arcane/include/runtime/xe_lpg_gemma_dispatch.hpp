#pragma once
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
// Read flags once per graph and keep the low-level kernel independent of host state.
#include "device.hpp"
#include "dispatch_m.hpp"
#include "platform.hpp"
#include "xe2_gemv.hpp"
#include "xe_lpg_gemma_policy.hpp"
#include "xe_lpg_gemma_tiles.hpp"
#include <string_view>

namespace b70::gemma_xe1 {
inline Profile select(const sycl::device& dev, int layers, int width, bool ple) noexcept {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    // This profile is validated only for the fused MAC build.
    return Profile::fallback;
#else
    try {
        if (!env_flag("B70_XE_LPG_GEMMA_TILES", true) || !env_flag("B70_XE_LPG_FULL_TILES", true) ||
            !dev.has(sycl::aspect::ext_intel_device_id))
            return Profile::fallback;
        return choose(dev.get_info<sycl::info::device::vendor_id>(),
                      dev.get_info<sycl::ext::intel::info::device::device_id>(),
                      dev.get_info<sycl::info::device::max_compute_units>(),
                      std::string_view(device_arch_name(dev)) == "Xe-LPG", layers, width, ple);
    } catch (const sycl::exception&) {
        return Profile::fallback;
    }
#endif
}

inline bool try_project(Profile profile, sycl::queue& q, const DevWeight& w, const float* x, float* y, int n,
                        int k, int m) {
    if (profile == Profile::fallback || w.type != GGML_Q8_0 || w.n_experts != 1 || n != w.N || k != w.K ||
        !w.ptr || !x || !y)
        return false;
    const int r = rows(profile, n, k, m);
    if (!r || verify_mode_on() || w.row_bytes != size_t(k / 32) * 34 || w.nbytes != size_t(n) * w.row_bytes)
        return false;
    if (r == 4)
        prof_emit(submit<8, 4, 4>(q, w.ptr, x, y, n, k, m));
    else
        prof_emit(submit<8, 2, 4>(q, w.ptr, x, y, n, k, m));
    return true;
}
} // namespace b70::gemma_xe1
#endif
