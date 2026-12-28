#pragma once
#include <cstdint>

namespace b70::gemma_xe1 {

// These are the two dense Gemma 4 graphs tested on a 64-CU Arrow Lake-S iGPU.
enum class Profile { fallback, e4b, g12b };

constexpr Profile choose(uint32_t vendor, uint32_t device, uint32_t units, bool xe_lpg, int layers, int width,
                         bool ple) noexcept {
    if (!xe_lpg || vendor != 0x8086 || device != 0x7d67 || units != 64) return Profile::fallback;
    if (layers == 42 && width == 2560 && ple) return Profile::e4b;
    if (layers == 48 && width == 3840 && !ple) return Profile::g12b;
    return Profile::fallback;
}

// Each subgroup shares one activation tile across this many output rows.
// Returning zero selects the original dispatcher for the whole projection.
constexpr int rows(Profile profile, int n, int k, int m) noexcept {
    if (m < 8 || m > 256) return 0;
    if (profile == Profile::e4b) {
        if (k == 2560 && (n == 10240 || n == 20480 || n == 2048 || n == 4096)) return 4;
        if ((n == 2560 && (k == 10240 || k == 2048 || k == 4096)) || (k == 2560 && (n == 512 || n == 1024)))
            return 2;
    }
    if (profile == Profile::g12b) {
        if (k == 3840 && (n == 15360 || n == 30720 || n == 4096 || n == 8192)) return 4;
        if ((n == 3840 && (k == 15360 || k == 4096 || k == 8192)) || (k == 3840 && n == 2048)) return 2;
    }
    return 0;
}
} // namespace b70::gemma_xe1
