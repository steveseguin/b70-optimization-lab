// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xebit4_int8_mode.hpp — process-wide switch of the XeBit4 INT8-activation prefill (B70_XEBIT4_INT8_PREFILL).
// The engine sets it from the quality mode. kernels/quant/xe2_xebit4.hpp never includes this file: callers hand it
// the state as XeBit4Plan::int8_prefill. SYCL-free.

#include "dispatch_m.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace b70 {

// Wave-8K exact-weight INT8 activation prefill is approximate and therefore opt-in. Lossless keeps
// the FP16 V2 path unless the environment explicitly sets "1" (or "true").
inline bool xebit4_int8_prefill_env_explicit() noexcept {
    static const bool v = []() noexcept {
        const char* s = std::getenv("B70_XEBIT4_INT8_PREFILL");
        return s != nullptr && *s != '\0';
    }();
    return v;
}
inline bool xebit4_int8_prefill_env_default() noexcept {
    static const bool v = []() noexcept {
        const char* s = std::getenv("B70_XEBIT4_INT8_PREFILL");
        if (!s || !*s) return false;
        return std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0;
    }();
    return v;
}
namespace detail {
inline std::atomic<bool>& xebit4_int8_prefill_storage() noexcept {
    static std::atomic<bool> v{xebit4_int8_prefill_env_default()};
    return v;
}
} // namespace detail
inline bool xebit4_int8_prefill_enabled() noexcept {
    return detail::xebit4_int8_prefill_storage().load(std::memory_order_relaxed);
}
inline void set_xebit4_int8_prefill_enabled(bool on) noexcept {
    detail::xebit4_int8_prefill_storage().store(on, std::memory_order_relaxed);
}
inline bool xebit4_int8_prefill_for_mode(QualityMode m) noexcept {
    if (m == QualityMode::Lossless || xebit4_int8_prefill_env_explicit()) return xebit4_int8_prefill_env_default();
    return true;
}

} // namespace b70
