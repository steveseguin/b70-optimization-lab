// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/iquant_lut_cache.hpp — process-wide cache of the I-quant grid tables, one device copy per context and
// device. Callers pass iquant_detail::device_lut(q) to the launchers of kernels/quant/xe2_iquant_gguf.hpp, which
// never includes this file. Env-free.

#include "xe2_iquant_gguf.hpp"

#include <mutex>
#include <vector>

namespace b70 {
namespace iquant_detail {

struct LutCacheEntry {
    sycl::context ctx;
    sycl::device dev;
    const DeviceLut* ptr;
};

// Null when the device allocation fails. The tables live until the process ends.
inline const DeviceLut* device_lut(sycl::queue& q) {
    static std::mutex mu;
    static std::vector<LutCacheEntry> cache;
    const sycl::context ctx = q.get_context();
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache) {
        if (e.ctx == ctx && e.dev == dev) return e.ptr;
    }
    auto* p = sycl::malloc_device<DeviceLut>(1, dev, ctx);
    if (!p) return nullptr;
    bool submitted = false;
    bool drained = false;
    try {
        // Use a dedicated event-producing queue so callers with discard_events
        // never throw errc::invalid on .wait() and never stall behind unrelated work.
        sycl::queue init_q(ctx, dev, sycl::property::queue::in_order{});
        init_q.memcpy(p, &host_lut(), sizeof(DeviceLut));
        submitted = true;
        init_q.wait_and_throw();
        drained = true;
        cache.push_back({ctx, dev, p});
    } catch (...) {
        // Skip free if the copy was submitted and completion could not be confirmed (avoid UAF).
        if (!submitted || drained) {
            try { sycl::free(p, ctx); } catch (...) {}
        }
        throw;
    }
    return p;
}

} // namespace iquant_detail
} // namespace b70
