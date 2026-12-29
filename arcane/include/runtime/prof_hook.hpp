// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/prof_hook.hpp — profiling hook that the caller hands to a kernel launcher.
// A launcher passes each submitted event to the hook and does nothing when it is null. Callers built on
// runtime/device.hpp pass ::b70::prof_emit, which records into the caller's ScopedProfSink.

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_GGUF_METADATA_ONLY)
#include <sycl/sycl.hpp>

namespace b70 {

using ProfEmitFn = sycl::event (*)(sycl::event);

} // namespace b70
#endif
