#pragma once
// Pinned host-memory kernel store for small device-to-host readbacks (< 4 KiB).
//
// Intel NEO 26.44 uses ExperimentalCopyThroughLock (CPU read over PCIe BAR)
// for small q.memcpy(host, device, bytes) transfers. Under concurrent host/GPU
// load that path intermittently returned stale bytes on streamed DeepSeek
// router packets (notes/2026-12-19-dsv41-offload-stage-visibility.md).
// Storing 32-bit words from a tiny GPU kernel into sycl::malloc_host memory
// reads through the GPU's own caches instead, followed by an explicit wait.
//
// Header-only and included only by models that need it (DeepSeek, Muse), so
// unrelated TUs are unaffected.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace b70 {

#ifndef B70_SHARED_HOST_ONLY
struct PinnedHostStoreWordsKernel {
    const std::byte* src;
    std::byte* dst;
    size_t words;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < words) {
            uint32_t w = 0;
            const size_t off = i * sizeof(uint32_t);
            std::memcpy(&w, src + off, sizeof(uint32_t));
            std::memcpy(dst + off, &w, sizeof(uint32_t));
        }
    }
};

// Enqueue a word-granularity store from device USM into pinned host USM
// (allocated with sycl::malloc_host in q's context) without waiting.
// Caller must pass an in-order queue and wait before reading `pinned_host`.
inline void enqueue_pinned_host_store_words(sycl::queue& q, const void* device,
                                            void* pinned_host, size_t bytes) {
    if (!q.is_in_order())
        throw std::invalid_argument("enqueue_pinned_host_store_words: queue must be in-order");
    if (!device || !pinned_host || !bytes || (bytes % sizeof(uint32_t)) != 0)
        throw std::invalid_argument("enqueue_pinned_host_store_words: null pointer or size not a positive multiple of 4");
    if ((reinterpret_cast<uintptr_t>(device) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(pinned_host) & 3u) != 0)
        throw std::invalid_argument("enqueue_pinned_host_store_words: pointers must be 4-byte aligned");
    const size_t words = bytes / sizeof(uint32_t);
    constexpr size_t wg = 64;
    const size_t global = ((words + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>{sycl::range<1>{global}, sycl::range<1>{wg}},
                   PinnedHostStoreWordsKernel{static_cast<const std::byte*>(device),
                                              static_cast<std::byte*>(pinned_host), words});
}

// Synchronous variant: stores `bytes` into `pinned_host` and drains `q`.
inline void store_words_to_pinned_host(sycl::queue& q, const void* device,
                                       void* pinned_host, size_t bytes) {
    enqueue_pinned_host_store_words(q, device, pinned_host, bytes);
    q.wait_and_throw();
}

// Typed convenience wrapper for copying into a plain host destination via a
// pinned staging buffer (strict-aliasing safe via std::memcpy).
inline void read_via_pinned_host(sycl::queue& q, const void* device,
                                 void* pinned_host, void* dst, size_t bytes) {
    if (!dst)
        throw std::invalid_argument("read_via_pinned_host: null dst");
    store_words_to_pinned_host(q, device, pinned_host, bytes);
    std::memcpy(dst, pinned_host, bytes);
}
#endif  // !B70_SHARED_HOST_ONLY

}  // namespace b70
