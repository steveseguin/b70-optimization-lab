#pragma once

#include "ze_dyn_loader.hpp"
#include <level_zero/ze_api.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {
namespace vmm_detail {

inline constexpr size_t min_page = 2ULL << 20;

struct Api {
    Api() = default;
    Api(const Api&) = delete;
    Api& operator=(const Api&) = delete;
    ZeDynLoader library;
#define B70_VMM_SYMBOL(name) decltype(&name) name##_fn = library.symbol<decltype(&name)>(#name)
    B70_VMM_SYMBOL(zeVirtualMemQueryPageSize);
    B70_VMM_SYMBOL(zeVirtualMemReserve);
    B70_VMM_SYMBOL(zeVirtualMemFree);
    B70_VMM_SYMBOL(zePhysicalMemCreate);
    B70_VMM_SYMBOL(zePhysicalMemDestroy);
    B70_VMM_SYMBOL(zeVirtualMemMap);
    B70_VMM_SYMBOL(zeVirtualMemUnmap);
    B70_VMM_SYMBOL(zeVirtualMemSetAccessAttribute);
#undef B70_VMM_SYMBOL

    bool available() const noexcept {
        return zeVirtualMemQueryPageSize_fn && zeVirtualMemReserve_fn && zeVirtualMemFree_fn &&
               zePhysicalMemCreate_fn && zePhysicalMemDestroy_fn && zeVirtualMemMap_fn &&
               zeVirtualMemUnmap_fn && zeVirtualMemSetAccessAttribute_fn;
    }
};

inline void check(ze_result_t result, const char* op) {
    if (result != ZE_RESULT_SUCCESS)
        throw std::runtime_error(std::string(op) + " failed (Level Zero " +
                                 std::to_string(static_cast<uint32_t>(result)) + ")");
}

inline size_t round_up(size_t n, size_t alignment) {
    const size_t rem = n % alignment;
    if (!rem) return n;
    if (n > std::numeric_limits<size_t>::max() - (alignment - rem))
        throw std::overflow_error("VMM page rounding overflow");
    return n + (alignment - rem);
}

struct Native {
    ze_context_handle_t ctx;
    ze_device_handle_t dev;
    size_t granularity = 0;
    size_t page;

    Native(const sycl::queue& q, const Api& api) {
        constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
        if (q.get_backend() != backend || !api.available())
            throw std::runtime_error("Level Zero virtual memory unavailable");
        ctx = sycl::get_native<backend>(q.get_context());
        dev = sycl::get_native<backend>(q.get_device());
        check(api.zeVirtualMemQueryPageSize_fn(ctx, dev, min_page, &granularity),
              "zeVirtualMemQueryPageSize");
        if (!granularity) throw std::runtime_error("Level Zero returned zero page size");
        page = round_up(min_page, granularity);
    }
};

// Use a compute kernel for native VA. Copy/fill backends may classify the
// reservation differently from a USM allocation. Every byte of every page
// (including a recycled page) is cleared before exposing the extended prefix.
struct Clear {
    uint8_t* ptr;
    size_t bytes;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t block = it.get_global_linear_id();
        if (block < bytes / 16)
            sycl::vec<uint8_t, 16>(0).store(block, ptr);
        else if (block == bytes / 16)
            for (size_t i = 0; i < bytes % 16; ++i) ptr[block * 16 + i] = 0;
    }
};

} // namespace vmm_detail

// A pool belongs to one in-order queue. Operations on the shared free list are
// serialized. The caller orders each slot's kernel submissions before release
// and accesses only its committed prefix. Slot addresses stay stable until
// destruction; moving or destroying the pool requires exclusive ownership.
class VmmKvPool {
    using Handle = ze_physical_mem_handle_t;
    struct State {
        sycl::queue queue;  // retain the SYCL context/device behind the native handles
        vmm_detail::Api api;
        vmm_detail::Native native;
        size_t stride, va_bytes, cap_pages, reserve;
        void* base = nullptr;
        std::vector<std::vector<Handle>> slots;
        std::vector<Handle> free;
        size_t physical = 0, creates = 0;
        mutable std::mutex mutex;
        bool rollback_failed = false;

        void require_available() const {
            if (rollback_failed) throw std::logic_error("VMM unavailable after failed rollback");
        }

        auto lock() const {
            std::unique_lock guard(mutex);
            require_available();
            return guard;
        }

        State(sycl::queue& q, int count, size_t slot_bytes, size_t cap, size_t guard)
            : queue(q), native(q, api), stride(vmm_detail::round_up(slot_bytes, native.page)),
              cap_pages(cap / native.page), reserve(guard) {
            if (!q.is_in_order() || count <= 0 || !stride || !cap_pages)
                throw std::invalid_argument("VMM requires an in-order queue, slots, VA and a physical page");
            if (static_cast<size_t>(count) > std::numeric_limits<size_t>::max() / stride)
                throw std::overflow_error("VMM slot reservation overflow");
            slots.resize(static_cast<size_t>(count));
            va_bytes = stride * static_cast<size_t>(count);
            vmm_detail::check(api.zeVirtualMemReserve_fn(native.ctx, nullptr, va_bytes, &base),
                              "zeVirtualMemReserve");
        }

        void* addr(size_t slot, size_t index = 0) const noexcept {
            return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base) +
                                           slot * stride + index * native.page);
        }

        void create_pages(size_t n) {
            if (!n) return;
            const auto dev = queue.get_device();
            if (!dev.has(sycl::aspect::ext_intel_free_memory))
                throw std::runtime_error("VMM free VRAM unavailable (enable ZES_ENABLE_SYSMAN=1)");
            ze_physical_mem_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
            desc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
            desc.size = native.page;
            for (size_t left = n; left; --left) {
                const auto avail = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                if (avail < reserve || (avail - reserve) / native.page < left)
                    throw std::length_error("VMM device VRAM reserve exceeded");
                Handle h = nullptr;
                vmm_detail::check(api.zePhysicalMemCreate_fn(native.ctx, native.dev, &desc, &h),
                                  "zePhysicalMemCreate");
                free.push_back(h);  // capacity guaranteed before the first driver call
                ++physical;
                ++creates;
            }
        }

        void unmap_to(size_t slot, size_t pages) {
            auto& mapped = slots[slot];
            while (mapped.size() > pages) {
                vmm_detail::check(api.zeVirtualMemUnmap_fn(native.ctx, addr(slot, mapped.size() - 1),
                                                           native.page), "zeVirtualMemUnmap");
                free.push_back(mapped.back());
                mapped.pop_back();
            }
        }

        size_t trim(size_t target) {
            const size_t before = free.size();
            while (free.size() > target) {
                vmm_detail::check(api.zePhysicalMemDestroy_fn(native.ctx, free.back()),
                                  "zePhysicalMemDestroy");
                free.pop_back();
                --physical;
            }
            return (before - free.size()) * native.page;
        }

        State* pending_next = nullptr;

        // Exclusive teardown can resume at the first failed operation, even
        // after a mapping rollback failed. Never destroy a possibly mapped page.
        void close() {
            rollback_failed = true;
            queue.wait_and_throw();
            for (size_t s = 0; s < slots.size(); ++s) unmap_to(s, 0);
            if (base) {
                vmm_detail::check(api.zeVirtualMemFree_fn(native.ctx, base, va_bytes), "zeVirtualMemFree");
                base = nullptr;
            }
            trim(0);
        }
    };

    // No allocation in a destructor, even under host memory pressure. Keep
    // the queue/context and API library alive until an explicit retry succeeds.
    inline static std::atomic<State*> pending_{nullptr};
    struct Retire {
        void operator()(State* p) const noexcept {
            try {
                if (p->base || p->physical) p->close();
                delete p;
            } catch (...) {
                std::fputs("VMM close failed; retaining context for retry_pending_closes()\n", stderr);
                p->pending_next = pending_.load();
                while (!pending_.compare_exchange_weak(p->pending_next, p)) {}
            }
        }
    };
    std::unique_ptr<State, Retire> state_;

    State& state() const {
        if (!state_) throw std::logic_error("VMM pool has been moved");
        return *state_;
    }

public:
    VmmKvPool(sycl::queue& q, int num_slots, size_t slot_va_bytes, size_t max_physical_bytes,
              size_t vram_reserve_bytes = 512ULL << 20)
        : state_(new State(q, num_slots, slot_va_bytes, max_physical_bytes, vram_reserve_bytes)) {}
    VmmKvPool(const VmmKvPool&) = delete;
    VmmKvPool& operator=(const VmmKvPool&) = delete;
    VmmKvPool(VmmKvPool&&) noexcept = default;
    VmmKvPool& operator=(VmmKvPool&&) noexcept = default;
    ~VmmKvPool() = default;

    // Checked, idempotent. On failure only close() may be retried.
    void close() {
        if (!state_) return;
        state_->close();
        state_.reset();
    }

    // One bounded pass over previously abandoned pools, for a quiescent owner.
    static bool retry_pending_closes() noexcept {
        State* p = pending_.exchange(nullptr);
        while (p) {
            State* next = p->pending_next;
            Retire{}(p);
            p = next;
        }
        return pending_.load() == nullptr;
    }

    size_t page_size() const { return state().native.page; }
    size_t queried_page_size() const { return state().native.granularity; }
    size_t slot_va_size() const { return state().stride; }
    size_t committed_bytes(int slot) const {
        const auto& s = state();
        auto guard = s.lock();
        return s.slots.at(slot).size() * s.native.page;
    }
    size_t total_physical_allocated_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.physical * s.native.page;
    }
    size_t free_pool_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.free.size() * s.native.page;
    }
    size_t total_committed_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return (s.physical - s.free.size()) * s.native.page;
    }
    size_t physical_create_count() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.creates;
    }

    void* slot_ptr(int slot) const {
        const auto& s = state();
        auto guard = s.lock();
        (void)s.slots.at(slot);
        return s.addr(slot);
    }

    // Returns the resulting committed prefix in bytes. A failure restores the
    // original prefix and cache. An L0 cleanup error keeps ownership for teardown.
    size_t ensure_committed(int slot, size_t needed_bytes, bool zero_new = true) {
        auto& s = state();
        auto guard = s.lock();
        auto& mapped = s.slots.at(slot);
        if (needed_bytes > s.stride) throw std::length_error("VMM request exceeds slot VA");
        const size_t page = page_size();
        const size_t pages = vmm_detail::round_up(needed_bytes, page) / page;
        const size_t before = mapped.size();
        if (pages <= before) return before * page;
        const size_t original_free = s.free.size();
        const size_t extra = pages - before;
        const size_t fresh = extra - std::min(extra, original_free);
        if (fresh > s.cap_pages - s.physical) throw std::length_error("VMM physical cap exceeded");
        mapped.reserve(pages);
        s.free.reserve(s.physical + fresh);  // release and rollback never allocate host memory
        bool clear_started = false;
        try {
            s.create_pages(fresh);
            while (mapped.size() < pages) {
                void* at = s.addr(slot, mapped.size());
                Handle h = s.free.back();
                auto rc = s.api.zeVirtualMemMap_fn(s.native.ctx, at, page, h, 0,
                                                   ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
                // NEO may register the mapping before makeResident returns an
                // error. Track its handle even then so rollback unmaps the VA.
                if (rc != ZE_RESULT_SUCCESS) {
                    // Other drivers may report INVALID_ARGUMENT for an absent mapping.
                    auto undo = s.api.zeVirtualMemUnmap_fn(s.native.ctx, at, page);
                    if (undo != ZE_RESULT_SUCCESS && undo != ZE_RESULT_ERROR_INVALID_ARGUMENT) {
                        mapped.push_back(h);
                        s.free.pop_back();
                    }
                    vmm_detail::check(rc, "zeVirtualMemMap");
                }
                mapped.push_back(h);
                s.free.pop_back();
                vmm_detail::check(s.api.zeVirtualMemSetAccessAttribute_fn(
                    s.native.ctx, at, page, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE),
                    "zeVirtualMemSetAccessAttribute");
            }
            if (zero_new) {
                auto* first = static_cast<uint8_t*>(s.addr(slot, before));
                const size_t bytes = extra * page;
                const size_t blocks = bytes / 16 + (bytes % 16 != 0);
                clear_started = true;
                s.queue.parallel_for(sycl::nd_range<1>{vmm_detail::round_up(blocks, 64), 64},
                                     vmm_detail::Clear{first, bytes});
                s.queue.wait_and_throw();
            }
        } catch (...) {
            // If the driver cannot finish a rollback, keep ownership for the
            // destructor and prevent subsequent access to the incomplete prefix.
            s.rollback_failed = true;
            if (clear_started) s.queue.wait();
            s.unmap_to(slot, before);
            s.trim(original_free);
            s.rollback_failed = false;
            throw;
        }
        return pages * page;
    }

    // Returns the number of bytes unmapped. Existing handles remain available
    // across slots until shrink_free_pool (which returns bytes destroyed).
    size_t release_slot(int slot, size_t keep_bytes = 0) {
        auto& s = state();
        auto guard = s.lock();
        const size_t before = s.slots.at(slot).size() * s.native.page;
        if (keep_bytes >= before) return 0;
        const size_t keep = vmm_detail::round_up(keep_bytes, page_size());
        s.queue.wait_and_throw();
        s.unmap_to(slot, keep / page_size());
        return before - keep;
    }
    // Full reset for an exclusively owned pool. This also drains an empty
    // pool's queue, which may still have graph work pending.
    void release_all_slots() {
        auto& s = state();
        std::unique_lock guard(s.mutex);
        // Drain graph work even if an earlier mapping rollback poisoned the pool.
        s.queue.wait_and_throw();
        s.require_available();
        for (size_t slot = 0; slot < s.slots.size(); ++slot) s.unmap_to(slot, 0);
    }

    size_t shrink_free_pool(size_t target_free_pages = 0) {
        auto& s = state();
        auto guard = s.lock();
        return s.trim(target_free_pages);
    }
};

inline bool vmm_supported(const sycl::queue& q) noexcept {
    try {
        auto queue = q;
        VmmKvPool probe(queue, 1, vmm_detail::min_page, std::numeric_limits<size_t>::max());
        probe.close();
        return true;
    } catch (...) { return false; }
}

} // namespace b70
