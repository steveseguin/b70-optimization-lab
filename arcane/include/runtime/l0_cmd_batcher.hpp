#pragma once

// Self-contained Level Zero regular command-list batcher (K3 prep) for Win11 + Linux.
// No edits to ze_api_compat.hpp and no SYCL dependency.
//
// - Default batch cap: 64 on _WIN32 (Win11 0xD1 TDR guard), 0 on Linux (pass-through/disabled).
// - Optional override via B70_L0_CMD_BATCH (strict unsigned integer parse; fail-closed to
//   the platform default on empty/unset, negative, garbage or integer overflow).
// - Ops function-pointer table isolates Level Zero so host CPU tests inject a mock backend
//   without linking libze_loader.
// - Zero global ze_* / ZE_* declarations or macros: private Win32 ABI layouts live in
//   b70::l0_batch::win32_abi and native entry points are resolved dynamically on _WIN32,
//   so <level_zero/ze_api.h> or ze_api_compat.hpp can be included before OR after this header
//   without redefinitions or conflicting C-linkage declarations.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
  #define NOMINMAX
  #define B70_L0_BATCH_UNDEF_NOMINMAX
#endif
#include <windows.h>
#ifdef B70_L0_BATCH_UNDEF_NOMINMAX
  #undef NOMINMAX
  #undef B70_L0_BATCH_UNDEF_NOMINMAX
#endif
#endif // _WIN32

namespace b70::l0_batch {

using Handle = void*; // opaque queue / command-list / fence handle
using Result = int32_t;

constexpr Result kResultSuccess = 0;
constexpr Result kResultErrorOutOfHostMemory = 0x70000002;
constexpr Result kResultErrorInvalidArgument = 0x78000004;
constexpr Result kResultErrorUnknown = 0x7FFFFFFE; // ZE_RESULT_ERROR_UNKNOWN
constexpr uint64_t kInfiniteTimeoutNs = (std::numeric_limits<uint64_t>::max)();
constexpr char kBatchEnvVar[] = "B70_L0_CMD_BATCH";
constexpr uint32_t kWin32DefaultBatchCap = 64u;
constexpr uint32_t kLinuxDefaultBatchCap = 0u;

namespace win32_abi {
// Exact Level Zero Win64 C ABI layouts and enum values (no global ze_* names).
using AbiResult = int32_t;
using AbiStructureType = int32_t;
using AbiQueueFlags = uint32_t;
using AbiListFlags = uint32_t;

constexpr AbiStructureType kAbiStructureTypeCommandQueueDesc = 0x0e;
constexpr AbiStructureType kAbiStructureTypeCommandListDesc = 0x0f;

using AbiContextHandle = void*;
using AbiDeviceHandle = void*;
using AbiQueueHandle = void*;
using AbiListHandle = void*;
using AbiFenceHandle = void*;

#pragma pack(push, 8)
struct AbiQueueDesc {
    AbiStructureType stype;              // offset 0, 4 B (+ 4 B pad on Win64)
    const void* pNext;                   // offset 8, 8 B
    uint32_t ordinal;                    // offset 16
    uint32_t index;                      // offset 20
    AbiQueueFlags flags;                 // offset 24
    int32_t mode;                        // ze_command_queue_mode_t: DEFAULT=0, SYNC=1, ASYNC=2
    int32_t priority;                    // ze_command_queue_priority_t: NORMAL=0, LOW=1, HIGH=2
};

struct AbiListDesc {
    AbiStructureType stype;              // offset 0
    const void* pNext;                   // offset 8
    uint32_t commandQueueGroupOrdinal;   // offset 16
    AbiListFlags flags;                  // offset 20
};
#pragma pack(pop)

#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(AbiQueueDesc) == 40, "Win64 ze_command_queue_desc_t must be 40 bytes");
static_assert(sizeof(AbiListDesc) == 24, "Win64 ze_command_list_desc_t must be 24 bytes");
static_assert(offsetof(AbiQueueDesc, pNext) == 8 && offsetof(AbiQueueDesc, mode) == 28 &&
              offsetof(AbiQueueDesc, priority) == 32, "Win64 queue desc offsets");
static_assert(offsetof(AbiListDesc, commandQueueGroupOrdinal) == 16, "Win64 list desc offsets");
#endif

#if defined(_WIN32)
using FnCommandQueueCreate = AbiResult (__cdecl *)(AbiContextHandle, AbiDeviceHandle,
                                                   const AbiQueueDesc*, AbiQueueHandle*);
using FnCommandListCreate = AbiResult (__cdecl *)(AbiContextHandle, AbiDeviceHandle,
                                                  const AbiListDesc*, AbiListHandle*);
using FnCommandListClose = AbiResult (__cdecl *)(AbiListHandle);
using FnCommandListReset = AbiResult (__cdecl *)(AbiListHandle);
using FnCommandQueueExecuteCommandLists = AbiResult (__cdecl *)(AbiQueueHandle, uint32_t,
                                                               AbiListHandle*, AbiFenceHandle);
using FnCommandQueueSynchronize = AbiResult (__cdecl *)(AbiQueueHandle, uint64_t);
#endif
} // namespace win32_abi

constexpr uint32_t default_batch_cap_for_platform(bool is_win32) noexcept {
    return is_win32 ? kWin32DefaultBatchCap : kLinuxDefaultBatchCap;
}

constexpr uint32_t default_batch_cap() noexcept {
#ifdef _WIN32
    return kWin32DefaultBatchCap;
#else
    return kLinuxDefaultBatchCap;
#endif
}

// Strict decimal uint32 parse: only ASCII digits accepted. Empty/unset, negative,
// garbage, trailing junk or uint32 overflow all fail closed to `fallback_cap`.
inline uint32_t parse_batch_cap_env(const char* value, uint32_t fallback_cap) noexcept {
    if (value == nullptr || *value == '\0') return fallback_cap;
    uint32_t acc = 0;
    for (const char* p = value; *p != '\0'; ++p) {
        const char c = *p;
        if (c < '0' || c > '9') return fallback_cap;
        const uint32_t digit = static_cast<uint32_t>(c - '0');
        if (acc > ((std::numeric_limits<uint32_t>::max)() - digit) / 10u) return fallback_cap;
        acc = acc * 10u + digit;
    }
    return acc;
}

inline uint32_t batch_cap_from_env() noexcept {
#if defined(_MSC_VER)
  #pragma warning(push)
  #pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(kBatchEnvVar);
#if defined(_MSC_VER)
  #pragma warning(pop)
#endif
    return parse_batch_cap_env(raw, default_batch_cap());
}

struct Ops {
    void* user = nullptr;
    Result (*close_list)(void* user, Handle list) = nullptr;
    Result (*execute_lists)(void* user, Handle queue, uint32_t count,
                            Handle* lists, Handle fence) = nullptr;
    Result (*reset_list)(void* user, Handle list) = nullptr;
    Result (*sync_queue)(void* user, Handle queue, uint64_t timeout_ns) = nullptr;

    bool complete() const noexcept {
        return close_list != nullptr && execute_lists != nullptr &&
               reset_list != nullptr && sync_queue != nullptr;
    }
};

#ifdef _WIN32
// Native Level Zero adapter for Win11 production callers. LoadLibraryA pins ze_loader.dll
// for the entire lifetime of the cached function pointers (module handle released only at
// static teardown, after the cached API table). Uses element-wise handle copies into typed
// native arrays (never reinterpret_cast ze_command_list_handle_t* over void**).
namespace detail {
struct ZeLoaderModulePin {
    HMODULE handle = nullptr;
    ZeLoaderModulePin() noexcept : handle(::LoadLibraryA("ze_loader.dll")) {}
    ~ZeLoaderModulePin() { if (handle != nullptr) ::FreeLibrary(handle); }
    ZeLoaderModulePin(const ZeLoaderModulePin&) = delete;
    ZeLoaderModulePin& operator=(const ZeLoaderModulePin&) = delete;
};

struct NativeL0Api {
    win32_abi::FnCommandListClose close_list = nullptr;
    win32_abi::FnCommandListReset reset_list = nullptr;
    win32_abi::FnCommandQueueExecuteCommandLists execute_lists = nullptr;
    win32_abi::FnCommandQueueSynchronize sync_queue = nullptr;
    bool ok = false;
};

inline const NativeL0Api& native_l0_api() noexcept {
    // Declared before api so api is destroyed before module at static teardown.
    static const ZeLoaderModulePin module{};
    static const NativeL0Api api = []() {
        NativeL0Api out{};
        if (module.handle == nullptr) return out;
        const HMODULE mod = module.handle;
        out.close_list = reinterpret_cast<win32_abi::FnCommandListClose>(
            ::GetProcAddress(mod, "zeCommandListClose"));
        out.reset_list = reinterpret_cast<win32_abi::FnCommandListReset>(
            ::GetProcAddress(mod, "zeCommandListReset"));
        out.execute_lists = reinterpret_cast<win32_abi::FnCommandQueueExecuteCommandLists>(
            ::GetProcAddress(mod, "zeCommandQueueExecuteCommandLists"));
        out.sync_queue = reinterpret_cast<win32_abi::FnCommandQueueSynchronize>(
            ::GetProcAddress(mod, "zeCommandQueueSynchronize"));
        out.ok = out.close_list && out.reset_list && out.execute_lists && out.sync_queue;
        return out;
    }();
    return api;
}

inline Result l0_close_list(void*, Handle list) {
    const NativeL0Api& api = native_l0_api();
    if (!api.ok || list == nullptr) return kResultErrorUnknown;
    return static_cast<Result>(api.close_list(static_cast<win32_abi::AbiListHandle>(list)));
}
inline Result l0_execute_lists(void*, Handle queue, uint32_t count, Handle* lists, Handle fence) {
    const NativeL0Api& api = native_l0_api();
    if (!api.ok || queue == nullptr || (count != 0 && lists == nullptr)) return kResultErrorInvalidArgument;
    if (count == 0) return kResultSuccess;
    std::vector<win32_abi::AbiListHandle> native_lists;
    try {
        native_lists.resize(count);
    } catch (...) {
        return kResultErrorOutOfHostMemory;
    }
    for (uint32_t i = 0; i < count; ++i) {
        native_lists[i] = static_cast<win32_abi::AbiListHandle>(lists[i]);
    }
    return static_cast<Result>(api.execute_lists(
        static_cast<win32_abi::AbiQueueHandle>(queue), count, native_lists.data(),
        static_cast<win32_abi::AbiFenceHandle>(fence)));
}
inline Result l0_reset_list(void*, Handle list) {
    const NativeL0Api& api = native_l0_api();
    if (!api.ok || list == nullptr) return kResultErrorUnknown;
    return static_cast<Result>(api.reset_list(static_cast<win32_abi::AbiListHandle>(list)));
}
inline Result l0_sync_queue(void*, Handle queue, uint64_t timeout_ns) {
    const NativeL0Api& api = native_l0_api();
    if (!api.ok || queue == nullptr) return kResultErrorInvalidArgument;
    return static_cast<Result>(api.sync_queue(static_cast<win32_abi::AbiQueueHandle>(queue), timeout_ns));
}
} // namespace detail

inline Ops native_ops() noexcept {
    Ops ops{};
    // Fail closed with an incomplete Ops table when DLL load or symbol resolution failed.
    if (!detail::native_l0_api().ok) return ops;
    ops.close_list = &detail::l0_close_list;
    ops.execute_lists = &detail::l0_execute_lists;
    ops.reset_list = &detail::l0_reset_list;
    ops.sync_queue = &detail::l0_sync_queue;
    return ops;
}
#endif // _WIN32

// Batches regular command lists into grouped zeCommandQueueExecuteCommandLists calls.
//
// Ownership contract:
// - Caller owns the raw handles (and their eventual destruction). Batcher only closes,
//   executes and resets lists handed to it via record_append() when cap() > 0.
// - Every handle is closed at most once by the batcher. Handles that fail close, or
//   remain in flight after a failed/timed-out/missing sync, are retained or relinquished
//   without a second close or an unsafe reset while GPU work may still be in flight.
// - Storage grows dynamically on demand BEFORE accepting new work (no fixed outstanding-list
//   ceiling other than host memory); once reserved, flush/sync compaction never reallocates.
// - cap() == 0 is pure pass-through: record_append() and every trigger are no-ops on handles.
class L0CmdBatcher {
public:
    L0CmdBatcher(Ops ops, Handle queue, uint32_t batch_cap,
                 uint64_t timeout_ns = kInfiniteTimeoutNs) noexcept
        : ops_(ops), queue_(queue), cap_(batch_cap), timeout_ns_(timeout_ns) {
        size_t target = static_cast<size_t>(batch_cap) + 256u;
        if (target > 65536u) target = 65536u;
        try {
            pending_.reserve(target);
            tracked_.reserve(target);
            submit_buf_.reserve(target);
            storage_ok_ = true;
        } catch (...) {
            storage_ok_ = false;
        }
    }

    static L0CmdBatcher from_env(Ops ops, Handle queue,
                                 uint64_t timeout_ns = kInfiniteTimeoutNs) noexcept {
        return L0CmdBatcher(ops, queue, batch_cap_from_env(), timeout_ns);
    }

    L0CmdBatcher(const L0CmdBatcher&) = delete;
    L0CmdBatcher& operator=(const L0CmdBatcher&) = delete;
    L0CmdBatcher(L0CmdBatcher&&) = delete;
    L0CmdBatcher& operator=(L0CmdBatcher&&) = delete;

    ~L0CmdBatcher() noexcept { (void)shutdown(); }

    uint32_t cap() const noexcept { return cap_; }
    Handle queue() const noexcept { return queue_; }
    size_t pending_count() const noexcept { return pending_.size(); }
    size_t tracked_count() const noexcept { return tracked_.size(); }
    size_t unresolved_count() const noexcept { return tracked_.size(); }
    bool has_unresolved() const noexcept { return !tracked_.empty(); }
    Result last_error() const noexcept { return last_error_; }

    bool record_append(Handle list) {
        if (cap_ == 0) return true; // pass-through: caller drives L0 directly
        if (!ops_.complete() || !storage_ok_ || list == nullptr || contains(pending_, list) || contains(tracked_, list)) {
            last_error_ = kResultErrorInvalidArgument;
            return false;
        }
        // Grow before accepting so subsequent flush/sync never reallocates or throws.
        if (!ensure_append_storage()) return false;
        shutdown_failed_ = false;
        pending_.push_back(Entry{list, false, false}); // noexcept: pre-reserved
        if (pending_.size() >= cap_) return flush();
        return true;
    }

    // Close and submit all pending recorded lists in one execute call.
    bool flush() {
        if (cap_ == 0) return true;
        if (!ops_.complete() || !storage_ok_) {
            // Fail closed BEFORE closing or submitting any handle.
            last_error_ = kResultErrorInvalidArgument;
            return false;
        }
        if (pending_.empty()) return true;
        try {
            // Ensure room for all pending entries to move into tracked_/submit_buf_ up front.
            if (tracked_.capacity() < tracked_.size() + pending_.size()) {
                tracked_.reserve(tracked_.size() + pending_.size());
            }
            if (submit_buf_.capacity() < pending_.size()) {
                submit_buf_.reserve(pending_.size());
            }
        } catch (...) {
            last_error_ = kResultErrorOutOfHostMemory;
            return false;
        }

        for (size_t i = 0; i < pending_.size(); ++i) {
            Entry& e = pending_[i];
            if (e.closed) continue;
            const Result r = ops_.close_list(ops_.user, e.list);
            if (r != kResultSuccess) {
                last_error_ = r;
                // Entries [0, i) were closed by us and never submitted: reset them cleanly
                // (retain only those whose reset fails). Entry [i] and [i+1..] were not
                // closed by us; relinquish them to the caller without a second close.
                for (size_t j = 0; j < i; ++j) {
                    if (pending_[j].closed && !try_reset_closed(pending_[j])) {
                        tracked_.push_back(pending_[j]); // fits: tracked+pending <= capacity
                    }
                }
                pending_.clear();
                return false;
            }
            e.closed = true;
        }

        submit_buf_.clear();
        for (const Entry& e : pending_) submit_buf_.push_back(e.list); // noexcept: pre-reserved
        const Result r = ops_.execute_lists(ops_.user, queue_,
                                            static_cast<uint32_t>(submit_buf_.size()),
                                            submit_buf_.data(), nullptr);
        if (r != kResultSuccess) {
            last_error_ = r;
            // Closed but unsubmitted: reset cleanly so lists can be reused; never close again.
            for (Entry& e : pending_) {
                if (e.closed && !try_reset_closed(e)) tracked_.push_back(e);
            }
            pending_.clear();
            return false;
        }

        for (Entry& e : pending_) {
            e.inflight = true;
            tracked_.push_back(e); // noexcept: pre-reserved
        }
        pending_.clear();
        return true;
    }

    bool flush_for_event() { return flush(); }
    bool flush_for_fence() { return flush(); }
    bool flush_for_barrier() { return flush(); }
    bool end_slice() { return flush(); }

    // Flush pending work, synchronize the queue with caller's exact timeout_ns, and
    // reset completed lists for reuse. Unresolved in-flight handles stay in tracked_.
    bool sync(uint64_t timeout_ns = kInfiniteTimeoutNs) {
        if (cap_ == 0) return true;
        if (!ops_.complete()) {
            last_error_ = kResultErrorInvalidArgument;
            return false;
        }
        const bool flushed = flush();
        // Even if flushing pending_ failed, still drain previously submitted tracked_ work.
        const bool drained = drain_tracked(timeout_ns);
        return flushed && drained;
    }

    bool sync_default_timeout() { return sync(timeout_ns_); }

    // Error / abort recovery. Never double-closes and never resets an in-flight list.
    bool reset_on_error() {
        if (cap_ == 0) return true;
        if (!ops_.complete()) {
            last_error_ = kResultErrorInvalidArgument;
            return false;
        }
        bool ok = true;
        try {
            if (tracked_.capacity() < tracked_.size() + pending_.size()) {
                tracked_.reserve(tracked_.size() + pending_.size());
            }
        } catch (...) {
            last_error_ = kResultErrorOutOfHostMemory;
            return false;
        }
        // Clean unflushed recorded lists: close once if still open, then reset.
        for (Entry& e : pending_) {
            if (!e.closed) {
                const Result r = ops_.close_list(ops_.user, e.list);
                if (r == kResultSuccess) {
                    e.closed = true;
                } else {
                    last_error_ = r;
                    ok = false;
                    continue; // failed close: relinquish to caller without touching again
                }
            }
            if (!try_reset_closed(e)) {
                tracked_.push_back(e); // closed but reset failed: retain for retry, never re-close
                ok = false;
            }
        }
        pending_.clear();

        const bool drained = drain_tracked(timeout_ns_);
        return drained && ok;
    }

    // Destructor-safe teardown (non-throwing, idempotent). Returns true ONLY when all
    // pending/tracked work drained cleanly. On failure, unresolved entries stay in tracked_
    // so has_unresolved()/unresolved_count() remain accurate and record_append() keeps
    // rejecting those handles. At most one failed teardown sync is attempted per failure
    // streak (repeated shutdown() calls after a failure have no side effects).
    [[nodiscard]] bool shutdown() noexcept {
        if (cap_ == 0) return true;
        if (shutdown_failed_) return false;
        if (!ops_.complete() || !storage_ok_) {
            // Unclosed pending entries are relinquished to caller; never drop tracked_.
            pending_.clear();
            submit_buf_.clear();
            shutdown_failed_ = !tracked_.empty();
            return tracked_.empty();
        }
        bool ok = false;
        try {
            // sync() flushes pending, syncs once with timeout_ns_ and resets completed lists.
            ok = sync(timeout_ns_);
        } catch (...) {
            ok = false;
        }
        submit_buf_.clear();
        const bool clean = ok && pending_.empty() && tracked_.empty();
        if (!clean) shutdown_failed_ = true;
        return clean;
    }

private:
    struct Entry {
        Handle list = nullptr;
        bool closed = false;
        bool inflight = false;
    };

    static bool contains(const std::vector<Entry>& v, Handle h) noexcept {
        for (const Entry& e : v) {
            if (e.list == h) return true;
        }
        return false;
    }

    static size_t grown_capacity(size_t cur, size_t need) noexcept {
        size_t c = cur ? cur : 320u;
        const size_t max_sz = (std::numeric_limits<size_t>::max)() / 2u;
        while (c < need) {
            if (c > max_sz) { c = need; break; }
            c *= 2u;
        }
        return c;
    }

    bool ensure_append_storage() noexcept {
        const size_t max_sz = (std::numeric_limits<size_t>::max)();
        if (pending_.size() == max_sz || tracked_.size() > max_sz - (pending_.size() + 1u)) {
            last_error_ = kResultErrorOutOfHostMemory;
            return false;
        }
        const size_t need_pending = pending_.size() + 1u;
        const size_t need_tracked = tracked_.size() + need_pending;
        try {
            if (pending_.capacity() < need_pending) {
                pending_.reserve(grown_capacity(pending_.capacity(), need_pending));
            }
            if (submit_buf_.capacity() < need_pending) {
                submit_buf_.reserve(grown_capacity(submit_buf_.capacity(), need_pending));
            }
            if (tracked_.capacity() < need_tracked) {
                tracked_.reserve(grown_capacity(tracked_.capacity(), need_tracked));
            }
        } catch (...) {
            // reserve() on trivially-copyable Entry/Handle leaves originals untouched on throw.
            last_error_ = kResultErrorOutOfHostMemory;
            return false;
        }
        return true;
    }

    bool try_reset_closed(Entry& e) noexcept {
        if (!e.closed || e.inflight || !ops_.reset_list) return false;
        const Result r = ops_.reset_list(ops_.user, e.list);
        if (r != kResultSuccess) {
            last_error_ = r;
            return false;
        }
        return true;
    }

    bool drain_tracked(uint64_t timeout_ns) noexcept {
        if (tracked_.empty()) return true;
        bool any_inflight = false;
        for (const Entry& e : tracked_) {
            if (e.inflight) { any_inflight = true; break; }
        }
        if (any_inflight) {
            if (!ops_.sync_queue) {
                last_error_ = kResultErrorInvalidArgument;
            } else {
                const Result r = ops_.sync_queue(ops_.user, queue_, timeout_ns);
                if (r == kResultSuccess) {
                    for (Entry& e : tracked_) {
                        if (e.inflight) e.inflight = false;
                    }
                } else {
                    last_error_ = r;
                }
            }
        }

        // In-place compaction: zero allocations, retains unresolved in-flight handles
        // and closed entries whose reset failed.
        size_t w = 0;
        for (size_t i = 0; i < tracked_.size(); ++i) {
            Entry e = tracked_[i];
            if (e.inflight || !try_reset_closed(e)) {
                tracked_[w++] = e;
            }
        }
        tracked_.erase(tracked_.begin() + static_cast<ptrdiff_t>(w), tracked_.end());
        return tracked_.empty();
    }

    Ops ops_{};
    Handle queue_ = nullptr;
    uint32_t cap_ = 0;
    uint64_t timeout_ns_ = kInfiniteTimeoutNs;
    Result last_error_ = kResultSuccess;
    bool storage_ok_ = false;
    bool shutdown_failed_ = false;
    std::vector<Entry> pending_;
    std::vector<Entry> tracked_;
    std::vector<Handle> submit_buf_;
};

} // namespace b70::l0_batch
