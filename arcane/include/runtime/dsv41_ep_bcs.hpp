#pragma once
// Wave-21E / #453. Standalone directed IPC push probe. No changes to EP
// dispatch, no shared-context shortcut and no staged transport.
#include "dsv41_ep.hpp"

#include <span>

namespace b70::dsv41_ep::bcs {

constexpr uint32_t compute_flag = 1u, copy_flag = 2u;

struct QueueGroupDesc {
    uint32_t ordinal, flags, numQueues;
    size_t maxMemoryFillPatternSize;
};

// Prefer the group with most physical engines, then the lowest ordinal.
// Actual transfer speed is measured separately for each directed edge.
inline QueueGroupDesc select_bcs_queue_group(std::span<const QueueGroupDesc> groups) {
    const QueueGroupDesc* best = nullptr;
    for (const auto& g : groups) {
        if (!g.numQueues || !(g.flags & copy_flag) || (g.flags & compute_flag)) continue;
        if (!best || g.numQueues > best->numQueues ||
            (g.numQueues == best->numQueues && g.ordinal < best->ordinal)) best = &g;
    }
    if (!best) throw std::runtime_error("no dedicated copy-only queue group (host fallback disabled)");
    return *best;
}

struct Edge { int src, dst; };

inline std::vector<Edge> directed_edges(int cards) {
    if (cards != 2 && cards != kEpRanks) throw std::invalid_argument("expected 2 or 6 cards");
    std::vector<Edge> edges;
    for (int s = 0; s < cards; ++s)
        for (int d = 0; d < cards; ++d)
            if (s != d) edges.push_back({s, d});
    return edges;
}

struct Layout {
    size_t width, rows, src_offset, dst_offset, src_pitch, dst_pitch, guard;

    size_t extent(size_t offset, size_t pitch) const {
        if (!width || !rows || pitch < width) throw std::invalid_argument("invalid row layout");
        const size_t last = checked_mul(rows - 1, pitch, "row offset overflow");
        if (offset > SIZE_MAX - last || width > SIZE_MAX - last - offset ||
            guard > SIZE_MAX - last - offset - width) throw std::invalid_argument("extent overflow");
        return offset + last + width + guard;
    }
    size_t src_bytes() const { return extent(src_offset, src_pitch); }
    size_t dst_bytes() const { return extent(dst_offset, dst_pitch); }
    static constexpr Layout contiguous(size_t bytes) { return {bytes, 1, 0, 0, bytes, bytes, 0}; }
};

using Clock = std::chrono::steady_clock;
inline Clock::time_point deadline() { return Clock::now() + std::chrono::seconds(5); }

inline uint64_t remaining_ns(Clock::time_point end) {
    const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(end - Clock::now());
    return left.count() > 0 ? static_cast<uint64_t>(left.count()) : 0;
}

// Submission errors can leave partially submitted work. Keep ownership
// until a positive drain, even after an event timeout or a failed execute.
class Pending {
    bool active_ = false;
public:
    bool active() const { return active_; }
    void start() {
        if (active_) throw std::logic_error("queue still in flight");
        active_ = true;
    }
    template<class Wait>
    bool drain(Clock::time_point end, Wait wait) {
        if (active_ && wait(remaining_ns(end))) active_ = false;
        return !active_;
    }
};

#if defined(B70_DSV41_EP_HAS_L0)
static_assert(compute_flag == ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);
static_assert(copy_flag == ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY);

inline void check(ze_result_t rc, const char* op) {
    if (rc != ZE_RESULT_SUCCESS)
        throw std::runtime_error(std::string(op) + " Level Zero result=" + std::to_string(rc) +
                                 (rc == ZE_RESULT_NOT_READY ? " (timeout)" : ""));
}

struct Api {
    ZeDynLoader loader;
    template<class Fn> Fn require(const char* name) const {
        auto f = loader.symbol<Fn>(name);
        if (!f) throw std::runtime_error(std::string("libze_loader.so.1 missing ") + name);
        return f;
    }
#define B70_BCS_API(name) decltype(&::name) name = require<decltype(&::name)>(#name)
    B70_BCS_API(zeDeviceGetCommandQueueGroupProperties);
    B70_BCS_API(zeDeviceCanAccessPeer);
    B70_BCS_API(zeMemAllocDevice);
    B70_BCS_API(zeMemFree);
    B70_BCS_API(zeMemGetIpcHandle);
    B70_BCS_API(zeMemOpenIpcHandle);
    B70_BCS_API(zeMemCloseIpcHandle);
    B70_BCS_API(zeCommandQueueCreate);
    B70_BCS_API(zeCommandQueueDestroy);
    B70_BCS_API(zeCommandQueueExecuteCommandLists);
    B70_BCS_API(zeCommandQueueSynchronize);
    B70_BCS_API(zeCommandListCreate);
    B70_BCS_API(zeCommandListDestroy);
    B70_BCS_API(zeCommandListReset);
    B70_BCS_API(zeCommandListClose);
    B70_BCS_API(zeCommandListAppendMemoryCopy);
    B70_BCS_API(zeCommandListAppendMemoryFill);
    B70_BCS_API(zeCommandListAppendBarrier);
    B70_BCS_API(zeCommandListAppendSignalEvent);
    B70_BCS_API(zeCommandListAppendWaitOnEvents);
    B70_BCS_API(zeEventPoolCreate);
    B70_BCS_API(zeEventPoolDestroy);
    B70_BCS_API(zeEventCreate);
    B70_BCS_API(zeEventDestroy);
    B70_BCS_API(zeEventHostSynchronize);
    B70_BCS_API(zeEventHostReset);
    B70_BCS_API(zeEventQueryStatus);
#undef B70_BCS_API

    std::vector<QueueGroupDesc> groups(ze_device_handle_t device) const {
        uint32_t n = 0;
        check(zeDeviceGetCommandQueueGroupProperties(device, &n, nullptr), "group count");
        std::vector<ze_command_queue_group_properties_t> props(n);
        for (auto& p : props) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        if (n) check(zeDeviceGetCommandQueueGroupProperties(device, &n, props.data()), "queue groups");
        std::vector<QueueGroupDesc> result;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& p = props.at(i);
            result.push_back({i, p.flags, p.numQueues, p.maxMemoryFillPatternSize});
        }
        return result;
    }
};

// Each stream has one reusable regular list and a host-visible completion
// event. The rank owner drains ALL streams before destroying any objects.
struct Stream {
    const Api& api;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;
    ze_event_handle_t done = nullptr;
    Pending pending;
    bool recorded = false;

    explicit Stream(const Api& a) : api(a) {}
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    void create(ze_context_handle_t ctx, ze_device_handle_t dev, uint32_t ordinal,
                ze_event_pool_handle_t pool, uint32_t slot) {
        ze_command_queue_desc_t q{};
        q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        q.ordinal = ordinal;
        q.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        q.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        check(api.zeCommandQueueCreate(ctx, dev, &q, &queue), "queue create");
        ze_command_list_desc_t l{};
        l.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        l.commandQueueGroupOrdinal = ordinal;
        check(api.zeCommandListCreate(ctx, dev, &l, &list), "list create");
        ze_event_desc_t e{};
        e.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        e.index = slot;
        e.signal = e.wait = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
        check(api.zeEventCreate(pool, &e, &done), "event create");
    }

    void begin(ze_event_handle_t after = nullptr) {
        if (pending.active()) throw std::logic_error("list reset before completion");
        if (recorded) {
            check(api.zeCommandListReset(list), "list reset");
            check(api.zeEventHostReset(done), "event reset");
        }
        recorded = true;
        if (after) check(api.zeCommandListAppendWaitOnEvents(list, 1, &after), "wait producer");
    }

    void copy(void* dst, const void* src, size_t bytes) {
        check(api.zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "copy");
    }

    void close() {
        // Independent row copies may reorder, but all must precede the signal.
        check(api.zeCommandListAppendBarrier(list, nullptr, 0, nullptr), "completion barrier");
        check(api.zeCommandListAppendSignalEvent(list, done), "signal");
        check(api.zeCommandListClose(list), "list close");
    }

    void execute() {
        pending.start();
        check(api.zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "queue execute");
    }

    bool drain(Clock::time_point end) {
        return pending.drain(end, [&](uint64_t ns) {
            return api.zeCommandQueueSynchronize(queue, ns) == ZE_RESULT_SUCCESS;
        });
    }

    void finish(Clock::time_point end) {
        check(api.zeEventHostSynchronize(done, remaining_ns(end)), "completion event");
        check(api.zeEventQueryStatus(done), "event status");
        if (!drain(end)) throw std::runtime_error("queue synchronization failed or timed out");
    }
};
#endif
}  // namespace b70::dsv41_ep::bcs
