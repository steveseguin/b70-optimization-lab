#pragma once
// Wave-21L / #453. Only the caller's exported IPC regions and device USM
// participate in DMA. No host staging, background threads or device.hpp.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && \
    __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include "ze_dyn_loader.hpp"
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define B70_DSV41_EP_BCS_L0 1
#endif

namespace b70::dsv41_ep::bcs {
inline constexpr int pipe_ranks = 6;

struct PipeConfig {
    bool handoff = false, pull = false, mirror = false;
    bool enabled() const noexcept { return handoff || pull || mirror; }

    static PipeConfig from_env() noexcept {
        // Only an explicit 1 opts in. The master switch always wins.
        const auto flag = [](const char* key, bool fallback) {
            const char* p = std::getenv(key);
            return p ? std::strcmp(p, "1") == 0 : fallback;
        };
        if (!flag("B70_DSV41_EP_BCS", false)) return {};
        return {flag("B70_DSV41_EP_BCS_HANDOFF", true), flag("B70_DSV41_EP_BCS_PULL", true),
                flag("B70_DSV41_EP_BCS_MIRROR", true)};
    }
};

// A push lands at the same byte offset in the two views of the receiver's
// export. Only the receiving SYCL queue may address its private graph output.
struct Receiver {
    int rank;
    uint8_t* imported;
    const uint8_t* local;
    void* output;
};
struct Payload {
    const void* data;
    size_t bytes, offset;
};

// The #453 probe includes dsv41_ep.hpp itself. Defer group selection until
// instantiation (in dsv41_ep.hpp or a test including dsv41_ep_bcs.hpp) so
// either header can be included first, with one selector.
struct QueueGroupDesc;
inline QueueGroupDesc select_bcs_queue_group(std::span<const QueueGroupDesc>);

template<class Ops>
class Pipe {
    Ops ops_{};
    bool opened_ = false, ready_ = false;
    int owner_ = -1;
    unsigned pending_ = 0, joined_ = 0;

    void retire() noexcept {
        ops_.retire();
        pending_ = joined_ = 0;
        owner_ = -1;
    }
    static bool valid(int r) noexcept { return r >= 0 && r < pipe_ranks; }
    static unsigned bit(int r) noexcept { return 1u << static_cast<unsigned>(r); }

public:
    Pipe() = default;
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;
    ~Pipe() { release(); }
    bool ready() const noexcept { return ready_; }
    void check_idle() const {
        if (opened_ && (!ready_ || owner_ >= 0))
            throw std::runtime_error("EP BCS transfers still pending");
    }

    template<class... Args>
    bool init(bool enabled, bool same_device, int edges, Args&&... args) noexcept {
        if (!release() || !enabled || same_device || edges != pipe_ranks * (pipe_ranks - 1)) return false;
        try {
            opened_ = true;
            ops_.open(std::forward<Args>(args)...);
            for (int r = 0; r < pipe_ranks; ++r) {
                const auto groups = ops_.groups(r);
                const auto selected = select_bcs_queue_group(std::span{groups});
                ops_.create(r, selected.ordinal);
            }
            ready_ = true;
        } catch (...) {
            release();
        }
        return ready_;
    }

    // Error path also covers a partially appended batch, including peers
    // whose expert callbacks were never reached. Never retry a partial copy.
    bool drain() noexcept {
        if (!opened_) return true;
        if (!ops_.drain()) {
            ready_ = false;
            return false;
        }
        retire();
        if (!ready_) {
            ops_.close();
            opened_ = false;
        }
        return true;
    }
    bool release() noexcept {
        ready_ = false;
        return drain();
    }

    // One source barrier covers streams and optional pre, or both mirrors.
    // A single source engine orders the two DMAs. Both are in flight before
    // we enqueue either consumer, so the local copies can run concurrently.
    bool push(int src, Payload data, Receiver a, Receiver b = {}, Payload pre = {}, void* out_pre = nullptr) {
        check_idle();
        const auto receiver_ok = [src](const Receiver& d) {
            return valid(d.rank) && d.rank != src && d.imported && d.local && d.output;
        };
        if (!ready_ || !valid(src) || !data.bytes || !receiver_ok(a) ||
            (b.output && (!receiver_ok(b) || b.rank == a.rank || pre.bytes)) ||
            (pre.bytes && !out_pre) || !ops_.device_pointer(src, data.data) ||
            (pre.bytes && !ops_.device_pointer(src, pre.data))) return false;
        try {
            ops_.fence(src);
            const auto send = [&](Receiver d) {
                // NEO 26.44 permits BCS waits on imported events, but both
                // BCS signals and SYCL joins must use the local pool.
                ops_.reset(src, d.rank);
                ops_.reset(d.rank, d.rank);
                if (pre.bytes) ops_.copy(src, d.imported + pre.offset, pre.data, pre.bytes, -1, -1);
                ops_.copy(src, d.imported + data.offset, data.data, data.bytes, -1, d.rank);
                ops_.relay(d.rank, src, d.rank);
            };
            const auto receive = [&](Receiver d) {
                ops_.join(d.rank);
                ops_.local_copy(d.rank, d.output, d.local + data.offset, data.bytes);
                if (pre.bytes) ops_.local_copy(d.rank, out_pre, d.local + pre.offset, pre.bytes);
            };
            send(a);
            if (b.output) send(b);
            receive(a);
            if (b.output) receive(b);
            ops_.sync(a.rank);
            if (b.output) ops_.sync(b.rank);
            ops_.check_async(src);
            retire();
            return true;
        } catch (...) {
            drain();
            throw;
        }
    }

    // The owner publishes once after its FP32 export or FP16 pack. A peer's
    // own SYCL fence protects against older users (even abandoned pre-exports)
    // of its x slot. Subsequent metadata uploads do not gate the DMA.
    void pull(int owner, int r, void* dst, const void* src, size_t bytes) {
        if (!ready_ || !valid(owner) || !valid(r) || owner == r || !dst || !src || !bytes ||
            (owner_ >= 0 && owner_ != owner) || (pending_ & bit(r)))
            throw std::logic_error("invalid EP BCS pull");
        if (owner_ < 0) {
            owner_ = owner;
            ops_.reset(owner, owner);
            ops_.fence(owner);
            ops_.publish(owner);
        }
        ops_.reset(r, r);
        ops_.fence(r);
        ops_.copy(r, dst, src, bytes, owner, r);
        pending_ |= bit(r);
    }
    void join_pull(int r) {
        if (!valid(r) || !(pending_ & bit(r)) || (joined_ & bit(r))) throw std::logic_error("unpaired EP BCS wait");
        ops_.join(r);
        joined_ |= bit(r);
    }
    // Called after exchange_impl's existing wait_and_throw on all active
    // peers. No event is recycled until the last waiter has finished.
    void finish_pulls() {
        if (pending_ != joined_) throw std::logic_error("unconsumed EP BCS pull");
        if (owner_ >= 0) retire();
    }
};

#if defined(B70_DSV41_EP_BCS_L0)
class NativeOps {
    static constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
    struct Rank {
        sycl::queue* q = nullptr;
        ze_context_handle_t ctx = nullptr;
        ze_device_handle_t dev = nullptr;
        ze_command_list_handle_t list = nullptr;
        // In pool[s], slot s publishes or completes local work. Each other
        // slot d completes a push from s to d. Imported views are wait-only.
        std::array<ze_event_pool_handle_t, pipe_ranks> pool{};
        std::array<std::array<ze_event_handle_t, pipe_ranks>, pipe_ranks> event{};
        ze_ipc_event_pool_handle_t ipc{};
        bool exported = false, submitted = false;
        std::vector<sycl::event> keep;
    };
    std::vector<Rank> ranks_;
    Rank& at(int r) noexcept { return ranks_[static_cast<size_t>(r)]; }

#define B70_EP_BCS_SYMBOLS(X) \
    X(zeDeviceGetCommandQueueGroupProperties) \
    X(zeMemGetAllocProperties) \
    X(zeCommandListCreateImmediate) \
    X(zeCommandListDestroy) \
    X(zeCommandListHostSynchronize) \
    X(zeCommandListAppendMemoryCopy) \
    X(zeCommandListAppendBarrier) \
    X(zeEventPoolCreate) \
    X(zeEventPoolDestroy) \
    X(zeEventPoolGetIpcHandle) \
    X(zeEventPoolOpenIpcHandle) \
    X(zeEventPoolCloseIpcHandle) \
    X(zeEventPoolPutIpcHandle) \
    X(zeEventCreate) \
    X(zeEventDestroy) \
    X(zeEventHostReset) \
    X(zeEventHostSignal) \
    X(zeEventQueryStatus)
#define B70_EP_BCS_FUNCTION(name) decltype(&::name) name = nullptr;
    B70_EP_BCS_SYMBOLS(B70_EP_BCS_FUNCTION)
#undef B70_EP_BCS_FUNCTION

    static void check_result(ze_result_t rc, const char* op) {
        if (rc != ZE_RESULT_SUCCESS)
            throw std::runtime_error(std::string("EP BCS ") + op + " failed: " + std::to_string(rc));
    }
    static sycl::event wrap(Rank& x, size_t s) {
        return sycl::make_event<backend>({x.event[s][s], sycl::ext::oneapi::level_zero::ownership::keep},
                                         x.q->get_context());
    }

public:
    void open(const ZeDynLoader& loader, const std::array<sycl::queue*, pipe_ranks>& queues) {
#define B70_EP_BCS_LOAD(name) if (!(name = loader.symbol<decltype(name)>(#name))) throw std::runtime_error(#name);
        B70_EP_BCS_SYMBOLS(B70_EP_BCS_LOAD)
#undef B70_EP_BCS_LOAD
#undef B70_EP_BCS_SYMBOLS
        ranks_.resize(pipe_ranks);
        for (size_t i = 0; i < ranks_.size(); ++i) {
            auto& x = ranks_[i];
            x.keep.reserve(2);
            x.q = queues[i];
            if (!x.q || !x.q->is_in_order() || x.q->get_backend() != backend)
                throw std::runtime_error("EP BCS needs in-order L0 queues");
            x.ctx = sycl::get_native<backend>(x.q->get_context());
            x.dev = sycl::get_native<backend>(x.q->get_device());
            for (size_t j = 0; j < i; ++j)
                if (x.ctx == ranks_[j].ctx || x.dev == ranks_[j].dev)
                    throw std::runtime_error("EP BCS needs six distinct IPC ranks");
        }
    }

    template<class Group = QueueGroupDesc>
    std::vector<Group> groups(int r) {
        uint32_t n = 0;
        auto dev = at(r).dev;
        check_result(zeDeviceGetCommandQueueGroupProperties(dev, &n, nullptr), "group count");
        std::vector<ze_command_queue_group_properties_t> props(n);
        for (auto& p : props) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        if (n) check_result(zeDeviceGetCommandQueueGroupProperties(dev, &n, props.data()), "queue groups");
        std::vector<Group> result;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& p = props.at(i);
            result.push_back({i, p.flags, p.numQueues, p.maxMemoryFillPatternSize});
        }
        return result;
    }

    void create(int r, uint32_t ordinal) {
        auto& x = at(r);
        ze_command_queue_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        desc.ordinal = ordinal;
        desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        check_result(zeCommandListCreateImmediate(x.ctx, x.dev, &desc, &x.list), "immediate list");
        const size_t s = static_cast<size_t>(r);
        ze_event_pool_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        pd.flags = ZE_EVENT_POOL_FLAG_IPC | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        pd.count = pipe_ranks;
        check_result(zeEventPoolCreate(x.ctx, &pd, 1, &x.dev, &x.pool[s]), "pool");
        check_result(zeEventPoolGetIpcHandle(x.pool[s], &x.ipc), "export pool");
        x.exported = true;
        // A foreign ze_event_handle_t is illegal even in the same process.
        // Import the pool into each context and create its own slot handles.
        ze_event_desc_t ed{};
        ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.signal = ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
        for (auto& y : ranks_) {
            if (&y != &x) check_result(zeEventPoolOpenIpcHandle(y.ctx, x.ipc, &y.pool[s]), "import pool");
            for (uint32_t slot = 0; slot < pipe_ranks; ++slot) {
                ed.index = slot;
                check_result(zeEventCreate(y.pool[s], &ed, &y.event[s][slot]), "event");
            }
        }
        // Probe every IPC alias, but wrap only the local completion in SYCL.
        for (uint32_t slot = 0; slot < pipe_ranks; ++slot) {
            check_result(zeEventHostSignal(x.event[s][slot]), "probe signal");
            for (auto& y : ranks_) check_result(zeEventQueryStatus(y.event[s][slot]), "probe alias");
            if (slot == s) (void)wrap(x, s);
            reset(r, static_cast<int>(slot));
            for (auto& y : ranks_)
                if (zeEventQueryStatus(y.event[s][slot]) != ZE_RESULT_NOT_READY)
                    throw std::runtime_error("EP BCS stale IPC event");
        }
    }

    bool device_pointer(int r, const void* p) {
        auto& x = at(r);
        ze_memory_allocation_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
        ze_device_handle_t dev = nullptr;
        return zeMemGetAllocProperties(x.ctx, p, &props, &dev) == ZE_RESULT_SUCCESS &&
               props.type == ZE_MEMORY_TYPE_DEVICE && dev == x.dev;
    }
    void reset(int r, int slot = -1) {
        if (slot < 0) slot = r;
        check_result(zeEventHostReset(at(r).event[static_cast<size_t>(r)][static_cast<size_t>(slot)]), "reset");
    }
    void fence(int r) {
        auto& x = at(r);
        // A raw CCS list cannot see SYCL's copy offload. Capture the *queue*
        // barrier and retain its event until all BCS readers have retired.
        auto& producer = x.keep.emplace_back(x.q->ext_oneapi_submit_barrier());
        ze_event_handle_t ev = nullptr;
        try {
            if (producer.get_backend() == backend) ev = sycl::get_native<backend>(producer);
        } catch (const sycl::exception&) {
            // An optimized-out barrier may have no native event.
        }
        if (!ev) { x.q->wait_and_throw(); return; }
        x.submitted = true;
        check_result(zeCommandListAppendBarrier(x.list, nullptr, 1, &ev), "producer wait");
    }
    void publish(int r) {
        auto& x = at(r);
        const size_t s = static_cast<size_t>(r);
        x.submitted = true;
        check_result(zeCommandListAppendBarrier(x.list, x.event[s][s], 0, nullptr), "publish");
    }
    void copy(int r, void* dst, const void* src, size_t bytes, int wait_owner, int signal_slot) {
        auto& x = at(r);
        x.submitted = true;
        const size_t owner = static_cast<size_t>(wait_owner);
        auto* dep = wait_owner < 0 ? nullptr : &x.event[owner][owner];
        auto done = signal_slot < 0 ? nullptr : x.event[static_cast<size_t>(r)][static_cast<size_t>(signal_slot)];
        check_result(zeCommandListAppendMemoryCopy(x.list, dst, src, bytes, done, dep ? 1u : 0u, dep), "copy");
    }
    void relay(int dst, int wait_owner, int wait_slot) {
        auto& x = at(dst);
        x.submitted = true;
        const size_t d = static_cast<size_t>(dst);
        auto dep = x.event[static_cast<size_t>(wait_owner)][static_cast<size_t>(wait_slot)];
        check_result(zeCommandListAppendBarrier(x.list, x.event[d][d], 1, &dep), "relay");
    }
    void join(int r) {
        auto& x = at(r);
        auto& consumer = x.keep.emplace_back(wrap(x, static_cast<size_t>(r)));
        x.q->ext_oneapi_submit_barrier({consumer});
    }
    void local_copy(int r, void* dst, const void* src, size_t bytes) { at(r).q->memcpy(dst, src, bytes); }
    void sync(int r) { at(r).q->wait_and_throw(); }
    void check_async(int r) { at(r).q->throw_asynchronous(); }

    bool drain() noexcept {
        bool ok = true;
        for (auto& x : ranks_)
            if (x.submitted && zeCommandListHostSynchronize(x.list, 5'000'000'000ULL) != ZE_RESULT_SUCCESS)
                ok = false;
        if (!ok) return false; // a consumer may still be blocked on a lost producer
        for (auto& x : ranks_) {
            if (!x.keep.empty()) {
                try { x.q->wait(); } catch (...) { ok = false; }
            }
        }
        return ok;
    }
    void retire() noexcept {
        for (auto& x : ranks_) {
            x.submitted = false;
            x.keep.clear();
        }
    }
    void close() noexcept {
        for (auto& x : ranks_) if (x.list) (void)zeCommandListDestroy(x.list);
        for (auto& x : ranks_)
            for (const auto& slots : x.event)
                for (auto e : slots) if (e) (void)zeEventDestroy(e);
        for (size_t s = 0; s < ranks_.size(); ++s)
            for (auto& x : ranks_)
                if (&x != &ranks_[s] && x.pool[s]) (void)zeEventPoolCloseIpcHandle(x.pool[s]);
        for (size_t s = 0; s < ranks_.size(); ++s) {
            auto& x = ranks_[s];
            if (x.exported) (void)zeEventPoolPutIpcHandle(x.ctx, x.ipc);
            if (x.pool[s]) (void)zeEventPoolDestroy(x.pool[s]);
        }
        ranks_.clear();
    }
};
#endif
} // namespace b70::dsv41_ep::bcs

namespace b70::dsv41_ep {
#if defined(B70_DSV41_EP_BCS_L0)
using Dsv41EpBcsPipe = bcs::Pipe<bcs::NativeOps>;
#else
struct Dsv41EpBcsPipe {
    template<class... Args> bool init(Args&&...) noexcept { return false; }
    bool ready() const noexcept { return false; }
    void check_idle() const {}
    bool drain() noexcept { return true; }
    bool release() noexcept { return true; }
    bool push(int, bcs::Payload, bcs::Receiver, bcs::Receiver = {}, bcs::Payload = {}, void* = nullptr) { return false; }
    void pull(int, int, void*, const void*, size_t) {}
    void join_pull(int) {}
    void finish_pulls() {}
};
#endif
} // namespace b70::dsv41_ep
