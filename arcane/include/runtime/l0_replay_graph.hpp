#pragma once
// Native replay on one borrowed, asynchronous, in-order immediate list.
// The queue, context, kernel owners and referenced allocations must outlive
// replay. Serialize access with SYCL submissions. No zeInit, SYCL or link-time
// loader dependency. Requires Level Zero headers with mutable CL declarations.
#include "ze_dyn_loader.hpp"
#include <level_zero/ze_api.h>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

// The experimental driver header isn't shipped with every loader SDK.
// Forward declarations match driver_experimental/zex_graph.h. The newer Ext
// entry points have a different argument order and are NOT interchangeable.
struct _ze_graph_handle_t;
struct _ze_executable_graph_handle_t;

namespace b70 {
namespace replay_detail {
using Graph = ::_ze_graph_handle_t*;
using Executable = ::_ze_executable_graph_handle_t*;
using List = ze_command_list_handle_t;
constexpr auto unavailable = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
constexpr auto invalid = ZE_RESULT_ERROR_INVALID_ARGUMENT;

struct Dispatch {
    std::shared_ptr<ZeDynLoader> library;
    List immediate = nullptr;
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    uint32_t ordinal = 0;
    bool has_append = false, has_arguments = false, has_graph = false;

    decltype(&zeCommandListHostSynchronize) sync = nullptr;
    decltype(&zeCommandListCreate) create = nullptr;
    decltype(&zeCommandListDestroy) destroy = nullptr;
    decltype(&zeCommandListClose) close = nullptr;
    decltype(&zeCommandListAppendLaunchKernel) launch = nullptr;
    decltype(&zeCommandListImmediateAppendCommandListsExp) append_lists = nullptr;
    decltype(&zeCommandListGetNextCommandIdExp) next_id = nullptr;
    decltype(&zeCommandListUpdateMutableCommandsExp) update = nullptr;

    ze_result_t (ZE_APICALL *begin)(List, void*) = nullptr;
    ze_result_t (ZE_APICALL *end)(List, Graph*, void*) = nullptr;
    ze_result_t (ZE_APICALL *instantiate)(Graph, Executable*, void*) = nullptr;
    ze_result_t (ZE_APICALL *append_graph)(List, Executable, void*, ze_event_handle_t,
                                           uint32_t, ze_event_handle_t*) = nullptr;
    ze_result_t (ZE_APICALL *destroy_graph)(Graph) = nullptr;
    ze_result_t (ZE_APICALL *destroy_exec)(Executable) = nullptr;

    bool lists() const noexcept {
        return immediate && sync && has_append && context && device && create && destroy &&
               close && launch && append_lists;
    }
    bool arguments() const noexcept { return lists() && has_arguments && next_id && update; }
    bool graphs() const noexcept {
        return immediate && sync && has_graph && begin && end && instantiate &&
               append_graph && destroy_graph && destroy_exec;
    }
};

template<class Fn>
inline Fn extension(decltype(&zeDriverGetExtensionFunctionAddress) lookup,
                    ze_driver_handle_t driver, const char* name) noexcept {
    void* address = nullptr;
    if (!lookup || lookup(driver, name, &address) != ZE_RESULT_SUCCESS || !address) return nullptr;
    return std::bit_cast<Fn>(address);
}

inline Dispatch discover(ze_driver_handle_t driver, List imm) {
    if (!driver || !imm) return {};
    Dispatch f;
    f.library = std::make_shared<ZeDynLoader>();
    const auto& lib = *f.library;
    const auto properties = lib.symbol<decltype(&zeDriverGetExtensionProperties)>(
        "zeDriverGetExtensionProperties");
    const auto lookup = lib.symbol<decltype(&zeDriverGetExtensionFunctionAddress)>(
        "zeDriverGetExtensionFunctionAddress");
    const auto is_imm = lib.symbol<decltype(&zeCommandListIsImmediate)>("zeCommandListIsImmediate");
    ze_bool_t immediate = 0;
    uint32_t count = 0;
    if (!properties || !is_imm || is_imm(imm, &immediate) || !immediate ||
        properties(driver, &count, nullptr) || !count) return {};
    std::vector<ze_driver_extension_properties_t> props(count);
    if (properties(driver, &count, props.data()) || count > props.size()) return {};
    auto advertised = [&](const char* name) {
        for (uint32_t i = 0; i < count; ++i) {
            if (ZE_MAJOR_VERSION(props[i].version) == 1 &&
                std::strncmp(props[i].name, name, sizeof(props[i].name)) == 0) return true;
        }
        return false;
    };
    f.immediate = imm;
    f.sync = lib.symbol<decltype(f.sync)>("zeCommandListHostSynchronize");
    f.has_graph = advertised("ZE_experimental_record_replay_graph");
    if (f.has_graph) {
        f.begin = extension<decltype(f.begin)>(lookup, driver, "zeCommandListBeginGraphCaptureExp");
        f.end = extension<decltype(f.end)>(lookup, driver, "zeCommandListEndGraphCaptureExp");
        f.instantiate = extension<decltype(f.instantiate)>(lookup, driver, "zeCommandListInstantiateGraphExp");
        f.append_graph = extension<decltype(f.append_graph)>(lookup, driver, "zeCommandListAppendGraphExp");
        f.destroy_graph = extension<decltype(f.destroy_graph)>(lookup, driver, "zeGraphDestroyExp");
        f.destroy_exec = extension<decltype(f.destroy_exec)>(lookup, driver, "zeExecutableGraphDestroyExp");
    }
    if (!advertised(ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME)) return f;
    const auto context = lib.symbol<decltype(&zeCommandListGetContextHandle)>("zeCommandListGetContextHandle");
    const auto device = lib.symbol<decltype(&zeCommandListGetDeviceHandle)>("zeCommandListGetDeviceHandle");
    const auto ordinal = lib.symbol<decltype(&zeCommandListGetOrdinal)>("zeCommandListGetOrdinal");
    if (!context || !device || !ordinal || context(imm, &f.context) ||
        device(imm, &f.device) || ordinal(imm, &f.ordinal) || !f.context || !f.device) return f;
    // Both tested drivers expose these Exp functions via the loader only.
    f.has_append = true;
    f.create = lib.symbol<decltype(f.create)>("zeCommandListCreate");
    f.destroy = lib.symbol<decltype(f.destroy)>("zeCommandListDestroy");
    f.close = lib.symbol<decltype(f.close)>("zeCommandListClose");
    f.launch = lib.symbol<decltype(f.launch)>("zeCommandListAppendLaunchKernel");
    f.append_lists = lib.symbol<decltype(f.append_lists)>("zeCommandListImmediateAppendCommandListsExp");
    if (!advertised(ZE_MUTABLE_COMMAND_LIST_EXP_NAME)) return f;
    const auto get_props = lib.symbol<decltype(&zeDeviceGetProperties)>("zeDeviceGetProperties");
    ze_mutable_command_list_exp_properties_t mut{};
    mut.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES;
    ze_device_properties_t dev{};
    dev.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    dev.pNext = &mut;
    if (!get_props || get_props(f.device, &dev) ||
        !(mut.mutableCommandFlags & ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS)) return f;
    f.has_arguments = true;
    f.next_id = lib.symbol<decltype(f.next_id)>("zeCommandListGetNextCommandIdExp");
    f.update = lib.symbol<decltype(f.update)>("zeCommandListUpdateMutableCommandsExp");
    return f;
}
} // namespace replay_detail

class L0ReplayApi {
    using Dispatch = replay_detail::Dispatch;
    std::shared_ptr<const Dispatch> dispatch_;
    friend class L0Replay;
public:
    L0ReplayApi() noexcept = default;
    L0ReplayApi(L0ReplayApi&&) noexcept = default;
    L0ReplayApi& operator=(L0ReplayApi&&) noexcept = default;
    explicit L0ReplayApi(Dispatch f) : dispatch_(std::make_shared<Dispatch>(std::move(f))) {}

    // Supply the driver of the queue's platform. Missing symbols, an unsupported
    // device and discovery errors all leave the corresponding path disabled.
    static L0ReplayApi load(ze_driver_handle_t driver, ze_command_list_handle_t imm) noexcept {
        try { return L0ReplayApi(replay_detail::discover(driver, imm)); }
        catch (...) { return {}; }
    }
    bool supports_graph() const noexcept { return dispatch_ && dispatch_->graphs(); }
    bool supports_closed() const noexcept { return dispatch_ && dispatch_->lists(); }
    bool supports_mutable() const noexcept { return dispatch_ && dispatch_->arguments(); }
};

// One submission at a time. wait() before changing arguments or reusing
// staging memory. A failed driver operation invalidates this recording. Never
// reissue an uncertain submission on a fallback path. Check wait() explicitly.
// If a queue can't drain, keep its owners alive for device recovery. Teardown
// leaves unsafe native handles alone instead of freeing live GPU resources.
class L0Replay {
protected:
    enum class State { empty, recording, captured, ready, pending, failed };
    struct Record {
        std::shared_ptr<const replay_detail::Dispatch> api;
        State state = State::empty;
        replay_detail::List list = nullptr;
        bool mutable_args = false;
        bool needs_drain = false;
        bool waited = false;
        replay_detail::Graph graph = nullptr;
        replay_detail::Executable exec = nullptr;

        explicit Record(const L0ReplayApi& source) : api(source.dispatch_) {}
        ze_result_t transition(ze_result_t rc, State next) noexcept {
            state = rc == ZE_RESULT_SUCCESS ? next : State::failed;
            return rc;
        }
        ~Record() {
            if (!api) return;
            // Respect a caller's timeout. Only an unwaited append gets a
            // bounded best-effort drain, otherwise just check completion.
            if (needs_drain && api->sync(api->immediate, waited ? 0 : 2'000'000'000ULL)) return;
            if (state == State::recording && !list) {
                replay_detail::Graph abandoned = nullptr;
                if (!api->end(api->immediate, &abandoned, nullptr)) graph = abandoned;
            }
            if (exec && api->destroy_exec(exec)) return;
            if (graph) api->destroy_graph(graph);
            if (list) api->destroy(list);
        }
    };
    std::unique_ptr<Record> r_;
    explicit L0Replay(const L0ReplayApi& api) : r_(std::make_unique<Record>(api)) {}
    L0Replay(L0Replay&&) noexcept = default;
    L0Replay& operator=(L0Replay&&) noexcept = default;
    ~L0Replay() = default;

public:
    bool ready() const noexcept { return r_ && r_->state == State::ready; }

    [[nodiscard]] ze_result_t append() noexcept {
        if (!ready()) return replay_detail::invalid;
        const auto& f = *r_->api;
        r_->needs_drain = true;
        r_->waited = false;
        auto rc = r_->list ? f.append_lists(f.immediate, 1, &r_->list, nullptr, 0, nullptr)
                           : f.append_graph(f.immediate, r_->exec, nullptr, nullptr, 0, nullptr);
        return r_->transition(rc, State::pending);
    }

    [[nodiscard]] ze_result_t wait(uint64_t timeout_ns) noexcept {
        if (!r_ || r_->state != State::pending) return replay_detail::invalid;
        r_->waited = true;
        const auto rc = r_->api->sync(r_->api->immediate, timeout_ns);
        if (rc == ZE_RESULT_SUCCESS) r_->needs_drain = false;
        if (rc == ZE_RESULT_NOT_READY) return rc;
        return r_->transition(rc, State::ready);
    }
};

class L0ExecutableGraph final : public L0Replay {
public:
    explicit L0ExecutableGraph(const L0ReplayApi& api) : L0Replay(api) {}

    // Begin creates its own source graph. Submit kernels to this same queue,
    // without waits, between begin and end. Destruction also ends an abandoned
    // capture (e.g. when a SYCL submission throws).
    [[nodiscard]] ze_result_t begin() noexcept {
        if (!r_ || !r_->api || !r_->api->graphs()) return replay_detail::unavailable;
        if (r_->state != State::empty) return replay_detail::invalid;
        return r_->transition(r_->api->begin(r_->api->immediate, nullptr), State::recording);
    }
    [[nodiscard]] ze_result_t end() noexcept {
        if (!r_ || r_->state != State::recording) return replay_detail::invalid;
        replay_detail::Graph graph = nullptr;
        auto rc = r_->api->end(r_->api->immediate, &graph, nullptr);
        if (!rc) {
            if (!graph) rc = replay_detail::invalid;
            else r_->graph = graph;
        }
        return r_->transition(rc, State::captured);
    }
    [[nodiscard]] ze_result_t instantiate() noexcept {
        if (!r_ || r_->state != State::captured) return replay_detail::invalid;
        replay_detail::Executable exec = nullptr;
        auto rc = r_->api->instantiate(r_->graph, &exec, nullptr);
        if (!rc) {
            if (!exec) rc = replay_detail::invalid;
            else r_->exec = exec;
        }
        return r_->transition(rc, State::ready);
    }
};

// Record a regular in-order list. The caller sets kernel arguments/group
// size before each launch. For mutable lists save each returned command ID.
class L0MutableCmdList final : public L0Replay {
public:
    enum class Mode { fixed, mutable_args };
    explicit L0MutableCmdList(const L0ReplayApi& api) : L0Replay(api) {}

    [[nodiscard]] ze_result_t create(Mode mode) noexcept {
        const bool mut = mode == Mode::mutable_args;
        if (!r_ || !r_->api || !(mut ? r_->api->arguments() : r_->api->lists()))
            return replay_detail::unavailable;
        if (r_->state != State::empty) return replay_detail::invalid;
        const auto& f = *r_->api;
        const ze_mutable_command_list_exp_desc_t ext{ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC, nullptr, 0};
        const ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, mut ? &ext : nullptr,
                                          f.ordinal, ZE_COMMAND_LIST_FLAG_IN_ORDER};
        replay_detail::List list = nullptr;
        auto rc = f.create(f.context, f.device, &desc, &list);
        if (!rc) {
            if (!list) rc = replay_detail::invalid;
            else r_->list = list;
        }
        r_->mutable_args = mut;
        return r_->transition(rc, State::recording);
    }

    [[nodiscard]] ze_result_t launch(ze_kernel_handle_t kernel, const ze_group_count_t& groups,
                                     uint64_t* id = nullptr) noexcept {
        if (!r_ || r_->state != State::recording || !kernel || r_->mutable_args != (id != nullptr))
            return replay_detail::invalid;
        const auto& f = *r_->api;
        if (id) {
            const ze_mutable_command_id_exp_desc_t desc{ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC,
                                                        nullptr, ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS};
            auto rc = f.next_id(r_->list, &desc, id);
            if (rc) return r_->transition(rc, State::failed);
        }
        return r_->transition(f.launch(r_->list, kernel, &groups, nullptr, 0, nullptr), State::recording);
    }

    [[nodiscard]] ze_result_t close() noexcept {
        if (!r_ || r_->state != State::recording) return replay_detail::invalid;
        return r_->transition(r_->api->close(r_->list), State::ready);
    }

    // first starts a caller-owned pNext chain of argument descriptors. On
    // success, update() closes the list itself and returns State::ready.
    [[nodiscard]] ze_result_t update(const ze_mutable_kernel_argument_exp_desc_t& first) noexcept {
        if (!ready() || !r_->mutable_args || first.stype != ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC)
            return replay_detail::invalid;
        const ze_mutable_commands_exp_desc_t desc{ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC, &first, 0};
        auto rc = r_->api->update(r_->list, &desc);
        if (rc) return r_->transition(rc, State::failed);
        return r_->transition(r_->api->close(r_->list), State::ready);
    }
};
} // namespace b70
