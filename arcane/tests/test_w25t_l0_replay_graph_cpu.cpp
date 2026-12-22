// Host-only. Compile with C++20, -fsanitize=address,undefined -Wall -Wextra -Werror.
// Uses SDK declarations only. No zeInit, GPU, SYCL or loader installation needed.
#include "../include/runtime/l0_replay_graph.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#ifdef SYCL_LANGUAGE_VERSION
#error "Replay must compile without SYCL"
#endif
#if __has_include(<level_zero/driver_experimental/zex_graph.h>)
#include <level_zero/driver_experimental/zex_graph.h>
using Table = b70::replay_detail::Dispatch;
static_assert(std::is_same_v<decltype(Table::begin), decltype(&zeCommandListBeginGraphCaptureExp)>);
static_assert(std::is_same_v<decltype(Table::end), decltype(&zeCommandListEndGraphCaptureExp)>);
static_assert(std::is_same_v<decltype(Table::instantiate), decltype(&zeCommandListInstantiateGraphExp)>);
static_assert(std::is_same_v<decltype(Table::append_graph), decltype(&zeCommandListAppendGraphExp)>);
static_assert(std::is_same_v<decltype(Table::destroy_graph), decltype(&zeGraphDestroyExp)>);
static_assert(std::is_same_v<decltype(Table::destroy_exec), decltype(&zeExecutableGraphDestroyExp)>);
#endif

namespace {
using namespace b70::replay_detail;
using Api = b70::L0ReplayApi;
using Capture = b70::L0ExecutableGraph;
using Commands = b70::L0MutableCmdList;
using Mode = Commands::Mode;
template<class T>
constexpr bool move_only = std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>
                          && !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T>;
static_assert(move_only<Api> && move_only<Capture> && move_only<Commands>);

int checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

constexpr auto ok = ZE_RESULT_SUCCESS;
constexpr auto error = ZE_RESULT_ERROR_DEVICE_LOST;
template<class T> T handle(uintptr_t tag) { return reinterpret_cast<T>(tag); }
const auto imm = handle<List>(1);
const auto list = handle<List>(2);
const auto graph = handle<Graph>(3);
const auto exec = handle<Executable>(4);
const auto kernel = handle<ze_kernel_handle_t>(5);
constexpr ze_group_count_t groups{4, 1, 1};
constexpr uint64_t command_id = 0x100000003ULL;

struct Mock {
    unsigned begins{}, ends{}, graphs{}, execs{}, lists{}, submits{}, closes{}, updates{}, launches{}, waits{};
    uint64_t timeout{};
    bool mut{}, null_output{};
    ze_result_t sync_rc = ok, close_rc = ok, update_rc = ok, destroy_rc = ok;
    ze_result_t begin_rc = ok, end_rc = ok, instantiate_rc = ok, append_rc = ok, id_rc = ok;
} m;

ze_result_t ZE_APICALL sync_list(List l, uint64_t ns) {
    CHECK(l == imm);
    ++m.waits;
    m.timeout = ns;
    return m.sync_rc;
}
ze_result_t ZE_APICALL begin(List l, void* next) {
    CHECK(l == imm && !next);
    ++m.begins;
    return m.begin_rc;
}
ze_result_t ZE_APICALL end(List l, Graph* g, void* next) {
    CHECK(l == imm && !next);
    ++m.ends;
    if (!m.null_output) *g = graph;
    return m.end_rc;
}
ze_result_t ZE_APICALL instantiate(Graph g, Executable* e, void* next) {
    CHECK(g == graph && !next);
    if (!m.null_output) *e = exec;
    return m.instantiate_rc;
}
ze_result_t ZE_APICALL submit_graph(List l, Executable e, void* next, ze_event_handle_t signal,
                                    uint32_t count, ze_event_handle_t* wait) {
    CHECK(l == imm && e == exec && !next && !signal && !count && !wait);
    ++m.submits;
    return m.append_rc;
}
ze_result_t ZE_APICALL destroy_exec(Executable e) {
    CHECK(e == exec && !m.graphs);
    ++m.execs;
    return m.destroy_rc;
}
ze_result_t ZE_APICALL destroy_graph(Graph g) {
    CHECK(g == graph);
    ++m.graphs;
    return ok;
}
ze_result_t ZE_APICALL create(ze_context_handle_t ctx, ze_device_handle_t dev,
                              const ze_command_list_desc_t* desc, List* output) {
    CHECK(ctx && dev && desc->stype == ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
    CHECK(desc->commandQueueGroupOrdinal == 7 && desc->flags == ZE_COMMAND_LIST_FLAG_IN_ORDER);
    auto ext = static_cast<const ze_mutable_command_list_exp_desc_t*>(desc->pNext);
    CHECK(m.mut ? ext && ext->stype == ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC : !ext);
    if (!m.null_output) *output = list;
    return ok;
}
ze_result_t ZE_APICALL destroy_list(List l) { CHECK(l == list); ++m.lists; return ok; }
ze_result_t ZE_APICALL close_list(List l) { CHECK(l == list); ++m.closes; return m.close_rc; }
ze_result_t ZE_APICALL next_id(List l, const ze_mutable_command_id_exp_desc_t* desc, uint64_t* id) {
    CHECK(l == list && desc->stype == ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC);
    CHECK(desc->flags == ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS);
    *id = command_id;
    return m.id_rc;
}
ze_result_t ZE_APICALL launch(List l, ze_kernel_handle_t k, const ze_group_count_t* g,
                              ze_event_handle_t signal, uint32_t n, ze_event_handle_t* wait) {
    CHECK(l == list && k == kernel && g->groupCountX == 4 && !signal && !n && !wait);
    ++m.launches;
    return ok;
}
ze_result_t ZE_APICALL submit_lists(List l, uint32_t count, List* lists, ze_event_handle_t signal,
                                    uint32_t n, ze_event_handle_t* wait) {
    CHECK(l == imm && count == 1 && *lists == list && !signal && !n && !wait);
    ++m.submits;
    return m.append_rc;
}
ze_result_t ZE_APICALL update(List l, const ze_mutable_commands_exp_desc_t* desc) {
    CHECK(l == list && desc->stype == ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC && !desc->flags);
    auto arg = static_cast<const ze_mutable_kernel_argument_exp_desc_t*>(desc->pNext);
    CHECK(arg->commandId == command_id && arg->argIndex == 2 && arg->argSize == sizeof(uint32_t));
    CHECK(*static_cast<const uint32_t*>(arg->pArgValue) == 42);
    ++m.updates;
    return m.update_rc;
}
Dispatch mock() {
    Dispatch f;
    f.immediate = imm;
    f.context = handle<ze_context_handle_t>(6);
    f.device = handle<ze_device_handle_t>(7);
    f.ordinal = 7;
    f.has_graph = f.has_append = f.has_arguments = true;
    f.sync = sync_list;
    f.begin = begin; f.end = end; f.instantiate = instantiate; f.append_graph = submit_graph;
    f.destroy_graph = destroy_graph; f.destroy_exec = destroy_exec;
    f.create = create; f.destroy = destroy_list; f.close = close_list;
    f.next_id = next_id; f.launch = launch; f.append_lists = submit_lists; f.update = update;
    return f;
}

ze_result_t ZE_APICALL missing(ze_driver_handle_t, const char*, void** out) {
    *out = nullptr;
    return ok;
}
ze_result_t ZE_APICALL refused(ze_driver_handle_t, const char*, void** out) {
    *out = &m; // Ignore even a non-null output if the query failed.
    return invalid;
}

void fallback() {
    Api none = Api::load(nullptr, nullptr);
    CHECK(!none.supports_graph() && !none.supports_closed() && !none.supports_mutable());
    CHECK(Capture(none).begin() == unavailable);
    CHECK(Commands(none).create(Mode::fixed) == unavailable);
    CHECK(Commands(none).create(Mode::mutable_args) == unavailable);
    CHECK(!Api(Dispatch{}).supports_graph());
    auto f = mock();
    f.has_graph = f.has_append = false;
    CHECK(!Api(f).supports_graph() && !Api(f).supports_mutable());
    f = mock(); f.destroy_exec = nullptr; f.next_id = nullptr;
    Api partial(f);
    CHECK(!partial.supports_graph() && !partial.supports_mutable() && partial.supports_closed());
    CHECK(Capture(partial).begin() == unavailable);
    CHECK(Commands(partial).create(Mode::mutable_args) == unavailable);
    f = mock(); f.sync = nullptr;
    CHECK(!Api(f).supports_graph() && !Api(f).supports_closed());
    f = mock(); f.update = nullptr;
    CHECK(!Api(f).supports_mutable() && Api(f).supports_graph());
    f = mock(); f.has_arguments = false;
    CHECK(!Api(f).supports_mutable());
    f = mock(); f.append_lists = nullptr;
    CHECK(!Api(f).supports_closed() && !Api(f).supports_mutable());
    CHECK(!extension<decltype(f.begin)>(nullptr, nullptr, "missing"));
    CHECK(!extension<decltype(f.begin)>(missing, nullptr, "missing"));
    CHECK(!extension<decltype(f.begin)>(refused, nullptr, "refused"));
    CHECK(!m.begins && !m.submits && !m.lists);
}

void capture_lifecycle() {
    m = {};
    {
        Api source(mock());
        Api api = std::move(source);
        CHECK(!source.supports_graph() && api.supports_graph());
        Capture a(api);
        api = {};
        CHECK(a.end() == invalid && a.append() == invalid && a.instantiate() == invalid);
        CHECK(a.begin() == ok && a.begin() == invalid);
        Capture b(std::move(a));
        CHECK(a.end() == invalid && b.end() == ok && b.end() == invalid);
        CHECK(b.instantiate() == ok && b.instantiate() == invalid && b.ready());
        CHECK(b.append() == ok && !b.ready() && b.append() == invalid);
        m.sync_rc = ZE_RESULT_NOT_READY;
        CHECK(b.wait(19) == ZE_RESULT_NOT_READY && m.timeout == 19 && !b.ready());
        m.sync_rc = ok;
        CHECK(b.wait(100) == ok && b.wait(100) == invalid);
        CHECK(b.append() == ok);
        a = std::move(b);
        CHECK(b.append() == invalid);
    }
    CHECK(m.begins == 1 && m.ends == 1 && m.graphs == 1 && m.execs == 1);
    CHECK(m.submits == 2 && m.waits == 3 && m.timeout > 0 && m.timeout < UINT64_MAX);
    m = {};
    { Capture a{Api(mock())}; CHECK(a.begin() == ok); }
    CHECK(m.ends == 1 && m.graphs == 1 && !m.execs);
}

void capture_failures() {
    Api api(mock());
    m = {}; m.begin_rc = unavailable;
    { Capture a(api); CHECK(a.begin() == unavailable && a.end() == invalid); }
    CHECK(!m.ends && !m.graphs);
    m = {}; m.end_rc = error;
    { Capture a(api); CHECK(a.begin() == ok && a.end() == error && a.instantiate() == invalid); }
    CHECK(!m.graphs && m.ends == 1);
    m = {}; m.null_output = true;
    { Capture a(api); CHECK(a.begin() == ok && a.end() == invalid); }
    CHECK(!m.graphs);
    m = {}; m.instantiate_rc = error;
    { Capture a(api); CHECK(a.begin() == ok && a.end() == ok && a.instantiate() == error); }
    CHECK(m.graphs == 1 && !m.execs);
    m = {};
    {
        Capture a(api);
        CHECK(a.begin() == ok && a.end() == ok);
        m.null_output = true;
        CHECK(a.instantiate() == invalid && a.append() == invalid);
    }
    CHECK(m.graphs == 1 && !m.execs);
    for (auto rc : {error, ZE_RESULT_NOT_READY}) {
        m = {}; m.sync_rc = rc;
        {
            Capture a(api);
            CHECK(a.begin() == ok && a.end() == ok && a.instantiate() == ok);
            CHECK(a.append() == ok && a.wait(13) == rc && a.append() == invalid);
        }
        CHECK(!m.graphs && !m.execs && m.waits == 2 && !m.timeout);
    }
    m = {}; m.destroy_rc = error; m.append_rc = error;
    {
        Capture a(api);
        CHECK(a.begin() == ok && a.end() == ok && a.instantiate() == ok);
        CHECK(a.append() == error && a.append() == invalid);
    }
    CHECK(m.execs == 1 && !m.graphs && m.submits == 1);
}

void command_lists() {
    Api api(mock());
    uint64_t id = 0;
    const uint32_t value = 42;
    ze_mutable_kernel_argument_exp_desc_t arg{ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC,
                                             nullptr, command_id, 2, sizeof(value), &value};
    m = {};
    {
        Commands fixed(api);
        CHECK(fixed.close() == invalid && fixed.append() == invalid);
        CHECK(fixed.create(Mode::fixed) == ok && fixed.create(Mode::fixed) == invalid);
        CHECK(fixed.launch(kernel, groups, &id) == invalid && fixed.launch(kernel, groups) == ok);
        CHECK(fixed.close() == ok && fixed.update(arg) == invalid);
        CHECK(fixed.append() == ok && fixed.wait(100) == ok);
        Commands other(api);
        CHECK(other.create(Mode::fixed) == ok);
        other = std::move(fixed);
        CHECK(m.lists == 1 && !fixed.ready() && other.ready());
    }
    CHECK(m.lists == 2 && m.launches == 1 && !m.updates);
    m = {}; m.mut = true;
    {
        Commands a(api);
        CHECK(a.create(Mode::mutable_args) == ok && a.update(arg) == invalid);
        CHECK(a.launch(kernel, groups) == invalid && a.launch(nullptr, groups, &id) == invalid);
        CHECK(a.launch(kernel, groups, &id) == ok && id == command_id);
        CHECK(a.close() == ok && a.close() == invalid && a.launch(kernel, groups, &id) == invalid);
        CHECK(a.update(arg) == ok && m.closes == 2 && a.append() == ok);
        CHECK(a.update(arg) == invalid && a.wait(77) == ok);
        m.close_rc = error;
        CHECK(a.update(arg) == error && a.append() == invalid && a.update(arg) == invalid);
    }
    CHECK(m.lists == 1 && m.updates == 2 && m.closes == 3 && m.submits == 1);
    m = {}; m.mut = true; m.id_rc = error;
    { Commands a(api); CHECK(a.create(Mode::mutable_args) == ok && a.launch(kernel, groups, &id) == error); }
    CHECK(!m.launches && m.lists == 1);
    m = {}; m.mut = true; m.update_rc = error;
    {
        Commands a(api);
        CHECK(a.create(Mode::mutable_args) == ok && a.launch(kernel, groups, &id) == ok);
        CHECK(a.close() == ok && a.update(arg) == error && a.append() == invalid);
    }
    CHECK(m.closes == 1 && m.lists == 1);
    m = {}; m.null_output = true;
    { Commands a(api); CHECK(a.create(Mode::fixed) == invalid && a.close() == invalid); }
    CHECK(!m.lists);
}
} // namespace

int main() {
    fallback();
    capture_lifecycle();
    capture_failures();
    command_lists();
    std::printf("W25T_L0_REPLAY_CPU_PASS checks=%d\n", checks);
}
