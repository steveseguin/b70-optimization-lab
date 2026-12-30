// CPU test of the Tier B v0 facade and of the host oracles. No GPU, no SYCL and no Level Zero loader: the facade
// runs on a mock table of Level Zero functions, and the mock runs a launch with the host oracle of its kernel.
//
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined
//       -fno-sanitize-recover=all -DTIER_B_V0_HOST_ONLY -Iarcane/include -o test_tier_b_facade_cpu
//       arcane/tests/tier_b/test_tier_b_facade_cpu.cpp arcane/src/tier_b/arcane_tier_b_v0.cpp
//   (one line), then run it. Building it with -DB70_SHARED_HOST_ONLY as well is the blueprint's G1 check.
//   gcc -std=c11 -fshort-enums -fsyntax-only -Wall -Wextra -Werror -x c arcane/include/tier_b/arcane_tier_b_v0.h
//
// The second command, also with -std=c99 and without -fshort-enums, is the pure C check of the public header and of
// the size of its status type; a C++ test cannot do it.
#ifndef TIER_B_V0_HOST_ONLY
#define TIER_B_V0_HOST_ONLY
#endif
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"
#include "../../include/tier_b/arcane_tier_b_v0.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace tb = tier_b_v0;
namespace fx = tier_b_v0::host;

// The status is a plain 32-bit number at the ABI, whatever the compiler does with enums, and its values are frozen.
static_assert(std::is_same_v<arcane_tb_status_t, int32_t> && sizeof(arcane_tb_status_t) == 4);
static_assert(std::is_same_v<decltype(arcane_tb_plan_destroy(nullptr)), int32_t>);
static_assert(ARCANE_TB_OK == 0 && ARCANE_TB_ERR_INVALID_ARG == 1 && ARCANE_TB_ERR_ALIGNMENT == 2 &&
              ARCANE_TB_ERR_OVERLAP == 3 && ARCANE_TB_ERR_AFFINITY == 4 && ARCANE_TB_ERR_SHAPE == 5 &&
              ARCANE_TB_ERR_KERNEL_MISSING == 6 && ARCANE_TB_ERR_ABI_MISMATCH == 7 && ARCANE_TB_ERR_L0_RUNTIME == 8 &&
              ARCANE_TB_ERR_OUT_OF_MEMORY == 9);

namespace {

// The mock's expected ABI is independent of the implementation under test.
using Status = arcane_tb_status_t;
enum Op : uint32_t { kRms, kVec, kFused, kOps };
constexpr uint32_t kMaxPointers = 5;
struct KernelAbi {
    const char* name;
    uint32_t group_size, pointers, scalars;
    bool esimd;
};
constexpr KernelAbi kAbi[kOps] = {
    {"__sycl_kernel_arcane_tb_rms_norm_row", 32, 3, 2, false},
    {"__sycl_kernel_arcane_tb_vec_scale_add", 8, 3, 1, true},
    {"__sycl_kernel_arcane_tb_fused_residual_rms_norm", 32, 5, 3, false},
};

int failures = 0, checks = 0;
bool check_at(bool ok, const char* what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "line %d: FAILED: %s\n", line, what);
    }
    return ok;
}
#define CHECK(cond) check_at((cond), #cond, __LINE__)
void expect_at(Status got, Status want, const std::string& what, int line) {
    ++checks;
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "line %d: FAILED: %s: got '%s', want '%s'\n", line, what.c_str(), arcane_tb_status_string(got),
                 arcane_tb_status_string(want));
}
#define EXPECT(call, want) expect_at((call), (want), #call, __LINE__)

// ---- mock Level Zero ------------------------------------------------------------------------------
// Handles are addresses of these objects. Unlike some drivers, the mock tracks USM per context.

struct Context {};
struct Device {};
struct Pool { Context* context; };
struct Event { Pool* pool; bool signalled = false; };
struct List { Context* context; Device* device; uint32_t ordinal; };
struct Module { int unused; };
struct Kernel {
    Op op;
    uint32_t group = 0;
    std::map<uint32_t, std::vector<uint8_t>> args;  // empty value: cleared
};
struct Allocation { const void* base; size_t bytes; ze_memory_type_t type; Context* context; Device* device; };
struct Recorded {
    Op op;
    uint32_t groups, group_size;
    std::vector<const void*> pointers;
    std::vector<Event*> waits;
    Event* signal;
    List* list;
};

struct Mock {
    std::mutex lock;
    std::set<Module*> modules;
    std::set<Kernel*> kernels;
    std::vector<Allocation> memory;
    std::vector<Recorded> launches;
    int set_args = 0;                          // zeKernelSetArgumentValue calls
    std::map<std::string, int> calls;
    std::string fail_name;                     // this function fails ...
    int fail_from = 0, fail_to = 0;            // ... on its calls fail_from..fail_to, counted from 1
    ze_result_t fail_with = ZE_RESULT_ERROR_UNKNOWN;
    std::function<void(ze_kernel_properties_t&)> edit_properties;
    bool execute = true;

    void fail(const std::string& name, int from, int to, ze_result_t with = ZE_RESULT_ERROR_UNKNOWN) {
        calls.clear();
        fail_name = name; fail_from = from; fail_to = to; fail_with = with;
    }
    void heal() { fail("", 0, 0); }
    bool failing(const char* name) {
        const int n = ++calls[name];
        return fail_name == name && n >= fail_from && n <= fail_to;
    }
};
Mock mock;  // the Level Zero functions have no user pointer

#define MOCK_ENTER(name)                              \
    const std::lock_guard<std::mutex> hold(mock.lock); \
    if (mock.failing(#name)) return mock.fail_with

template <class T, class H>
T* as(H handle) { return reinterpret_cast<T*>(handle); }
template <class H, class T>
H to(T* object) { return reinterpret_cast<H>(object); }

ze_result_t m_module_create(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t* d, ze_module_handle_t* out,
                            ze_module_build_log_handle_t*) {
    MOCK_ENTER(zeModuleCreate);
    CHECK(d->format == ZE_MODULE_FORMAT_NATIVE && d->inputSize && d->pInputModule);
    *out = to<ze_module_handle_t>(*mock.modules.insert(new Module{}).first);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_module_destroy(ze_module_handle_t h) {
    MOCK_ENTER(zeModuleDestroy);
    CHECK(mock.kernels.empty());
    CHECK(mock.modules.erase(as<Module>(h)) == 1);
    delete as<Module>(h);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_kernel_create(ze_module_handle_t h, const ze_kernel_desc_t* d, ze_kernel_handle_t* out) {
    MOCK_ENTER(zeKernelCreate);
    CHECK(mock.modules.count(as<Module>(h)) == 1);
    for (uint32_t op = 0; op < kOps; ++op)
        if (std::strcmp(kAbi[op].name, d->pKernelName) == 0) {
            *out = to<ze_kernel_handle_t>(*mock.kernels.insert(new Kernel{static_cast<Op>(op), 0, {}}).first);
            return ZE_RESULT_SUCCESS;
        }
    return ZE_RESULT_ERROR_INVALID_KERNEL_NAME;
}
ze_result_t m_kernel_destroy(ze_kernel_handle_t h) {
    MOCK_ENTER(zeKernelDestroy);
    CHECK(mock.kernels.erase(as<Kernel>(h)) == 1);
    delete as<Kernel>(h);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_kernel_properties(ze_kernel_handle_t h, ze_kernel_properties_t* p) {
    MOCK_ENTER(zeKernelGetProperties);
    CHECK(p->stype == ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES && !p->pNext);
    const KernelAbi& abi = kAbi[as<Kernel>(h)->op];
    p->numKernelArgs = abi.pointers + abi.scalars;
    p->requiredGroupSizeX = abi.esimd ? 0 : abi.group_size;
    p->requiredGroupSizeY = p->requiredGroupSizeZ = abi.esimd ? 0 : 1;
    p->localMemSize = abi.esimd ? 0 : 128;
    if (mock.edit_properties) mock.edit_properties(*p);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_set_group_size(ze_kernel_handle_t h, uint32_t x, uint32_t y, uint32_t z) {
    MOCK_ENTER(zeKernelSetGroupSize);
    CHECK(y == 1 && z == 1);
    as<Kernel>(h)->group = x;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_set_argument(ze_kernel_handle_t h, uint32_t i, size_t size, const void* value) {
    MOCK_ENTER(zeKernelSetArgumentValue);
    ++mock.set_args;
    Kernel& k = *as<Kernel>(h);
    const KernelAbi& abi = kAbi[k.op];
    if (i >= abi.pointers + abi.scalars) return ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX;
    if (size != (i < abi.pointers ? 8u : 4u)) return ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE;
    const uint8_t* bytes = static_cast<const uint8_t*>(value);
    k.args[i] = value ? std::vector<uint8_t>(bytes, bytes + size) : std::vector<uint8_t>{};
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_queue_groups(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    MOCK_ENTER(zeDeviceGetCommandQueueGroupProperties);
    if (p) {
        CHECK(*n == 2);
        p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        p[1].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
    }
    *n = 2;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_list_context(ze_command_list_handle_t h, ze_context_handle_t* out) {
    MOCK_ENTER(zeCommandListGetContextHandle);
    *out = to<ze_context_handle_t>(as<List>(h)->context);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_list_device(ze_command_list_handle_t h, ze_device_handle_t* out) {
    MOCK_ENTER(zeCommandListGetDeviceHandle);
    *out = to<ze_device_handle_t>(as<List>(h)->device);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_list_ordinal(ze_command_list_handle_t h, uint32_t* out) {
    MOCK_ENTER(zeCommandListGetOrdinal);
    *out = as<List>(h)->ordinal;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_launch(ze_command_list_handle_t list, ze_kernel_handle_t h, const ze_group_count_t* groups,
                     ze_event_handle_t signal, uint32_t n, ze_event_handle_t* waits) {
    MOCK_ENTER(zeCommandListAppendLaunchKernel);
    const Kernel& k = *as<Kernel>(h);
    const KernelAbi& abi = kAbi[k.op];
    CHECK((n == 0) == (waits == nullptr));
    CHECK(groups->groupCountY == 1 && groups->groupCountZ == 1);
    Recorded r{k.op, groups->groupCountX, k.group, {}, {}, as<Event>(signal), as<List>(list)};
    for (uint32_t i = 0; i < n; ++i) {
        r.waits.push_back(as<Event>(waits[i]));
        CHECK(r.waits.back()->signalled);  // the mock runs at once, so the chain must already be complete
    }
    const auto pointer = [&](uint32_t i) {
        void* p = nullptr;
        if (CHECK(k.args.count(i) && k.args.at(i).size() == 8)) std::memcpy(&p, k.args.at(i).data(), 8);
        return static_cast<float*>(p);
    };
    const auto scalar = [&]<class T>(uint32_t nth, T v) {
        const uint32_t i = abi.pointers + nth;
        if (CHECK(k.args.count(i) && k.args.at(i).size() == 4)) std::memcpy(&v, k.args.at(i).data(), 4);
        return v;
    };
    float* p[kMaxPointers] = {};
    for (uint32_t i = 0; i < abi.pointers; ++i) r.pointers.push_back(p[i] = pointer(i));
    const uint32_t rows = groups->groupCountX;
    if (mock.execute) switch (k.op) {
        case kRms: fx::rms_norm_row_ref(p[0], p[1], p[2], scalar(0, 0.0f), rows, scalar(1, 0u)); break;
        case kVec: fx::vec_scale_add_ref(p[0], p[1], p[2], scalar(0, 0.0f), rows * tb::kVecTile * tb::kVecWg); break;
        default:
            fx::fused_residual_rms_norm_ref(p[0], p[1], p[2], p[3], p[4], scalar(0, 0.0f), scalar(1, 0.0f), rows,
                                            scalar(2, 0u));
    }
    if (r.signal) r.signal->signalled = true;
    mock.launches.push_back(std::move(r));
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_event_pool(ze_event_handle_t h, ze_event_pool_handle_t* out) {
    MOCK_ENTER(zeEventGetEventPool);
    *out = to<ze_event_pool_handle_t>(as<Event>(h)->pool);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_pool_context(ze_event_pool_handle_t h, ze_context_handle_t* out) {
    MOCK_ENTER(zeEventPoolGetContextHandle);
    *out = to<ze_context_handle_t>(as<Pool>(h)->context);
    return ZE_RESULT_SUCCESS;
}
const Allocation* find_allocation(ze_context_handle_t c, const void* p) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    for (const Allocation& a : mock.memory) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(a.base);
        if (a.context == as<Context>(c) && at >= base && at - base < a.bytes) return &a;
    }
    return nullptr;
}
ze_result_t m_alloc_properties(ze_context_handle_t c, const void* p, ze_memory_allocation_properties_t* props,
                               ze_device_handle_t* device) {
    MOCK_ENTER(zeMemGetAllocProperties);
    CHECK(props->stype == ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES && !props->pNext);
    const Allocation* a = find_allocation(c, p);
    props->type = a ? a->type : ZE_MEMORY_TYPE_UNKNOWN;
    *device = a ? to<ze_device_handle_t>(a->device) : nullptr;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_address_range(ze_context_handle_t c, const void* p, void** base, size_t* bytes) {
    MOCK_ENTER(zeMemGetAddressRange);
    const Allocation* a = find_allocation(c, p);
    if (!a) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *base = const_cast<void*>(a->base);
    *bytes = a->bytes;
    return ZE_RESULT_SUCCESS;
}

constexpr arcane_tb_l0_ops_t kOpsTable = {
    sizeof(arcane_tb_l0_ops_t), m_module_create, m_module_destroy, m_kernel_create, m_kernel_destroy,
    m_kernel_properties, m_set_group_size, m_set_argument, m_queue_groups, m_list_context, m_list_device,
    m_list_ordinal, m_launch, m_event_pool, m_pool_context, m_alloc_properties, m_address_range};

// ---- synthetic .zebin --------------------------------------------------------------------------------

// Laid out as ocloc 26.22 and 26.44 write it; the offsets are spelled out here independently of the facade.
std::string kernel_info(Op op) {
    const KernelAbi& abi = kAbi[op];
    const bool esimd = op == kVec;
    std::string s = "  - name:            " + std::string(abi.name) + "\n";
    if (!esimd) s += "    user_attributes:\n      reqd_work_group_size: [ 32, 1, 1 ]\n";
    s += "    execution_env:\n      grf_count:       128\n      has_no_stateless_write: true\n";
    if (!esimd) s += "      required_work_group_size: [ 32, 1, 1 ]\n      slm_size:        128\n";
    s += "      simd_size:       " + std::string(esimd ? "1" : "32") + "\n    payload_arguments:\n";
    int at = esimd ? 24 : 0, index = 0;
    const auto entry = [&](const char* type, int offset, int size, const std::string& more) {
        s += "      - arg_type:        " + std::string(type) + "\n        offset:          " + std::to_string(offset) +
             "\n        size:            " + std::to_string(size) + "\n" + more;
    };
    const auto explicit_arg = [&](const char* type, int size, const char* more) {
        entry(type, at, size, "        arg_index:       " + std::to_string(index++) + "\n" + more);
        at += size;
    };
    for (int i = 0; i < (op == kFused ? 5 : 3); ++i)
        explicit_arg("arg_bypointer", 8,
                     "        addrmode:        stateless\n        addrspace:       global\n        access_type:     readwrite\n");
    for (int i = 0; i < (op == kFused ? 3 : op == kRms ? 2 : 1); ++i)
        explicit_arg("arg_byvalue", 4, esimd ? "        source_offset:   0\n" : "");
    if (esimd) {
        entry("local_size", 0, 12, "");
        entry("private_base_stateless", 16, 8, "");
    }
    s += "    per_thread_payload_arguments:\n";
    if (esimd) entry("packed_local_ids", 0, 6, "");
    else entry("local_id", 0, 64, "");
    return s;
}
std::string ze_info(std::initializer_list<Op> ops) {
    std::string s = "---\nversion:         '1.73'\nkernels:\n";
    for (Op op : ops) s += kernel_info(op);
    return s + "kernels_misc_info:\n  - name:            other\n    args_info:\n      - index:           0\n"
               "        type_name:       'float*;8'\n...\n";
}
// Header, section names, .ze_info text, section table: null, .strtab, .ze_info.
std::vector<uint8_t> zebin(const std::string& text) {
    const std::string names("\0.strtab\0.ze_info\0", 18);
    std::vector<uint8_t> b(64);
    const auto put = [&](size_t at, auto v) { std::memcpy(b.data() + at, &v, sizeof v); };
    std::memcpy(b.data(), "\x7f" "ELF\x02\x01\x01", 7);
    put(18, uint16_t{205});
    put(20, uint32_t{1});
    const uint64_t names_at = b.size();
    b.insert(b.end(), names.begin(), names.end());
    const uint64_t text_at = b.size();
    b.insert(b.end(), text.begin(), text.end());
    const uint64_t table = b.size();
    b.resize(table + 3 * 64);
    put(40, table);
    put(58, uint16_t{64});
    put(60, uint16_t{3});
    put(62, uint16_t{1});
    put(table + 64, uint32_t{1});
    put(table + 64 + 24, names_at);
    put(table + 64 + 32, uint64_t{names.size()});
    put(table + 128, uint32_t{9});
    put(table + 128 + 24, text_at);
    put(table + 128 + 32, uint64_t{text.size()});
    return b;
}
std::string replaced(std::string s, const std::string& from, const std::string& with) {
    const size_t at = s.find(from);
    CHECK(at != std::string::npos);
    return at == std::string::npos ? s : s.replace(at, from.size(), with);
}

// ---- world shared by the append tests ------------------------------------------------------------------

Context ctx, other_ctx;
Device dev, other_dev;
const ze_context_handle_t ze_ctx = to<ze_context_handle_t>(&ctx);
const ze_device_handle_t ze_dev = to<ze_device_handle_t>(&dev);
Pool pool{&ctx}, foreign_pool{&other_ctx};
std::deque<std::vector<float>> storage;

// `floats` values at a 64-byte boundary, in an allocation of exactly that size.
float* usm(size_t floats, ze_memory_type_t type = ZE_MEMORY_TYPE_DEVICE, Context* c = &ctx, Device* d = &dev) {
    std::vector<float>& s = storage.emplace_back(floats + 16);
    const uintptr_t p = reinterpret_cast<uintptr_t>(s.data());
    float* const at = s.data() + ((64 - p % 64) % 64) / sizeof(float);
    mock.memory.push_back({at, floats * sizeof(float), type, c, d});
    return at;
}

arcane_tb_module_t* make_module(std::initializer_list<Op> ops) {
    const std::vector<uint8_t> z = zebin(ze_info(ops));
    arcane_tb_module_t* m = nullptr;
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), z.size(), &m), ARCANE_TB_OK);
    return m;
}
// The full set, in the two images the compiler makes.
struct Modules {
    arcane_tb_module_t* simt = make_module({kRms, kFused});
    arcane_tb_module_t* esimd = make_module({kVec});
    void destroy() {
        EXPECT(arcane_tb_module_destroy(simt), ARCANE_TB_OK);
        EXPECT(arcane_tb_module_destroy(esimd), ARCANE_TB_OK);
    }
};
struct Scalars {
    float alpha = fx::kAlpha, eps = fx::kEps;
};
arcane_tb_plan_t* make_plan(const Modules& m, Op op, uint32_t rows, uint32_t k, Scalars v = {}) {
    arcane_tb_plan_t* p = nullptr;
    if (op == kRms) EXPECT(arcane_tb_plan_create_rms_norm(m.simt, rows, k, v.eps, &p), ARCANE_TB_OK);
    if (op == kVec) EXPECT(arcane_tb_plan_create_vec_scale_add(m.esimd, rows * k, v.alpha, &p), ARCANE_TB_OK);
    if (op == kFused)
        EXPECT(arcane_tb_plan_create_fused_residual_rms_norm(m.simt, rows, k, v.alpha, v.eps, &p), ARCANE_TB_OK);
    return p;
}

struct Call {
    arcane_tb_plan_t* plan;
    Op op;
    List* list;
    std::vector<const float*> p;  // operands in argument order
    Event* signal = nullptr;
    uint32_t num_waits = 0;
    ze_event_handle_t* waits = nullptr;

    Status run() const {
        const auto l = to<ze_command_list_handle_t>(list);
        const auto e = to<ze_event_handle_t>(signal);
        const auto w = [&](size_t i) { return const_cast<float*>(p[i]); };
        if (op == kRms) return arcane_tb_append_rms_norm(plan, l, p[0], p[1], w(2), e, num_waits, waits);
        if (op == kVec) return arcane_tb_append_vec_scale_add(plan, l, p[0], p[1], w(2), e, num_waits, waits);
        return arcane_tb_append_fused_residual_rms_norm(plan, l, p[0], p[1], p[2], w(3), w(4), e, num_waits, waits);
    }
};
const std::map<Op, std::vector<bool>> kWritten = {
    {kRms, {false, false, true}}, {kVec, {false, false, true}}, {kFused, {false, false, false, true, true}}};
const char* const kOpName[] = {"rms_norm", "vec_scale_add", "fused"};

// Extents in floats, written down independently of the facade.
std::vector<size_t> extents(Op op, size_t rows, size_t k) {
    if (op == kRms) return {rows * k, k, rows * k};
    if (op == kVec) return {rows * k, rows * k, rows * k};
    return {rows * k, rows * k, k, rows * k, rows * k};
}

bool holds_no_pointer() {
    for (const Kernel* k : mock.kernels)
        for (const auto& [i, value] : k->args)
            if (i < kAbi[k->op].pointers && !value.empty()) return false;
    return true;
}

// A refused call must not have touched the kernel object or the list.
void refuse_at(const Call& c, Status want, const std::string& what, int line) {
    const int set_args = mock.set_args;
    const size_t launches = mock.launches.size();
    expect_at(c.run(), want, std::string(kOpName[c.op]) + ": " + what, line);
    check_at(mock.set_args == set_args && mock.launches.size() == launches, (what + ": call had a side effect").c_str(),
             line);
}
#define REFUSE(call, want, what) refuse_at((call), (want), (what), __LINE__)

// ---- tests -----------------------------------------------------------------------------------------------

uint64_t hash_bits(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (const float f : v) h = (h ^ std::bit_cast<uint32_t>(f)) * 1099511628211ull;
    return h;
}

struct Fixture {
    std::vector<float> x, gamma, rx, ry, rms, vec, chain, y, out;
};
const Fixture& fixture() {
    static const Fixture f = [] {
        constexpr size_t n = fx::kVecN;
        Fixture v;
        for (auto* in : {&v.x, &v.rx, &v.ry}) in->resize(n);
        v.gamma.resize(fx::kK);
        fx::fill_inputs(v.x.data(), v.gamma.data(), v.rx.data(), v.ry.data());
        std::vector<float> results(fx::kResultFloats);
        fx::run_oracles(v.x.data(), v.gamma.data(), v.rx.data(), v.ry.data(), results.data());
        const auto section = [&](fx::Section s) {
            const auto from = results.begin() + static_cast<long>(s * n);
            return std::vector<float>(from, from + static_cast<long>(n));
        };
        v.rms = section(fx::kRmsOut);
        v.vec = section(fx::kVecOut);
        v.chain = section(fx::kChainOut);
        v.y = section(fx::kFusedY);
        v.out = section(fx::kFusedOut);
        return v;
    }();
    return f;
}

void test_oracles() {
    const Fixture& f = fixture();
    constexpr size_t n = fx::kVecN;
    CHECK(fx::compare_bits(f.y.data(), f.vec.data(), n).total == 0);
    CHECK(fx::compare_bits(f.out.data(), f.chain.data(), n).total == 0);

    // The same arithmetic written differently: one lane at a time and a tree that halves level by level.
    for (uint32_t r = 0; r < fx::kRows; ++r) {
        const float* y = f.vec.data() + size_t{r} * fx::kK;
        std::vector<float> level(tb::kRmsLanes, 0.0f);
        for (uint32_t l = 0; l < tb::kRmsLanes; ++l)
            for (uint32_t j = l; j < fx::kK; j += tb::kRmsLanes) level[l] = std::fma(y[j], y[j], level[l]);
        while (level.size() > 1) {
            std::vector<float> up;
            for (size_t i = 0; i < level.size(); i += 2) up.push_back(level[i] + level[i + 1]);
            level = up;
        }
        const float inv = 1.0f / std::sqrt(level[0] / static_cast<float>(fx::kK) + fx::kEps);
        size_t wrong = 0;
        for (uint32_t j = 0; j < fx::kK; ++j) {
            const float scaled = y[j] * inv, want = scaled * f.gamma[j];
            wrong += std::bit_cast<uint32_t>(want) != std::bit_cast<uint32_t>(f.out[size_t{r} * fx::kK + j]);
        }
        CHECK(wrong == 0);
    }

    // The fixtures really hold what they claim, in the inputs and in what the second operation reads.
    const auto count = [](const std::vector<float>& v, size_t from, size_t to, auto want) {
        return static_cast<size_t>(std::count_if(v.begin() + from, v.begin() + to, want));
    };
    const auto minus_zero = [](float v) { return v == 0.0f && std::signbit(v); };
    const auto plus_zero = [](float v) { return v == 0.0f && !std::signbit(v); };
    const auto subnormal = [](float v) { return std::fpclassify(v) == FP_SUBNORMAL; };
    constexpr size_t k = fx::kK;
    CHECK(count(f.x, k, 2 * k, minus_zero) == k / 2 && count(f.x, 2 * k, 3 * k, subnormal) == k);
    CHECK(count(f.rms, k, 2 * k, minus_zero) > 0 && count(f.rms, k, 2 * k, plus_zero) > 0);
    // Row 1: only -0 + -0 stays negative, a quarter of the pairs.
    CHECK(count(f.vec, k, 2 * k, minus_zero) == k / 4 && count(f.vec, k, 2 * k, plus_zero) == 3 * k / 4);
    CHECK(count(f.vec, 2 * k, 5 * k, subnormal) > 2 * k);
    CHECK(count(f.vec, 5 * k, 6 * k, [](float v) { return v != 0.0f; }) > k / 2);  // zero without a real fma
    for (const auto* v : {&f.rms, &f.vec, &f.out}) CHECK(count(*v, 0, n, [](float a) { return !std::isfinite(a); }) == 0);

    // compare_bits tells the classes apart.
    const float nan1 = std::bit_cast<float>(0x7fc00001u), nan2 = std::bit_cast<float>(0x7fc00002u);
    const float a[] = {1.0f, 0.0f, nan1, 2.0f}, b[] = {1.0f, -0.0f, nan2, 3.0f};
    const fx::BitDiff d = fx::compare_bits(a, b, 4);
    CHECK(d.total == 3 && d.signed_zero == 1 && d.nan_payload == 1 && d.first == 1);

    // Golden values: a change of an oracle or of a fixture is a new oracle id, not an edit.
    const uint64_t got[] = {hash_bits(f.rms), hash_bits(f.vec), hash_bits(f.out)};
    const uint64_t want[] = {0x6f2c8bae2527a2bfull, 0x61ea9a22c8b234b6ull, 0xadd2f7e2aab58814ull};
    for (int i = 0; i < 3; ++i)
        if (!CHECK(got[i] == want[i])) std::fprintf(stderr, "  golden %d is 0x%016llxull\n", i, (unsigned long long)got[i]);
}

// The same arithmetic as the oracles, written differently: explicit lanes, a tree that halves level by level.
std::vector<float> rms_again(const std::vector<float>& x, const std::vector<float>& gamma, float eps, uint32_t rows,
                             uint32_t k) {
    std::vector<float> out;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* const row = x.data() + size_t{r} * k;
        std::vector<float> level(32, 0.0f);
        for (uint32_t l = 0; l < 32; ++l)
            for (uint32_t j = l; j < k; j += 32) level[l] = std::fma(row[j], row[j], level[l]);
        while (level.size() > 1) {
            std::vector<float> up;
            for (size_t i = 0; i < level.size(); i += 2) up.push_back(level[i] + level[i + 1]);
            level = up;
        }
        const float mean = level[0] / static_cast<float>(k);
        const float inv = 1.0f / std::sqrt(mean + eps);
        for (uint32_t j = 0; j < k; ++j) {
            const float scaled = row[j] * inv;
            out.push_back(scaled * gamma[j]);
        }
    }
    return out;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && fx::compare_bits(a.data(), b.data(), a.size()).total == 0;
}

// Shapes and scalars the main fixture does not reach: K that is no power of two, negative alpha, alpha = -0, eps
// below the smallest normal number.
struct ScalarCase {
    const char* name;
    float alpha, eps;
};
const float kSubnormalEps = std::bit_cast<float>(0x00000123u);
const ScalarCase kScalarCases[] = {{"ordinary", fx::kAlpha, fx::kEps},
                                   {"negative alpha", -1.375f, fx::kEps},
                                   {"alpha -0", -0.0f, fx::kEps},
                                   {"alpha +0", 0.0f, fx::kEps},
                                   {"subnormal eps", fx::kAlpha, kSubnormalEps},
                                   {"alpha -0, subnormal eps", -0.0f, kSubnormalEps}};
constexpr uint32_t kCaseRows = 16;  // rows * k is a multiple of 512 for every k below
struct CaseInputs {
    std::vector<float> x, y, gamma;
};
// Rows 0 to 5 are the special rows of the main fixture; row 6 is so small that eps decides the result.
CaseInputs case_inputs(uint32_t k) {
    CaseInputs in;
    for (uint32_t r = 0; r < kCaseRows; ++r)
        for (uint32_t j = 0; j < k; ++j) {
            in.x.push_back(r == 6 ? 0.0f : fx::residual_x(r, j));
            in.y.push_back(r == 6 ? fx::subnormal(j) : fx::residual_y(r, j));
        }
    for (uint32_t j = 0; j < k; ++j) in.gamma.push_back(fx::rms_gamma(j));
    return in;
}

void test_oracle_cases() {
    CHECK(std::fpclassify(kSubnormalEps) == FP_SUBNORMAL);
    for (const uint32_t k : {32u, 96u, 160u, 224u, 1056u}) {
        const CaseInputs in = case_inputs(k);
        const size_t n = in.x.size();
        std::vector<float> plus_zero_y;
        for (const ScalarCase& c : kScalarCases) {
            const std::string at = std::string(c.name) + ", k " + std::to_string(k);
            const auto check = [&](bool ok, const char* what) { check_at(ok, (at + ": " + what).c_str(), __LINE__); };
            std::vector<float> vec(n), rms(n), y(n), out(n), want_y;
            for (size_t i = 0; i < n; ++i) want_y.push_back(std::fma(c.alpha, in.x[i], in.y[i]));
            fx::vec_scale_add_ref(in.x.data(), in.y.data(), vec.data(), c.alpha, static_cast<uint32_t>(n));
            fx::rms_norm_row_ref(vec.data(), in.gamma.data(), rms.data(), c.eps, kCaseRows, k);
            fx::fused_residual_rms_norm_ref(in.x.data(), in.y.data(), in.gamma.data(), y.data(), out.data(), c.alpha,
                                            c.eps, kCaseRows, k);
            check(same_bits(vec, want_y) && same_bits(y, want_y), "vec_scale_add");
            check(same_bits(rms, rms_again(want_y, in.gamma, c.eps, kCaseRows, k)), "rms_norm_row");
            check(same_bits(out, rms), "fused against the two operations");
            check(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }), "finite");
            if (c.alpha == 0.0f) {
                // The sum is y, but where y is -0 the sign of the zero product decides: only -0 + -0 stays negative.
                bool sums = true;
                for (size_t i = 0; i < n; ++i) {
                    const bool negative = std::signbit(c.alpha) != std::signbit(in.x[i]);
                    const float want = in.y[i] != 0.0f ? in.y[i] : negative && std::signbit(in.y[i]) ? -0.0f : 0.0f;
                    sums &= std::bit_cast<uint32_t>(want) == std::bit_cast<uint32_t>(y[i]);
                }
                check(sums, "signed-zero sums");
                if (!std::signbit(c.alpha)) plus_zero_y = y;
            }
            // Row 0 is all zero, so its mean is 0 and the result is 0 whatever eps is; row 6 shows eps itself.
            if (c.eps == kSubnormalEps) {
                const float inv = 1.0f / std::sqrt(kSubnormalEps), first = y[size_t{6} * k] * inv;
                check(out[0] == 0.0f && std::isfinite(inv) && first != 0.0f &&
                          std::bit_cast<uint32_t>(first * in.gamma[0]) == std::bit_cast<uint32_t>(out[size_t{6} * k]),
                      "eps is not flushed to zero");
            }
        }
        std::vector<float> minus_zero_y(n);
        fx::vec_scale_add_ref(in.x.data(), in.y.data(), minus_zero_y.data(), -0.0f, static_cast<uint32_t>(n));
        const fx::BitDiff d = fx::compare_bits(plus_zero_y.data(), minus_zero_y.data(), n);
        CHECK(d.total > 0 && d.total == d.signed_zero);  // the sign of a zero alpha is visible, and only there
    }
}

void test_shapes() {
    CHECK(tb::rms_shape_ok(1, 32) && tb::rms_shape_ok((1u << 27) - 1, 0xffffffe0u));
    CHECK(!tb::rms_shape_ok(0, 32) && !tb::rms_shape_ok(1u << 27, 32) && !tb::rms_shape_ok(1, 0) &&
          !tb::rms_shape_ok(1, 33) && !tb::fused_shape_ok(1, 16) && !tb::fused_shape_ok(0, 32));
    CHECK(tb::vec_shape_ok(512) && !tb::vec_shape_ok(0) && !tb::vec_shape_ok(511) && !tb::vec_shape_ok(64));
}

void test_status_strings() {
    std::set<std::string> seen;
    for (int s = ARCANE_TB_OK; s <= ARCANE_TB_ERR_OUT_OF_MEMORY; ++s)
        CHECK(seen.insert(arcane_tb_status_string(static_cast<Status>(s))).second);
    CHECK(!seen.count("unknown status"));
    for (const Status s : {-1, 10, INT32_MIN, INT32_MAX}) CHECK(!std::strcmp(arcane_tb_status_string(s), "unknown status"));
}

Status check_text(const std::string& text, uint32_t* mask = nullptr) {
    const std::vector<uint8_t> z = zebin(text);
    return arcane_tb_zebin_check(z.data(), z.size(), mask);
}

void test_zebin_check() {
    uint32_t mask = 99;
    EXPECT(check_text(ze_info({kRms, kFused}), &mask), ARCANE_TB_OK);
    CHECK(mask == (ARCANE_TB_KERNEL_RMS_NORM | ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM));
    EXPECT(check_text(ze_info({kVec}), &mask), ARCANE_TB_OK);
    CHECK(mask == ARCANE_TB_KERNEL_VEC_SCALE_ADD);
    // SIMT and ESIMD kernels in one image, in either order.
    for (const auto& mixed : {ze_info({kRms, kVec, kFused}), ze_info({kRms, kVec}), ze_info({kVec, kFused})}) {
        mask = 99;
        EXPECT(check_text(mixed, &mask), ARCANE_TB_ERR_ABI_MISMATCH);
        CHECK(mask == 0);
    }
    const std::string vec = kAbi[kVec].name;
    for (const auto& name : {"\"" + vec + "\"", "'" + vec + "'", "'" + vec, vec + "\"", "'" + vec + "\"", vec + "_typo"}) {
        mask = 99;
        EXPECT(check_text(replaced(ze_info({kRms, kVec}), vec, name), &mask), ARCANE_TB_ERR_ABI_MISMATCH);
        CHECK(mask == 0);
    }
    EXPECT(check_text(replaced(ze_info({kVec}), vec, "\"" + vec + "\"")), ARCANE_TB_ERR_ABI_MISMATCH);
    EXPECT(check_text(ze_info({}), &mask), ARCANE_TB_ERR_KERNEL_MISSING);
    CHECK(mask == 0);
    EXPECT(arcane_tb_zebin_check(nullptr, 10, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    const std::vector<uint8_t> good = zebin(ze_info({kRms, kFused}));
    EXPECT(arcane_tb_zebin_check(good.data(), 0, nullptr), ARCANE_TB_ERR_INVALID_ARG);

    // Every truncation and every damaged header byte is refused or still a valid image, never a bad read.
    int truncated = 0;
    for (size_t n = 1; n < good.size(); n += n < 100 ? 1 : 97) {
        const std::vector<uint8_t> cut(good.begin(), good.begin() + static_cast<long>(n));  // own allocation, for ASan
        truncated += arcane_tb_zebin_check(cut.data(), cut.size(), nullptr) == ARCANE_TB_ERR_ABI_MISMATCH;
    }
    CHECK(truncated > 100);
    const size_t table = good.size() - 3 * 64;
    for (size_t i = 0; i < 64 + 3 * 64; ++i)
        for (const uint8_t v : {0x00, 0x7f, 0xff}) {
            std::vector<uint8_t> bad = good;
            bad[i < 64 ? i : table + i - 64] = v;
            arcane_tb_zebin_check(bad.data(), bad.size(), nullptr);
        }

    // EI_VERSION at 6, e_machine at 18..19 and e_version at 20..23.
    for (const size_t i : {0u, 4u, 5u, 6u, 18u, 19u, 20u, 21u, 22u, 23u}) {
        std::vector<uint8_t> bad = good;
        ++bad[i];
        expect_at(arcane_tb_zebin_check(bad.data(), bad.size(), nullptr), ARCANE_TB_ERR_ABI_MISMATCH,
                  "ELF header byte " + std::to_string(i), __LINE__);
    }
    // A section name that runs to the end of the string table without a terminator, and one that only starts right.
    {
        std::vector<uint8_t> bad = good;
        const uint64_t size = 17;  // cuts exactly the last terminator
        std::memcpy(bad.data() + table + 64 + 32, &size, sizeof size);
        EXPECT(arcane_tb_zebin_check(bad.data(), bad.size(), nullptr), ARCANE_TB_ERR_ABI_MISMATCH);
        bad = good;
        bad[64 + 17] = 'x';
        EXPECT(arcane_tb_zebin_check(bad.data(), bad.size(), nullptr), ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // Each deviation from the contract, one at a time.
    const auto spoil = [](Op op, const char* from, const char* with) {
        expect_at(check_text(replaced(ze_info({op}), from, with)), ARCANE_TB_ERR_ABI_MISMATCH,
                  std::string(kOpName[op]) + ": '" + from + "' -> '" + with + "'", __LINE__);
    };
    for (Op op : {kRms, kVec, kFused}) {
        spoil(op, "arg_index:       1\n", "arg_index:       0\n");     // repeated, and 1 missing
        spoil(op, "arg_index:       1\n", "arg_index:       17\n");
        spoil(op, "arg_index:       1\n", "arg_index:       -1\n");
        spoil(op, "arg_index:       1\n", "arg_index:       1 # x\n");
        spoil(op, "arg_bypointer", "arg_byvalue");
        spoil(op, "arg_byvalue", "arg_bypointer");
        spoil(op, "addrmode:        stateless", "addrmode:        bindless");
        spoil(op, "addrspace:       global", "addrspace:       local");
        spoil(op, "size:            8\n        arg_index", "size:            4\n        arg_index");
        spoil(op, "size:            4\n        arg_index", "size:            8\n        arg_index");  // also overlaps
        spoil(op, "payload_arguments:\n", "payload_arguments: x\n");
        spoil(op, "simd_size:       ", "simd_size:       1");         // 132 or 11
        spoil(op, op == kVec ? "simd_size:       1" : "simd_size:       32", "simd_size:       0");
        spoil(op, "execution_env:\n", "execution_env:\n      required_sub_group_size: 16\n");
        spoil(op, "grf_count:       128\n", "grf_count:       128\n      spill_size: 64\n");
        spoil(op, "grf_count:       128\n", "grf_count:       128\n      spill_mem_size: 64\n");
        spoil(op, "grf_count:       128\n", "grf_count:       128\n      private_size: 64\n");
        spoil(op, "grf_count:       128\n", "grf_count:       128\n      scratch_mem_size: 64\n");
        spoil(op, "    payload_arguments:\n",
              "    per_thread_memory_buffers:\n      - type: scratch\n        usage: spill_fill_space\n        size: 64\n"
              "    payload_arguments:\n");
        spoil(op, "    payload_arguments:\n", "    binding_table_indices:\n      - bti_value: 0\n    payload_arguments:\n");
    }
    for (Op op : {kRms, kFused}) {
        spoil(op, "reqd_work_group_size: [ 32, 1, 1 ]", "reqd_work_group_size: [ 16, 1, 1 ]");
        spoil(op, "user_attributes:\n", "user_attributes:\n      intel_reqd_sub_group_size: 16\n");
        spoil(op, "required_work_group_size: [ 32, 1, 1 ]", "required_work_group_size: [ 16, 1, 1 ]");
        spoil(op, "required_work_group_size: [ 32, 1, 1 ]", "required_work_group_size: [ 32, 2, 1 ]");
        spoil(op, "required_work_group_size: [ 32, 1, 1 ]", "required_work_group_size: [ 32, 1 ]");
        spoil(op, "required_work_group_size: [ 32, 1, 1 ]", "required_work_group_size: 32");
        spoil(op, "      required_work_group_size: [ 32, 1, 1 ]\n", "");
        spoil(op, "local_id\n", "global_id\n");
        spoil(op, "local_id\n", "packed_local_ids\n");
        spoil(op, "size:            64\n", "size:            65\n");
        spoil(op, "size:            64\n", "size:            256\n");
    }

    // Implicit arguments. The SIMT kernels have none, so even the ESIMD pair at its usual or at a free place is wrong.
    const std::string local_size = "      - arg_type:        local_size\n        offset:          0\n        size:            12\n";
    const std::string private_base =
        "      - arg_type:        private_base_stateless\n        offset:          16\n        size:            8\n";
    const std::string end_of_payload = "    per_thread_payload_arguments:\n";
    const auto with_offset = [](const std::string& entry, const char* offset) {
        const size_t at = entry.find("offset:          ") + 17;
        return entry.substr(0, at) + offset + entry.substr(entry.find('\n', at));
    };
    for (Op op : {kRms, kFused})
        for (const std::string& extra : {local_size, private_base, local_size + private_base,
                                         with_offset(private_base, "56"), with_offset(local_size, "56")})
            spoil(op, end_of_payload.c_str(), (extra + end_of_payload).c_str());
    spoil(kVec, local_size.c_str(), "");
    spoil(kVec, private_base.c_str(), "");
    spoil(kVec, (local_size + private_base).c_str(), "");
    spoil(kVec, local_size.c_str(), (local_size + local_size).c_str());
    spoil(kVec, private_base.c_str(), (private_base + private_base).c_str());
    spoil(kVec, private_base.c_str(), (private_base + with_offset(private_base, "56")).c_str());
    spoil(kVec, private_base.c_str(), (private_base + with_offset(local_size, "56")).c_str());
    for (const char* offset : {"4", "12", "56"}) {
        spoil(kVec, local_size.c_str(), with_offset(local_size, offset).c_str());
        spoil(kVec, private_base.c_str(), with_offset(private_base, offset).c_str());
    }
    spoil(kVec, "size:            12\n", "size:            8\n");
    spoil(kVec, "size:            12\n", "size:            16\n");
    spoil(kVec, private_base.c_str(), replaced(private_base, "size:            8", "size:            4").c_str());
    spoil(kVec, private_base.c_str(), (private_base + "        addrmode:        stateless\n").c_str());
    spoil(kVec, "local_size", "buffer_address");  // an implicit argument nobody reviewed
    spoil(kVec, "local_size", "enqueued_local_size");
    spoil(kVec, private_base.c_str(), (private_base + replaced(with_offset(local_size, "56"), "local_size", "global_size")).c_str());
    spoil(kVec, "packed_local_ids", "local_id");
    spoil(kVec, "size:            6\n", "size:            12\n");

    // Repeated fields: the first value must not be overwritten, not even by the same one.
    for (Op op : {kRms, kVec, kFused}) {
        for (const char* line : {"      grf_count:       128\n", "      simd_size:       ", "        arg_index:       1\n",
                                 "        addrmode:        stateless\n", "        addrspace:       global\n",
                                 "        access_type:     readwrite\n"}) {
            std::string twice = line;
            if (twice.back() != '\n') twice += "7\n";
            spoil(op, line, (twice + line).c_str());
        }
        spoil(op, "        arg_index:       1\n", "        size:            8\n        arg_index:       1\n");
        spoil(op, "        arg_index:       1\n", "        offset:          8\n        arg_index:       1\n");
        spoil(op, "        arg_index:       1\n", "        arg_type:        arg_bypointer\n        arg_index:       1\n");
        spoil(op, "        arg_index:       0\n", "        arg_index:       9\n        arg_index:       0\n");
        spoil(op, "    payload_arguments:\n", "    execution_env:\n      grf_count:       128\n    payload_arguments:\n");
        spoil(op, "    per_thread_payload_arguments:\n", "    payload_arguments:\n    per_thread_payload_arguments:\n");
        spoil(op, "      grf_count:       128\n",
              "      grf_count:       128\n      spill_size:      0\n      spill_size:      64\n");
        spoil(op, "kernels_misc_info:\n", "kernels:\nkernels_misc_info:\n");
    }
    spoil(kVec, "        source_offset:   0\n", "        source_offset:   0\n        source_offset:   0\n");
    // Whole sections and entries given twice, each copy valid by itself.
    const std::string attributes = "    user_attributes:\n      reqd_work_group_size: [ 32, 1, 1 ]\n";
    const std::string local_ids = "      - arg_type:        local_id\n        offset:          0\n        size:            64\n";
    const std::string packed_ids = "      - arg_type:        packed_local_ids\n        offset:          0\n        size:            6\n";
    for (Op op : {kRms, kFused}) {
        spoil(op, attributes.c_str(), (attributes + attributes).c_str());
        spoil(op, local_ids.c_str(), (local_ids + local_ids).c_str());
        spoil(op, local_ids.c_str(), (local_ids + with_offset(local_ids, "64")).c_str());
        spoil(op, local_ids.c_str(), (local_ids + end_of_payload + local_ids).c_str());
    }
    spoil(kVec, packed_ids.c_str(), (packed_ids + packed_ids).c_str());
    spoil(kVec, packed_ids.c_str(), (packed_ids + end_of_payload + packed_ids).c_str());

    // Lines that do not belong. Each is placed in the execution environment, inside an argument and between sections.
    for (Op op : {kRms, kVec, kFused})
        for (const char* place : {"      grf_count:       128\n", "        arg_index:       1\n", "    payload_arguments:\n"})
            for (const char* junk :
                 {"garbage\n", "      garbage\n", "        garbage\n", "      : 5\n", "      slm_size 128\n", "      slm_size:128\n",
                  "\tslm_size: 128\n", "      Slm_size: 128\n", "      # comment\n", "      # note: comment\n", "       slm_size: 128\n",
                  "     slm_size: 128\n", "          offset: 8\n", "      -\n", "      - \n", "      -  arg_type: x\n",
                  "      slm_size:\n", "      unknown_field: 1\n", "        unknown_field: 1\n", "  - nome: x\n", "  name: x\n",
                  "---\n", "...\n", "unknown_top: 1\n", "functions:\n"})
                spoil(op, place, (std::string(junk) + place).c_str());
    for (Op op : {kRms, kVec, kFused}) {
        spoil(op, "---\n", "");
        spoil(op, "...\n", "");  // cut off at a line end
        spoil(op, "...\n", "...\nkernels:\n");
        spoil(op, "      grf_count:       128\n", "      grf_count:       128\r\n      slm_size:        128\r\n");
        spoil(op, "has_no_stateless_write: true\n", "has_no_stateless_write: true\r\n");
        spoil(op, "grf_count:       128\n", "grf_count:       many\n");
        spoil(op, "        type_name:       'float*;8'\n", "        garbage\n");
        spoil(op, "      grf_count:       128\n", "      grf_count:       128\n      has_stack_calls: true\n");
        spoil(op, "        arg_index:       1\n", "        arg_index:       1\n        is_ptr:          true\n");
        spoil(op, "    execution_env:\n", "    per_thread_env:\n");
    }

    // source_offset: ocloc writes 0 on ESIMD scalars and nothing on SIMT ones; anything else is a piece of a struct.
    for (Op op : {kRms, kVec, kFused}) {
        const std::string last = "arg_index:       " + std::to_string(kAbi[op].pointers + kAbi[op].scalars - 1) + "\n";
        const std::string text = op == kVec ? replaced(ze_info({op}), "        source_offset:   0\n", "") : ze_info({op});
        EXPECT(check_text(text), ARCANE_TB_OK);
        EXPECT(check_text(replaced(text, last, last + "        source_offset:   0\n")), ARCANE_TB_OK);
        for (const char* bad : {"4", "8", "-1", "x"})
            EXPECT(check_text(replaced(text, last, last + "        source_offset:   " + bad + "\n")), ARCANE_TB_ERR_ABI_MISMATCH);
        spoil(op, "arg_index:       1\n", "arg_index:       1\n        source_offset:   8\n");
    }

    // The payload has to end where the contract ends: nothing moved out, nothing appended, no gap.
    const std::pair<Op, const char*> last_offsets[] = {{kRms, "28"}, {kVec, "48"}, {kFused, "48"}};
    for (const auto& [op, offset] : last_offsets) {
        const std::string from = "offset:          " + std::string(offset) + "\n        size:            4\n";
        for (const char* to : {"52", "64", "4096", "2147483647", "2147483648"})
            spoil(op, from.c_str(), ("offset:          " + std::string(to) + "\n        size:            4\n").c_str());
        spoil(op, from.c_str(), ("offset:          " + std::string(offset) + "\n        size:            4096\n").c_str());
        const std::string next = std::to_string(kAbi[op].pointers + kAbi[op].scalars);
        spoil(op, end_of_payload.c_str(),
              ("      - arg_type:        arg_byvalue\n        offset:          52\n        size:            4\n"
               "        arg_index:       " + next + "\n" + end_of_payload).c_str());
    }
    // Two arguments of one kind that swapped places: same sizes, no overlap, still another layout.
    spoil(kRms, "offset:          0\n        size:            8\n        arg_index:       0\n",
          "offset:          0\n        size:            8\n        arg_index:       2\n");
    std::string swapped = replaced(ze_info({kRms}), "arg_index:       0\n", "arg_index:       A\n");
    swapped = replaced(replaced(swapped, "arg_index:       1\n", "arg_index:       0\n"), "arg_index:       A\n", "arg_index:       1\n");
    EXPECT(check_text(swapped), ARCANE_TB_ERR_ABI_MISMATCH);

    // Each kernel in the encoding of the other compilation mode: explicit arguments moved by the implicit ones.
    for (Op op : {kRms, kVec, kFused}) {
        const std::string implicit = local_size + private_base;
        std::string text = op == kVec ? replaced(ze_info({op}), implicit, "")
                                      : replaced(ze_info({op}), end_of_payload, implicit + end_of_payload);
        for (uint32_t i = 0; i < kAbi[op].pointers + kAbi[op].scalars; ++i) {
            const uint32_t p = kAbi[op].pointers, at = i < p ? 8 * i : 8 * p + 4 * (i - p);
            const std::string tail = i < p ? "\n        size:            8\n        arg_index:       "
                                           : "\n        size:            4\n        arg_index:       ";
            const auto line = [&](uint32_t base) { return "offset:          " + std::to_string(base + at) + tail + std::to_string(i) + "\n"; };
            text = replaced(text, line(op == kVec ? 24 : 0), line(op == kVec ? 0 : 24));
        }
        EXPECT(check_text(text), ARCANE_TB_ERR_ABI_MISMATCH);
    }
    // The bare name an OpenCL C compiler would give: known by its name, but no such encoding is allowed.
    for (Op op : {kRms, kVec, kFused}) {
        spoil(op, "__sycl_kernel_", "");
        spoil(op, "grf_count:       128\n", "grf_count:       0\n");
        spoil(op, "      grf_count:       128\n", "");
    }
    for (Op op : {kRms, kFused}) {
        spoil(op, "      slm_size:        128\n", "");
        spoil(op, "slm_size:        128\n", "slm_size:        124\n");
    }
    // A Q8 planar kernel belongs to the other library.
    spoil(kVec, "arcane_tb_vec_scale_add", "arcane_tb_q8_planar_gemm_shortlist_rc4_nt1_wg16");

    spoil(kVec, "grf_count:       128\n", "grf_count:       128\n      required_work_group_size: [ 16, 1, 1 ]\n");
    EXPECT(check_text(replaced(ze_info({kVec}), "grf_count:       128\n",
                               "grf_count:       128\n      required_work_group_size: [ 8, 1, 1 ]\n      spill_size: 0\n")),
           ARCANE_TB_OK);
    EXPECT(check_text(ze_info({kRms, kRms})), ARCANE_TB_ERR_ABI_MISMATCH);  // listed twice
    std::string quoted = replaced(ze_info({kRms}), kAbi[kRms].name, "'" + std::string(kAbi[kRms].name) + "'");
    EXPECT(check_text(quoted), ARCANE_TB_OK);
    // Kernels of others in the same image are not judged, only read.
    const std::string stranger = "  - name:            Intel_Symbol_Table_Void_Program\n    execution_env:\n      simd_size:       8\n";
    EXPECT(check_text(replaced(ze_info({kRms}), "kernels:\n", "kernels:\n" + stranger)), ARCANE_TB_OK);
    EXPECT(check_text(replaced(ze_info({kRms}), "kernels:\n", "kernels:\n" + stranger + stranger)), ARCANE_TB_ERR_ABI_MISMATCH);
}

void test_module() {
    const std::vector<uint8_t> z = zebin(ze_info({kRms, kFused})), z_esimd = zebin(ze_info({kVec}));
    arcane_tb_module_t* const junk = reinterpret_cast<arcane_tb_module_t*>(&ctx);
    arcane_tb_module_t* m = junk;
    const auto create = [&](const arcane_tb_l0_ops_t* ops) {
        m = junk;
        return arcane_tb_module_create(ops, ze_ctx, ze_dev, z.data(), z.size(), &m);
    };
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), z.size(), nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_module_create(&kOpsTable, nullptr, ze_dev, z.data(), z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    CHECK(m == nullptr);
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, nullptr, z.data(), z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, nullptr, z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), 0, &m), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), z.size() / 2, &m), ARCANE_TB_ERR_ABI_MISMATCH);

    arcane_tb_l0_ops_t ops = kOpsTable;
    ops.struct_size -= sizeof(void*);
    EXPECT(create(&ops), ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(m == nullptr);
    for (size_t at = sizeof(size_t); at < sizeof ops; at += sizeof(void*)) {  // every entry is required
        ops = kOpsTable;
        std::memset(reinterpret_cast<char*>(&ops) + at, 0, sizeof(void*));
        EXPECT(create(&ops), ARCANE_TB_ERR_INVALID_ARG);
    }
    CHECK(mock.calls.empty());  // nothing above reached Level Zero

    // A failure at every setup call, and on a later call of the ones made per kernel, leaves nothing behind.
    for (const char* name : {"zeDeviceGetCommandQueueGroupProperties", "zeModuleCreate", "zeKernelCreate",
                             "zeKernelGetProperties", "zeKernelSetGroupSize"})
        for (const int nth : {1, 2}) {
            if (nth == 2 && !std::strcmp(name, "zeModuleCreate")) continue;
            mock.fail(name, nth, nth);
            EXPECT(create(&kOpsTable), ARCANE_TB_ERR_L0_RUNTIME);
            CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
        }
    const std::pair<ze_result_t, Status> mapped[] = {
        {ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY, ARCANE_TB_ERR_OUT_OF_MEMORY},
        {ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, ARCANE_TB_ERR_OUT_OF_MEMORY},
        {ZE_RESULT_ERROR_INVALID_NATIVE_BINARY, ARCANE_TB_ERR_ABI_MISMATCH},
        {ZE_RESULT_ERROR_DEVICE_LOST, ARCANE_TB_ERR_L0_RUNTIME}};
    for (const auto& [from, want] : mapped) {
        mock.fail("zeModuleCreate", 1, 1, from);
        EXPECT(create(&kOpsTable), want);
    }
    mock.fail("zeKernelCreate", 1, 1, ZE_RESULT_ERROR_INVALID_KERNEL_NAME);  // in .ze_info but not in the module
    EXPECT(create(&kOpsTable), ARCANE_TB_ERR_KERNEL_MISSING);
    mock.heal();

    ops = kOpsTable;
    ops.zeKernelDestroy = [](ze_kernel_handle_t kernel) {
        m_kernel_destroy(kernel);  // release the mock object, then report a driver failure
        return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    };
    EXPECT(create(&ops), ARCANE_TB_ERR_L0_RUNTIME);
    CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
    CHECK(mock.calls["zeKernelDestroy"] == 1 && mock.calls["zeModuleDestroy"] == 1);

    // What the driver reports must agree with the contract too.
    const std::function<void(ze_kernel_properties_t&)> edits[] = {
        [](auto& p) { ++p.numKernelArgs; },          [](auto& p) { p.spillMemSize = 64; },
        [](auto& p) { p.privateMemSize = 64; },      [](auto& p) { p.privateMemSize = 1; },
        [](auto& p) { p.requiredGroupSizeX = 16; },  [](auto& p) { p.requiredGroupSizeY = 2; },
        [](auto& p) { p.requiredGroupSizeZ = 2; }};
    for (const auto& edit : edits)
        for (const std::vector<uint8_t>* image : {&z, &z_esimd}) {
            mock.edit_properties = edit;
            m = junk;
            EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, image->data(), image->size(), &m), ARCANE_TB_ERR_ABI_MISMATCH);
            CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
        }
    mock.edit_properties = nullptr;
    const std::vector<uint8_t> mixed = zebin(ze_info({kRms, kVec, kFused}));
    mock.calls.clear();
    m = junk;
    EXPECT(arcane_tb_module_create(&kOpsTable, ze_ctx, ze_dev, mixed.data(), mixed.size(), &m), ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(m == nullptr && mock.calls.empty());

    ops = kOpsTable;
    EXPECT(create(&ops), ARCANE_TB_OK);
    std::memset(&ops, 0, sizeof ops);  // the module has its own copy
    uint32_t mask = 0;
    EXPECT(arcane_tb_module_kernels(m, &mask), ARCANE_TB_OK);
    CHECK(mask == (ARCANE_TB_KERNEL_RMS_NORM | ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM) && mock.kernels.empty());
    EXPECT(arcane_tb_module_kernels(nullptr, &mask), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_module_kernels(m, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    arcane_tb_plan_t* p = nullptr;
    EXPECT(arcane_tb_plan_create_rms_norm(m, 1, 32, fx::kEps, &p), ARCANE_TB_OK);
    EXPECT(arcane_tb_module_destroy(m), ARCANE_TB_ERR_INVALID_ARG);  // a plan still uses it
    CHECK(mock.modules.size() == 1);
    EXPECT(arcane_tb_plan_destroy(p), ARCANE_TB_OK);
    EXPECT(arcane_tb_module_destroy(m), ARCANE_TB_OK);
    EXPECT(arcane_tb_module_destroy(nullptr), ARCANE_TB_OK);
    EXPECT(arcane_tb_plan_destroy(nullptr), ARCANE_TB_OK);
    CHECK(mock.modules.empty() && mock.kernels.empty());
}

void test_plans() {
    Modules both;
    arcane_tb_module_t *simt = both.simt, *esimd = both.esimd;
    arcane_tb_plan_t* p = nullptr;
    const float inf = INFINITY, nan = NAN;
    const float good_alpha = fx::kAlpha, good_eps = fx::kEps;
    const auto rms = [&](uint32_t rows, uint32_t k, float eps) { return arcane_tb_plan_create_rms_norm(simt, rows, k, eps, &p); };
    const auto vec = [&](uint32_t n, float alpha) { return arcane_tb_plan_create_vec_scale_add(esimd, n, alpha, &p); };
    const auto fused = [&](uint32_t rows, uint32_t k, float alpha, float eps) {
        return arcane_tb_plan_create_fused_residual_rms_norm(simt, rows, k, alpha, eps, &p);
    };
    for (const auto& [rows, k] : {std::pair{0u, 32u}, {1u, 0u}, {1u, 31u}, {1u, 48u}, {1u << 27, 32u}}) {
        EXPECT(rms(rows, k, good_eps), ARCANE_TB_ERR_SHAPE);
        EXPECT(fused(rows, k, good_alpha, good_eps), ARCANE_TB_ERR_SHAPE);
    }
    for (const uint32_t n : {0u, 64u, 511u, 513u}) EXPECT(vec(n, good_alpha), ARCANE_TB_ERR_SHAPE);
    for (const float eps : {0.0f, -0.0f, -1.0e-6f, inf, -inf, nan}) {
        EXPECT(rms(1, 32, eps), ARCANE_TB_ERR_INVALID_ARG);
        EXPECT(fused(1, 32, good_alpha, eps), ARCANE_TB_ERR_INVALID_ARG);
    }
    for (const float alpha : {inf, -inf, nan}) {
        EXPECT(vec(512, alpha), ARCANE_TB_ERR_INVALID_ARG);
        EXPECT(fused(1, 32, alpha, good_eps), ARCANE_TB_ERR_INVALID_ARG);
    }
    EXPECT(arcane_tb_plan_create_rms_norm(nullptr, 1, 32, good_eps, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_vec_scale_add(nullptr, 512, good_alpha, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_fused_residual_rms_norm(nullptr, 1, 32, good_alpha, good_eps, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_rms_norm(simt, 1, 32, good_eps, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_vec_scale_add(esimd, 512, good_alpha, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_fused_residual_rms_norm(simt, 1, 32, good_alpha, good_eps, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    CHECK(p == nullptr && mock.kernels.empty());

    for (const char* name : {"zeKernelCreate", "zeKernelGetProperties", "zeKernelSetGroupSize", "zeKernelSetArgumentValue"}) {
        p = reinterpret_cast<arcane_tb_plan_t*>(&ctx);
        mock.fail(name, 1, 1);
        EXPECT(fused(1, 32, good_alpha, good_eps), ARCANE_TB_ERR_L0_RUNTIME);
        CHECK(p == nullptr && mock.kernels.empty());
    }
    mock.heal();

    for (Op op : {kRms, kVec, kFused}) {
        p = make_plan(both, op, 2, 512);
        size_t bytes = 1;
        EXPECT(arcane_tb_plan_workspace_bytes(p, &bytes), ARCANE_TB_OK);
        CHECK(bytes == 0);
        EXPECT(arcane_tb_plan_workspace_bytes(p, nullptr), ARCANE_TB_ERR_INVALID_ARG);
        EXPECT(arcane_tb_plan_workspace_bytes(nullptr, &bytes), ARCANE_TB_ERR_INVALID_ARG);
        CHECK(holds_no_pointer());
        EXPECT(arcane_tb_plan_destroy(p), ARCANE_TB_OK);
    }

    // A SIMT .zebin has no ESIMD kernel and the other way round.
    std::swap(simt, esimd);
    EXPECT(vec(512, good_alpha), ARCANE_TB_ERR_KERNEL_MISSING);
    EXPECT(rms(1, 32, good_eps), ARCANE_TB_ERR_KERNEL_MISSING);
    EXPECT(fused(1, 32, good_alpha, good_eps), ARCANE_TB_ERR_KERNEL_MISSING);
    CHECK(p == nullptr);
    both.destroy();
}

void test_append_guards() {
    constexpr uint32_t rows = 4, k = 512;
    Modules m;
    List list{&ctx, &dev, 0};
    mock.execute = false;
    for (Op op : {kRms, kVec, kFused}) {
        const std::vector<size_t> size = extents(op, rows, k);
        const std::vector<bool>& written = kWritten.at(op);
        Event done{&pool};
        Call good{make_plan(m, op, rows, k), op, &list, {}, &done};
        for (const size_t n : size) good.p.push_back(usm(n));
        const auto with = [&](auto&& edit) { Call c = good; edit(c); return c; };
        const auto operand = [&](size_t i, const float* p) { return with([&](Call& c) { c.p[i] = p; }); };
        const auto name = [](const char* what, size_t i) { return what + std::string(" operand ") + std::to_string(i); };

        REFUSE(with([](Call& c) { c.plan = nullptr; }), ARCANE_TB_ERR_INVALID_ARG, "null plan");
        REFUSE(with([](Call& c) { c.list = nullptr; }), ARCANE_TB_ERR_INVALID_ARG, "null list");
        arcane_tb_plan_t* const other = make_plan(m, op == kRms ? kVec : kRms, rows, k);
        REFUSE(with([&](Call& c) { c.plan = other; }), ARCANE_TB_ERR_INVALID_ARG, "plan of another operation");
        EXPECT(arcane_tb_plan_destroy(other), ARCANE_TB_OK);

        for (size_t i = 0; i < size.size(); ++i) {
            REFUSE(operand(i, nullptr), ARCANE_TB_ERR_INVALID_ARG, name("null", i));
            REFUSE(operand(i, good.p[i] + 1), ARCANE_TB_ERR_ALIGNMENT, name("misaligned", i));
            REFUSE(operand(i, good.p[i] + 8), ARCANE_TB_ERR_ALIGNMENT, name("32-byte aligned", i));
            REFUSE(operand(i, usm(size[i], ZE_MEMORY_TYPE_DEVICE, &other_ctx)), ARCANE_TB_ERR_AFFINITY, name("cross-context", i));
            REFUSE(operand(i, usm(size[i], ZE_MEMORY_TYPE_DEVICE, &ctx, &other_dev)), ARCANE_TB_ERR_AFFINITY, name("cross-device", i));
            REFUSE(operand(i, usm(size[i], ZE_MEMORY_TYPE_SHARED, &ctx, &other_dev)), ARCANE_TB_ERR_AFFINITY, name("cross-device shared", i));
            REFUSE(operand(i, usm(size[i], ZE_MEMORY_TYPE_SHARED, &ctx, nullptr)), ARCANE_TB_ERR_AFFINITY, name("ownerless shared", i));
            REFUSE(operand(i, usm(size[i], ZE_MEMORY_TYPE_UNKNOWN)), ARCANE_TB_ERR_AFFINITY, name("not USM", i));
            REFUSE(operand(i, usm(size[i] - 1)), ARCANE_TB_ERR_SHAPE, name("one value short", i));
            REFUSE(operand(i, usm(size[i] + 15) + 16), ARCANE_TB_ERR_SHAPE, name("runs past its allocation", i));
            EXPECT(operand(i, usm(size[i] + 16) + 16).run(), ARCANE_TB_OK);
            EXPECT(operand(i, usm(size[i], ZE_MEMORY_TYPE_HOST, &ctx, nullptr)).run(), ARCANE_TB_OK);
            EXPECT(operand(i, usm(size[i], ZE_MEMORY_TYPE_SHARED)).run(), ARCANE_TB_OK);
        }

        // Every pair: equal, touching by one 64-byte step from either side, and exactly adjacent.
        for (size_t i = 0; i < size.size(); ++i)
            for (size_t j = i + 1; j < size.size(); ++j) {
                const Status want = written[i] || written[j] ? ARCANE_TB_ERR_OVERLAP : ARCANE_TB_OK;
                const float* const block = usm(size[i] + size[j]);
                const auto pair = [&](size_t at_i, size_t at_j) {
                    return with([&](Call& c) { c.p[i] = block + at_i; c.p[j] = block + at_j; });
                };
                const std::string what = "operands " + std::to_string(i) + " and " + std::to_string(j);
                const Call cases[] = {pair(0, 0), pair(0, size[i] - 16), pair(size[j] - 16, 0)};
                for (const Call& c : cases) {
                    if (want == ARCANE_TB_OK) expect_at(c.run(), want, what + " are inputs", __LINE__);
                    else REFUSE(c, want, what + " overlap");
                }
                expect_at(pair(0, size[i]).run(), ARCANE_TB_OK, what + " are adjacent", __LINE__);
                expect_at(pair(size[j], 0).run(), ARCANE_TB_OK, what + " are adjacent, swapped", __LINE__);
            }

        List wrong_context{&other_ctx, &dev, 0}, wrong_device{&ctx, &other_dev, 0}, copy_queue{&ctx, &dev, 1},
            no_queue{&ctx, &dev, 64};
        for (List* l : {&wrong_context, &wrong_device, &copy_queue, &no_queue})
            REFUSE(with([&](Call& c) { c.list = l; }), ARCANE_TB_ERR_AFFINITY, "foreign or non-compute list");

        Event a{&pool, true}, b{&pool, true}, foreign{&foreign_pool, true}, loose{nullptr, true};
        const auto waits = [&](std::vector<ze_event_handle_t>& w) {
            return with([&](Call& c) { c.num_waits = static_cast<uint32_t>(w.size()); c.waits = w.data(); });
        };
        const auto h = [](Event& e) { return to<ze_event_handle_t>(&e); };
        std::vector<ze_event_handle_t> w_null{h(a), nullptr}, w_self{h(a), h(done)}, w_foreign{h(a), h(foreign)},
            w_loose{h(loose)}, w_good{h(a), h(b)};
        REFUSE(with([](Call& c) { c.num_waits = 1; }), ARCANE_TB_ERR_INVALID_ARG, "wait count without an array");
        REFUSE(waits(w_null), ARCANE_TB_ERR_INVALID_ARG, "null wait event");
        REFUSE(waits(w_self), ARCANE_TB_ERR_INVALID_ARG, "waits for its own signal event");
        REFUSE(waits(w_foreign), ARCANE_TB_ERR_AFFINITY, "wait event of another context");
        REFUSE(waits(w_loose), ARCANE_TB_ERR_AFFINITY, "wait event without a pool");
        REFUSE(with([&](Call& c) { c.signal = &foreign; }), ARCANE_TB_ERR_AFFINITY, "signal event of another context");
        REFUSE(with([&](Call& c) { c.signal = &loose; }), ARCANE_TB_ERR_AFFINITY, "signal event without a pool");
        EXPECT(waits(w_good).run(), ARCANE_TB_OK);
        CHECK(mock.launches.back().waits == (std::vector<Event*>{&a, &b}) && mock.launches.back().signal == &done);
        EXPECT(with([&](Call& c) { c.waits = w_null.data(); }).run(), ARCANE_TB_OK);  // count 0: array not read
        CHECK(mock.launches.back().waits.empty());
        EXPECT(with([](Call& c) { c.signal = nullptr; }).run(), ARCANE_TB_OK);

        // A failed query is a refusal, not a pass.
        for (const char* fn : {"zeCommandListGetContextHandle", "zeCommandListGetDeviceHandle", "zeCommandListGetOrdinal",
                               "zeEventGetEventPool", "zeEventPoolGetContextHandle", "zeMemGetAllocProperties",
                               "zeMemGetAddressRange"}) {
            mock.fail(fn, 1, 1);
            REFUSE(waits(w_good), ARCANE_TB_ERR_L0_RUNTIME, fn);
        }
        mock.heal();
        CHECK(holds_no_pointer());
        EXPECT(arcane_tb_plan_destroy(good.plan), ARCANE_TB_OK);
    }
    mock.execute = true;
    m.destroy();
}

// Failures of the driver after validation: no launch, no pointer left behind, and the plan stays usable unless a
// pointer could not be cleared.
void test_append_driver_failures() {
    Modules m;
    List list{&ctx, &dev, 0};
    for (Op op : {kRms, kVec, kFused}) {
        Call c{make_plan(m, op, 1, 512), op, &list, {}};
        for (const size_t n : extents(op, 1, 512)) c.p.push_back(usm(n));
        const int pointers = static_cast<int>(c.p.size());
        const size_t before = mock.launches.size();
        for (int nth = 1; nth <= pointers; ++nth) {
            mock.fail("zeKernelSetArgumentValue", nth, nth);
            EXPECT(c.run(), ARCANE_TB_ERR_L0_RUNTIME);
            CHECK(holds_no_pointer());
        }
        mock.fail("zeCommandListAppendLaunchKernel", 1, 1, ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY);
        EXPECT(c.run(), ARCANE_TB_ERR_OUT_OF_MEMORY);
        CHECK(holds_no_pointer() && mock.launches.size() == before);
        mock.heal();
        EXPECT(c.run(), ARCANE_TB_OK);
        CHECK(holds_no_pointer() && mock.launches.size() == before + 1);

        mock.fail("zeKernelSetArgumentValue", pointers + 1, pointers + 1);  // the first clear
        EXPECT(c.run(), ARCANE_TB_OK);                                      // the launch is on the list
        CHECK(mock.launches.size() == before + 2);
        mock.heal();
        const int set_args = mock.set_args;
        EXPECT(c.run(), ARCANE_TB_ERR_L0_RUNTIME);
        CHECK(mock.launches.size() == before + 2 && mock.set_args == set_args);
        mock.fail("zeKernelDestroy", 1, 1);
        Kernel* const leaked = *mock.kernels.begin();
        EXPECT(arcane_tb_plan_destroy(c.plan), ARCANE_TB_ERR_L0_RUNTIME);  // reported, and the plan is gone
        mock.heal();
        mock.kernels.erase(leaked);
        delete leaked;
    }
    m.destroy();
}

// Full path on the fixture: arguments, group counts, event chain and output bits.
void test_append_results() {
    const Fixture& f = fixture();
    constexpr size_t n = fx::kVecN;
    Modules m;
    List list{&ctx, &dev, 0};
    const auto upload = [](const std::vector<float>& v) {
        float* p = usm(v.size());
        std::copy(v.begin(), v.end(), p);
        return p;
    };
    const float *x = upload(f.x), *gamma = upload(f.gamma), *rx = upload(f.rx), *ry = upload(f.ry);
    float *rms = usm(n), *y = usm(n), *chain = usm(n), *fused_y = usm(n), *fused_out = usm(n);
    arcane_tb_plan_t* const p_rms = make_plan(m, kRms, fx::kRows, fx::kK);
    arcane_tb_plan_t* const p_vec = make_plan(m, kVec, fx::kRows, fx::kK);
    arcane_tb_plan_t* const p_fused = make_plan(m, kFused, fx::kRows, fx::kK);
    mock.launches.clear();

    EXPECT((Call{p_rms, kRms, &list, {x, gamma, rms}}.run()), ARCANE_TB_OK);
    CHECK(holds_no_pointer());
    Event ev1{&pool}, ev2{&pool};
    ze_event_handle_t first = to<ze_event_handle_t>(&ev1);
    EXPECT((Call{p_vec, kVec, &list, {rx, ry, y}, &ev1}.run()), ARCANE_TB_OK);
    EXPECT((Call{p_rms, kRms, &list, {y, gamma, chain}, &ev2, 1, &first}.run()), ARCANE_TB_OK);
    EXPECT((Call{p_fused, kFused, &list, {rx, ry, gamma, fused_y, fused_out}}.run()), ARCANE_TB_OK);
    CHECK(holds_no_pointer() && ev1.signalled && ev2.signalled);

    CHECK(mock.launches.size() == 4);
    CHECK(mock.launches[1].groups == n / 512 && mock.launches[1].group_size == 8);
    CHECK(mock.launches[2].groups == fx::kRows && mock.launches[2].group_size == 32);
    CHECK(mock.launches[2].pointers == (std::vector<const void*>{y, gamma, chain}));
    CHECK(mock.launches[3].groups == fx::kRows && mock.launches[3].group_size == 32);
    CHECK(mock.launches[3].pointers == (std::vector<const void*>{rx, ry, gamma, fused_y, fused_out}));
    CHECK(fx::compare_bits(rms, f.rms.data(), n).total == 0);
    CHECK(fx::compare_bits(y, f.vec.data(), n).total == 0);
    CHECK(fx::compare_bits(chain, f.out.data(), n).total == 0);
    CHECK(fx::compare_bits(fused_y, y, n).total == 0);
    CHECK(fx::compare_bits(fused_out, chain, n).total == 0);

    for (arcane_tb_plan_t* p : {p_rms, p_vec, p_fused}) EXPECT(arcane_tb_plan_destroy(p), ARCANE_TB_OK);
    m.destroy();
}

// The scalar and shape cases through the facade: the plan must hand over exactly these scalars, -0 and subnormals
// included, and size its launch for a k that is no power of two.
void test_append_cases() {
    Modules m;
    List list{&ctx, &dev, 0};
    for (const uint32_t k : {96u, 160u})
        for (const ScalarCase& c : kScalarCases) {
            const CaseInputs in = case_inputs(k);
            const size_t n = in.x.size();
            const auto upload = [](const std::vector<float>& v) {
                float* p = usm(v.size());
                std::copy(v.begin(), v.end(), p);
                return p;
            };
            const float *x = upload(in.x), *y = upload(in.y), *gamma = upload(in.gamma);
            std::vector<float> want_y(n), want(n);
            fx::fused_residual_rms_norm_ref(x, y, gamma, want_y.data(), want.data(), c.alpha, c.eps, kCaseRows, k);
            float *vec = usm(n), *rms = usm(n), *fused_y = usm(n), *fused_out = usm(n);
            const std::pair<Op, std::vector<const float*>> calls[] = {
                {kVec, {x, y, vec}}, {kRms, {vec, gamma, rms}}, {kFused, {x, y, gamma, fused_y, fused_out}}};
            for (const auto& [op, operands] : calls) {
                arcane_tb_plan_t* const p = make_plan(m, op, kCaseRows, k, {c.alpha, c.eps});
                EXPECT((Call{p, op, &list, operands}.run()), ARCANE_TB_OK);
                CHECK(mock.launches.back().groups == (op == kVec ? n / 512 : kCaseRows));
                EXPECT(arcane_tb_plan_destroy(p), ARCANE_TB_OK);
            }
            const auto same = [&](const float* got, const std::vector<float>& ref) {
                return fx::compare_bits(got, ref.data(), n).total == 0;
            };
            check_at(same(vec, want_y) && same(fused_y, want_y) && same(rms, want) && same(fused_out, want), c.name, __LINE__);
        }
    m.destroy();
}

// One plan, two threads, each with its own list and buffers, as the header asks: no launch may mix their pointers or
// land on the other thread's list.
void test_shared_plan() {
    constexpr int kThreads = 2, kLaunches = 2000;
    Modules m;
    arcane_tb_plan_t* const plan = make_plan(m, kRms, 1, 512);
    std::vector<List> lists(kThreads, List{&ctx, &dev, 0});
    mock.launches.clear();
    mock.execute = false;
    std::vector<Call> calls;
    for (List& list : lists) calls.push_back({plan, kRms, &list, {usm(512), usm(512), usm(512)}});
    std::atomic<int> refused{0};
    std::vector<std::thread> threads;
    for (const Call& c : calls)
        threads.emplace_back([&refused, &c] {
            for (int i = 0; i < kLaunches; ++i) refused += c.run() != ARCANE_TB_OK;
        });
    for (std::thread& t : threads) t.join();
    CHECK(refused == 0 && mock.launches.size() == size_t{kThreads} * kLaunches);
    for (const Call& c : calls)
        CHECK(std::count_if(mock.launches.begin(), mock.launches.end(), [&](const Recorded& r) {
                  return r.list == c.list && std::equal(c.p.begin(), c.p.end(), r.pointers.begin(), r.pointers.end());
              }) == kLaunches);
    mock.execute = true;
    EXPECT(arcane_tb_plan_destroy(plan), ARCANE_TB_OK);
    m.destroy();
}

}  // namespace

int main() {
    test_oracles();
    test_oracle_cases();
    test_shapes();
    test_status_strings();
    test_zebin_check();
    test_module();
    test_plans();
    test_append_guards();
    test_append_driver_failures();
    test_append_results();
    test_append_cases();
    test_shared_plan();
    CHECK(mock.modules.empty() && mock.kernels.empty());
    std::printf("test_tier_b_facade_cpu: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
