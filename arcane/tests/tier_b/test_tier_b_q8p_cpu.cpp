// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// CPU test of the Tier B Q8 planar facade and of its host references. No GPU, no SYCL and no Level Zero loader: the
// facade runs on a mock table of Level Zero functions, and the mock runs a launch with the host model of its kernel.
// The device code is not compiled here.
//
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined
//       -fno-sanitize-recover=all -DTIER_B_Q8P_HOST_ONLY -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -o test_tier_b_q8p_cpu arcane/tests/tier_b/test_tier_b_q8p_cpu.cpp arcane/src/tier_b/arcane_tier_b_q8p.cpp
//   (one line), then run it.
//   gcc -std=c99 -fsyntax-only -Wall -Wextra -Werror -x c arcane/include/tier_b/arcane_tier_b_q8p.h
//   gcc -std=c11 -fshort-enums -fsyntax-only -Wall -Wextra -Werror -x c arcane/include/tier_b/arcane_tier_b_q8p.h
//
// Groups A, B and C are those of docs/ikc-phase3-tierb-q8p-spec.md, section 4.3.
#ifndef TIER_B_Q8P_HOST_ONLY
#define TIER_B_Q8P_HOST_ONLY
#endif
#include "../../include/kernels/registry/q8_0_planar_v0.hpp"
#include "../../include/tier_b/arcane_tier_b_q8p.h"
#include "../../include/tier_b/tier_b_q8p_kernels.hpp"
#include "../../src/tier_b/tier_b_zebin_abi.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace tb = tier_b_q8p;
namespace planar = b70::kernels::registry::q8_0_planar_v0;
namespace abi = arcane_tb_internal;

static_assert(ARCANE_TB_KERNEL_Q8_PLANAR_GEMM == 8 && ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV == 16);
static_assert(ARCANE_TB_Q8P_SHORTLIST == 1 && ARCANE_TB_Q8P_GENERALIZED == 2);
static_assert(ARCANE_TB_Q8P_BIAS == 1 && ARCANE_TB_Q8P_ADD_TO_Y == 2);
static_assert(sizeof(arcane_tb_q8_planar_gemm_desc_t) == 40 && sizeof(arcane_tb_rms_norm_q8_planar_qkv_desc_t) == 40);

// A handle of one library is no argument for the other, in either direction.
template <class T, class U>
constexpr bool kUnrelated = !std::is_same_v<T, U> && !std::is_convertible_v<T*, U*> && !std::is_convertible_v<U*, T*> &&
                            !std::is_convertible_v<T**, U**> && !std::is_convertible_v<U**, T**>;
static_assert(kUnrelated<arcane_tb_module_t, arcane_tb_q8p_module_t> && kUnrelated<arcane_tb_plan_t, arcane_tb_q8p_plan_t>);
static_assert(kUnrelated<arcane_tb_q8p_module_t, arcane_tb_q8p_plan_t>);
template <class Handle, class F>
constexpr bool kAccepts = std::is_invocable_v<F, Handle*>;
static_assert(kAccepts<arcane_tb_q8p_module_t, decltype(&arcane_tb_q8p_module_destroy)> &&
              !kAccepts<arcane_tb_module_t, decltype(&arcane_tb_q8p_module_destroy)>);
static_assert(kAccepts<arcane_tb_module_t, decltype(&arcane_tb_module_destroy)> &&
              !kAccepts<arcane_tb_q8p_module_t, decltype(&arcane_tb_module_destroy)>);
static_assert(kAccepts<arcane_tb_q8p_plan_t, decltype(&arcane_tb_q8p_plan_destroy)> &&
              !kAccepts<arcane_tb_plan_t, decltype(&arcane_tb_q8p_plan_destroy)>);
static_assert(kAccepts<arcane_tb_plan_t, decltype(&arcane_tb_plan_destroy)> &&
              !kAccepts<arcane_tb_q8p_plan_t, decltype(&arcane_tb_plan_destroy)>);

namespace {

using Status = arcane_tb_status_t;
using Gemm = arcane_tb_q8_planar_gemm_desc_t;
using Qkv = arcane_tb_rms_norm_q8_planar_qkv_desc_t;

int failures = 0, checks = 0;
bool check_at(bool ok, const std::string& what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "line %d: FAILED: %s\n", line, what.c_str());
    }
    return ok;
}
#define CHECK(cond) check_at((cond), #cond, __LINE__)
void expect_at(Status got, Status want, const std::string& what, int line) {
    check_at(got == want, what + ": got status " + std::to_string(got) + ", want " + std::to_string(want), line);
}
#define EXPECT(call, want) expect_at((call), (want), #call, __LINE__)

// ---- mock Level Zero ------------------------------------------------------------------------------
// Handles are addresses of these objects. The contract of the kernels is written down here independently of the facade:
// only the names carry the variant.

struct Context {};
struct Device {};
struct Pool { Context* context; };
struct Event { Pool* pool; bool signalled = false; };
struct List { Context* context; Device* device; uint32_t ordinal; };
struct Module { int unused; };
struct KernelId {
    bool qkv, shortlist;
    uint32_t rc, nt, wg;
    uint32_t pointers() const { return qkv ? 8 : 4; }
    uint32_t scalars() const { return qkv ? 6 : 5; }
    std::string name() const {
        return std::string("__sycl_kernel_arcane_tb_") +
               (qkv ? "rms_norm_q8_planar_qkv" : shortlist ? "q8_planar_gemm_shortlist" : "q8_planar_gemm_generalized") +
               "_rc" + std::to_string(rc) + "_nt" + std::to_string(nt) + "_wg" + std::to_string(wg);
    }
};
std::vector<KernelId> all_kernels() {
    std::vector<KernelId> all;
    for (const uint32_t rc : {4u, 8u}) {
        for (const uint32_t wg : {4u, 5u, 8u, 10u, 16u, 20u, 24u})
            for (const bool qkv : {false, true}) all.push_back({qkv, true, rc, 1, wg});
        for (const uint32_t wg : {1u, 4u, 5u, 8u, 10u, 11u, 16u, 20u, 24u}) all.push_back({false, false, rc, 1, wg});
        all.push_back({false, false, rc, 2, 11});
    }
    return all;
}
const std::vector<KernelId> kKernels = all_kernels();

struct Kernel {
    KernelId id;
    uint32_t group = 0;
    std::map<uint32_t, std::vector<uint8_t>> args;  // empty value: cleared
};
struct Allocation { uintptr_t base; size_t bytes; ze_memory_type_t type; Context* context; Device* device; };
struct Recorded {
    KernelId id;
    uint32_t group_size;
    ze_group_count_t groups;
    std::vector<const void*> pointers;
    std::vector<uint32_t> scalars;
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
    int set_args = 0;
    std::map<std::string, int> calls;
    std::string fail_name;                // this function fails ...
    std::set<int> fail_calls;             // ... on these calls, counted from 1
    ze_result_t fail_with = ZE_RESULT_ERROR_UNKNOWN;
    std::string fail_also;                // and this one on its first call, always with UNKNOWN
    std::function<void(ze_kernel_properties_t&)> edit_properties;
    bool execute = false;

    void fail(const std::string& name, std::set<int> which, ze_result_t with = ZE_RESULT_ERROR_UNKNOWN) {
        calls.clear();
        fail_name = name; fail_calls = std::move(which); fail_with = with; fail_also.clear();
    }
    void heal() { fail("", {}); }
    ze_result_t enter(const char* name) {
        const int n = ++calls[name];
        if (fail_name == name && fail_calls.count(n)) return fail_with;
        return fail_also == name && n == 1 ? ZE_RESULT_ERROR_UNKNOWN : ZE_RESULT_SUCCESS;
    }
};
Mock mock;  // the Level Zero functions have no user pointer

#define MOCK_ENTER(name)                               \
    const std::lock_guard<std::mutex> hold(mock.lock); \
    if (const ze_result_t failure = mock.enter(#name); failure != ZE_RESULT_SUCCESS) return failure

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
    CHECK(mock.kernels.empty() && mock.modules.erase(as<Module>(h)) == 1);
    delete as<Module>(h);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_kernel_create(ze_module_handle_t h, const ze_kernel_desc_t* d, ze_kernel_handle_t* out) {
    MOCK_ENTER(zeKernelCreate);
    CHECK(mock.modules.count(as<Module>(h)) == 1);
    for (const KernelId& id : kKernels)
        if (id.name() == d->pKernelName) {
            *out = to<ze_kernel_handle_t>(*mock.kernels.insert(new Kernel{id, 0, {}}).first);
            return ZE_RESULT_SUCCESS;
        }
    return ZE_RESULT_ERROR_INVALID_KERNEL_NAME;
}
// Unlike the others it releases the object before it fails, so that a reported failure leaves nothing behind.
ze_result_t m_kernel_destroy(ze_kernel_handle_t h) {
    const std::lock_guard<std::mutex> hold(mock.lock);
    CHECK(mock.kernels.erase(as<Kernel>(h)) == 1);
    delete as<Kernel>(h);
    return mock.enter("zeKernelDestroy");
}
ze_result_t m_kernel_properties(ze_kernel_handle_t h, ze_kernel_properties_t* p) {
    MOCK_ENTER(zeKernelGetProperties);
    CHECK(p->stype == ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES && !p->pNext);
    const KernelId& id = as<Kernel>(h)->id;
    p->numKernelArgs = id.pointers() + id.scalars();
    p->localMemSize = id.qkv ? (68u * id.rc * id.wg) : (id.wg > 1 ? 64u * id.rc * id.nt * id.wg : 0u);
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
    if (i >= k.id.pointers() + k.id.scalars()) return ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX;
    if (size != (i < k.id.pointers() ? 8u : 4u)) return ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE;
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
// Runs a recorded launch with the host model. Everything it uses comes from the arguments.
void execute(const Recorded& r) {
    const auto in = [&](int i) { return static_cast<const float*>(r.pointers[i]); };
    const auto weight = [&](int i) { return static_cast<const uint8_t*>(r.pointers[i]); };
    const auto out = [&](int i) { return static_cast<float*>(const_cast<void*>(r.pointers[i])); };
    if (r.id.qkv) {
        const tb::host::QkvShape s{{r.scalars[0], r.scalars[1], r.scalars[2]}, r.scalars[3], r.scalars[4],
                                   std::bit_cast<float>(r.scalars[5])};
        const uint8_t* const w[3] = {weight(2), weight(3), weight(4)};
        float* const y[3] = {out(5), out(6), out(7)};
        tb::host::rms_norm_q8_planar_qkv_model(s, in(0), in(1), w, y);
        return;
    }
    // The kernel is not told geometry_rows; here it equals weight_rows.
    const tb::GemmShape s{r.id.shortlist ? tb::Contract::kShortlist : tb::Contract::kGeneralized,
                          r.scalars[0], r.scalars[1], r.scalars[2], r.scalars[3], r.scalars[3]};
    CHECK(tb::select(s.contract, s.geometry_rows, s.k) == (tb::Config{r.id.nt, r.id.wg}));
    tb::host::q8_planar_gemm_model(s, weight(0), in(1), out(2), in(3), r.scalars[4] != 0);
}
ze_result_t m_launch(ze_command_list_handle_t list, ze_kernel_handle_t h, const ze_group_count_t* groups,
                     ze_event_handle_t signal, uint32_t n, ze_event_handle_t* waits) {
    MOCK_ENTER(zeCommandListAppendLaunchKernel);
    const Kernel& k = *as<Kernel>(h);
    CHECK((n == 0) == (waits == nullptr));
    Recorded r{k.id, k.group, *groups, {}, {}, {}, as<Event>(signal), as<List>(list)};
    for (uint32_t i = 0; i < n; ++i) r.waits.push_back(as<Event>(waits[i]));
    for (uint32_t i = 0; i < k.id.pointers() + k.id.scalars(); ++i) {
        const auto arg = k.args.find(i);
        if (!CHECK(arg != k.args.end() && !arg->second.empty())) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        uint64_t v = 0;
        std::memcpy(&v, arg->second.data(), arg->second.size());
        if (i < k.id.pointers()) r.pointers.push_back(reinterpret_cast<const void*>(v));
        else r.scalars.push_back(static_cast<uint32_t>(v));
    }
    if (mock.execute) execute(r);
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
    for (const Allocation& a : mock.memory)
        if (a.context == as<Context>(c) && at >= a.base && at - a.base < a.bytes) return &a;
    return nullptr;
}
ze_result_t m_alloc_properties(ze_context_handle_t c, const void* p, ze_memory_allocation_properties_t* props,
                               ze_device_handle_t* device) {
    MOCK_ENTER(zeMemGetAllocProperties);
    CHECK(props->stype == ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES && !props->pNext && p);
    const Allocation* a = find_allocation(c, p);
    props->type = a ? a->type : ZE_MEMORY_TYPE_UNKNOWN;
    *device = a ? to<ze_device_handle_t>(a->device) : nullptr;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_address_range(ze_context_handle_t c, const void* p, void** base, size_t* bytes) {
    MOCK_ENTER(zeMemGetAddressRange);
    const Allocation* a = find_allocation(c, p);
    if (!a) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *base = reinterpret_cast<void*>(a->base);
    *bytes = a->bytes;
    return ZE_RESULT_SUCCESS;
}

constexpr arcane_tb_l0_ops_t kOpsTable = {
    sizeof(arcane_tb_l0_ops_t), m_module_create, m_module_destroy, m_kernel_create, m_kernel_destroy,
    m_kernel_properties, m_set_group_size, m_set_argument, m_queue_groups, m_list_context, m_list_device,
    m_list_ordinal, m_launch, m_event_pool, m_pool_context, m_alloc_properties, m_address_range};

// ---- synthetic .zebin --------------------------------------------------------------------------------
// Laid out like the Q8P ESIMD images emitted by icpx 2026.3.0 + ocloc 26.44.40734.11: single implicit
// private_base_stateless at offset 0 (8 B), explicit arguments from offset 8, explicit slm_size and barrier_count.

std::string kernel_info(const KernelId& id) {
    const uint32_t slm = id.qkv ? (68u * id.rc * id.wg) : (id.wg > 1 ? 64u * id.rc * id.nt * id.wg : 0u);
    std::string s = "  - name:            " + id.name() + "\n    execution_env:\n      barrier_count:   " +
                    std::to_string((id.qkv || id.wg > 1) ? 1u : 0u) + "\n      grf_count:       128\n"
                    "      has_dpas:        true\n      simd_size:       1\n      slm_size:        " +
                    std::to_string(slm) + "\n    payload_arguments:\n";
    uint32_t at = 8, index = 0;
    const auto entry = [&](const char* type, uint32_t offset, uint32_t size) {
        s += "      - arg_type:        " + std::string(type) + "\n        offset:          " + std::to_string(offset) +
             "\n        size:            " + std::to_string(size) + "\n";
    };
    for (uint32_t i = 0; i < id.pointers(); ++i, at += 8) {
        entry("arg_bypointer", at, 8);
        s += "        arg_index:       " + std::to_string(index++) +
             "\n        addrmode:        stateless\n        addrspace:       global\n        access_type:     readwrite\n";
    }
    for (uint32_t i = 0; i < id.scalars(); ++i, at += 4) {
        entry("arg_byvalue", at, 4);
        s += "        arg_index:       " + std::to_string(index++) + "\n        source_offset:   0\n";
    }
    entry("private_base_stateless", 0, 8);
    s += "    per_thread_payload_arguments:\n";
    entry("packed_local_ids", 0, 6);
    return s;
}
std::string ze_info(const std::vector<KernelId>& ids) {
    std::string s = "---\nversion:         '1.73'\nkernels:\n";
    for (const KernelId& id : ids) s += kernel_info(id);
    return s + "...\n";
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
    return CHECK(at != std::string::npos) ? s.replace(at, from.size(), with) : s;
}

// ---- world shared by the tests ----------------------------------------------------------------------------

Context ctx, other_ctx;
Device dev, other_dev;
const ze_context_handle_t ze_ctx = to<ze_context_handle_t>(&ctx);
const ze_device_handle_t ze_dev = to<ze_device_handle_t>(&dev);
Pool pool{&ctx}, foreign_pool{&other_ctx};
List compute_list{&ctx, &dev, 0};

// An allocation of exactly `bytes` bytes at a 64-byte aligned address that nobody may read or write. It allows sizes
// far beyond the memory of the host.
uintptr_t next_address = uintptr_t{1} << 40;
uintptr_t reserve(size_t bytes, ze_memory_type_t type = ZE_MEMORY_TYPE_DEVICE, Context* c = &ctx, Device* d = &dev) {
    const uintptr_t at = next_address;
    next_address += (bytes / 64 + 2) * 64;
    mock.memory.push_back({at, bytes, type, c, d});
    return at;
}

// Real memory at a 64-byte boundary, in an allocation of exactly that size.
template <class T>
struct Buffer {
    std::vector<T> storage;
    T* data;
    size_t size;
    explicit Buffer(size_t n) : storage(n + 64 / sizeof(T)), size(n) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(storage.data());
        data = storage.data() + (64 - p % 64) % 64 / sizeof(T);
        mock.memory.push_back({reinterpret_cast<uintptr_t>(data), n * sizeof(T), ZE_MEMORY_TYPE_DEVICE, &ctx, &dev});
    }
    ~Buffer() {
        const uintptr_t base = reinterpret_cast<uintptr_t>(data);
        std::erase_if(mock.memory, [base](const Allocation& a) { return a.base == base; });
    }
    Buffer(const Buffer&) = delete;
};

arcane_tb_q8p_module_t* make_module(const std::vector<KernelId>& ids = kKernels) {
    const std::vector<uint8_t> z = zebin(ze_info(ids));
    arcane_tb_q8p_module_t* m = nullptr;
    EXPECT(arcane_tb_q8p_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), z.size(), &m), ARCANE_TB_OK);
    return m;
}

Gemm shortlist(uint32_t n, uint32_t k, uint32_t m, uint32_t weight_rows, uint32_t flags = 0) {
    return {sizeof(Gemm), ARCANE_TB_Q8P_SHORTLIST, n, k, m, weight_rows, weight_rows, flags};
}
Gemm generalized(uint32_t n, uint32_t k, uint32_t m, uint32_t geometry_rows, uint32_t flags = 0) {
    return {sizeof(Gemm), ARCANE_TB_Q8P_GENERALIZED, n, k, m, n, geometry_rows, flags};
}
Qkv qkv(uint32_t n_q, uint32_t n_k, uint32_t n_v, uint32_t k, uint32_t m, float eps = 1e-6f) {
    return {sizeof(Qkv), n_q, n_k, n_v, k, m, eps, 0};
}

Status create(arcane_tb_q8p_module_t* m, const Gemm& d, arcane_tb_q8p_plan_t** p) {
    return arcane_tb_plan_create_q8_planar_gemm(m, &d, p);
}
Status create(arcane_tb_q8p_module_t* m, const Qkv& d, arcane_tb_q8p_plan_t** p) {
    return arcane_tb_plan_create_rms_norm_q8_planar_qkv(m, &d, p);
}
template <class Desc>
arcane_tb_q8p_plan_t* make_plan(arcane_tb_q8p_module_t* m, const Desc& d) {
    arcane_tb_q8p_plan_t* p = nullptr;
    EXPECT(create(m, d, &p), ARCANE_TB_OK);
    return p;
}

// One append. Operands are addresses in argument order; 0 is null.
struct Call {
    arcane_tb_q8p_plan_t* plan;
    bool qkv;
    std::vector<uintptr_t> p;
    List* list = &compute_list;
    Event* signal = nullptr;
    uint32_t num_waits = 0;
    ze_event_handle_t* waits = nullptr;

    Status run() const {
        const auto l = to<ze_command_list_handle_t>(list);
        const auto e = to<ze_event_handle_t>(signal);
        const auto f = [&](size_t i) { return reinterpret_cast<float*>(p[i]); };
        const auto w = [&](size_t i) { return reinterpret_cast<const uint8_t*>(p[i]); };
        if (!qkv) return arcane_tb_append_q8_planar_gemm(plan, l, w(0), f(1), f(2), f(3), e, num_waits, waits);
        return arcane_tb_append_rms_norm_q8_planar_qkv(plan, l, f(0), f(1), w(2), w(3), w(4), f(5), f(6), f(7), e,
                                                       num_waits, waits);
    }
};

// Extents in bytes, written down independently of the facade.
std::vector<size_t> extents(const Gemm& d) {
    return {size_t{d.weight_rows} * (d.k / 32) * 34, size_t{4} * d.m * d.k, size_t{4} * d.m * d.n,
            d.flags & ARCANE_TB_Q8P_BIAS ? size_t{4} * d.n : 0};
}
std::vector<size_t> extents(const Qkv& d) {
    const size_t w = d.k / 32 * 34, y = size_t{4} * d.m;
    return {y * d.k, size_t{4} * d.k, d.n_q * w, d.n_k * w, d.n_v * w, y * d.n_q, y * d.n_k, y * d.n_v};
}
bool is_output(bool qkv_op, size_t i) { return qkv_op ? i >= 5 : i == 2; }

bool holds_no_pointer() {
    for (const Kernel* k : mock.kernels)
        for (const auto& [i, value] : k->args)
            if (i < k->id.pointers() && !value.empty()) return false;
    return true;
}

// A refused call must not have touched the kernel object or the list.
void refuse_at(const Call& c, Status want, const std::string& what, int line) {
    const int set_args = mock.set_args;
    const size_t launches = mock.launches.size();
    expect_at(c.run(), want, (c.qkv ? "qkv: " : "gemm: ") + what, line);
    check_at(mock.set_args == set_args && mock.launches.size() == launches, what + ": call had a side effect", line);
}
#define REFUSE(call, want, what) refuse_at((call), (want), (what), __LINE__)
void accept_at(const Call& c, const std::string& what, int line) {
    const size_t launches = mock.launches.size();
    expect_at(c.run(), ARCANE_TB_OK, (c.qkv ? "qkv: " : "gemm: ") + what, line);
    if (!check_at(mock.launches.size() == launches + 1, what + ": not exactly one launch", line)) return;
    bool same = true;
    for (size_t i = 0; i < c.p.size(); ++i)
        same &= reinterpret_cast<uintptr_t>(mock.launches.back().pointers[i]) == c.p[i];
    check_at(same && holds_no_pointer(), what + ": wrong pointers, or one was kept", line);
}
#define ACCEPT(call, what) accept_at((call), (what), __LINE__)

// ---- shapes and the .zebin contract --------------------------------------------------------------------------

void test_selection() {
    struct Case { uint32_t rows, k, shortlist_wg, nt, wg; };  // shortlist_wg 0: k is no multiple of 256
    const Case cases[] = {
        {4096, 2048, 16, 1, 16}, {4096, 4096, 16, 1, 16}, {5120, 5120, 20, 1, 20}, {5120, 6144, 24, 1, 24},
        {2560, 2560, 20, 1, 20}, {1024, 256, 4, 1, 4},    {1024, 512, 8, 1, 8},    {1024, 768, 4, 1, 4},
        {1024, 1024, 16, 1, 16}, {1024, 640, 0, 1, 10},   {1024, 320, 0, 1, 5},    {1024, 64, 0, 1, 1},
        {1024, 192, 0, 1, 1},    {2816, 2112, 0, 2, 11},  {2816, 2816, 4, 2, 11},  {4096, 2816, 4, 2, 11},
        {2048, 2816, 4, 1, 11},  {2048, 2112, 0, 1, 11},  {65535, 5120, 20, 1, 20}, {65536, 5120, 8, 1, 8},
        {65536, 1280, 5, 1, 5},  {65536, 2816, 4, 1, 4},  {262144, 4096, 8, 1, 8}, {65536, 64, 0, 1, 4}};
    for (const Case& c : cases) {
        const std::string at = std::to_string(c.rows) + " x " + std::to_string(c.k);
        if (c.shortlist_wg)
            check_at(tb::shortlist_config(c.rows, c.k) == tb::Config{1, c.shortlist_wg}, "shortlist " + at, __LINE__);
        check_at(tb::generalized_config(c.rows, c.k) == tb::Config{c.nt, c.wg}, "generalized " + at, __LINE__);
    }
    // Whatever the shape rules allow selects a variant that exists.
    std::set<std::string> known, used;
    for (const KernelId& id : kKernels) known.insert(id.name());
    CHECK(known.size() == 48);
    for (const uint32_t rows : {16u, 2816u, 4096u, 65535u, 65536u, 1u << 24})
        for (uint32_t k = 64; k <= 64 * 480; k += 64) {
            const tb::Config s = tb::shortlist_config(rows, k), g = tb::generalized_config(rows, k);
            if (k % 256 == 0) used.insert(KernelId{false, true, 4, s.n_tiles, s.wg_k}.name());
            used.insert(KernelId{false, false, 4, g.n_tiles, g.wg_k}.name());
        }
    CHECK(std::includes(known.begin(), known.end(), used.begin(), used.end()));
}

Status check_text(const std::string& text, uint32_t* mask = nullptr) {
    const std::vector<uint8_t> z = zebin(text);
    return arcane_tb_q8p_zebin_check(z.data(), z.size(), mask);
}

void test_zebin_check() {
    const KernelId s{false, true, 4, 1, 16}, g{false, false, 8, 2, 11}, q{true, true, 8, 1, 20};
    uint32_t mask = 99;
    EXPECT(check_text(ze_info(kKernels), &mask), ARCANE_TB_OK);
    CHECK(mask == (ARCANE_TB_KERNEL_Q8_PLANAR_GEMM | ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV));
    for (const KernelId& id : {s, g}) {
        EXPECT(check_text(ze_info({id}), &mask), ARCANE_TB_OK);
        CHECK(mask == ARCANE_TB_KERNEL_Q8_PLANAR_GEMM);
    }
    EXPECT(check_text(ze_info({q}), &mask), ARCANE_TB_OK);
    CHECK(mask == ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV);
    EXPECT(check_text(ze_info({}), &mask), ARCANE_TB_ERR_KERNEL_MISSING);
    CHECK(mask == 0);
    EXPECT(arcane_tb_q8p_zebin_check(nullptr, 10, &mask), ARCANE_TB_ERR_INVALID_ARG);
    const std::vector<uint8_t> good = zebin(ze_info({s}));
    EXPECT(arcane_tb_q8p_zebin_check(good.data(), 0, nullptr), ARCANE_TB_ERR_INVALID_ARG);

    // Every truncation and every damaged header byte is refused or still a valid image, never a bad read.
    for (size_t n = 1; n < good.size(); n += n < 100 ? 1 : 97) {
        const std::vector<uint8_t> cut(good.begin(), good.begin() + static_cast<long>(n));  // own allocation, for ASan
        EXPECT(arcane_tb_q8p_zebin_check(cut.data(), cut.size(), nullptr), ARCANE_TB_ERR_ABI_MISMATCH);
    }
    const size_t table = good.size() - 3 * 64;
    for (size_t i = 0; i < 64 + 3 * 64; ++i)
        for (const uint8_t v : {0x00, 0x7f, 0xff}) {
            std::vector<uint8_t> bad = good;
            bad[i < 64 ? i : table + i - 64] = v;
            arcane_tb_q8p_zebin_check(bad.data(), bad.size(), nullptr);
        }

    // A kernel of v0, SIMT or not, and any arcane_tb kernel nobody reviewed.
    for (const char* name : {"rms_norm_row", "vec_scale_add", "q8_planar_gemm_shortlist_rc4_nt1_wg11"})
        EXPECT(check_text(replaced(ze_info({s, q}), s.name(), std::string("__sycl_kernel_arcane_tb_") + name), &mask),
               ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(mask == 0);
    EXPECT(check_text(ze_info({s, s})), ARCANE_TB_ERR_ABI_MISMATCH);  // listed twice

    for (const KernelId& id : {s, g, q}) {
        const auto edit = [&](const std::string& from, const std::string& with, Status want) {
            expect_at(check_text(replaced(ze_info({id}), from, with)), want, id.name() + ": '" + with + "'", __LINE__);
        };
        const auto spoil = [&](const std::string& from, const std::string& with) {
            edit(from, with, ARCANE_TB_ERR_ABI_MISMATCH);
        };
        const std::string grf = "      grf_count:       128\n", args = "    payload_arguments:\n";
        for (const char* field : {"spill_size", "spill_mem_size", "private_size", "scratch_mem_size"}) {
            spoil(grf, grf + "      " + field + ": 64\n");
            edit(grf, grf + "      " + field + ": 0\n", ARCANE_TB_OK);
        }
        spoil(args, "    per_thread_memory_buffers:\n      - type: scratch\n        size: 64\n" + args);
        spoil(grf, "      grf_count:       256\n");
        spoil(grf, "");
        spoil(grf, grf + "      has_stack_calls: true\n");
        spoil("simd_size:       1", "simd_size:       16");
        spoil(grf, grf + "      required_sub_group_size: 16\n");
        const std::string wg = std::to_string(id.wg);
        edit(grf, grf + "      required_work_group_size: [ " + wg + ", 1, 1 ]\n", ARCANE_TB_OK);
        spoil(grf, grf + "      required_work_group_size: [ 1, " + wg + ", 1 ]\n");
        spoil(grf, grf + "      required_work_group_size: [ 32, 1, 1 ]\n");
        // SLM and barrier minimums.
        const uint32_t slm = id.qkv ? (68u * id.rc * id.wg) : (id.wg > 1 ? 64u * id.rc * id.nt * id.wg : 0u);
        if (slm > 0) {
            spoil("      slm_size:        " + std::to_string(slm) + "\n", "");
            spoil("      slm_size:        " + std::to_string(slm) + "\n",
                  "      slm_size:        " + std::to_string(slm - 1) + "\n");
        }
        if (id.qkv || id.wg > 1) {
            spoil("      barrier_count:   1\n", "");
            spoil("      barrier_count:   1\n", "      barrier_count:   0\n");
        }
        // Payload: kind, size, index and offset of each argument, implicit ones included, and nothing more.
        spoil("arg_index:       1\n", "arg_index:       0\n");
        spoil("arg_index:       1\n", "arg_index:       40\n");
        spoil("offset:          16\n", "offset:          20\n");
        spoil("arg_bypointer", "arg_byvalue");
        spoil("addrmode:        stateless", "addrmode:        bindless");
        spoil("source_offset:   0", "source_offset:   4");
        spoil("offset:          0\n        size:            8\n", "offset:          4\n        size:            8\n");
        spoil("private_base_stateless", "global_size");
        spoil("      - arg_type:        private_base_stateless\n        offset:          0\n        size:            8\n",
              "      - arg_type:        local_size\n        offset:          0\n        size:            12\n"
              "      - arg_type:        private_base_stateless\n        offset:          16\n        size:            8\n");
        const uint32_t end = 8 + 8 * id.pointers() + 4 * id.scalars();
        const std::string last = "offset:          " + std::to_string(end - 4) + "\n";
        spoil(last, "offset:          " + std::to_string(end) + "\n");
        spoil("      - arg_type:        private_base_stateless\n",
              "      - arg_type:        arg_byvalue\n        offset:          " + std::to_string(end) +
                  "\n        size:            4\n        arg_index:       " +
                  std::to_string(id.pointers() + id.scalars()) + "\n      - arg_type:        private_base_stateless\n");
        spoil("packed_local_ids", "local_id");
        spoil("...\n", "");
    }
}

// The .ze_info of one kernel, built from a contract and a fingerprint. Only for the tests of the layers: the fixtures
// above stay written out by hand.
std::string encoded(const abi::LogicalKernelSpec& spec, const abi::CompilerZebinFingerprint& fp) {
    const std::string group = "[ " + std::to_string(spec.group_size) + ", 1, 1 ]\n";
    std::string s = "  - name:            " + std::string(fp.symbol_prefix) + std::string(spec.name) +
                    "\n    execution_env:\n      barrier_count:   " + (spec.needs_barrier ? "1" : "0") +
                    "\n      grf_count:       128\n      simd_size:       " + std::to_string(spec.simd_size) +
                    "\n      slm_size:        " + std::to_string(spec.min_slm_bytes) + "\n";
    if (fp.require_wg_size_in_zeinfo) s += "      required_work_group_size: " + group;
    s += "    payload_arguments:\n";
    const auto entry = [&](std::string_view type, uint32_t offset, uint32_t size) {
        s += "      - arg_type:        " + std::string(type) + "\n        offset:          " + std::to_string(offset) +
             "\n        size:            " + std::to_string(size) + "\n";
    };
    uint32_t at = static_cast<uint32_t>(fp.explicit_arg_base_offset);
    for (uint32_t i = 0; i < spec.pointers + spec.scalars; ++i) {
        const bool pointer = i < spec.pointers;
        entry(pointer ? "arg_bypointer" : "arg_byvalue", at, pointer ? 8 : 4);
        s += "        arg_index:       " + std::to_string(i) + "\n";
        if (pointer) s += "        addrmode:        stateless\n        addrspace:       global\n        access_type:     readwrite\n";
        at += pointer ? 8 : 4;
    }
    for (const abi::ImplicitArg& a : fp.implicit_args)
        entry(a.type, static_cast<uint32_t>(a.offset), static_cast<uint32_t>(a.size));
    s += "    per_thread_payload_arguments:\n";
    if (fp.local_ids == abi::LocalIds::kPacked) entry("packed_local_ids", 0, 6);
    else entry("local_id", 0, 6 * spec.simd_size);
    return s;
}
std::string document(const std::string& kernels) { return "---\nversion:         '1.73'\nkernels:\n" + kernels + "...\n"; }

// One operation, several compilers: the logical contract and the encoding are judged separately.
void test_contract_layers() {
    using Fingerprints = std::vector<const abi::CompilerZebinFingerprint*>;
    CHECK(std::size(abi::kKnownFingerprints) == 4);
    std::set<std::string_view> profiles;
    for (const auto* const fp : abi::kKnownFingerprints) profiles.insert(fp->profile_name);
    CHECK(profiles == (std::set<std::string_view>{"icpx-2026-simt", "icpx-2026-esimd-functor", "icpx-2026-esimd-free-fn",
                                                  "opencl-c-30"}));
    CHECK(abi::kIcpx2026Simt.symbol_prefix == "__sycl_kernel_" && abi::kOpenClC30.symbol_prefix.empty());
    CHECK(abi::kIcpx2026EsimdFreeFn.required_grf_count == 128 && abi::kIcpx2026Simt.required_grf_count == 0);

    abi::LogicalKernelSpec simt, esimd;
    simt.name = "arcane_tb_layer_a";
    simt.op_mask = 1, simt.pointers = 2, simt.scalars = 1, simt.group_size = 32, simt.simd_size = 16;
    simt.min_slm_bytes = 64, simt.needs_barrier = true;
    esimd = simt;
    esimd.name = "arcane_tb_layer_b";
    esimd.op_mask = 2, esimd.simd_size = 1;

    const auto status = [](const std::string& kernels, std::span<const abi::KernelContract> contracts,
                           abi::ZebinMatch* out = nullptr) {
        const std::string text = document(kernels);
        return abi::guarded([&] {
            const abi::ZebinMatch m = abi::check_ze_info(text, contracts);
            if (out) *out = m;
        });
    };
    // Every encoding is accepted by its own fingerprint, by a list that holds it, and by no other fingerprint.
    for (const abi::LogicalKernelSpec& spec : {simt, esimd})
        for (const auto* const written : abi::kKnownFingerprints) {
            const std::string text = encoded(spec, *written);
            for (const auto* const allowed : abi::kKnownFingerprints) {
                const Fingerprints one{allowed};
                const abi::KernelContract contract[] = {{spec, one}};
                check_at(status(text, contract) == (written == allowed ? ARCANE_TB_OK : ARCANE_TB_ERR_ABI_MISMATCH),
                         std::string(written->profile_name) + " read as " + std::string(allowed->profile_name), __LINE__);
            }
            const abi::KernelContract contract[] = {{spec, abi::kKnownFingerprints}};
            abi::ZebinMatch match;
            EXPECT(status(text, contract, &match), ARCANE_TB_OK);
            CHECK(match.found == 1 && match.fingerprint == written);
            const Fingerprints none;
            const abi::KernelContract closed[] = {{spec, none}};
            EXPECT(status(text, closed), ARCANE_TB_ERR_ABI_MISMATCH);  // ours by name, but no encoding is reviewed

            // What breaks the operation is refused whichever compiler wrote it, by layer 2 alone.
            const auto logical = [&](const std::string& kernel) {
                const std::string whole = document(kernel);
                return abi::guarded([&] { abi::check_logical(abi::parse_ze_info(whole).at(0), spec); });
            };
            EXPECT(logical(text), ARCANE_TB_OK);
            const std::string grf = "      grf_count:       128\n", args = "    payload_arguments:\n";
            const std::string simd = "simd_size:       " + std::to_string(spec.simd_size) + "\n";
            for (const std::string& bad :
                 {replaced(text, simd, "simd_size:       8\n"), replaced(text, "slm_size:        64", "slm_size:        63"),
                  replaced(text, "barrier_count:   1", "barrier_count:   0"), replaced(text, grf, grf + "      spill_size: 64\n"),
                  replaced(text, grf, grf + "      private_size: 1\n"), replaced(text, grf, grf + "      scratch_mem_size: 64\n"),
                  replaced(text, args, "    per_thread_memory_buffers:\n      - type: scratch\n        size: 64\n" + args),
                  replaced(text, args, "    user_attributes:\n      reqd_work_group_size: [ 16, 1, 1 ]\n" + args)}) {
                EXPECT(logical(bad), ARCANE_TB_ERR_ABI_MISMATCH);
                EXPECT(status(bad, contract), ARCANE_TB_ERR_ABI_MISMATCH);
            }
            // What only breaks the encoding passes layer 2 and is refused by layer 3.
            const std::string last = "offset:          " + std::to_string(written->explicit_arg_base_offset + 16) + "\n";
            for (const std::string& bad :
                 {replaced(text, last, "offset:          100\n"), replaced(text, grf, ""),
                  replaced(text, grf, "      grf_count:       0\n"), replaced(text, grf, grf + "      has_stack_calls: true\n"),
                  replaced(text, args, "    binding_table_indices:\n      - bti_value: 0\n" + args)}) {
                EXPECT(logical(bad), ARCANE_TB_OK);
                EXPECT(status(bad, contract), ARCANE_TB_ERR_ABI_MISMATCH);
            }
            const std::string grf256 = replaced(text, grf, "      grf_count:       256\n");
            EXPECT(logical(grf256), ARCANE_TB_OK);
            EXPECT(status(grf256, contract), written->required_grf_count ? ARCANE_TB_ERR_ABI_MISMATCH : ARCANE_TB_OK);
        }

    // One image, one fingerprint, even where both operations allow both.
    const abi::KernelContract both[] = {{simt, abi::kKnownFingerprints}, {esimd, abi::kKnownFingerprints}};
    for (const auto* const a : abi::kKnownFingerprints)
        for (const auto* const b : abi::kKnownFingerprints)
            check_at(status(encoded(simt, *a) + encoded(esimd, *b), both) ==
                         (a == b ? ARCANE_TB_OK : ARCANE_TB_ERR_ABI_MISMATCH),
                     std::string(a->profile_name) + " with " + std::string(b->profile_name), __LINE__);
}

// The shipped contracts allow the free-function encoding only.
void test_shipped_fingerprint() {
    abi::LogicalKernelSpec spec;
    spec.name = "arcane_tb_q8_planar_gemm_shortlist_rc4_nt1_wg16";
    spec.pointers = 4, spec.scalars = 5, spec.group_size = 16, spec.simd_size = 1;
    spec.min_slm_bytes = 64 * 4 * 16, spec.needs_barrier = true;
    for (const auto* const fp : abi::kKnownFingerprints)
        check_at(check_text(document(encoded(spec, *fp))) ==
                     (fp == &abi::kIcpx2026EsimdFreeFn ? ARCANE_TB_OK : ARCANE_TB_ERR_ABI_MISMATCH),
                 std::string(fp->profile_name), __LINE__);
}

void test_status_strings() {
    const std::pair<Status, const char*> texts[] = {
        {ARCANE_TB_OK, "ok"},
        {ARCANE_TB_ERR_INVALID_ARG, "invalid argument"},
        {ARCANE_TB_ERR_ALIGNMENT, "buffer is not 64-byte aligned"},
        {ARCANE_TB_ERR_OVERLAP, "output overlaps another operand"},
        {ARCANE_TB_ERR_AFFINITY, "object belongs to another context, device or queue kind"},
        {ARCANE_TB_ERR_SHAPE, "unsupported shape or buffer too small"},
        {ARCANE_TB_ERR_KERNEL_MISSING, "kernel is not in the module"},
        {ARCANE_TB_ERR_ABI_MISMATCH, "module does not match the kernel contract"},
        {ARCANE_TB_ERR_L0_RUNTIME, "Level Zero call failed"},
        {ARCANE_TB_ERR_OUT_OF_MEMORY, "out of memory"}};
    CHECK(std::size(texts) == ARCANE_TB_ERR_OUT_OF_MEMORY + 1);
    for (const auto& [status, text] : texts) CHECK(!std::strcmp(arcane_tb_q8p_status_string(status), text));
    for (const Status s : {-1, 10, INT32_MIN, INT32_MAX})
        CHECK(!std::strcmp(arcane_tb_q8p_status_string(s), "unknown status"));
}

// ---- modules and plans ------------------------------------------------------------------------------------------

const std::pair<ze_result_t, Status> kMapped[] = {
    {ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY, ARCANE_TB_ERR_OUT_OF_MEMORY},
    {ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, ARCANE_TB_ERR_OUT_OF_MEMORY},
    {ZE_RESULT_ERROR_INVALID_NATIVE_BINARY, ARCANE_TB_ERR_ABI_MISMATCH},
    {ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED, ARCANE_TB_ERR_ABI_MISMATCH},
    {ZE_RESULT_ERROR_MODULE_BUILD_FAILURE, ARCANE_TB_ERR_ABI_MISMATCH},
    {ZE_RESULT_ERROR_MODULE_LINK_FAILURE, ARCANE_TB_ERR_ABI_MISMATCH},
    {ZE_RESULT_ERROR_INVALID_KERNEL_NAME, ARCANE_TB_ERR_KERNEL_MISSING},
    {ZE_RESULT_ERROR_UNKNOWN, ARCANE_TB_ERR_L0_RUNTIME},
    {ZE_RESULT_ERROR_DEVICE_LOST, ARCANE_TB_ERR_L0_RUNTIME}};

void test_module() {
    const std::vector<uint8_t> z = zebin(ze_info({{false, true, 4, 1, 16}, {true, true, 4, 1, 16}}));
    arcane_tb_q8p_module_t* const junk = reinterpret_cast<arcane_tb_q8p_module_t*>(&ctx);
    arcane_tb_q8p_module_t* m = junk;
    const auto make = [&](const arcane_tb_l0_ops_t* ops) {
        m = junk;
        return arcane_tb_q8p_module_create(ops, ze_ctx, ze_dev, z.data(), z.size(), &m);
    };
    EXPECT(arcane_tb_q8p_module_create(&kOpsTable, ze_ctx, ze_dev, z.data(), z.size(), nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_module_create(&kOpsTable, nullptr, ze_dev, z.data(), z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    CHECK(m == nullptr);
    EXPECT(arcane_tb_q8p_module_create(&kOpsTable, ze_ctx, nullptr, z.data(), z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_module_create(&kOpsTable, ze_ctx, ze_dev, nullptr, z.size(), &m), ARCANE_TB_ERR_INVALID_ARG);
    arcane_tb_l0_ops_t ops = kOpsTable;
    ops.struct_size -= sizeof(void*);
    EXPECT(make(&ops), ARCANE_TB_ERR_ABI_MISMATCH);
    for (size_t at = sizeof(size_t); at < sizeof ops; at += sizeof(void*)) {  // every entry is required
        ops = kOpsTable;
        std::memset(reinterpret_cast<char*>(&ops) + at, 0, sizeof(void*));
        EXPECT(make(&ops), ARCANE_TB_ERR_INVALID_ARG);
    }
    CHECK(m == nullptr && mock.calls.empty());  // nothing above reached Level Zero

    // Group C: a failure at every setup call, for the first and for the second kernel.
    for (const char* name : {"zeDeviceGetCommandQueueGroupProperties", "zeModuleCreate", "zeKernelCreate",
                             "zeKernelGetProperties", "zeKernelSetGroupSize"})
        for (const int nth : {1, 2})
            for (const auto& [from, want] : kMapped) {
                if (nth == 2 && !std::strcmp(name, "zeModuleCreate")) continue;
                mock.fail(name, {nth}, from);
                expect_at(make(&kOpsTable), want, std::string(name) + " fails in setup", __LINE__);
                CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
            }
    mock.fail("zeKernelDestroy", {1}, ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY);  // not mapped
    EXPECT(make(&kOpsTable), ARCANE_TB_ERR_L0_RUNTIME);
    CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
    mock.heal();

    const std::function<void(ze_kernel_properties_t&)> edits[] = {
        [](auto& p) { ++p.numKernelArgs; },         [](auto& p) { p.spillMemSize = 64; },
        [](auto& p) { p.privateMemSize = 64; },     [](auto& p) { p.requiredGroupSizeX = 8; },
        [](auto& p) { p.requiredGroupSizeY = 2; },  [](auto& p) { p.requiredGroupSizeZ = 2; }};
    for (const auto& edit : edits) {
        mock.edit_properties = edit;
        EXPECT(make(&kOpsTable), ARCANE_TB_ERR_ABI_MISMATCH);
        CHECK(m == nullptr && mock.modules.empty() && mock.kernels.empty());
    }
    mock.edit_properties = [](auto& p) { p.requiredGroupSizeX = 16, p.requiredGroupSizeY = p.requiredGroupSizeZ = 1; };
    EXPECT(make(&kOpsTable), ARCANE_TB_OK);
    mock.edit_properties = nullptr;

    uint32_t mask = 0;
    EXPECT(arcane_tb_q8p_module_kernels(m, &mask), ARCANE_TB_OK);
    CHECK(mask == (ARCANE_TB_KERNEL_Q8_PLANAR_GEMM | ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV) && mock.kernels.empty());
    EXPECT(arcane_tb_q8p_module_kernels(m, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_module_kernels(nullptr, &mask), ARCANE_TB_ERR_INVALID_ARG);
    arcane_tb_q8p_plan_t* const p = make_plan(m, shortlist(16, 1024, 1, 16));
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_ERR_INVALID_ARG);  // a plan still uses it
    // Objects that are not of this library, here the start of a v0 module, and a plan taken for a module.
    size_t v0[32] = {sizeof(arcane_tb_l0_ops_t)};
    EXPECT(arcane_tb_q8p_module_destroy(reinterpret_cast<arcane_tb_q8p_module_t*>(v0)), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_plan_destroy(reinterpret_cast<arcane_tb_q8p_plan_t*>(v0)), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_module_kernels(reinterpret_cast<arcane_tb_q8p_module_t*>(p), &mask), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_q8p_plan_destroy(p), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(nullptr), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_plan_destroy(nullptr), ARCANE_TB_OK);
    CHECK(mock.modules.empty() && mock.kernels.empty());
}

void test_plans() {
    arcane_tb_q8p_module_t* const m = make_module();
    arcane_tb_q8p_plan_t* p = nullptr;
    const auto refuse = [&](const auto& d, Status want, const std::string& what) {
        p = reinterpret_cast<arcane_tb_q8p_plan_t*>(&ctx);
        const int created = mock.calls["zeKernelCreate"];
        expect_at(create(m, d, &p), want, what, __LINE__);
        check_at(p == nullptr && mock.calls["zeKernelCreate"] == created, what + ": side effect", __LINE__);
    };
    const auto accept = [&](const auto& d, const std::string& what) {
        expect_at(create(m, d, &p), ARCANE_TB_OK, what, __LINE__);
        size_t bytes = 1;
        EXPECT(arcane_tb_q8p_plan_workspace_bytes(p, &bytes), ARCANE_TB_OK);
        CHECK(bytes == 0 && holds_no_pointer());
        EXPECT(arcane_tb_q8p_plan_destroy(p), ARCANE_TB_OK);
    };
    constexpr uint32_t kMax = INT32_MAX;
    const Gemm s = shortlist(32, 1024, 2, 64), g = generalized(33, 320, 2, 64);
    const auto edited = [](auto d, auto&& edit) { edit(d); return d; };

    accept(s, "shortlist");
    accept(g, "generalized");
    accept(shortlist(16, 256, 1, 16), "smallest shortlist");
    accept(shortlist(17, 256, 1, 17), "odd n with m = 1");
    accept(shortlist(1u << 24, 1u << 22, 8, kMax), "largest shortlist");
    accept(generalized(16, 64, 1, 16), "smallest generalized");
    accept(generalized(1u << 24, 1u << 22, 8, kMax), "largest generalized");
    accept(edited(s, [](Gemm& d) { d.struct_size += 8; }), "longer descriptor");
    accept(edited(s, [](Gemm& d) { d.flags = 3; }), "both flags");

    for (const Gemm& d : {s, g}) {
        for (const uint32_t contract : {0u, 3u, UINT32_MAX})
            refuse(edited(d, [&](Gemm& e) { e.contract = contract; }), ARCANE_TB_ERR_INVALID_ARG, "unknown contract");
        for (const uint32_t flags : {4u, 7u, 0x80000000u})
            refuse(edited(d, [&](Gemm& e) { e.flags = flags; }), ARCANE_TB_ERR_INVALID_ARG, "unknown flag");
        for (const size_t size : {size_t{0}, sizeof(Gemm) - 4, sizeof(Gemm) - 1})
            refuse(edited(d, [&](Gemm& e) { e.struct_size = size; }), ARCANE_TB_ERR_ABI_MISMATCH, "short descriptor");
        for (const uint32_t bad : {0u, 9u, 0x80000001u, 0xffffffffu})
            refuse(edited(d, [&](Gemm& e) { e.m = bad; }), ARCANE_TB_ERR_SHAPE, "m " + std::to_string(bad));
        // The large values are valid again once truncated or read as negative numbers.
        for (const uint32_t bad : {0u, 32u, 96u, (1u << 22) + 256u, 0x80000400u, 0xffffff00u})
            refuse(edited(d, [&](Gemm& e) { e.k = bad; }), ARCANE_TB_ERR_SHAPE, "k " + std::to_string(bad));
        for (const uint32_t bad : {0u, 15u, (1u << 24) + 1u, (1u << 24) + 16u, 0x80000020u, 0xfffffff0u})
            refuse(edited(d, [&](Gemm& e) {
                       e.n = bad;
                       e.weight_rows = e.contract == ARCANE_TB_Q8P_SHORTLIST ? kMax : bad;
                       e.geometry_rows = kMax;
                   }), ARCANE_TB_ERR_SHAPE, "n " + std::to_string(bad));
        refuse(edited(d, [&](Gemm& e) { e.geometry_rows = kMax + 1u; }), ARCANE_TB_ERR_SHAPE, "geometry_rows > INT32_MAX");
        refuse(edited(d, [&](Gemm& e) { e.weight_rows = kMax + 1u; }), ARCANE_TB_ERR_SHAPE, "weight_rows > INT32_MAX");
        refuse(edited(d, [&](Gemm& e) { e.weight_rows = e.geometry_rows = kMax + 1u; }), ARCANE_TB_ERR_SHAPE,
               "both > INT32_MAX");
    }
    // Swapped contracts: each descriptor is valid under its own name only.
    refuse(edited(s, [](Gemm& d) { d.contract = ARCANE_TB_Q8P_GENERALIZED; }), ARCANE_TB_ERR_SHAPE, "shortlist as generalized");
    refuse(edited(generalized(32, 1024, 2, 64), [](Gemm& d) { d.contract = ARCANE_TB_Q8P_SHORTLIST; }), ARCANE_TB_ERR_SHAPE,
           "generalized as shortlist");
    refuse(shortlist(32, 320, 1, 64), ARCANE_TB_ERR_SHAPE, "shortlist with k % 256 != 0");
    refuse(shortlist(33, 1024, 2, 64), ARCANE_TB_ERR_SHAPE, "shortlist with n % 4 != 0 and m > 1");
    refuse(shortlist(32, 1024, 1, 31), ARCANE_TB_ERR_SHAPE, "weight_rows < n");
    refuse(generalized(32, 1024, 1, 31), ARCANE_TB_ERR_SHAPE, "geometry_rows < n");

    const Qkv q = qkv(64, 32, 16, 1024, 4);
    accept(q, "qkv");
    accept(qkv(1u << 24, 1u << 16, 1u << 16, 1u << 22, 8), "large qkv");
    accept(qkv(65535, 16, 17, 256, 1), "qkv with odd n");
    accept(edited(q, [](Qkv& d) { d.eps = std::numeric_limits<float>::min(); }), "smallest eps");
    refuse(edited(q, [](Qkv& d) { d.flags = 1; }), ARCANE_TB_ERR_INVALID_ARG, "unknown flag");
    refuse(edited(q, [](Qkv& d) { d.struct_size = sizeof(Qkv) - 1; }), ARCANE_TB_ERR_ABI_MISMATCH, "short descriptor");
    using limits = std::numeric_limits<float>;
    for (const float eps : {0.0f, -0.0f, -1e-6f, limits::denorm_min(), limits::infinity(), limits::quiet_NaN()})
        refuse(edited(q, [&](Qkv& d) { d.eps = eps; }), ARCANE_TB_ERR_INVALID_ARG, "eps " + std::to_string(eps));
    for (uint32_t Qkv::*n : {&Qkv::n_q, &Qkv::n_k, &Qkv::n_v}) {
        for (const uint32_t bad : {0u, 15u, 18u, (1u << 24) + 4u, 0x80000010u})
            refuse(edited(q, [&](Qkv& d) { d.*n = bad; }), ARCANE_TB_ERR_SHAPE, "qkv n " + std::to_string(bad));
        // 1024 columns: 16 threads below 65536 rows, 8 from there on.
        refuse(edited(q, [&](Qkv& d) { d.*n = 65536; }), ARCANE_TB_ERR_SHAPE, "different work-group sizes");
    }
    for (const uint32_t bad : {0u, 64u, 320u, (1u << 22) + 256u})
        refuse(edited(q, [&](Qkv& d) { d.k = bad; }), ARCANE_TB_ERR_SHAPE, "qkv k " + std::to_string(bad));
    for (const uint32_t bad : {0u, 9u}) refuse(edited(q, [&](Qkv& d) { d.m = bad; }), ARCANE_TB_ERR_SHAPE, "qkv m");

    EXPECT(arcane_tb_plan_create_q8_planar_gemm(m, &s, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_q8_planar_gemm(m, nullptr, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_q8_planar_gemm(nullptr, &s, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_rms_norm_q8_planar_qkv(m, &q, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_rms_norm_q8_planar_qkv(m, nullptr, &p), ARCANE_TB_ERR_INVALID_ARG);
    EXPECT(arcane_tb_plan_create_rms_norm_q8_planar_qkv(nullptr, &q, &p), ARCANE_TB_ERR_INVALID_ARG);

    // Group C: a failure at every call of plan creation leaves no plan and a usable module.
    for (const char* name : {"zeKernelCreate", "zeKernelGetProperties", "zeKernelSetGroupSize", "zeKernelSetArgumentValue"})
        for (const auto& [from, want] : kMapped) {
            mock.fail(name, {1}, from);
            expect_at(create(m, s, &p), want, std::string(name) + " fails in plan creation", __LINE__);
            CHECK(p == nullptr && mock.kernels.empty());
        }
    mock.fail("zeKernelSetArgumentValue", {6});  // the last scalar
    EXPECT(create(m, q, &p), ARCANE_TB_ERR_L0_RUNTIME);
    CHECK(p == nullptr && mock.kernels.empty());
    mock.heal();
    accept(s, "module after failures");
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);

    // The operation is there, the variant is not: other contract, row tile, work-group size or operation.
    arcane_tb_q8p_module_t* const one = make_module({{false, true, 4, 1, 16}});
    EXPECT(create(one, shortlist(32, 1024, 5, 64), &p), ARCANE_TB_ERR_KERNEL_MISSING);
    EXPECT(create(one, shortlist(32, 512, 4, 64), &p), ARCANE_TB_ERR_KERNEL_MISSING);
    EXPECT(create(one, generalized(32, 1024, 4, 64), &p), ARCANE_TB_ERR_KERNEL_MISSING);
    EXPECT(create(one, q, &p), ARCANE_TB_ERR_KERNEL_MISSING);
    CHECK(p == nullptr);
    EXPECT(arcane_tb_q8p_plan_destroy(make_plan(one, shortlist(32, 1024, 4, 64))), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(one), ARCANE_TB_OK);
}

// ---- append: groups A and B -----------------------------------------------------------------------------------------

// Extents that are no multiple of 64 bytes appear in the first two shapes, so there an allocation ends inside a line.
template <class Desc>
void guards(arcane_tb_q8p_module_t* m, const Desc& desc, arcane_tb_q8p_plan_t* other_op) {
    constexpr bool kQkv = std::is_same_v<Desc, Qkv>;
    const std::vector<size_t> size = extents(desc);
    Event done{&pool};
    Call good{make_plan(m, desc), kQkv, {}, &compute_list, &done};
    for (const size_t n : size) good.p.push_back(n ? reserve(n) : 0);
    const auto with = [&](auto&& edit) { Call c = good; edit(c); return c; };
    const auto operand = [&](size_t i, uintptr_t p) { return with([&](Call& c) { c.p[i] = p; }); };
    const auto name = [](const char* what, size_t i) { return what + std::string(", operand ") + std::to_string(i); };

    ACCEPT(good, "every buffer has exactly its size");
    REFUSE(with([](Call& c) { c.plan = nullptr; }), ARCANE_TB_ERR_INVALID_ARG, "null plan");
    REFUSE(with([](Call& c) { c.list = nullptr; }), ARCANE_TB_ERR_INVALID_ARG, "null list");
    REFUSE(with([&](Call& c) { c.plan = other_op; }), ARCANE_TB_ERR_INVALID_ARG, "plan of the other operation");

    for (size_t i = 0; i < size.size(); ++i) {
        if (size[i] == 0) {  // no flag, so any bias is refused, before any other property of it is looked at
            REFUSE(operand(i, reserve(1 << 20)), ARCANE_TB_ERR_INVALID_ARG, "bias without its flag");
            REFUSE(operand(i, good.p[1]), ARCANE_TB_ERR_INVALID_ARG, "x as a bias without its flag");
            REFUSE(operand(i, 1), ARCANE_TB_ERR_INVALID_ARG, "misaligned bias without its flag");
            continue;
        }
        REFUSE(operand(i, 0), ARCANE_TB_ERR_INVALID_ARG, name("null", i));
        for (const uintptr_t off : {1u, 4u, 16u, 32u, 63u})
            REFUSE(operand(i, reserve(size[i] + 64) + off), ARCANE_TB_ERR_ALIGNMENT, name("misaligned", i));
        REFUSE(operand(i, reserve(size[i], ZE_MEMORY_TYPE_DEVICE, &other_ctx)), ARCANE_TB_ERR_AFFINITY, name("other context", i));
        REFUSE(operand(i, reserve(size[i], ZE_MEMORY_TYPE_DEVICE, &ctx, &other_dev)), ARCANE_TB_ERR_AFFINITY, name("other card", i));
        REFUSE(operand(i, reserve(size[i], ZE_MEMORY_TYPE_SHARED, &ctx, nullptr)), ARCANE_TB_ERR_AFFINITY, name("no owner", i));
        REFUSE(operand(i, reserve(size[i], ZE_MEMORY_TYPE_UNKNOWN)), ARCANE_TB_ERR_AFFINITY, name("not USM", i));
        REFUSE(operand(i, reserve(size[i] - 1)), ARCANE_TB_ERR_SHAPE, name("one byte short", i));
        REFUSE(operand(i, reserve(size[i] + 63) + 64), ARCANE_TB_ERR_SHAPE, name("one byte short behind an offset", i));
        ACCEPT(operand(i, reserve(size[i] + 64) + 64), name("ends with its allocation", i));
        ACCEPT(operand(i, reserve(size[i], ZE_MEMORY_TYPE_HOST, &ctx, nullptr)), name("host memory", i));
        ACCEPT(operand(i, reserve(size[i], ZE_MEMORY_TYPE_SHARED)), name("shared memory", i));
    }

    for (size_t i = 0; i < size.size(); ++i)
        for (size_t j = 0; j < size.size(); ++j) {
            if (i == j || size[i] == 0 || size[j] == 0) continue;
            const bool written = is_output(kQkv, i) || is_output(kQkv, j);
            const std::string what = "operands " + std::to_string(i) + " and " + std::to_string(j);
            const uintptr_t block = reserve(2 * (size[i] + size[j]) + 128);
            // i at the start of the block, j at an offset.
            const auto at = [&](size_t offset) {
                return with([&](Call& c) { c.p[i] = block; c.p[j] = block + offset; });
            };
            const auto overlapping = [&](size_t offset, const std::string& how) {
                if (written) REFUSE(at(offset), ARCANE_TB_ERR_OVERLAP, what + how);
                else ACCEPT(at(offset), what + how + ", both inputs");
            };
            overlapping(0, " at one address");
            overlapping((size[i] - 1) / 64 * 64, " share the last line of the first");
            if (size[i] > size[j] + 64) overlapping(64, " contained");
            const size_t end = (size[i] + 63) / 64 * 64;
            ACCEPT(at(end), what + (end == size[i] ? " abut" : " in neighbouring lines"));
            if (written) REFUSE(at(size[i] - 1), size[i] % 64 == 1 ? ARCANE_TB_ERR_OVERLAP : ARCANE_TB_ERR_ALIGNMENT,
                                what + " overlap by one byte");
        }

    List wrong_context{&other_ctx, &dev, 0}, wrong_device{&ctx, &other_dev, 0}, copy_queue{&ctx, &dev, 1},
        no_queue{&ctx, &dev, 64};
    for (List* l : {&wrong_context, &wrong_device, &copy_queue, &no_queue})
        REFUSE(with([&](Call& c) { c.list = l; }), ARCANE_TB_ERR_AFFINITY, "foreign or non-compute list");

    Event a{&pool}, b{&pool}, foreign{&foreign_pool}, loose{nullptr};
    const auto h = [](Event& e) { return to<ze_event_handle_t>(&e); };
    std::vector<ze_event_handle_t> w_null{h(a), nullptr}, w_self{h(a), h(done)}, w_foreign{h(a), h(foreign)},
        w_loose{h(loose)}, w_good{h(a), h(b)};
    const auto waits = [&](std::vector<ze_event_handle_t>& w) {
        return with([&](Call& c) { c.num_waits = static_cast<uint32_t>(w.size()); c.waits = w.data(); });
    };
    REFUSE(with([](Call& c) { c.num_waits = 1; }), ARCANE_TB_ERR_INVALID_ARG, "wait count without an array");
    REFUSE(waits(w_null), ARCANE_TB_ERR_INVALID_ARG, "null wait event");
    REFUSE(waits(w_self), ARCANE_TB_ERR_INVALID_ARG, "waits for its own signal event");
    REFUSE(waits(w_foreign), ARCANE_TB_ERR_AFFINITY, "wait event of another context");
    REFUSE(waits(w_loose), ARCANE_TB_ERR_AFFINITY, "wait event without a pool");
    REFUSE(with([&](Call& c) { c.signal = &foreign; }), ARCANE_TB_ERR_AFFINITY, "signal event of another context");
    ACCEPT(waits(w_good), "two wait events");
    CHECK(mock.launches.back().waits == (std::vector<Event*>{&a, &b}) && mock.launches.back().signal == &done);
    ACCEPT(with([](Call& c) { c.signal = nullptr; }), "no signal event");

    // The order of the checks. Each call breaks two rules, and the earlier one is reported.
    const size_t out = kQkv ? 5 : 2;
    const uintptr_t foreign_x = reserve(size[0] + size[out] + 128, ZE_MEMORY_TYPE_DEVICE, &other_ctx);
    REFUSE(with([&](Call& c) { c.p[0] = 0; c.p[1] += 4; }), ARCANE_TB_ERR_INVALID_ARG, "null before alignment");
    REFUSE(with([&](Call& c) { c.num_waits = 1; c.p[1] += 4; }), ARCANE_TB_ERR_INVALID_ARG, "events before alignment");
    REFUSE(with([&](Call& c) { c.p[out] = c.p[0] + 4; }), ARCANE_TB_ERR_ALIGNMENT, "alignment before overlap");
    REFUSE(with([&](Call& c) { c.p[out] = c.p[0]; c.list = &copy_queue; }), ARCANE_TB_ERR_OVERLAP, "overlap before list");
    REFUSE(with([&](Call& c) { c.p[out] = c.p[0] = foreign_x; }), ARCANE_TB_ERR_OVERLAP, "overlap before owner");
    REFUSE(with([&](Call& c) { c.p[0] = reserve(size[0] - 1); c.list = &copy_queue; }), ARCANE_TB_ERR_AFFINITY,
           "list before size");
    REFUSE(with([&](Call& c) { c.p[0] = reserve(size[0] - 1); c.signal = &foreign; }), ARCANE_TB_ERR_AFFINITY,
           "event before size");

    // Group C: a failed query is a refusal, and the plan stays usable.
    for (const char* fn : {"zeCommandListGetContextHandle", "zeCommandListGetDeviceHandle", "zeCommandListGetOrdinal",
                           "zeEventGetEventPool", "zeEventPoolGetContextHandle", "zeMemGetAllocProperties",
                           "zeMemGetAddressRange"})
        for (const auto& [from, want] : kMapped) {
            mock.fail(fn, {1}, from);
            REFUSE(waits(w_good), want, std::string(fn) + " fails");
        }
    mock.heal();
    ACCEPT(good, "after refusals");
    EXPECT(arcane_tb_q8p_plan_destroy(good.plan), ARCANE_TB_OK);
}

void test_append_guards() {
    arcane_tb_q8p_module_t* const m = make_module();
    arcane_tb_q8p_plan_t* const any_gemm = make_plan(m, shortlist(16, 256, 1, 16));
    arcane_tb_q8p_plan_t* const any_qkv = make_plan(m, qkv(16, 16, 16, 256, 1));
    guards(m, shortlist(20, 256, 3, 21), any_qkv);
    guards(m, generalized(17, 64, 1, 40, ARCANE_TB_Q8P_BIAS), any_qkv);
    guards(m, shortlist(32, 1024, 8, 64, ARCANE_TB_Q8P_BIAS | ARCANE_TB_Q8P_ADD_TO_Y), any_qkv);
    guards(m, generalized(48, 320, 5, 48), any_qkv);
    guards(m, qkv(32, 16, 48, 512, 4), any_gemm);
    guards(m, qkv(20, 24, 28, 256, 5), any_gemm);

    // The weight has n rows, the plan says there are more: the scale plane would lie elsewhere.
    const Gemm d = shortlist(32, 1024, 1, 64);
    Call c{make_plan(m, d), false, {}};
    for (const size_t n : extents(d)) c.p.push_back(n ? reserve(n) : 0);
    c.p[0] = reserve(extents(shortlist(32, 1024, 1, 32))[0]);
    REFUSE(c, ARCANE_TB_ERR_SHAPE, "weight with n instead of weight_rows rows");
    EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);

    // Byte counts far beyond 32 bits.
    const Gemm huge = shortlist(1u << 24, 1u << 22, 8, INT32_MAX, ARCANE_TB_Q8P_BIAS);
    CHECK(extents(huge)[0] == 9570149203705856u && tb::weight_bytes(huge.weight_rows, huge.k) == extents(huge)[0]);
    Call big{make_plan(m, huge), false, {}};
    for (const size_t n : extents(huge)) big.p.push_back(reserve(n));
    ACCEPT(big, "largest shape");
    CHECK(mock.launches.back().groups.groupCountY == 1u << 20);
    for (size_t i = 0; i < 4; ++i) {
        Call short_one = big;
        short_one.p[i] = reserve(extents(huge)[i] - 1);
        REFUSE(short_one, ARCANE_TB_ERR_SHAPE, "largest shape, one byte short");
    }
    EXPECT(arcane_tb_q8p_plan_destroy(big.plan), ARCANE_TB_OK);

    EXPECT(arcane_tb_q8p_plan_destroy(any_gemm), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_plan_destroy(any_qkv), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
}

// What reaches Level Zero: kernel, group size, group count and scalars.
void test_launches() {
    arcane_tb_q8p_module_t* const m = make_module();
    struct Case { Gemm d; const char* kernel; uint32_t group, count; };
    const Case cases[] = {
        {shortlist(33, 1024, 1, 100), "q8_planar_gemm_shortlist_rc4_nt1_wg16", 16, 3},
        {shortlist(32, 1024, 5, 65536), "q8_planar_gemm_shortlist_rc8_nt1_wg8", 8, 2},  // from weight_rows, not n
        {generalized(33, 1024, 4, 65536), "q8_planar_gemm_generalized_rc4_nt1_wg8", 8, 3},  // from geometry_rows
        {generalized(2816, 2112, 8, 2816), "q8_planar_gemm_generalized_rc8_nt2_wg11", 11, 88},
        {generalized(2817, 2112, 1, 4096), "q8_planar_gemm_generalized_rc4_nt2_wg11", 11, 89},
        {generalized(16, 64, 1, 16, ARCANE_TB_Q8P_ADD_TO_Y), "q8_planar_gemm_generalized_rc4_nt1_wg1", 1, 1}};
    for (const Case& t : cases) {
        Call c{make_plan(m, t.d), false, {}};
        for (const size_t n : extents(t.d)) c.p.push_back(n ? reserve(n) : 0);
        ACCEPT(c, t.kernel);
        const Recorded& r = mock.launches.back();
        CHECK(r.id.name() == std::string("__sycl_kernel_arcane_tb_") + t.kernel && r.group_size == t.group);
        CHECK(r.groups.groupCountX == 1 && r.groups.groupCountY == t.count && r.groups.groupCountZ == 1);
        CHECK(r.scalars == (std::vector<uint32_t>{t.d.n, t.d.k, t.d.m, t.d.weight_rows, t.d.flags >> 1}));
        EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);
    }
    const Qkv d = qkv(33, 16, 17, 5120, 1, 1e-5f);
    Call c{make_plan(m, d), true, {}};
    for (const size_t n : extents(d)) c.p.push_back(reserve(n));
    ACCEPT(c, "qkv");
    const Recorded& r = mock.launches.back();
    CHECK(r.id.name() == "__sycl_kernel_arcane_tb_rms_norm_q8_planar_qkv_rc4_nt1_wg20" && r.group_size == 20);
    CHECK(r.groups.groupCountX == 1 && r.groups.groupCountY == 3 + 1 + 2 && r.groups.groupCountZ == 1);
    CHECK(r.scalars == (std::vector<uint32_t>{33, 16, 17, 5120, 1, std::bit_cast<uint32_t>(1e-5f)}));
    EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
}

// ---- append: group C -------------------------------------------------------------------------------------------------

template <class Desc>
void driver_failures(arcane_tb_q8p_module_t* m, const Desc& desc) {
    const auto make_call = [&] {
        Call c{make_plan(m, desc), std::is_same_v<Desc, Qkv>, {}};
        for (const size_t n : extents(desc)) c.p.push_back(n ? reserve(n) : 0);
        return c;
    };
    const auto poisoned = [&](const Call& c) {
        REFUSE(c, ARCANE_TB_ERR_L0_RUNTIME, "poisoned plan");
        Call bad = c;
        bad.p[0] += 4;
        REFUSE(bad, ARCANE_TB_ERR_ALIGNMENT, "poisoned plan, validation comes first");
        EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);
    };
    const Call c = make_call();
    const int pointers = static_cast<int>(c.p.size());
    const size_t before = mock.launches.size();
    const auto fails = [&](Status want, const std::string& what) {
        expect_at(c.run(), want, what, __LINE__);
        CHECK(holds_no_pointer() && mock.launches.size() == before);
    };
    for (int nth = 1; nth <= pointers; ++nth)
        for (const auto& [from, want] : kMapped) {
            mock.fail("zeKernelSetArgumentValue", {nth}, from);
            fails(want, "argument " + std::to_string(nth));
        }
    for (const auto& [from, want] : kMapped) {
        mock.fail("zeCommandListAppendLaunchKernel", {1}, from);
        fails(want, "launch");
    }
    mock.heal();
    ACCEPT(c, "plan after failures");
    mock.fail("zeKernelDestroy", {1}, ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_ERR_OUT_OF_MEMORY);  // reported, and the plan is gone
    mock.heal();
    CHECK(mock.kernels.empty());

    for (int nth = 1; nth <= pointers; ++nth) {
        // The launch is on the list, then one clear fails: the caller hears OK, the next append is refused.
        const Call d = make_call();
        const size_t launches = mock.launches.size();
        mock.fail("zeKernelSetArgumentValue", {pointers + nth}, ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY);
        EXPECT(d.run(), ARCANE_TB_OK);
        CHECK(mock.launches.size() == launches + 1 && mock.calls["zeKernelSetArgumentValue"] == 2 * pointers);
        mock.heal();
        poisoned(d);
        CHECK(mock.launches.size() == launches + 1);

        // A failed argument, then a failed clear: the first failure is reported.
        const Call e = make_call();
        mock.fail("zeKernelSetArgumentValue", {nth, nth + 1}, ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY);
        EXPECT(e.run(), ARCANE_TB_ERR_OUT_OF_MEMORY);
        mock.heal();
        poisoned(e);
        CHECK(mock.launches.size() == launches + 1);
    }
    // A failed launch, then a failed clear with another code.
    const Call f = make_call();
    const size_t launches = mock.launches.size();
    mock.fail("zeKernelSetArgumentValue", {pointers + 1}, ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY);
    mock.fail_also = "zeCommandListAppendLaunchKernel";
    EXPECT(f.run(), ARCANE_TB_ERR_L0_RUNTIME);
    mock.heal();
    poisoned(f);
    CHECK(mock.launches.size() == launches);
}

void test_append_driver_failures() {
    arcane_tb_q8p_module_t* const m = make_module();
    driver_failures(m, shortlist(32, 1024, 2, 64));
    driver_failures(m, shortlist(32, 1024, 2, 64, ARCANE_TB_Q8P_BIAS));
    driver_failures(m, generalized(33, 320, 5, 40, ARCANE_TB_Q8P_BIAS));
    driver_failures(m, qkv(32, 16, 16, 1024, 2));
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
}

// One plan, two threads, each with its own list and buffers: no launch may mix their pointers.
void test_shared_plan() {
    constexpr int kLaunches = 500;
    arcane_tb_q8p_module_t* const m = make_module();
    const Gemm d = shortlist(32, 1024, 2, 64, ARCANE_TB_Q8P_BIAS);
    arcane_tb_q8p_plan_t* const plan = make_plan(m, d);
    List lists[2] = {{&ctx, &dev, 0}, {&ctx, &dev, 0}};
    std::vector<Call> calls;
    for (List& list : lists) {
        calls.push_back({plan, false, {}, &list});
        for (const size_t n : extents(d)) calls.back().p.push_back(reserve(n));
    }
    mock.launches.clear();
    std::atomic<int> refused{0};
    std::vector<std::thread> threads;
    for (const Call& c : calls)
        threads.emplace_back([&refused, &c] {
            for (int i = 0; i < kLaunches; ++i) refused += c.run() != ARCANE_TB_OK;
        });
    for (std::thread& t : threads) t.join();
    CHECK(refused == 0 && mock.launches.size() == 2 * size_t{kLaunches});
    for (const Call& c : calls)
        CHECK(std::count_if(mock.launches.begin(), mock.launches.end(), [&](const Recorded& r) {
                  bool same = r.list == c.list;
                  for (size_t i = 0; i < c.p.size(); ++i) same &= reinterpret_cast<uintptr_t>(r.pointers[i]) == c.p[i];
                  return same;
              }) == kLaunches);
    EXPECT(arcane_tb_q8p_plan_destroy(plan), ARCANE_TB_OK);
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
}

// ---- arithmetic --------------------------------------------------------------------------------------------------------

uint32_t mix(uint32_t v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
// Random sign and mantissa, exponent 2^-4 .. 2^3.
float sample(uint32_t seed, uint32_t i) {
    const uint32_t h = mix(i * 0x9e3779b9u + seed);
    return std::bit_cast<float>((h & 0x80000000u) | (123u + (h >> 23 & 7u)) << 23 | (h & 0x7fffffu));
}

// The source is GGUF Q8_0, and the registered packer makes the planar form.
struct Weights {
    uint32_t rows, k;
    std::vector<uint8_t> blocks;  // [rows][k/32] of FP16 scale + 32 codes
    Buffer<uint8_t> planar_form;

    Weights(uint32_t rows_, uint32_t k_, uint32_t seed)
        : rows(rows_), k(k_), blocks(size_t{rows_} * (k_ / 32) * 34), planar_form(blocks.size()) {
        for (size_t b = 0; b < blocks.size() / 34; ++b) {
            const uint32_t i = static_cast<uint32_t>(b);
            const uint16_t scale = tb::host::fp32_to_fp16(sample(seed, i) * 0x1p-7f);
            std::memcpy(&blocks[b * 34], &scale, 2);
            for (uint32_t c = 0; c < 32; ++c) blocks[b * 34 + 2 + c] = static_cast<uint8_t>(mix(i * 32 + c + seed) >> 9);
        }
        CHECK(planar::pack_q8_0_to_planar(blocks.data(), planar_form.data, static_cast<int>(rows), static_cast<int>(k)));
    }
    // One value from the blocks, without the layout code under test.
    double value(uint32_t row, uint32_t col) const {
        const uint8_t* const block = &blocks[(size_t{row} * (k / 32) + col / 32) * 34];
        uint16_t scale;
        std::memcpy(&scale, block, 2);
        return double{tb::host::fp16_to_fp32(scale)} * static_cast<int8_t>(block[2 + col % 32]);
    }
};

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void test_fp16() {
    using tb::host::fp16_to_fp32;
    using tb::host::fp32_to_fp16;
    CHECK(fp16_to_fp32(0x3c00) == 1.0f && fp16_to_fp32(0x7bff) == 65504.0f && fp16_to_fp32(0x0001) == 0x1p-24f);
    CHECK(std::signbit(fp16_to_fp32(0x8000)) && fp32_to_fp16(-0.0f) == 0x8000);
    size_t wrong = 0;
    for (uint32_t h = 0; h < 0x7c00; ++h) {
        const float v = fp16_to_fp32(static_cast<uint16_t>(h)), up = h == 0x7bff ? 65536.0f : fp16_to_fp32(static_cast<uint16_t>(h + 1));
        const float half = v + (up - v) / 2;  // exact
        const uint16_t even = static_cast<uint16_t>(h & 1 ? h + 1 : h), next = static_cast<uint16_t>(h + 1);
        wrong += fp32_to_fp16(v) != h || fp32_to_fp16(-v) != (h | 0x8000) || fp32_to_fp16(half) != even ||
                 fp32_to_fp16(std::nextafter(half, 0.0f)) != h || fp32_to_fp16(std::nextafter(half, 1e9f)) != next;
#ifdef __FLT16_MANT_DIG__
        wrong += static_cast<float>(std::bit_cast<_Float16>(static_cast<uint16_t>(h))) != v;
#endif
    }
    CHECK(wrong == 0);
    CHECK(tb::host::clamp_to_fp16(1e30f) == 65504.0f && tb::host::clamp_to_fp16(-65530.0f) == -65504.0f);
}

// Model and FP64 reference against each other and against a plain matrix product over the unpacked blocks. The limit is
// the FP16 rounding of x (2^-11) plus the FP32 steps, relative to the sum of the magnitudes.
void test_gemm_math() {
    struct Case { uint32_t contract, n, weight_rows, geometry_rows, k, m; };
    const uint32_t S = ARCANE_TB_Q8P_SHORTLIST, G = ARCANE_TB_Q8P_GENERALIZED;
    const Case cases[] = {{S, 16, 40, 40, 1024, 3}, {S, 32, 32, 32, 256, 8},  {S, 33, 50, 50, 1536, 1},
                          {G, 17, 17, 17, 64, 5},   {G, 33, 33, 48, 320, 2},  {G, 40, 40, 2816, 704, 3},
                          {G, 21, 21, 65536, 640, 4}};
    for (const Case& c : cases) {
        const tb::GemmShape s{static_cast<tb::Contract>(c.contract), c.n, c.k, c.m, c.weight_rows, c.geometry_rows};
        CHECK(tb::gemm_shape_ok(s));
        const Weights w(c.weight_rows, c.k, 7);
        std::vector<float> x(size_t{c.m} * c.k), y(size_t{c.m} * c.n);
        for (size_t i = 0; i < x.size(); ++i) x[i] = sample(1, static_cast<uint32_t>(i));
        std::vector<double> ref(y.size());
        tb::host::q8_planar_gemm_model(s, w.planar_form.data, x.data(), y.data(), nullptr, false);
        tb::host::q8_planar_gemm_ref64(s, w.planar_form.data, x.data(), ref.data());
        size_t bad_ref = 0, bad_model = 0;
        for (uint32_t m = 0; m < c.m; ++m)
            for (uint32_t n = 0; n < c.n; ++n) {
                double sum = 0, magnitude = 0;
                for (uint32_t k = 0; k < c.k; ++k) {
                    const double term = w.value(n, k) * x[size_t{m} * c.k + k];
                    sum += term;
                    magnitude += std::abs(term);
                }
                const size_t i = size_t{m} * c.n + n;
                bad_ref += !(std::isfinite(ref[i]) && std::abs(ref[i] - sum) <= 1e-12 * magnitude);
                bad_model += !(std::isfinite(y[i]) && std::abs(y[i] - sum) <= 0x1p-10 * magnitude);
            }
        CHECK(bad_ref == 0 && bad_model == 0);

        // Same bits for each row alone; bias and add_to_y are one FP32 addition each, in that order.
        std::vector<float> row(c.n), bias(c.n), old(y.size()), sum;
        for (uint32_t m = 0; m < c.m; ++m) {
            tb::GemmShape one = s;
            one.m = 1;
            tb::host::q8_planar_gemm_model(one, w.planar_form.data, &x[size_t{m} * c.k], row.data(), nullptr, false);
            CHECK(same_bits(row.data(), &y[size_t{m} * c.n], c.n));
        }
        for (uint32_t n = 0; n < c.n; ++n) bias[n] = sample(3, n);
        for (size_t i = 0; i < old.size(); ++i) old[i] = sample(4, static_cast<uint32_t>(i));
        sum = old;
        tb::host::q8_planar_gemm_model(s, w.planar_form.data, x.data(), sum.data(), bias.data(), true);
        size_t wrong = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const float biased = y[i] + bias[i % c.n];
            wrong += sum[i] != biased + old[i];
        }
        CHECK(wrong == 0);
    }
}

// The two traps of the contracts: where the scales are, and which rows decide the order of the sum.
void test_contract_traps() {
    constexpr uint32_t k = 1024, m = 2;
    std::vector<float> x(m * k);
    for (size_t i = 0; i < x.size(); ++i) x[i] = sample(9, static_cast<uint32_t>(i));
    {
        const Weights w(64, k, 11);
        std::vector<float> full(m * 64), few(m * 32), wrong(m * 32);
        tb::host::q8_planar_gemm_model({tb::Contract::kShortlist, 64, k, m, 64, 64}, w.planar_form.data, x.data(),
                                       full.data(), nullptr, false);
        tb::host::q8_planar_gemm_model({tb::Contract::kShortlist, 32, k, m, 64, 64}, w.planar_form.data, x.data(),
                                       few.data(), nullptr, false);
        CHECK(same_bits(&full[0], &few[0], 32) && same_bits(&full[64], &few[32], 32));
        // Generalized puts the scales behind n rows: inside the codes of this matrix. Plausible, and wrong.
        tb::host::q8_planar_gemm_model({tb::Contract::kGeneralized, 32, k, m, 32, 64}, w.planar_form.data, x.data(),
                                       wrong.data(), nullptr, false);
        CHECK(!same_bits(wrong.data(), few.data(), 16));
    }
    {
        // 65536 stored rows of which only the first 32 are read: 8 partial sums, where 32 rows would have 16.
        const Weights top(32, k, 13);
        const uint32_t rows = 65536;
        std::vector<uint8_t> w(tb::weight_bytes(rows, k));
        std::memcpy(w.data(), top.planar_form.data, size_t{32} * k);
        std::memcpy(w.data() + size_t{rows} * k, top.planar_form.data + size_t{32} * k, 32 * (k / 32) * 2);
        std::vector<float> few(m * 32), large(m * 32), small(m * 32);
        tb::host::q8_planar_gemm_model({tb::Contract::kShortlist, 32, k, m, rows, rows}, w.data(), x.data(), few.data(),
                                       nullptr, false);
        tb::host::q8_planar_gemm_model({tb::Contract::kGeneralized, 32, k, m, 32, rows}, top.planar_form.data, x.data(),
                                       large.data(), nullptr, false);
        tb::host::q8_planar_gemm_model({tb::Contract::kGeneralized, 32, k, m, 32, 32}, top.planar_form.data, x.data(),
                                       small.data(), nullptr, false);
        CHECK(same_bits(few.data(), large.data(), few.size()));
        CHECK(!same_bits(small.data(), large.data(), small.size()));
    }
}

struct QkvData {
    tb::host::QkvShape s;
    Weights q, k, v;
    Buffer<float> x, gamma;
    QkvData(uint32_t n_q, uint32_t n_k, uint32_t n_v, uint32_t cols, float eps)
        : s{{n_q, n_k, n_v}, cols, tb::kMaxM, eps}, q(n_q, cols, 21), k(n_k, cols, 22), v(n_v, cols, 23),
          x(size_t{tb::kMaxM} * cols), gamma(cols) {
        for (uint32_t m = 0; m < tb::kMaxM; ++m) {
            // Rows of very different size: only a norm of its own brings each into the FP16 range. Row 2 is zero.
            const float size = m == 2 ? 0.0f : std::ldexp(1.0f, 6 * static_cast<int>(m) - 14);
            for (uint32_t c = 0; c < cols; ++c) x.data[size_t{m} * cols + c] = sample(31, m * cols + c) * size;
        }
        for (uint32_t c = 0; c < cols; ++c) gamma.data[c] = sample(32, c);
    }
    std::vector<std::vector<float>> run(const float* rows, uint32_t m) const {
        std::vector<std::vector<float>> y;
        for (const uint32_t n : s.n) y.emplace_back(size_t{m} * n);
        const uint8_t* const w[3] = {q.planar_form.data, k.planar_form.data, v.planar_form.data};
        float* const out[3] = {y[0].data(), y[1].data(), y[2].data()};
        tb::host::rms_norm_q8_planar_qkv_model({{s.n[0], s.n[1], s.n[2]}, s.k, m, s.eps}, rows, gamma.data, w, out);
        return y;
    }
};

void test_qkv_math() {
    CHECK(tb::tree_split(2) == 1 && tb::tree_split(5) == 4 && tb::tree_split(20) == 16 && tb::tree_split(24) == 16);
    struct Case { uint32_t n_q, n_k, n_v, k; };
    for (const Case& c : {Case{32, 16, 20, 256}, Case{33, 16, 17, 512}, Case{24, 16, 16, 1024}, Case{16, 16, 16, 1280},
                          Case{16, 16, 16, 1536}}) {
        const QkvData d(c.n_q, c.n_k, c.n_v, c.k, 1e-6f);
        const auto all = d.run(d.x.data, tb::kMaxM);

        // A row has the same bits for every m and at every place in the batch.
        for (uint32_t m = 1; m < tb::kMaxM; ++m)
            for (uint32_t first = 0; first + m <= tb::kMaxM; ++first) {
                const auto part = d.run(d.x.data + size_t{first} * c.k, m);
                bool same = true;
                for (int i = 0; i < 3; ++i) same &= same_bits(part[i].data(), &all[i][size_t{first} * d.s.n[i]], part[i].size());
                check_at(same, "rows " + std::to_string(first) + " + " + std::to_string(m), __LINE__);
            }

        // Against FP64, computed here from the blocks, and against the FP64 reference of the header.
        std::vector<std::vector<double>> ref;
        for (const uint32_t n : d.s.n) ref.emplace_back(size_t{tb::kMaxM} * n);
        const uint8_t* const w[3] = {d.q.planar_form.data, d.k.planar_form.data, d.v.planar_form.data};
        double* const out[3] = {ref[0].data(), ref[1].data(), ref[2].data()};
        tb::host::rms_norm_q8_planar_qkv_ref64(d.s, d.x.data, d.gamma.data, w, out);
        size_t bad_ref = 0, bad_model = 0;
        const Weights* const matrices[] = {&d.q, &d.k, &d.v};
        for (uint32_t m = 0; m < tb::kMaxM; ++m) {
            const float* const row = d.x.data + size_t{m} * c.k;
            double squares = 0;
            for (uint32_t k = 0; k < c.k; ++k) squares += double{row[k]} * row[k];
            const double norm = std::sqrt(squares / c.k + double{d.s.eps});
            for (int i = 0; i < 3; ++i)
                for (uint32_t n = 0; n < d.s.n[i]; ++n) {
                    double sum = 0, magnitude = 0;
                    for (uint32_t k = 0; k < c.k; ++k) {
                        const double term = matrices[i]->value(n, k) * (row[k] / norm * d.gamma.data[k]);
                        sum += term;
                        magnitude += std::abs(term);
                    }
                    const size_t at = size_t{m} * d.s.n[i] + n;
                    bad_ref += !(std::isfinite(ref[i][at]) && std::abs(ref[i][at] - sum) <= 1e-12 * magnitude);
                    bad_model += !(std::isfinite(all[i][at]) && std::abs(all[i][at] - sum) <= 0x1p-10 * magnitude);
                }
        }
        CHECK(bad_ref == 0 && bad_model == 0);
        CHECK(std::all_of(&all[0][size_t{2} * c.n_q], &all[0][size_t{3} * c.n_q], [](float v) { return v == 0.0f; }));
    }
}

// The whole path on real memory: descriptor, plan, append, mock launch, result.
void test_append_results() {
    mock.execute = true;
    arcane_tb_q8p_module_t* const m = make_module();
    const auto address = [](const auto& b) { return reinterpret_cast<uintptr_t>(b.data); };
    for (const Gemm& d : {shortlist(32, 1024, 3, 64), shortlist(32, 1024, 5, 64, ARCANE_TB_Q8P_BIAS),
                          generalized(35, 320, 2, 35, ARCANE_TB_Q8P_BIAS | ARCANE_TB_Q8P_ADD_TO_Y)}) {
        const Weights w(d.weight_rows, d.k, 41);
        Buffer<float> x(size_t{d.m} * d.k), y(size_t{d.m} * d.n), bias(d.n);
        for (size_t i = 0; i < x.size; ++i) x.data[i] = sample(42, static_cast<uint32_t>(i));
        for (size_t i = 0; i < y.size; ++i) y.data[i] = sample(43, static_cast<uint32_t>(i));
        for (size_t i = 0; i < bias.size; ++i) bias.data[i] = sample(44, static_cast<uint32_t>(i));
        const bool has_bias = d.flags & ARCANE_TB_Q8P_BIAS;
        std::vector<float> want(y.data, y.data + y.size);
        tb::host::q8_planar_gemm_model(
            {static_cast<tb::Contract>(d.contract), d.n, d.k, d.m, d.weight_rows, d.geometry_rows}, w.planar_form.data,
            x.data, want.data(), has_bias ? bias.data : nullptr, d.flags & ARCANE_TB_Q8P_ADD_TO_Y);
        const Call c{make_plan(m, d), false, {address(w.planar_form), address(x), address(y), has_bias ? address(bias) : 0}};
        ACCEPT(c, "gemm on real memory");
        CHECK(same_bits(y.data, want.data(), y.size));
        EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);
    }
    const QkvData q(32, 16, 20, 1024, 1e-5f);
    for (const uint32_t rows : {1u, 4u, 5u, 8u}) {
        Buffer<float> y_q(size_t{rows} * 32), y_k(size_t{rows} * 16), y_v(size_t{rows} * 20);
        const Call c{make_plan(m, qkv(32, 16, 20, 1024, rows, 1e-5f)), true,
                     {address(q.x), address(q.gamma), address(q.q.planar_form), address(q.k.planar_form),
                      address(q.v.planar_form), address(y_q), address(y_k), address(y_v)}};
        ACCEPT(c, "qkv on real memory");
        const auto want = q.run(q.x.data, rows);
        CHECK(same_bits(y_q.data, want[0].data(), y_q.size) && same_bits(y_k.data, want[1].data(), y_k.size) &&
              same_bits(y_v.data, want[2].data(), y_v.size));
        EXPECT(arcane_tb_q8p_plan_destroy(c.plan), ARCANE_TB_OK);
    }
    EXPECT(arcane_tb_q8p_module_destroy(m), ARCANE_TB_OK);
    mock.execute = false;
}

}  // namespace

int main() {
    test_selection();
    test_zebin_check();
    test_contract_layers();
    test_shipped_fingerprint();
    test_status_strings();
    test_module();
    test_plans();
    test_append_guards();
    test_launches();
    test_append_driver_failures();
    test_shared_plan();
    test_fp16();
    test_gemm_math();
    test_contract_traps();
    test_qkv_math();
    test_append_results();
    CHECK(mock.modules.empty() && mock.kernels.empty());
    std::printf("test_tier_b_q8p_cpu: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
