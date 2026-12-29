// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier B v0 facade (arcane/include/tier_b/arcane_tier_b_v0.h): plain C++ over Level Zero, no SYCL.
//
//   g++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden arcane_tier_b_v0.cpp -o libarcane_tier_b_v0.so -ldl
//
// The library does not link the Level Zero loader: it opens libze_loader.so.1 when no table is passed.
#ifndef TIER_B_V0_HOST_ONLY
#define TIER_B_V0_HOST_ONLY
#endif
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"
#include "../../include/tier_b/arcane_tier_b_v0.h"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tb = tier_b_v0;

static_assert(sizeof(void*) == 8 && sizeof(size_t) == 8, "the kernels take 64-bit pointers");
static_assert(ARCANE_TB_BUFFER_ALIGN == tb::kBufferAlign);

// Every entry point the library uses. The list drives the loader, the null check and this signature check.
#define TIER_B_L0_FUNCTIONS(X)                                                                                      \
    X(zeModuleCreate) X(zeModuleDestroy) X(zeKernelCreate) X(zeKernelDestroy) X(zeKernelGetProperties)              \
    X(zeKernelSetGroupSize) X(zeKernelSetArgumentValue) X(zeDeviceGetCommandQueueGroupProperties)                   \
    X(zeCommandListGetContextHandle) X(zeCommandListGetDeviceHandle) X(zeCommandListGetOrdinal)                     \
    X(zeCommandListAppendLaunchKernel) X(zeEventGetEventPool) X(zeEventPoolGetContextHandle)                        \
    X(zeMemGetAllocProperties) X(zeMemGetAddressRange)
#define TIER_B_SAME_SIGNATURE(fn) static_assert(std::is_same_v<decltype(arcane_tb_l0_ops_t::fn), decltype(&::fn)>);
TIER_B_L0_FUNCTIONS(TIER_B_SAME_SIGNATURE)
#define TIER_B_COUNT(fn) +1
static_assert(sizeof(arcane_tb_l0_ops_t) == sizeof(size_t) + sizeof(void*) * (0 TIER_B_L0_FUNCTIONS(TIER_B_COUNT)));

// ---- kernel contracts --------------------------------------------------------------------------
// Pointer arguments come first in every kernel, then 4-byte scalars.

namespace tier_b_facade {  // named, because arcane_tb_plan has a member of this type
enum Op : uint32_t { kRms, kVec, kFused, kOps };
inline constexpr uint32_t kMaxPointers = 5;
}  // namespace tier_b_facade
using namespace tier_b_facade;

namespace {

using Status = arcane_tb_status_t;

struct ImplicitArg {
    std::string_view type;
    int offset, size;
};
// What the driver fills by itself. The SIMT kernels take nothing. The ESIMD kernel takes local_size, which
// zeKernelSetGroupSize provides, and private_base_stateless, which stays unused because it has no private memory.
constexpr ImplicitArg kEsimdImplicit[] = {{"local_size", 0, 12}, {"private_base_stateless", 16, 8}};
constexpr int kEsimdExplicitBegin = 24;

struct KernelAbi {
    const char* name;
    uint32_t mask;
    uint32_t group_size;
    uint32_t simd_size;
    bool esimd;
    uint32_t pointers;
    uint32_t scalars;
};
constexpr KernelAbi kAbi[kOps] = {
    {"__sycl_kernel_arcane_tb_rms_norm_row", ARCANE_TB_KERNEL_RMS_NORM, tb::kRmsLanes, tb::kRmsSubGroup, false, 3, 2},
    {"__sycl_kernel_arcane_tb_vec_scale_add", ARCANE_TB_KERNEL_VEC_SCALE_ADD, tb::kVecWg, 1, true, 3, 1},
    {"__sycl_kernel_arcane_tb_fused_residual_rms_norm", ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM, tb::kRmsLanes,
     tb::kRmsSubGroup, false, 5, 3},
};

// Setup code reports a failure by throwing this; it never leaves an exported function.
struct Failure {
    Status status;
};
[[noreturn]] void fail(Status s) { throw Failure{s}; }
void require(bool ok, Status s) {
    if (!ok) fail(s);
}

Status status_of(ze_result_t r) {
    switch (r) {
        case ZE_RESULT_SUCCESS: return ARCANE_TB_OK;
        case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY:
        case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return ARCANE_TB_ERR_OUT_OF_MEMORY;
        case ZE_RESULT_ERROR_INVALID_KERNEL_NAME: return ARCANE_TB_ERR_KERNEL_MISSING;
        case ZE_RESULT_ERROR_INVALID_NATIVE_BINARY:
        case ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED:
        case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE:
        case ZE_RESULT_ERROR_MODULE_LINK_FAILURE: return ARCANE_TB_ERR_ABI_MISMATCH;
        default: return ARCANE_TB_ERR_L0_RUNTIME;
    }
}
void ze(ze_result_t r) { require(r == ZE_RESULT_SUCCESS, status_of(r)); }

// Runs setup code behind the C boundary.
template <class F>
Status guarded(F&& f) noexcept {
    try {
        f();
        return ARCANE_TB_OK;
    } catch (const Failure& e) {
        return e.status;
    } catch (const std::bad_alloc&) {
        return ARCANE_TB_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return ARCANE_TB_ERR_L0_RUNTIME;
    }
}

template <class T>
T described(ze_structure_type_t type) {
    T t{};
    t.stype = type;
    return t;
}

// ---- .ze_info of the .zebin ---------------------------------------------------------------------
// Level Zero reports only the argument count, so sizes, kinds and implicit arguments come from the module file.
// Everything malformed is ARCANE_TB_ERR_ABI_MISMATCH.

void valid(bool ok) { require(ok, ARCANE_TB_ERR_ABI_MISMATCH); }

struct Field {
    std::string_view key, value;
};
using Entry = std::vector<Field>;  // each key once
struct Section {
    std::string_view key;
    bool list = false;  // "- key: value" entries; otherwise one entry
    std::vector<Entry> entries;
};
struct KernelInfo {
    std::string_view name;
    std::vector<Section> sections;
};

std::string_view ze_info_text(const uint8_t* elf, size_t bytes) {
    const auto need = [&](uint64_t pos, uint64_t n) { valid(pos <= bytes && n <= bytes - pos); };
    const auto read = [&]<class T>(uint64_t pos, T v) {
        need(pos, sizeof v);
        std::memcpy(&v, elf + pos, sizeof v);
        return v;
    };
    need(0, 64);
    valid(std::memcmp(elf, "\x7f" "ELF\x02\x01\x01", 7) == 0);  // 64-bit, little endian, EI_VERSION = EV_CURRENT
    valid(read(18, uint16_t{}) == 205);                         // e_machine EM_INTELGT, as ocloc writes it
    valid(read(20, uint32_t{}) == 1);                           // e_version = EV_CURRENT
    const uint64_t table = read(40, uint64_t{});
    const uint64_t stride = read(58, uint16_t{});
    uint64_t count = read(60, uint16_t{});
    uint64_t names = read(62, uint16_t{});
    valid(stride == 64);
    valid(table != 0);  // reject missing section header tables (e_shoff == 0)
    // Extended section numbering (gABI): e_shnum == 0 takes the real section count from sh[0].sh_size, and
    // e_shstrndx == SHN_XINDEX (0xffff) takes the real section-name string-table index from sh[0].sh_link.
    if (count == 0 || names == 0xffff) {
        need(table, 64);  // sh[0] must be fully inside the file before reading any of its fields
        if (count == 0) count = read(table + 32, uint64_t{});   // sh[0].sh_size
        if (names == 0xffff) names = read(table + 40, uint32_t{});  // sh[0].sh_link
    }
    // Section 0 is SHN_UNDEF (never a string table): its sh_size holds the extended section count, so treating
    // section 0 as a string table would reinterpret the section count as string-table byte length.
    valid(count > 0 && names > 0 && names < count);
    valid(count <= UINT64_MAX / stride);  // stride * count cannot overflow
    need(table, stride * count);
    const auto section = [&](uint64_t i) {
        const uint64_t at = table + i * stride, pos = read(at + 24, uint64_t{}), n = read(at + 32, uint64_t{});
        need(pos, n);
        return std::string_view(reinterpret_cast<const char*>(elf) + pos, n);
    };
    const std::string_view strings = section(names);
    std::string_view found;
    bool have_found = false;
    for (uint64_t i = 1; i < count; ++i) {  // skip section 0 by construction
        const uint32_t at = read(table + i * stride, uint32_t{});
        if (at >= strings.size()) continue;
        if (!strings.substr(at).starts_with(std::string_view(".ze_info\0", 9))) continue;  // with its terminator
        valid(!have_found);  // reject a second hit immediately (never overflow a hit counter)
        found = section(i);
        have_found = true;
    }
    valid(have_found);
    return found;
}

std::string_view trimmed(std::string_view s) {
    const size_t from = s.find_first_not_of(' ');
    if (from == s.npos) return {};
    return s.substr(from, s.find_last_not_of(' ') - from + 1);
}

// Digits only, so "128 # comment" and "-1" are refused.
int number(std::string_view s) {
    int v = 0;
    const auto [stop, error] = std::from_chars(s.data(), s.data() + s.size(), v);
    valid(error == std::errc{} && stop == s.data() + s.size() && v >= 0);
    return v;
}

// "[ 32, 1, 1 ]"
std::vector<int> number_list(std::string_view s) {
    valid(s.size() >= 2 && s.front() == '[' && s.back() == ']');
    s = s.substr(1, s.size() - 2);
    std::vector<int> out;
    while (true) {
        const size_t comma = s.find(',');
        out.push_back(number(trimmed(s.substr(0, comma))));
        if (comma == s.npos) return out;
        s.remove_prefix(comma + 1);
    }
}

bool one_of(std::string_view s, std::initializer_list<std::string_view> all) {
    return std::find(all.begin(), all.end(), s) != all.end();
}

// "key:" or "key: value"
Field field(std::string_view body) {
    const size_t colon = body.find(':');
    valid(colon != body.npos && colon != 0 && (colon + 1 == body.size() || body[colon + 1] == ' '));
    const std::string_view key = body.substr(0, colon);
    valid(key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == key.npos);
    return {key, trimmed(body.substr(colon + 1))};
}
void add_once(Entry& entry, const Field& f) {
    for (const Field& have : entry) valid(have.key != f.key);
    entry.push_back(f);
}
const std::string_view* find(const Entry& entry, std::string_view key) {
    for (const Field& f : entry)
        if (f.key == key) return &f.value;
    return nullptr;
}
std::string_view text_of(const Entry& entry, std::string_view key) {
    const std::string_view* const v = find(entry, key);
    return v ? *v : std::string_view{};
}
int number_of(const Entry& entry, std::string_view key) {  // -1 when absent
    const std::string_view* const v = find(entry, key);
    return v ? number(*v) : -1;
}

// Reads the regular block layout ocloc writes: a document from "---" to "...", kernels at two spaces, their sections
// at four, fields at six and, inside list entries, eight. Every line has to fit, and a repeated key, section or kernel
// is refused rather than resolved. The top-level sections after `kernels` describe source-level argument names and
// costs; their lines are checked for form only.
std::vector<KernelInfo> parse_ze_info(std::string_view text) {
    std::vector<KernelInfo> kernels;
    Entry top;
    bool started = false, ended = false;
    while (!text.empty()) {
        const size_t eol = text.find('\n');
        const std::string_view line = text.substr(0, eol);
        text.remove_prefix(eol == text.npos ? text.size() : eol + 1);
        for (const char c : line) valid(static_cast<unsigned char>(c) >= 0x20);  // no tab, no carriage return, no NUL
        std::string_view body = trimmed(line);
        if (body.empty()) continue;
        valid(!ended && started == (line != "---"));
        started = true;
        if (line == "---") continue;
        if (line == "...") {
            ended = true;
            continue;
        }
        const size_t indent = line.find_first_not_of(' ');
        const bool item = body.starts_with("- ");
        if (item) body.remove_prefix(2);
        const Field f = field(body);
        if (indent == 0) {
            const bool scalar = one_of(f.key, {"version", "l1_cache_policy"});
            valid(!item && scalar == !f.value.empty());
            valid(scalar || one_of(f.key, {"kernels", "kernels_misc_info", "kernels_cost_info"}));
            add_once(top, f);
            continue;
        }
        valid(!top.empty() && top.back().value.empty());
        if (top.back().key != "kernels") continue;
        if (indent == 2) {
            std::string_view name = f.value;
            if (name.size() >= 2 && name.front() == '\'' && name.back() == '\'') name = name.substr(1, name.size() - 2);
            valid(item && f.key == "name" && !name.empty());
            valid(name.find_first_of("'\" ") == name.npos);  // only bare names or one matching pair of single quotes
            for (const KernelInfo& have : kernels) valid(have.name != name);
            kernels.push_back({name, {}});
            continue;
        }
        valid(!kernels.empty());
        std::vector<Section>& sections = kernels.back().sections;
        if (indent == 4) {
            valid(!item && f.value.empty());
            for (const Section& have : sections) valid(have.key != f.key);
            sections.push_back({f.key, false, {}});
            continue;
        }
        valid(!sections.empty() && !f.value.empty());
        Section& s = sections.back();
        if (indent == 6) {
            if (s.entries.empty()) s.list = item;
            valid(s.list == item);
            if (item || s.entries.empty()) s.entries.emplace_back();
        } else {
            valid(indent == 8 && !item && s.list);
        }
        add_once(s.entries.back(), f);
    }
    valid(ended);
    return kernels;
}

void check_execution_env(const Entry& env, const KernelAbi& abi) {
    for (const auto& [key, value] : env) {
        // spill_size, spill_mem_size, spill_memory_size and so on: releases differ in the spelling.
        if (key.ends_with("_size") &&
            (key.starts_with("spill_") || key.starts_with("private_") || key.starts_with("scratch_")))
            valid(number(value) == 0);
        else  // fields of IGC's schema that need nothing from the caller; stack calls, printf and so on are not here
            valid(one_of(key, {"barrier_count", "disable_mid_thread_preemption", "eu_thread_count", "generate_local_id",
                               "grf_count", "has_4gb_buffers", "has_dpas", "has_fence_for_image_access",
                               "has_global_atomics", "has_no_stateless_write", "indirect_stateless_count",
                               "inline_data_payload_size", "offset_to_skip_per_thread_data_load",
                               "offset_to_skip_set_ffid_gp", "quantum_partition_dimension", "quantum_size",
                               "quantum_walk_order", "require_disable_eufusion", "required_sub_group_size",
                               "required_work_group_size", "simd_size", "slm_size",
                               "subgroup_independent_forward_progress", "thread_scheduling_mode",
                               "work_group_walk_order_dimensions"}));
        if (key.ends_with("_count") || key == "slm_size") number(value);
    }
    // An ESIMD image compiled as SIMT (or the reverse) keeps the same explicit argument list.
    const int simd = number_of(env, "simd_size");
    valid(simd > 0 && simd == static_cast<int>(abi.simd_size) && abi.group_size % simd == 0);
    const int subgroup = number_of(env, "required_sub_group_size");
    valid(subgroup == -1 || subgroup == simd);
    // ESIMD images do not record the required size, so there only the facade enforces it.
    const std::string_view* const group = find(env, "required_work_group_size");
    valid(group ? number_list(*group) == std::vector<int>{static_cast<int>(abi.group_size), 1, 1} : abi.esimd);
}

// The whole payload: every argument exactly once, with its kind, size and byte offset, and nothing else. Level Zero
// sets arguments by index, but a payload that is laid out differently is one nobody has reviewed.
void check_payload(const std::vector<Entry>& payload, const KernelAbi& abi) {
    const int begin = abi.esimd ? kEsimdExplicitBegin : 0;
    const int pointers = static_cast<int>(abi.pointers), explicit_args = pointers + static_cast<int>(abi.scalars);
    std::vector<bool> seen_explicit(explicit_args), seen_implicit(abi.esimd ? std::size(kEsimdImplicit) : 0);
    const auto once = [](std::vector<bool>& seen, size_t i) {
        valid(i < seen.size() && !seen[i]);
        seen[i] = true;
    };
    for (const Entry& e : payload) {
        const std::string_view type = text_of(e, "arg_type");
        const int index = number_of(e, "arg_index"), offset = number_of(e, "offset"), size = number_of(e, "size");
        if (index < 0) {
            for (const Field& f : e) valid(one_of(f.key, {"arg_type", "offset", "size"}));
            const auto* const known = std::find_if(std::begin(kEsimdImplicit), std::end(kEsimdImplicit),
                                                   [&](const ImplicitArg& a) { return a.type == type; });
            once(seen_implicit, static_cast<size_t>(known - kEsimdImplicit));  // past the end for a SIMT kernel
            valid(offset == known->offset && size == known->size);
            continue;
        }
        once(seen_explicit, static_cast<size_t>(index));
        for (const Field& f : e)
            valid(one_of(f.key, {"arg_type", "offset", "size", "arg_index", "source_offset"}) ||
                  (index < pointers && one_of(f.key, {"addrmode", "addrspace", "access_type"})));
        valid(number_of(e, "source_offset") <= 0);  // absent or 0: no argument is a piece of a struct
        if (index < pointers) {
            valid(type == "arg_bypointer" && size == 8 && offset == begin + 8 * index);
            valid(text_of(e, "addrmode") == "stateless" && text_of(e, "addrspace") == "global");
            valid(one_of(text_of(e, "access_type"), {"readwrite", "readonly", "writeonly"}));
        } else {
            valid(type == "arg_byvalue" && size == 4 && offset == begin + 8 * pointers + 4 * (index - pointers));
        }
    }
    for (const std::vector<bool>* seen : {&seen_explicit, &seen_implicit})
        valid(std::find(seen->begin(), seen->end(), false) == seen->end());
}

// The local ids the hardware thread starts with; the driver writes them, so only their kind and extent matter.
void check_per_thread_payload(const std::vector<Entry>& entries, const KernelAbi& abi) {
    valid(entries.size() == 1);
    const Entry& e = entries[0];
    for (const Field& f : e) valid(one_of(f.key, {"arg_type", "offset", "size"}));
    const int size = number_of(e, "size");
    valid(number_of(e, "offset") == 0);
    if (abi.esimd) {
        valid(text_of(e, "arg_type") == "packed_local_ids" && size == 6);  // three 16-bit ids
    } else {
        const int per_dimension = static_cast<int>(abi.simd_size) * 2;  // a 16-bit id per lane, for 1 to 3 dimensions
        valid(text_of(e, "arg_type") == "local_id" && size > 0 && size <= 3 * per_dimension && size % per_dimension == 0);
    }
}

void check_contract(const KernelInfo& kernel, const KernelAbi& abi) {
    bool env = false, payload = false, per_thread = false;
    for (const Section& s : kernel.sections) {
        if (s.key == "execution_env") {
            valid(!s.list && s.entries.size() == 1);
            check_execution_env(s.entries[0], abi);
            env = true;
        } else if (s.key == "payload_arguments") {
            valid(s.list);
            check_payload(s.entries, abi);
            payload = true;
        } else if (s.key == "per_thread_payload_arguments") {
            valid(s.list);
            check_per_thread_payload(s.entries, abi);
            per_thread = true;
        } else {  // no binding tables, no per-thread memory buffers, no inline samplers
            valid(s.key == "user_attributes" && !s.list && s.entries.size() == 1);
            for (const auto& [key, value] : s.entries[0]) {
                valid(one_of(key, {"reqd_work_group_size", "intel_reqd_sub_group_size", "reqd_sub_group_size"}));
                if (key == "reqd_work_group_size")
                    valid(number_list(value) == std::vector<int>{static_cast<int>(abi.group_size), 1, 1});
                if (one_of(key, {"intel_reqd_sub_group_size", "reqd_sub_group_size"}))
                    valid(number(value) == static_cast<int>(abi.simd_size));
            }
        }
    }
    valid(env && payload && per_thread);
}

uint32_t check_zebin(const uint8_t* zebin, size_t bytes) {
    require(zebin && bytes, ARCANE_TB_ERR_INVALID_ARG);
    uint32_t kernels = 0, simt = 0, esimd = 0;
    for (const KernelInfo& kernel : parse_ze_info(ze_info_text(zebin, bytes))) {
        bool known = false;
        for (const KernelAbi& abi : kAbi) {
            if (kernel.name != abi.name) continue;
            known = true;
            check_contract(kernel, abi);
            kernels |= abi.mask;
            ++(abi.esimd ? esimd : simt);
            break;
        }
        valid(known || !kernel.name.starts_with("__sycl_kernel_arcane_tb_"));
    }
    require(kernels != 0, ARCANE_TB_ERR_KERNEL_MISSING);
    valid(simt == 0 || esimd == 0);  // sycl-post-link always splits them, so nobody has reviewed such an image
    return kernels;
}

}  // namespace

// ---- objects ------------------------------------------------------------------------------------

struct arcane_tb_module {
    arcane_tb_l0_ops_t l0{};
    void* loader = nullptr;  // only when the library opened it
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    ze_module_handle_t module = nullptr;
    uint32_t kernels = 0;
    uint64_t compute_ordinals = 0;  // bit i: queue group i can run kernels
    std::atomic<uint32_t> plans{0};

    ze_result_t close() {
        const ze_module_handle_t m = std::exchange(module, nullptr);
        const ze_result_t r = m ? l0.zeModuleDestroy(m) : ZE_RESULT_SUCCESS;
        if (void* const h = std::exchange(loader, nullptr)) dlclose(h);
        return r;
    }
    ~arcane_tb_module() { close(); }
};

// Shape and scalars are fixed at creation. The mutex only guards the Level Zero kernel object, which carries the
// pointer arguments between setting them and recording the launch.
struct arcane_tb_plan {
    arcane_tb_module& owner;
    const Op op;
    ze_kernel_handle_t kernel = nullptr;
    ze_group_count_t groups{0, 1, 1};
    size_t bytes[kMaxPointers] = {};  // extent of each pointer argument
    std::mutex lock;
    bool unusable = false;  // the kernel object may still hold a caller's pointer

    arcane_tb_plan(arcane_tb_module& m, Op o) : owner(m), op(o) { owner.plans.fetch_add(1); }
    ze_result_t close() {
        const ze_kernel_handle_t k = std::exchange(kernel, nullptr);
        return k ? owner.l0.zeKernelDestroy(k) : ZE_RESULT_SUCCESS;
    }
    ~arcane_tb_plan() {
        close();
        owner.plans.fetch_sub(1);
    }
};

namespace {

// ---- setup --------------------------------------------------------------------------------------

void load_ops(arcane_tb_module& m, const arcane_tb_l0_ops_t* given) {
    if (given) {
        // Prefix-extensible vtable: accept any struct_size >= our known prefix and never touch trailing fields.
        require(given->struct_size >= sizeof m.l0, ARCANE_TB_ERR_ABI_MISMATCH);
        std::memcpy(&m.l0, given, sizeof m.l0);
#define TIER_B_REQUIRE(fn) require(m.l0.fn != nullptr, ARCANE_TB_ERR_INVALID_ARG);
        TIER_B_L0_FUNCTIONS(TIER_B_REQUIRE)
        return;
    }
    // The caller already has a context, so this is normally one more reference to the loader in use.
    m.loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
    require(m.loader != nullptr, ARCANE_TB_ERR_L0_RUNTIME);
    m.l0.struct_size = sizeof m.l0;
#define TIER_B_LOAD(fn)                                                       \
    m.l0.fn = reinterpret_cast<decltype(m.l0.fn)>(dlsym(m.loader, #fn));      \
    require(m.l0.fn != nullptr, ARCANE_TB_ERR_L0_RUNTIME);
    TIER_B_L0_FUNCTIONS(TIER_B_LOAD)
}

uint64_t compute_ordinals(const arcane_tb_module& m) {
    uint32_t n = 0;
    ze(m.l0.zeDeviceGetCommandQueueGroupProperties(m.device, &n, nullptr));
    std::vector<ze_command_queue_group_properties_t> groups(
        n, described<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
    ze(m.l0.zeDeviceGetCommandQueueGroupProperties(m.device, &n, groups.data()));
    uint64_t mask = 0;
    for (size_t i = 0; i < groups.size() && i < 64; ++i)
        if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) mask |= uint64_t{1} << i;
    return mask;
}

// Creates the plan's kernel object, checks what the driver says about it and fixes its group size.
void open_kernel(arcane_tb_plan& p) {
    const arcane_tb_l0_ops_t& l0 = p.owner.l0;
    const KernelAbi& abi = kAbi[p.op];
    auto desc = described<ze_kernel_desc_t>(ZE_STRUCTURE_TYPE_KERNEL_DESC);
    desc.pKernelName = abi.name;
    ze(l0.zeKernelCreate(p.owner.module, &desc, &p.kernel));
    auto props = described<ze_kernel_properties_t>(ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
    ze(l0.zeKernelGetProperties(p.kernel, &props));
    valid(props.numKernelArgs == abi.pointers + abi.scalars);
    valid(props.spillMemSize == 0 && props.privateMemSize == 0);
    valid(props.requiredGroupSizeX == 0 || props.requiredGroupSizeX == abi.group_size);  // 0: not recorded
    valid(props.requiredGroupSizeY <= 1 && props.requiredGroupSizeZ <= 1);
    ze(l0.zeKernelSetGroupSize(p.kernel, abi.group_size, 1, 1));
}

template <class T>
void set_scalar(arcane_tb_plan& p, uint32_t nth, T value) {
    static_assert(sizeof value == 4);
    ze(p.owner.l0.zeKernelSetArgumentValue(p.kernel, kAbi[p.op].pointers + nth, sizeof value, &value));
}

// fill(plan) sets the scalars, the group count and the extents.
template <class Fill>
Status create_plan(arcane_tb_module* m, Op op, bool scalars_ok, bool shape_ok, arcane_tb_plan** out, Fill&& fill) {
    if (!out) return ARCANE_TB_ERR_INVALID_ARG;
    *out = nullptr;
    if (!m || !scalars_ok) return ARCANE_TB_ERR_INVALID_ARG;
    if (!shape_ok) return ARCANE_TB_ERR_SHAPE;
    if (!(m->kernels & kAbi[op].mask)) return ARCANE_TB_ERR_KERNEL_MISSING;
    return guarded([&] {
        auto p = std::make_unique<arcane_tb_plan>(*m, op);
        open_kernel(*p);
        fill(*p);
        *out = p.release();
    });
}

bool eps_ok(float eps) { return std::isfinite(eps) && eps > 0.0f; }

// ---- append: no allocation, no exception, no call that waits for the GPU on an asynchronous list -----

struct Operand {
    const void* ptr;
    bool written;
};

struct Launch {
    const Operand* operands;  // in argument order
    ze_command_list_handle_t list;
    ze_event_handle_t signal;
    uint32_t num_waits;
    ze_event_handle_t* waits;
};

// Compares distances, because an end address could wrap.
bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa < pb ? na > pb - pa : nb > pa - pb;
}

Status check_event(const arcane_tb_module& m, ze_event_handle_t event) {
    ze_event_pool_handle_t pool = nullptr;
    ze_result_t r = m.l0.zeEventGetEventPool(event, &pool);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    if (!pool) return ARCANE_TB_ERR_AFFINITY;  // its context cannot be shown
    ze_context_handle_t context = nullptr;
    r = m.l0.zeEventPoolGetContextHandle(pool, &context);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    return context == m.context ? ARCANE_TB_OK : ARCANE_TB_ERR_AFFINITY;
}

Status check_list(const arcane_tb_module& m, ze_command_list_handle_t list) {
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    uint32_t ordinal = 0;
    ze_result_t r = m.l0.zeCommandListGetContextHandle(list, &context);
    if (r == ZE_RESULT_SUCCESS) r = m.l0.zeCommandListGetDeviceHandle(list, &device);
    if (r == ZE_RESULT_SUCCESS) r = m.l0.zeCommandListGetOrdinal(list, &ordinal);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    const bool compute = ordinal < 64 && (m.compute_ordinals >> ordinal & 1);
    return context == m.context && device == m.device && compute ? ARCANE_TB_OK : ARCANE_TB_ERR_AFFINITY;
}

Status check_usm(const arcane_tb_module& m, const void* ptr, size_t bytes) {
    auto props = described<ze_memory_allocation_properties_t>(ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES);
    ze_device_handle_t device = nullptr;
    ze_result_t r = m.l0.zeMemGetAllocProperties(m.context, ptr, &props, &device);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    switch (props.type) {
        case ZE_MEMORY_TYPE_HOST: break;
        case ZE_MEMORY_TYPE_DEVICE:
        case ZE_MEMORY_TYPE_SHARED:  // without an owner nothing says that this device may use it
            if (device != m.device) return ARCANE_TB_ERR_AFFINITY;
            break;
        default: return ARCANE_TB_ERR_AFFINITY;  // ZE_MEMORY_TYPE_UNKNOWN: ordinary memory, or another context's
    }
    void* base = nullptr;
    size_t size = 0;
    r = m.l0.zeMemGetAddressRange(m.context, ptr, &base, &size);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    if (!base) return ARCANE_TB_ERR_AFFINITY;  // known to the driver, but not as memory of this context
    const size_t skip = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    return skip <= size && bytes <= size - skip ? ARCANE_TB_OK : ARCANE_TB_ERR_SHAPE;
}

// Everything that can be refused, without touching the kernel object or the list. Local checks come first.
Status validate(const arcane_tb_plan& p, const Launch& c) {
    const arcane_tb_module& m = p.owner;
    const uint32_t n = kAbi[p.op].pointers;
    if (!c.list || (c.num_waits && !c.waits)) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < c.num_waits; ++i)
        if (!c.waits[i] || c.waits[i] == c.signal) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n; ++i)
        if (!c.operands[i].ptr) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n; ++i)
        if (reinterpret_cast<uintptr_t>(c.operands[i].ptr) % tb::kBufferAlign) return ARCANE_TB_ERR_ALIGNMENT;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j)
            if ((c.operands[i].written || c.operands[j].written) &&
                overlap(c.operands[i].ptr, p.bytes[i], c.operands[j].ptr, p.bytes[j]))
                return ARCANE_TB_ERR_OVERLAP;

    Status s = check_list(m, c.list);
    if (s == ARCANE_TB_OK && c.signal) s = check_event(m, c.signal);
    for (uint32_t i = 0; s == ARCANE_TB_OK && i < c.num_waits; ++i) s = check_event(m, c.waits[i]);
    for (uint32_t i = 0; s == ARCANE_TB_OK && i < n; ++i) s = check_usm(m, c.operands[i].ptr, p.bytes[i]);
    return s;
}

Status append(arcane_tb_plan* plan, Op op, const Launch& c) noexcept {
    if (!plan || plan->op != op) return ARCANE_TB_ERR_INVALID_ARG;
    arcane_tb_plan& p = *plan;
    if (const Status s = validate(p, c); s != ARCANE_TB_OK) return s;

    const arcane_tb_l0_ops_t& l0 = p.owner.l0;
    const uint32_t n = kAbi[op].pointers;
    const std::lock_guard<std::mutex> hold(p.lock);
    if (p.unusable) return ARCANE_TB_ERR_L0_RUNTIME;
    ze_result_t r = ZE_RESULT_SUCCESS;
    for (uint32_t i = 0; r == ZE_RESULT_SUCCESS && i < n; ++i)
        r = l0.zeKernelSetArgumentValue(p.kernel, i, sizeof(void*), &c.operands[i].ptr);
    if (r == ZE_RESULT_SUCCESS)
        r = l0.zeCommandListAppendLaunchKernel(c.list, p.kernel, &p.groups, c.signal, c.num_waits,
                                               c.num_waits ? c.waits : nullptr);
    // The list has captured the arguments, or never will. Either way the kernel object must not keep the caller's
    // buffers, so every pointer is cleared on every way out, also after one of the clears failed.
    for (uint32_t i = 0; i < n; ++i)
        if (l0.zeKernelSetArgumentValue(p.kernel, i, sizeof(void*), nullptr) != ZE_RESULT_SUCCESS) p.unusable = true;
    return status_of(r);
}

}  // namespace

// ---- exported functions ---------------------------------------------------------------------------

const char* arcane_tb_status_string(arcane_tb_status_t status) {
    switch (status) {
        case ARCANE_TB_OK: return "ok";
        case ARCANE_TB_ERR_INVALID_ARG: return "invalid argument";
        case ARCANE_TB_ERR_ALIGNMENT: return "buffer is not 64-byte aligned";
        case ARCANE_TB_ERR_OVERLAP: return "output overlaps another operand";
        case ARCANE_TB_ERR_AFFINITY: return "object belongs to another context, device or queue kind";
        case ARCANE_TB_ERR_SHAPE: return "unsupported shape or buffer too small";
        case ARCANE_TB_ERR_KERNEL_MISSING: return "kernel is not in the module";
        case ARCANE_TB_ERR_ABI_MISMATCH: return "module does not match the kernel contract";
        case ARCANE_TB_ERR_L0_RUNTIME: return "Level Zero call failed";
        case ARCANE_TB_ERR_OUT_OF_MEMORY: return "out of memory";
    }
    return "unknown status";
}

arcane_tb_status_t arcane_tb_zebin_check(const uint8_t* zebin, size_t zebin_bytes, uint32_t* out_kernels) {
    if (out_kernels) *out_kernels = 0;
    return guarded([&] {
        const uint32_t kernels = check_zebin(zebin, zebin_bytes);
        if (out_kernels) *out_kernels = kernels;
    });
}

arcane_tb_status_t arcane_tb_module_create(const arcane_tb_l0_ops_t* ops_or_null, void* ze_context, void* ze_device,
                                           const uint8_t* zebin, size_t zebin_bytes,
                                           arcane_tb_module_t** out_module) {
    if (!out_module) return ARCANE_TB_ERR_INVALID_ARG;
    *out_module = nullptr;
    if (!ze_context || !ze_device) return ARCANE_TB_ERR_INVALID_ARG;
    return guarded([&] {
        auto m = std::make_unique<arcane_tb_module>();
        m->context = static_cast<ze_context_handle_t>(ze_context);
        m->device = static_cast<ze_device_handle_t>(ze_device);
        m->kernels = check_zebin(zebin, zebin_bytes);
        load_ops(*m, ops_or_null);
        m->compute_ordinals = compute_ordinals(*m);
        auto desc = described<ze_module_desc_t>(ZE_STRUCTURE_TYPE_MODULE_DESC);
        desc.format = ZE_MODULE_FORMAT_NATIVE;
        desc.inputSize = zebin_bytes;
        desc.pInputModule = zebin;
        ze(m->l0.zeModuleCreate(m->context, m->device, &desc, &m->module, nullptr));
        for (uint32_t op = 0; op < kOps; ++op) {
            if (!(m->kernels & kAbi[op].mask)) continue;
            arcane_tb_plan probe(*m, static_cast<Op>(op));
            open_kernel(probe);
            require(probe.close() == ZE_RESULT_SUCCESS, ARCANE_TB_ERR_L0_RUNTIME);
        }
        *out_module = m.release();
    });
}

arcane_tb_status_t arcane_tb_module_kernels(const arcane_tb_module_t* module, uint32_t* out_kernels) {
    if (!module || !out_kernels) return ARCANE_TB_ERR_INVALID_ARG;
    *out_kernels = module->kernels;
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_module_destroy(arcane_tb_module_t* module) {
    if (!module) return ARCANE_TB_OK;
    if (module->plans.load() != 0) return ARCANE_TB_ERR_INVALID_ARG;
    const ze_result_t r = module->close();
    delete module;
    return status_of(r);
}

arcane_tb_status_t arcane_tb_plan_create_rms_norm(arcane_tb_module_t* module, uint32_t rows, uint32_t k, float eps,
                                                  arcane_tb_plan_t** out_plan) {
    return create_plan(module, kRms, eps_ok(eps), tb::rms_shape_ok(rows, k), out_plan, [&](arcane_tb_plan& p) {
        const size_t row = size_t{k} * sizeof(float), all = row * rows;
        p.groups.groupCountX = rows;
        p.bytes[0] = p.bytes[2] = all;
        p.bytes[1] = row;
        set_scalar(p, 0, eps);
        set_scalar(p, 1, k);
    });
}

arcane_tb_status_t arcane_tb_plan_create_vec_scale_add(arcane_tb_module_t* module, uint32_t n, float alpha,
                                                       arcane_tb_plan_t** out_plan) {
    return create_plan(module, kVec, std::isfinite(alpha), tb::vec_shape_ok(n), out_plan, [&](arcane_tb_plan& p) {
        p.groups.groupCountX = n / (tb::kVecTile * tb::kVecWg);
        p.bytes[0] = p.bytes[1] = p.bytes[2] = size_t{n} * sizeof(float);
        set_scalar(p, 0, alpha);
    });
}

arcane_tb_status_t arcane_tb_plan_create_fused_residual_rms_norm(arcane_tb_module_t* module, uint32_t rows, uint32_t k,
                                                                 float alpha, float eps, arcane_tb_plan_t** out_plan) {
    const bool scalars_ok = std::isfinite(alpha) && eps_ok(eps);
    return create_plan(module, kFused, scalars_ok, tb::fused_shape_ok(rows, k), out_plan, [&](arcane_tb_plan& p) {
        const size_t row = size_t{k} * sizeof(float), all = row * rows;
        p.groups.groupCountX = rows;
        p.bytes[0] = p.bytes[1] = p.bytes[3] = p.bytes[4] = all;
        p.bytes[2] = row;
        set_scalar(p, 0, alpha);
        set_scalar(p, 1, eps);
        set_scalar(p, 2, k);
    });
}

arcane_tb_status_t arcane_tb_plan_workspace_bytes(const arcane_tb_plan_t* plan, size_t* out_bytes) {
    if (!plan || !out_bytes) return ARCANE_TB_ERR_INVALID_ARG;
    constexpr size_t bytes[kOps] = {tb::rms_norm_row_workspace_bytes(), tb::vec_scale_add_workspace_bytes(),
                                    tb::fused_residual_rms_norm_workspace_bytes()};
    *out_bytes = bytes[plan->op];
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_plan_destroy(arcane_tb_plan_t* plan) {
    if (!plan) return ARCANE_TB_OK;
    const ze_result_t r = plan->close();
    delete plan;
    return status_of(r);
}

arcane_tb_status_t arcane_tb_append_rms_norm(arcane_tb_plan_t* plan, ze_command_list_handle_t list, const float* x,
                                             const float* gamma, float* out, ze_event_handle_t signal_event,
                                             uint32_t num_wait_events, ze_event_handle_t* wait_events) {
    const Operand operands[] = {{x, false}, {gamma, false}, {out, true}};
    return append(plan, kRms, {operands, list, signal_event, num_wait_events, wait_events});
}

arcane_tb_status_t arcane_tb_append_vec_scale_add(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                  const float* x, const float* y, float* out,
                                                  ze_event_handle_t signal_event, uint32_t num_wait_events,
                                                  ze_event_handle_t* wait_events) {
    const Operand operands[] = {{x, false}, {y, false}, {out, true}};
    return append(plan, kVec, {operands, list, signal_event, num_wait_events, wait_events});
}

arcane_tb_status_t arcane_tb_append_fused_residual_rms_norm(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                            const float* x, const float* residual, const float* gamma,
                                                            float* y_resid, float* out, ze_event_handle_t signal_event,
                                                            uint32_t num_wait_events, ze_event_handle_t* wait_events) {
    const Operand operands[] = {{x, false}, {residual, false}, {gamma, false}, {y_resid, true}, {out, true}};
    return append(plan, kFused, {operands, list, signal_event, num_wait_events, wait_events});
}
