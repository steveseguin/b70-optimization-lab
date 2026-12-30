// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Internal to the Tier B facades (arcane_tier_b_v0.cpp, arcane_tier_b_q8p.cpp): the .zebin contract check and the calls
// around Level Zero that both need. Never installed, no SYCL, no link dependency on the Level Zero loader.
//
// Three things that change for different reasons are kept apart:
//
//   Layer 1  Host C ABI            the public headers arcane_tier_b_v0.h and arcane_tier_b_q8p.h. C99, frozen numbers.
//   Layer 2  LogicalKernelSpec     what an operation is, whatever compiled it: arguments, group, SLM, barrier.
//   Layer 3  CompilerZebinFingerprint
//                                  how one compiler writes such a kernel into .ze_info: symbol prefix, implicit
//                                  arguments, byte offsets, GRF count.
//
// A KernelContract joins layers 2 and 3: one operation and the fingerprints that have been reviewed for it. A new
// compiler encoding is a new fingerprint in that list; the operation and the C ABI stay as they are.
//
// Everything is inline in a hidden namespace. Both facades can be linked into one program, and neither shared library
// exports any of it.
#ifndef ARCANE_TIER_B_ZEBIN_ABI_HPP
#define ARCANE_TIER_B_ZEBIN_ABI_HPP

#include "../../include/tier_b/arcane_tier_b_v0.h"  // layer 1: status codes and the Level Zero table, shared by both

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <bit>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef ARCANE_TB_HIDDEN
#if defined(__GNUC__) || defined(__clang__)
#define ARCANE_TB_HIDDEN __attribute__((visibility("hidden")))
#else
#define ARCANE_TB_HIDDEN
#endif
#endif

namespace arcane_tb_internal ARCANE_TB_HIDDEN {

using Status = arcane_tb_status_t;

static_assert(sizeof(void*) == 8 && sizeof(size_t) == 8, "the kernels take 64-bit pointers");

// ==== layer 2: logical kernel contract ===============================================================

inline constexpr uint32_t kMaxPointers = 8;

// Arguments are global USM pointers first, then 4-byte scalars. The group is group_size x 1 x 1.
struct LogicalKernelSpec {
    std::string_view name;       // without the prefix a compiler adds
    uint32_t op = 0;             // the facade's own number of the operation
    uint32_t op_mask = 0;        // ARCANE_TB_KERNEL_*
    uint32_t pointers = 0;
    uint32_t scalars = 0;
    uint32_t group_size = 0;
    uint32_t simd_size = 0;      // 1 for ESIMD
    uint32_t min_slm_bytes = 0;
    bool needs_barrier = false;  // a hardware barrier: only a group of more than one hardware thread has one

    // Holds for every operation: no spill, private or scratch memory and no per-thread memory buffer.
    static constexpr int kHiddenMemoryBytes = 0;
};

// ==== layer 3: compiler fingerprints =================================================================

struct ImplicitArg {
    std::string_view type;
    int offset, size;
};

enum class LocalIds {
    kPerLane,  // "local_id": a 16-bit id per lane, for 1 to 3 dimensions
    kPacked,   // "packed_local_ids": three 16-bit ids
};

struct CompilerZebinFingerprint {
    std::string_view profile_name;
    std::string_view symbol_prefix;
    std::span<const ImplicitArg> implicit_args;  // exactly these; the driver fills them
    int explicit_arg_base_offset;                // pointers from here, 8 bytes each, then scalars, 4 bytes each
    int required_grf_count;                      // 0: any positive count
    bool require_wg_size_in_zeinfo;              // false: may be absent, but a recorded size must still be right
    LocalIds local_ids;
};

// arcane_tb_rms_norm_row and arcane_tb_fused_residual_rms_norm, ocloc 26.22 and 26.44.
inline constexpr CompilerZebinFingerprint kIcpx2026Simt{
    "icpx-2026-simt", "__sycl_kernel_", {}, 0, 0, true, LocalIds::kPerLane};

// arcane_tb_vec_scale_add, ocloc 26.22 and 26.44. zeKernelSetGroupSize provides local_size; private_base_stateless
// stays unused because there is no private memory. The image does not record the group size.
inline constexpr ImplicitArg kEsimdFunctorImplicit[] = {{"local_size", 0, 12}, {"private_base_stateless", 16, 8}};
inline constexpr CompilerZebinFingerprint kIcpx2026EsimdFunctor{
    "icpx-2026-esimd-functor", "__sycl_kernel_", kEsimdFunctorImplicit, 24, 0, false, LocalIds::kPacked};

// All Q8 planar kernels, icpx 2026.3.0 and ocloc 26.44.40734.11.
inline constexpr ImplicitArg kEsimdFreeFnImplicit[] = {{"private_base_stateless", 0, 8}};
inline constexpr CompilerZebinFingerprint kIcpx2026EsimdFreeFn{
    "icpx-2026-esimd-free-fn", "__sycl_kernel_", kEsimdFreeFnImplicit, 8, 128, false, LocalIds::kPacked};

// An OpenCL C 3.0 kernel that has reqd_work_group_size and intel_reqd_sub_group_size and reads no global offset or
// size, so that it needs no implicit argument. PROVISIONAL: written from the .ze_info format, not from a compiled
// image, and therefore in no contract. Compare it with real ocloc output before listing it for an operation.
inline constexpr CompilerZebinFingerprint kOpenClC30{
    "opencl-c-30", "", {}, 0, 0, true, LocalIds::kPerLane};

inline constexpr const CompilerZebinFingerprint* kKnownFingerprints[] = {&kIcpx2026Simt, &kIcpx2026EsimdFunctor,
                                                                         &kIcpx2026EsimdFreeFn, &kOpenClC30};

// Layers 2 and 3 joined. Fingerprints are compared by address.
struct KernelContract {
    LogicalKernelSpec spec;
    std::span<const CompilerZebinFingerprint* const> allowed;
};

// ==== failures =======================================================================================

// Setup code reports a failure by throwing this; it never leaves an exported function.
struct Failure {
    Status status;
};
[[noreturn]] inline void fail(Status s) { throw Failure{s}; }
inline void require(bool ok, Status s) {
    if (!ok) fail(s);
}
// Everything malformed or off contract in a .zebin.
inline void valid(bool ok) { require(ok, ARCANE_TB_ERR_ABI_MISMATCH); }

inline Status status_of(ze_result_t r) {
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
inline void ze(ze_result_t r) { require(r == ZE_RESULT_SUCCESS, status_of(r)); }

inline const char* status_text(Status status) {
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

// ==== .ze_info reader ================================================================================
// Level Zero reports only the argument count, so sizes, kinds and implicit arguments come from the module file.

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

inline std::string_view ze_info_text(const uint8_t* elf, size_t bytes) {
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
        if (count == 0) count = read(table + 32, uint64_t{});       // sh[0].sh_size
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

inline std::string_view trimmed(std::string_view s) {
    const size_t from = s.find_first_not_of(' ');
    if (from == s.npos) return {};
    return s.substr(from, s.find_last_not_of(' ') - from + 1);
}

// Digits only, so "128 # comment" and "-1" are refused.
inline int number(std::string_view s) {
    int v = 0;
    const auto [stop, error] = std::from_chars(s.data(), s.data() + s.size(), v);
    valid(error == std::errc{} && stop == s.data() + s.size() && v >= 0);
    return v;
}

// Whether s is "[ x, 1, 1 ]". Text that is no list of numbers fails.
inline bool is_group_size(std::string_view s, uint32_t x) {
    valid(s.size() >= 2 && s.front() == '[' && s.back() == ']');
    s = s.substr(1, s.size() - 2);
    const int want[3] = {static_cast<int>(x), 1, 1};
    bool same = true;
    for (size_t i = 0;; ++i) {
        const size_t comma = s.find(',');
        const int v = number(trimmed(s.substr(0, comma)));
        same &= i < 3 && v == want[i];
        if (comma == s.npos) return same && i == 2;
        s.remove_prefix(comma + 1);
    }
}

inline bool one_of(std::string_view s, std::initializer_list<std::string_view> all) {
    return std::find(all.begin(), all.end(), s) != all.end();
}

// "key:" or "key: value"
inline Field field(std::string_view body) {
    const size_t colon = body.find(':');
    valid(colon != body.npos && colon != 0 && (colon + 1 == body.size() || body[colon + 1] == ' '));
    const std::string_view key = body.substr(0, colon);
    valid(key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == key.npos);
    return {key, trimmed(body.substr(colon + 1))};
}
inline void add_once(Entry& entry, const Field& f) {
    for (const Field& have : entry) valid(have.key != f.key);
    entry.push_back(f);
}
inline const std::string_view* find(const Entry& entry, std::string_view key) {
    for (const Field& f : entry)
        if (f.key == key) return &f.value;
    return nullptr;
}
inline std::string_view text_of(const Entry& entry, std::string_view key) {
    const std::string_view* const v = find(entry, key);
    return v ? *v : std::string_view{};
}
inline int number_of(const Entry& entry, std::string_view key) {  // -1 when absent
    const std::string_view* const v = find(entry, key);
    return v ? number(*v) : -1;
}

// Reads the regular block layout ocloc writes: a document from "---" to "...", kernels at two spaces, their sections
// at four, fields at six and, inside list entries, eight. Every line has to fit, and a repeated key, section or kernel
// is refused rather than resolved. The top-level sections after `kernels` describe source-level argument names and
// costs; their lines are checked for form only.
inline std::vector<KernelInfo> parse_ze_info(std::string_view text) {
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

inline const Section* find(const KernelInfo& kernel, std::string_view key) {
    for (const Section& s : kernel.sections)
        if (s.key == key) return &s;
    return nullptr;
}
// The fields of a section that is no list.
inline const Entry& fields_of(const Section* s) {
    valid(s && !s->list && s->entries.size() == 1);
    return s->entries[0];
}
inline const std::vector<Entry>& list_of(const Section* s) {
    valid(s && s->list);
    return s->entries;
}

// ==== checking a kernel ==============================================================================

// spill_size, spill_mem_size, spill_memory_size and so on: releases differ in the spelling.
inline bool is_hidden_memory(std::string_view key) {
    return key.ends_with("_size") &&
           (key.starts_with("spill_") || key.starts_with("private_") || key.starts_with("scratch_"));
}

// Layer 2: what the kernel is, in fields that mean the same whichever compiler wrote them.
inline void check_logical(const KernelInfo& kernel, const LogicalKernelSpec& spec) {
    const Entry& env = fields_of(find(kernel, "execution_env"));
    for (const auto& [key, value] : env)
        if (is_hidden_memory(key)) valid(number(value) == LogicalKernelSpec::kHiddenMemoryBytes);
    valid(!find(kernel, "per_thread_memory_buffers"));

    // An ESIMD image compiled as SIMT (or the reverse) keeps the same explicit argument list.
    const int simd = static_cast<int>(spec.simd_size);
    valid(simd > 0 && number_of(env, "simd_size") == simd && spec.group_size % spec.simd_size == 0);
    const int subgroup = number_of(env, "required_sub_group_size");
    valid(subgroup == -1 || subgroup == simd);
    if (const std::string_view* const group = find(env, "required_work_group_size"))
        valid(is_group_size(*group, spec.group_size));
    if (spec.min_slm_bytes) valid(number_of(env, "slm_size") >= static_cast<int>(spec.min_slm_bytes));
    if (spec.needs_barrier) valid(number_of(env, "barrier_count") >= 1);

    if (const Section* const attributes = find(kernel, "user_attributes"))
        for (const auto& [key, value] : fields_of(attributes)) {
            valid(one_of(key, {"reqd_work_group_size", "intel_reqd_sub_group_size", "reqd_sub_group_size"}));
            valid(key == "reqd_work_group_size" ? is_group_size(value, spec.group_size) : number(value) == simd);
        }
}

inline void check_env_encoding(const Entry& env, const CompilerZebinFingerprint& fp) {
    for (const auto& [key, value] : env) {
        // Fields of IGC's schema that need nothing from the caller; stack calls, printf and so on are not here.
        valid(is_hidden_memory(key) ||
              one_of(key, {"barrier_count", "disable_mid_thread_preemption", "eu_thread_count", "generate_local_id",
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
    const int grf = number_of(env, "grf_count");
    valid(fp.required_grf_count ? grf == fp.required_grf_count : grf > 0);
    valid(find(env, "required_work_group_size") || !fp.require_wg_size_in_zeinfo);
}

// The whole payload: every argument exactly once, with its kind, size and byte offset, and nothing else. Level Zero
// sets arguments by index, but a payload that is laid out differently is one nobody has reviewed.
inline void check_payload(const std::vector<Entry>& payload, const LogicalKernelSpec& spec,
                          const CompilerZebinFingerprint& fp) {
    const int begin = fp.explicit_arg_base_offset;
    const int pointers = static_cast<int>(spec.pointers), explicit_args = pointers + static_cast<int>(spec.scalars);
    const int implicit_args = static_cast<int>(fp.implicit_args.size());
    valid(explicit_args < 32 && implicit_args < 32);
    uint32_t seen_explicit = 0, seen_implicit = 0;
    const auto once = [](uint32_t& seen, int i, int count) {
        valid(i < count && !(seen >> i & 1));
        seen |= 1u << i;
    };
    for (const Entry& e : payload) {
        const std::string_view type = text_of(e, "arg_type");
        const int index = number_of(e, "arg_index"), offset = number_of(e, "offset"), size = number_of(e, "size");
        if (index < 0) {
            for (const Field& f : e) valid(one_of(f.key, {"arg_type", "offset", "size"}));
            int i = 0;
            while (i < implicit_args && fp.implicit_args[i].type != type) ++i;
            once(seen_implicit, i, implicit_args);  // past the end when this compiler has no such argument
            valid(offset == fp.implicit_args[i].offset && size == fp.implicit_args[i].size);
            continue;
        }
        once(seen_explicit, index, explicit_args);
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
    valid(seen_explicit == (1u << explicit_args) - 1 && seen_implicit == (1u << implicit_args) - 1);
}

// The local ids the hardware thread starts with; the driver writes them, so only their kind and extent matter.
inline void check_local_ids(const std::vector<Entry>& entries, const LogicalKernelSpec& spec, LocalIds kind) {
    valid(entries.size() == 1);
    const Entry& e = entries[0];
    for (const Field& f : e) valid(one_of(f.key, {"arg_type", "offset", "size"}));
    const int size = number_of(e, "size");
    valid(number_of(e, "offset") == 0);
    if (kind == LocalIds::kPacked) {
        valid(text_of(e, "arg_type") == "packed_local_ids" && size == 6);
    } else {
        const int per_dimension = static_cast<int>(spec.simd_size) * 2;
        valid(text_of(e, "arg_type") == "local_id" && size > 0 && size <= 3 * per_dimension && size % per_dimension == 0);
    }
}

// Layer 3: the encoding. The spec only says how many arguments and lanes there are to place.
inline void check_encoding(const KernelInfo& kernel, const LogicalKernelSpec& spec, const CompilerZebinFingerprint& fp) {
    for (const Section& s : kernel.sections)  // no binding tables, no inline samplers
        valid(one_of(s.key, {"execution_env", "payload_arguments", "per_thread_payload_arguments", "user_attributes"}));
    check_env_encoding(fields_of(find(kernel, "execution_env")), fp);
    check_payload(list_of(find(kernel, "payload_arguments")), spec, fp);
    check_local_ids(list_of(find(kernel, "per_thread_payload_arguments")), spec, fp.local_ids);
}

inline bool is_symbol(std::string_view symbol, const CompilerZebinFingerprint& fp, const LogicalKernelSpec& spec) {
    return symbol.size() == fp.symbol_prefix.size() + spec.name.size() && symbol.starts_with(fp.symbol_prefix) &&
           symbol.ends_with(spec.name);
}
// A name of this project under any known prefix.
inline bool is_reserved_symbol(std::string_view symbol) {
    for (const CompilerZebinFingerprint* const fp : kKnownFingerprints)
        if (symbol.starts_with(fp->symbol_prefix) && symbol.substr(fp->symbol_prefix.size()).starts_with("arcane_tb_"))
            return true;
    return false;
}

inline bool has_fingerprint(const KernelInfo& kernel, const LogicalKernelSpec& spec, const CompilerZebinFingerprint& fp) {
    if (!is_symbol(kernel.name, fp, spec)) return false;
    try {
        check_encoding(kernel, spec, fp);
        return true;
    } catch (const Failure&) {
        return false;
    }
}

// The one allowed fingerprint the kernel was written with. Fails when it breaks the operation's contract or has none.
inline const CompilerZebinFingerprint* match_kernel(const KernelInfo& kernel, const KernelContract& contract) {
    check_logical(kernel, contract.spec);
    for (const CompilerZebinFingerprint* const fp : contract.allowed)
        if (has_fingerprint(kernel, contract.spec, *fp)) return fp;
    fail(ARCANE_TB_ERR_ABI_MISMATCH);
}

struct ZebinMatch {
    uint64_t found = 0;  // bit i: contracts[i] is in the file and holds
    const CompilerZebinFingerprint* fingerprint = nullptr;
};

inline ZebinMatch check_ze_info(std::string_view text, std::span<const KernelContract> contracts) {
    valid(contracts.size() <= 64);
    ZebinMatch match;
    for (const KernelInfo& kernel : parse_ze_info(text)) {
        const auto contract = std::find_if(contracts.begin(), contracts.end(), [&](const KernelContract& c) {
            return std::any_of(c.allowed.begin(), c.allowed.end(), [&](const CompilerZebinFingerprint* fp) {
                return is_symbol(kernel.name, *fp, c.spec);
            });
        });
        if (contract == contracts.end()) {  // others' kernels are not judged, but one of this project must be known
            valid(!is_reserved_symbol(kernel.name));
            continue;
        }
        const CompilerZebinFingerprint* const fp = match_kernel(kernel, *contract);
        // sycl-post-link never puts SIMT and ESIMD into one image, so nobody has reviewed a mixed one.
        valid(!match.fingerprint || match.fingerprint == fp);
        match.fingerprint = fp;
        match.found |= uint64_t{1} << (contract - contracts.begin());
    }
    require(match.found != 0, ARCANE_TB_ERR_KERNEL_MISSING);
    return match;
}

inline ZebinMatch check_zebin(const uint8_t* zebin, size_t bytes, std::span<const KernelContract> contracts) {
    require(zebin && bytes, ARCANE_TB_ERR_INVALID_ARG);
    return check_ze_info(ze_info_text(zebin, bytes), contracts);
}

inline uint32_t kernel_mask(uint64_t found, std::span<const KernelContract> contracts) {
    uint32_t mask = 0;
    for (size_t i = 0; i < contracts.size(); ++i)
        if (found >> i & 1) mask |= contracts[i].spec.op_mask;
    return mask;
}

// ==== objects ========================================================================================

// Every entry point the library uses. The list drives the loader, the null check and this signature check.
#define TIER_B_L0_FUNCTIONS(X)                                                                                      \
    X(zeModuleCreate) X(zeModuleDestroy) X(zeKernelCreate) X(zeKernelDestroy) X(zeKernelGetProperties)              \
    X(zeKernelSetGroupSize) X(zeKernelSetArgumentValue) X(zeDeviceGetCommandQueueGroupProperties)                   \
    X(zeCommandListGetContextHandle) X(zeCommandListGetDeviceHandle) X(zeCommandListGetOrdinal)                     \
    X(zeCommandListAppendLaunchKernel) X(zeEventGetEventPool) X(zeEventPoolGetContextHandle)                        \
    X(zeMemGetAllocProperties) X(zeMemGetAddressRange)
#define TIER_B_SAME_SIGNATURE(fn) static_assert(std::is_same_v<decltype(arcane_tb_l0_ops_t::fn), decltype(&::fn)>);
TIER_B_L0_FUNCTIONS(TIER_B_SAME_SIGNATURE)
#undef TIER_B_SAME_SIGNATURE
#define TIER_B_COUNT(fn) +1
static_assert(sizeof(arcane_tb_l0_ops_t) == sizeof(size_t) + sizeof(void*) * (0 TIER_B_L0_FUNCTIONS(TIER_B_COUNT)));
#undef TIER_B_COUNT

// The part of a module handle's object that both facades have.
struct ModuleCore {
    arcane_tb_l0_ops_t l0{};
    void* loader = nullptr;  // only when the library opened it
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    ze_module_handle_t module = nullptr;
    std::span<const KernelContract> contracts;
    ZebinMatch match;
    uint64_t compute_ordinals = 0;  // bit i: queue group i can run kernels
    std::atomic<uint32_t> plans{0};

    ModuleCore() = default;
    ModuleCore(const ModuleCore&) = delete;
    ModuleCore& operator=(const ModuleCore&) = delete;
    ze_result_t close() {
        const ze_module_handle_t m = std::exchange(module, nullptr);
        const ze_result_t r = m ? l0.zeModuleDestroy(m) : ZE_RESULT_SUCCESS;
        if (void* const h = std::exchange(loader, nullptr)) {
#ifdef _WIN32
            ::FreeLibrary(static_cast<HMODULE>(h));
#else
            dlclose(h);
#endif
        }
        return r;
    }
    ~ModuleCore() { close(); }
};

// Shape and scalars are fixed at creation. The mutex only guards the Level Zero kernel object, which carries the
// pointer arguments between setting them and recording the launch.
struct PlanCore {
    ModuleCore* const owner;
    const size_t index;  // of the kernel in owner->contracts
    ze_kernel_handle_t kernel = nullptr;
    ze_group_count_t groups{1, 1, 1};  // the facade sets the dimension it launches over
    size_t bytes[kMaxPointers] = {};  // extent of each pointer argument; 0: this plan has none, the pointer is null
    std::mutex lock;
    bool unusable = false;  // the kernel object may still hold a caller's pointer

    PlanCore(ModuleCore& m, size_t i) : owner(&m), index(i) { owner->plans.fetch_add(1); }
    PlanCore(const PlanCore&) = delete;
    PlanCore& operator=(const PlanCore&) = delete;
    const LogicalKernelSpec& spec() const { return owner->contracts[index].spec; }
    ze_result_t close() {
        const ze_kernel_handle_t k = std::exchange(kernel, nullptr);
        return k ? owner->l0.zeKernelDestroy(k) : ZE_RESULT_SUCCESS;
    }
    ~PlanCore() {
        close();
        owner->plans.fetch_sub(1);
    }
};

// ==== setup ==========================================================================================

inline void load_ops(ModuleCore& m, const arcane_tb_l0_ops_t* given) {
    if (given) {
        // Prefix-extensible vtable: accept any struct_size >= our known prefix and never touch trailing fields.
        require(given->struct_size >= sizeof m.l0, ARCANE_TB_ERR_ABI_MISMATCH);
        std::memcpy(&m.l0, given, sizeof m.l0);
        m.l0.struct_size = sizeof m.l0;  // normalize so caller-chosen struct_size cannot forge an internal tag
#define TIER_B_REQUIRE(fn) require(m.l0.fn != nullptr, ARCANE_TB_ERR_INVALID_ARG);
        TIER_B_L0_FUNCTIONS(TIER_B_REQUIRE)
#undef TIER_B_REQUIRE
        return;
    }
    // The caller already has a context, so this is normally one more reference to the loader in use.
#ifdef _WIN32
    m.loader = static_cast<void*>(
        ::LoadLibraryExA("ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
#else
    m.loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    require(m.loader != nullptr, ARCANE_TB_ERR_L0_RUNTIME);
    m.l0.struct_size = sizeof m.l0;
#ifdef _WIN32
#define TIER_B_LOAD(fn)                                                                                \
    m.l0.fn = std::bit_cast<decltype(m.l0.fn)>(::GetProcAddress(static_cast<HMODULE>(m.loader), #fn)); \
    require(m.l0.fn != nullptr, ARCANE_TB_ERR_L0_RUNTIME);
#else
#define TIER_B_LOAD(fn)                                                  \
    m.l0.fn = reinterpret_cast<decltype(m.l0.fn)>(dlsym(m.loader, #fn)); \
    require(m.l0.fn != nullptr, ARCANE_TB_ERR_L0_RUNTIME);
#endif
    TIER_B_L0_FUNCTIONS(TIER_B_LOAD)
#undef TIER_B_LOAD
}
#undef TIER_B_L0_FUNCTIONS

inline uint64_t compute_ordinals(const ModuleCore& m) {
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

// What a facade adds to the checks of the properties the driver reports; may be null.
using PropertyCheck = void (*)(const LogicalKernelSpec&, const ze_kernel_properties_t&);

// Creates the plan's kernel object, checks what the driver says about it and fixes its group size.
inline void open_kernel(PlanCore& p, PropertyCheck extra) {
    const arcane_tb_l0_ops_t& l0 = p.owner->l0;
    const LogicalKernelSpec& spec = p.spec();
    char name[128];
    const std::string_view prefix = p.owner->match.fingerprint->symbol_prefix;
    valid(prefix.size() + spec.name.size() < sizeof name);
    *std::copy(spec.name.begin(), spec.name.end(), std::copy(prefix.begin(), prefix.end(), name)) = '\0';
    auto desc = described<ze_kernel_desc_t>(ZE_STRUCTURE_TYPE_KERNEL_DESC);
    desc.pKernelName = name;
    ze(l0.zeKernelCreate(p.owner->module, &desc, &p.kernel));
    auto props = described<ze_kernel_properties_t>(ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
    ze(l0.zeKernelGetProperties(p.kernel, &props));
    valid(props.numKernelArgs == spec.pointers + spec.scalars);
    valid(props.spillMemSize == 0 && props.privateMemSize == 0);
    valid(props.requiredGroupSizeX == 0 || props.requiredGroupSizeX == spec.group_size);  // 0: not recorded
    valid(props.requiredGroupSizeY <= 1 && props.requiredGroupSizeZ <= 1);
    if (extra) extra(spec, props);
    ze(l0.zeKernelSetGroupSize(p.kernel, spec.group_size, 1, 1));
}

// Module is the facade's object: a struct with a ModuleCore named core.
template <class Module>
Status create_module(const arcane_tb_l0_ops_t* ops, ze_context_handle_t context, ze_device_handle_t device,
                     const uint8_t* zebin, size_t zebin_bytes, std::span<const KernelContract> contracts,
                     PropertyCheck extra, Module** out) {
    if (!out) return ARCANE_TB_ERR_INVALID_ARG;
    *out = nullptr;
    if (!context || !device) return ARCANE_TB_ERR_INVALID_ARG;
    return guarded([&] {
        auto object = std::make_unique<Module>();
        ModuleCore& m = object->core;
        m.context = context;
        m.device = device;
        m.contracts = contracts;
        m.match = check_zebin(zebin, zebin_bytes, contracts);
        load_ops(m, ops);
        m.compute_ordinals = compute_ordinals(m);
        auto desc = described<ze_module_desc_t>(ZE_STRUCTURE_TYPE_MODULE_DESC);
        desc.format = ZE_MODULE_FORMAT_NATIVE;
        desc.inputSize = zebin_bytes;
        desc.pInputModule = zebin;
        ze(m.l0.zeModuleCreate(m.context, m.device, &desc, &m.module, nullptr));
        for (size_t i = 0; i < contracts.size(); ++i) {
            if (!(m.match.found >> i & 1)) continue;
            PlanCore probe(m, i);
            open_kernel(probe, extra);
            require(probe.close() == ZE_RESULT_SUCCESS, ARCANE_TB_ERR_L0_RUNTIME);
        }
        *out = object.release();
    });
}

template <class Module>
Status destroy_module(Module* m) {
    if (m->core.plans.load() != 0) return ARCANE_TB_ERR_INVALID_ARG;
    const ze_result_t r = m->core.close();
    delete m;
    return status_of(r);
}
template <class Plan>
Status destroy_plan(Plan* p) {
    const ze_result_t r = p->core.close();
    delete p;
    return status_of(r);
}

// All scalars of the kernel, in argument order.
template <class... T>
void set_scalars(PlanCore& p, T... values) {
    static_assert(((sizeof values == 4) && ...));
    uint32_t index = p.spec().pointers;
    (ze(p.owner->l0.zeKernelSetArgumentValue(p.kernel, index++, sizeof values, &values)), ...);
}

// ==== append: no allocation, no exception, no call that waits for the GPU on an asynchronous list ====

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
inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa < pb ? na > pb - pa : nb > pa - pb;
}

inline Status check_event(const ModuleCore& m, ze_event_handle_t event) {
    ze_event_pool_handle_t pool = nullptr;
    ze_result_t r = m.l0.zeEventGetEventPool(event, &pool);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    if (!pool) return ARCANE_TB_ERR_AFFINITY;  // its context cannot be shown
    ze_context_handle_t context = nullptr;
    r = m.l0.zeEventPoolGetContextHandle(pool, &context);
    if (r != ZE_RESULT_SUCCESS) return status_of(r);
    return context == m.context ? ARCANE_TB_OK : ARCANE_TB_ERR_AFFINITY;
}

inline Status check_list(const ModuleCore& m, ze_command_list_handle_t list) {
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

inline Status check_usm(const ModuleCore& m, const void* ptr, size_t bytes) {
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
inline Status validate(const PlanCore& p, const Launch& c) {
    const ModuleCore& m = *p.owner;
    const uint32_t n = p.spec().pointers;
    if (!c.list || (c.num_waits && !c.waits)) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < c.num_waits; ++i)
        if (!c.waits[i] || c.waits[i] == c.signal) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n; ++i)
        if ((c.operands[i].ptr == nullptr) != (p.bytes[i] == 0)) return ARCANE_TB_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n; ++i)
        if (reinterpret_cast<uintptr_t>(c.operands[i].ptr) % ARCANE_TB_BUFFER_ALIGN) return ARCANE_TB_ERR_ALIGNMENT;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j)
            if (p.bytes[i] && p.bytes[j] && (c.operands[i].written || c.operands[j].written) &&
                overlap(c.operands[i].ptr, p.bytes[i], c.operands[j].ptr, p.bytes[j]))
                return ARCANE_TB_ERR_OVERLAP;

    Status s = check_list(m, c.list);
    if (s == ARCANE_TB_OK && c.signal) s = check_event(m, c.signal);
    for (uint32_t i = 0; s == ARCANE_TB_OK && i < c.num_waits; ++i) s = check_event(m, c.waits[i]);
    for (uint32_t i = 0; s == ARCANE_TB_OK && i < n; ++i)
        if (p.bytes[i]) s = check_usm(m, c.operands[i].ptr, p.bytes[i]);
    return s;
}

// The plan, or null, is the caller's; op is the operation of the exported function.
inline Status append(PlanCore* plan, uint32_t op, const Launch& c) noexcept {
    if (!plan || plan->spec().op != op) return ARCANE_TB_ERR_INVALID_ARG;
    PlanCore& p = *plan;
    try {
        if (const Status s = validate(p, c); s != ARCANE_TB_OK) return s;

        const arcane_tb_l0_ops_t& l0 = p.owner->l0;
        const uint32_t n = p.spec().pointers;
        const std::lock_guard<std::mutex> hold(p.lock);
        if (p.unusable) return ARCANE_TB_ERR_L0_RUNTIME;
        ze_result_t r = ZE_RESULT_SUCCESS;
        for (uint32_t i = 0; r == ZE_RESULT_SUCCESS && i < n; ++i)  // an absent operand is set too, to a null pointer
            r = l0.zeKernelSetArgumentValue(p.kernel, i, sizeof(void*), &c.operands[i].ptr);
        if (r == ZE_RESULT_SUCCESS)
            r = l0.zeCommandListAppendLaunchKernel(c.list, p.kernel, &p.groups, c.signal, c.num_waits,
                                                   c.num_waits ? c.waits : nullptr);
        // The list has captured the arguments, or never will. Either way the kernel object must not keep the caller's
        // buffers, so every pointer is cleared on every way out, also after one of the clears failed.
        for (uint32_t i = 0; i < n; ++i)
            if (l0.zeKernelSetArgumentValue(p.kernel, i, sizeof(void*), nullptr) != ZE_RESULT_SUCCESS) p.unusable = true;
        return status_of(r);
    } catch (...) {
        return ARCANE_TB_ERR_L0_RUNTIME;
    }
}

}  // namespace arcane_tb_internal

#endif  // ARCANE_TIER_B_ZEBIN_ABI_HPP
