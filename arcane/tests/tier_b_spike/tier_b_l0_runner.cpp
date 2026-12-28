// Tier B runner: drives the free-function kernels in a prebuilt .zebin through Level Zero only. It links
// libze_loader and never libsycl or libur; run_tier_b_spike.sh asserts that with ldd.
//
//   tier_b_l0_runner --zebin <path> --kernel <name> --expect-bdf <bdf> [--compare-dump <tier_a_bin>]
//                    [--json <path>] [--list-mode imm|reg] [--iters N] [--reps R]
//                    [--expect-offsets a,b,...] [--validate full|handles] [--diagnostic]
//   tier_b_l0_runner --list-devices       one "<ordinal> <bdf>" line per visible GPU; runs nothing
//
// TierBPlan is blueprint section 2: plan() does the setup and keeps no caller pointer; append()
// validates everything first, then records one launch with explicit events and no implicit sync.
//
// --validate handles skips the per-pointer driver queries. It cannot show that a call was safe, so it is
// accepted only together with --diagnostic, which marks the run "qualifying": false.
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error.
#define TIER_B_SPIKE_HOST_ONLY
#include "tier_b_spike_kernels.hpp"

#include <level_zero/ze_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spike = tier_b_spike;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kSingleSamples = 100;
constexpr uint64_t kWaitNs = 30'000'000'000ull;  // a hung card must fail the run, not block it forever

struct CheckFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string hex(ze_result_t r) {
    char code[32];
    std::snprintf(code, sizeof code, "0x%x", static_cast<unsigned>(r));
    return code;
}
void ze(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) throw std::runtime_error(what + (" failed: " + hex(r)));
}
#define ZE_CALL(fn, ...) ze(fn(__VA_ARGS__), #fn)

template <class T>
T described(ze_structure_type_t type) {
    T t{};
    t.stype = type;
    return t;
}

// Digits only: no blanks, no '+', no trailing text such as "128 # comment".
int integer(const std::string& what, const std::string& text, int lo, int hi = 100000) {
    int v = 0;
    const char* end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, v);
    if (error != std::errc{} || stop != end || v < lo || v > hi)
        throw std::invalid_argument(what + " needs an integer in " + std::to_string(lo) + ".." + std::to_string(hi) +
                                    ", got '" + text + "'");
    return v;
}

// ---- argument contract ------------------------------------------------------------------------

struct Arg {
    const void* value;  // address of the argument value; for a USM argument, of the pointer
    size_t size;
};
template <class T>
Arg arg(const T& v) {
    return {&v, sizeof(T)};
}
template <class T>
T arg_as(const Arg& a) {
    T v;
    std::memcpy(&v, a.value, sizeof v);
    return v;
}

struct ArgSpec {
    uint32_t size;
    bool pointer;
    bool written;
};

struct Groups {
    std::array<uint32_t, 3> size;
    ze_group_count_t count;
};

// The fixed contract of each kernel in tier_b_free_funcs.cpp. `extents` checks the scalar arguments and
// the dispatch, and returns the bytes each argument must span (0 for scalars).
struct KernelAbi {
    const char* name;
    uint32_t group_size;
    uint32_t simd_size;
    std::vector<ArgSpec> args;
    std::function<std::vector<size_t>(std::span<const Arg>, const Groups&)> extents;
};

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("append refused: " + why); }

// Bytes a caller must provide: a product that wrapped would let a short allocation pass.
size_t checked_bytes(std::initializer_list<size_t> factors) {
    size_t a = 1;
    for (const size_t b : factors) {
        if (b != 0 && a > std::numeric_limits<size_t>::max() / b) refuse("the buffer extent overflows");
        a *= b;
    }
    return a;
}

const std::vector<KernelAbi>& known_kernels() {
    static const std::vector<KernelAbi> table = {
        {"tier_b_rms_norm_row", spike::kRmsLanes, 32,
         {{8, true, false}, {8, true, false}, {8, true, true}, {4, false, false}, {4, false, false}},
         [](std::span<const Arg> a, const Groups& g) {
             const float eps = arg_as<float>(a[3]);
             const uint32_t k = arg_as<uint32_t>(a[4]);
             if (!spike::rms_shape_ok(k)) refuse("k must be a non-zero multiple of 32");
             if (!(eps > 0.0f) || !std::isfinite(eps)) refuse("eps must be finite and positive");
             const size_t row = checked_bytes({k, sizeof(float)}), all = checked_bytes({row, g.count.groupCountX});
             return std::vector<size_t>{all, row, all, 0, 0};
         }},
        {"tier_b_vec_scale_add", spike::kVecWg, 1,
         {{8, true, false}, {8, true, false}, {8, true, true}, {4, false, false}},
         [](std::span<const Arg> a, const Groups& g) {
             if (!std::isfinite(arg_as<float>(a[3]))) refuse("alpha must be finite");
             const size_t all = checked_bytes({g.count.groupCountX, spike::kVecWg, spike::kVecTile, sizeof(float)});
             return std::vector<size_t>{all, all, all, 0};
         }},
    };
    return table;
}

constexpr const char* kFreeFunctionPrefix = "__sycl_kernel_";

const KernelAbi& find_abi(std::string name) {
    if (name.starts_with(kFreeFunctionPrefix)) name.erase(0, std::strlen(kFreeFunctionPrefix));
    for (const KernelAbi& abi : known_kernels())
        if (name == abi.name) return abi;
    throw std::invalid_argument("no argument contract for kernel " + name);
}

// ---- .ze_info of the .zebin -------------------------------------------------------------------
// Level Zero reports only the argument count, so sizes, kinds and offsets are read from the module file.

struct PayloadArg {
    std::string type, addrmode, addrspace;
    int index = -1;  // -1: implicit
    int offset = -1, size = -1;
};
struct ZeInfo {
    int simd_size = 0;
    int spill_bytes = 0, private_bytes = 0, scratch_bytes = 0;
    bool thread_buffers = false, binding_table = false;
    std::vector<PayloadArg> payload, per_thread;
};

std::string ze_info_text(const std::vector<uint8_t>& elf) {
    const auto need = [&](uint64_t pos, uint64_t n) {
        if (pos > elf.size() || n > elf.size() - pos) throw std::runtime_error("truncated .zebin");
    };
    const auto read = [&]<class T>(uint64_t pos, T) {
        need(pos, sizeof(T));
        T v;
        std::memcpy(&v, elf.data() + pos, sizeof v);
        return v;
    };
    need(0, 64);
    if (std::memcmp(elf.data(), "\x7f" "ELF\x02\x01", 6) != 0) throw std::runtime_error("not a 64-bit ELF .zebin");
    const uint64_t table = read(40, uint64_t{});
    const uint64_t stride = read(58, uint16_t{}), count = read(60, uint16_t{}), names = read(62, uint16_t{});
    if (stride != 64 || names >= count) throw std::runtime_error("unexpected .zebin section table");
    need(table, stride * count);
    const auto section = [&](uint64_t i) {
        const uint64_t at = table + i * stride;
        const std::pair<uint64_t, uint64_t> range{read(at + 24, uint64_t{}), read(at + 32, uint64_t{})};
        need(range.first, range.second);
        return std::string(reinterpret_cast<const char*>(elf.data()) + range.first, range.second);
    };
    const std::string strings = section(names);
    for (uint64_t i = 0; i < count; ++i) {
        const uint32_t at = read(table + i * stride, uint32_t{});
        if (at < strings.size() && std::strcmp(strings.c_str() + at, ".ze_info") == 0) return section(i);
    }
    throw std::runtime_error(".zebin has no .ze_info section");
}

// Reads the regular block layout ocloc writes: kernels at two spaces, their sections at four. Anything else
// in the sections used here is refused, not skipped.
ZeInfo parse_ze_info(const std::string& text, const std::string& kernel) {
    ZeInfo info;
    const auto number = [](const std::string& key, const std::string& value) {
        return integer(".ze_info " + key, value, 0, std::numeric_limits<int>::max());
    };
    // spill_size, spill_mem_size, spill_memory_size and so on: releases differ in the spelling.
    const auto counter = [](const std::string& key, const char* kind) {
        return key.starts_with(kind) && key.ends_with("_size");
    };
    std::istringstream lines(text);
    std::string line, section;
    bool in_kernels = false, in_kernel = false, found = false;
    while (std::getline(lines, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        const size_t indent = line.find_first_not_of(' ');
        if (indent == std::string::npos) continue;
        std::string body = line.substr(indent);
        if (indent == 0) {
            in_kernels = body == "kernels:";
            in_kernel = false;
            continue;
        }
        if (!in_kernels) continue;
        const bool item = body.starts_with("- ");
        if (item) body = body.substr(std::min(body.find_first_not_of(' ', 1), body.size()));
        const size_t colon = body.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = body.substr(0, colon);
        std::string value = body.substr(colon + 1);
        value.erase(0, std::min(value.find_first_not_of(' '), value.size()));
        if (indent == 2 && item && key == "name") {
            in_kernel = value == kernel || value == "'" + kernel + "'";
            if (in_kernel && std::exchange(found, true)) throw std::runtime_error("kernel appears twice in .ze_info");
            section.clear();
            continue;
        }
        if (!in_kernel) continue;
        if (indent == 4) {
            section = key;
            info.thread_buffers |= key == "per_thread_memory_buffers";
            info.binding_table |= key == "binding_table_indices";
            const bool used = key == "execution_env" || key == "payload_arguments" || key == "per_thread_payload_arguments";
            if (item || (used && !value.empty())) throw std::runtime_error("unexpected .ze_info layout at " + key);
            continue;
        }
        if (section == "execution_env") {
            if (key == "simd_size") info.simd_size = number(key, value);
            if (counter(key, "spill_")) info.spill_bytes = std::max(info.spill_bytes, number(key, value));
            if (counter(key, "private_")) info.private_bytes = std::max(info.private_bytes, number(key, value));
            if (counter(key, "scratch_")) info.scratch_bytes = std::max(info.scratch_bytes, number(key, value));
        } else if (section == "payload_arguments" || section == "per_thread_payload_arguments") {
            std::vector<PayloadArg>& entries = section == "payload_arguments" ? info.payload : info.per_thread;
            if (item) entries.emplace_back();
            if (entries.empty()) throw std::runtime_error("malformed " + section);
            PayloadArg& p = entries.back();
            if (key == "arg_type") p.type = value;
            if (key == "addrmode") p.addrmode = value;
            if (key == "addrspace") p.addrspace = value;
            if (key == "arg_index") p.index = number(key, value);
            if (key == "offset") p.offset = number(key, value);
            if (key == "size") p.size = number(key, value);
        }
    }
    if (!found) throw std::runtime_error("kernel " + kernel + " is not in the .zebin");
    return info;
}

// Every entry needs its own bytes [offset, offset + size), driver-filled ones included.
void check_ranges(std::vector<PayloadArg> entries, const char* section) {
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
    int64_t end = 0;
    for (const PayloadArg& p : entries) {
        if (p.offset < 0 || p.size <= 0) throw CheckFailed(std::string("ABI: entry without offset or size in ") + section);
        if (p.offset < end)
            throw CheckFailed(std::string("ABI: overlapping entries in ") + section + " at offset " +
                              std::to_string(p.offset));
        end = int64_t{p.offset} + p.size;
    }
}

bool one_of(const std::string& type, std::initializer_list<const char*> allowed) {
    return std::any_of(allowed.begin(), allowed.end(), [&](const char* a) { return type == a; });
}

// Arguments are set by index, so index, size and kind are the hard contract. Byte offsets are the
// driver's business; they are compared only when the caller pins them. What the driver fills by itself is
// limited to the kinds these kernels are known to need: anything else is a layout nobody has reviewed.
void check_payload(const ZeInfo& info, const KernelAbi& abi, const std::vector<int>& expect_offsets) {
    check_ranges(info.payload, "payload_arguments");
    check_ranges(info.per_thread, "per_thread_payload_arguments");
    std::vector<const PayloadArg*> by_index(abi.args.size(), nullptr);
    for (const PayloadArg& p : info.payload) {
        if (p.index < 0) {
            if (!one_of(p.type, {"local_size", "private_base_stateless"}))
                throw CheckFailed("ABI: unexpected implicit argument '" + p.type + "'");
            continue;
        }
        if (static_cast<size_t>(p.index) >= abi.args.size() || by_index[p.index])
            throw CheckFailed("ABI: unexpected or repeated argument index " + std::to_string(p.index));
        by_index[p.index] = &p;
    }
    for (const PayloadArg& p : info.per_thread)
        if (p.index >= 0 || !one_of(p.type, {"local_id", "packed_local_ids"}))
            throw CheckFailed("ABI: unexpected per-thread argument '" + p.type + "'");
    if (info.binding_table) throw CheckFailed("ABI: kernel uses a binding table");
    for (size_t i = 0; i < abi.args.size(); ++i) {
        const std::string at = "ABI: argument " + std::to_string(i);
        if (!by_index[i]) throw CheckFailed(at + " is missing from payload_arguments");
        const PayloadArg& p = *by_index[i];
        if (p.type != (abi.args[i].pointer ? "arg_bypointer" : "arg_byvalue"))
            throw CheckFailed(at + " has type '" + p.type + "'");
        if (abi.args[i].pointer && (p.addrmode != "stateless" || p.addrspace != "global"))
            throw CheckFailed(at + " is '" + p.addrmode + "'/'" + p.addrspace + "', expected a stateless global pointer");
        if (p.size != static_cast<int>(abi.args[i].size))
            throw CheckFailed(at + " has size " + std::to_string(p.size));
        if (!expect_offsets.empty() && p.offset != expect_offsets[i])
            throw CheckFailed(at + " is at offset " + std::to_string(p.offset) + ", expected " +
                              std::to_string(expect_offsets[i]));
    }
    // An ESIMD image compiled as SIMT (or the reverse) keeps the same argument list.
    if (info.simd_size != static_cast<int>(abi.simd_size))
        throw CheckFailed("ABI: simd_size is " + std::to_string(info.simd_size) + ", expected " +
                          std::to_string(abi.simd_size));
    if (info.spill_bytes || info.private_bytes || info.scratch_bytes || info.thread_buffers)
        throw CheckFailed("spill gate: kernel uses spill, private, scratch or thread buffers");
}

// ---- TierBPlan --------------------------------------------------------------------------------

enum class Validate {
    full,     // handles, shapes and the provenance and extent of every USM pointer
    handles,  // the same without the per-pointer driver queries
};

// An event pool and the devices it was created for; an empty list means every device of its context. The driver
// reports a pool's context but not its devices, so the caller states them.
struct EventPool {
    ze_event_pool_handle_t handle = nullptr;
    std::vector<ze_device_handle_t> devices;
};

// append() failed after validation. `appended` tells whether the list holds the launch all the same, in which
// case the caller still has to drain it before freeing the buffers.
struct AppendFailed : std::runtime_error {
    AppendFailed(const std::string& what, bool launched) : std::runtime_error(what), appended(launched) {}
    bool appended;
};

std::vector<ze_command_queue_group_properties_t> queue_groups(ze_device_handle_t device) {
    uint32_t n = 0;
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, nullptr);
    std::vector<ze_command_queue_group_properties_t> groups(
        n, described<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, groups.data());
    return groups;
}
bool is_compute(const ze_command_queue_group_properties_t& g) {
    return g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
}

// Not thread safe: a Level Zero kernel handle carries its arguments, so use one plan per thread.
class TierBPlan {
public:
    static TierBPlan plan(ze_device_handle_t device, ze_context_handle_t context, const std::string& zebin_path,
                          const std::string& kernel_name, const std::vector<int>& expect_offsets, Validate mode) {
        if (!device || !context) throw std::invalid_argument("plan: null device or context");
        ZE_CALL(zeContextGetStatus, context);
        std::ifstream f(zebin_path, std::ios::binary);
        const std::vector<uint8_t> image((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (!f || image.empty()) throw std::runtime_error("cannot read " + zebin_path);

        TierBPlan p;
        p.device_ = device;
        p.context_ = context;
        p.abi_ = &find_abi(kernel_name);
        p.mode_ = mode;
        for (const auto& group : queue_groups(device)) p.compute_groups_.push_back(is_compute(group));
        const std::string exported = kFreeFunctionPrefix + std::string(p.abi_->name);
        p.info_ = parse_ze_info(ze_info_text(image), exported);
        if (!expect_offsets.empty() && expect_offsets.size() != p.abi_->args.size())
            throw std::invalid_argument("--expect-offsets needs one offset per explicit argument");
        check_payload(p.info_, *p.abi_, expect_offsets);

        auto md = described<ze_module_desc_t>(ZE_STRUCTURE_TYPE_MODULE_DESC);
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = image.size();
        md.pInputModule = image.data();
        ze_module_build_log_handle_t log = nullptr;
        const ze_result_t built = zeModuleCreate(context, device, &md, &p.module_, &log);
        std::string text;
        if (log) {
            size_t n = 0;
            if (built != ZE_RESULT_SUCCESS && zeModuleBuildLogGetString(log, &n, nullptr) == ZE_RESULT_SUCCESS && n) {
                text.resize(n);
                zeModuleBuildLogGetString(log, &n, text.data());
            }
            zeModuleBuildLogDestroy(log);
        }
        if (built != ZE_RESULT_SUCCESS) std::fprintf(stderr, "module build log: %s\n", text.c_str());
        ze(built, "zeModuleCreate");
        auto kd = described<ze_kernel_desc_t>(ZE_STRUCTURE_TYPE_KERNEL_DESC);
        kd.pKernelName = exported.c_str();
        ZE_CALL(zeKernelCreate, p.module_, &kd, &p.kernel_);

        auto props = described<ze_kernel_properties_t>(ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
        ZE_CALL(zeKernelGetProperties, p.kernel_, &props);
        if (props.numKernelArgs != p.abi_->args.size())
            throw CheckFailed("ABI: driver reports " + std::to_string(props.numKernelArgs) + " arguments");
        if (props.spillMemSize) throw CheckFailed("spill gate: driver reports spill memory");
        if (props.requiredGroupSizeX && props.requiredGroupSizeX != p.abi_->group_size)
            throw CheckFailed("ABI: module requires group size " + std::to_string(props.requiredGroupSizeX));
        if (props.requiredGroupSizeY > 1 || props.requiredGroupSizeZ > 1)
            throw CheckFailed("ABI: module requires a group of more than one dimension");
        return p;
    }

    TierBPlan() = default;
    TierBPlan(TierBPlan&& o) noexcept { *this = std::move(o); }
    TierBPlan& operator=(TierBPlan&& o) noexcept {
        std::swap(device_, o.device_);
        std::swap(context_, o.context_);
        std::swap(module_, o.module_);
        std::swap(kernel_, o.kernel_);
        std::swap(abi_, o.abi_);
        std::swap(info_, o.info_);
        std::swap(mode_, o.mode_);
        std::swap(compute_groups_, o.compute_groups_);
        std::swap(invalid_, o.invalid_);
        return *this;
    }
    ~TierBPlan() { destroy(); }

    // Appends one launch. Everything is checked before the kernel handle or the list is touched, so a
    // refused call (std::invalid_argument) leaves both unchanged. Waits only on wait_events, signals only
    // signal_event; `pools` describes the pools those events come from.
    void append(ze_command_list_handle_t list, ze_context_handle_t context, ze_device_handle_t device,
                const Groups& groups, std::span<const Arg> args, std::span<const EventPool> pools,
                std::span<ze_event_handle_t> wait_events, ze_event_handle_t signal_event) {
        validate(list, context, device, groups, args, pools, wait_events, signal_event);
        ze_result_t failed = ZE_RESULT_SUCCESS, uncleared = ZE_RESULT_SUCCESS;
        const char* what = "";
        const auto step = [&](ze_result_t r, const char* name) {
            if (r == ZE_RESULT_SUCCESS) return true;
            failed = r;
            what = name;
            return false;
        };
        bool appended = false;
        {
            const ClearPointers guard{*this, uncleared};
            bool ready = step(zeKernelSetGroupSize(kernel_, groups.size[0], groups.size[1], groups.size[2]),
                              "zeKernelSetGroupSize");
            for (uint32_t i = 0; ready && i < args.size(); ++i)
                ready = step(zeKernelSetArgumentValue(kernel_, i, args[i].size, args[i].value), "zeKernelSetArgumentValue");
            appended = ready && step(zeCommandListAppendLaunchKernel(
                                         list, kernel_, &groups.count, signal_event,
                                         static_cast<uint32_t>(wait_events.size()),
                                         wait_events.empty() ? nullptr : wait_events.data()),
                                     "zeCommandListAppendLaunchKernel");
        }
        if (failed == ZE_RESULT_SUCCESS && uncleared == ZE_RESULT_SUCCESS) return;
        std::string why = appended ? "the launch was appended" : what + (" failed: " + hex(failed));
        if (uncleared != ZE_RESULT_SUCCESS)
            why += "; clearing the pointer arguments failed: " + hex(uncleared) + ", so the plan is no longer usable";
        throw AppendFailed(why, appended);
    }

    // Returns the first failure; safe to call twice. A kernel that could not be destroyed may still be in use,
    // so its module is then left to process exit.
    ze_result_t destroy() {
        const ze_module_handle_t module = std::exchange(module_, nullptr);
        if (kernel_) {
            const ze_result_t r = zeKernelDestroy(std::exchange(kernel_, nullptr));
            if (r != ZE_RESULT_SUCCESS) return r;
        }
        return module ? zeModuleDestroy(module) : ZE_RESULT_SUCCESS;
    }

    const KernelAbi& abi() const { return *abi_; }
    const ZeInfo& info() const { return info_; }

private:
    // The list has captured the arguments, or never will. Either way the kernel handle must not keep the
    // caller's buffers, so every pointer is cleared on every way out, also after one of the clears failed.
    struct ClearPointers {
        TierBPlan& plan;
        ze_result_t& first_error;
        ~ClearPointers() {
            for (uint32_t i = 0; i < plan.abi_->args.size(); ++i) {
                if (!plan.abi_->args[i].pointer) continue;
                const ze_result_t r = zeKernelSetArgumentValue(plan.kernel_, i, sizeof(void*), nullptr);
                if (r == ZE_RESULT_SUCCESS) continue;
                plan.invalid_ = true;
                if (first_error == ZE_RESULT_SUCCESS) first_error = r;
            }
        }
    };

    void validate(ze_command_list_handle_t list, ze_context_handle_t context, ze_device_handle_t device,
                  const Groups& groups, std::span<const Arg> args, std::span<const EventPool> pools,
                  std::span<ze_event_handle_t> wait_events, ze_event_handle_t signal_event) const {
        if (!kernel_) refuse("plan is empty");
        if (invalid_) refuse("an earlier call left caller pointers in this plan");
        if (!list) refuse("null command list");
        if (context != context_ || device != device_) refuse("plan belongs to another context or device");
        ze_context_handle_t list_context = nullptr;
        ze_device_handle_t list_device = nullptr;
        ZE_CALL(zeCommandListGetContextHandle, list, &list_context);
        ZE_CALL(zeCommandListGetDeviceHandle, list, &list_device);
        if (list_context != context_ || list_device != device_) refuse("command list belongs to another context or device");
        uint32_t ordinal = 0;
        ZE_CALL(zeCommandListGetOrdinal, list, &ordinal);
        if (ordinal >= compute_groups_.size() || !compute_groups_[ordinal]) refuse("command list is not on a compute queue");
        for (ze_event_handle_t e : wait_events) {
            if (!e) refuse("null wait event");
            if (e == signal_event) refuse("signal event is also a wait event");
            check_event("wait event", e, pools);
        }
        if (signal_event) check_event("signal event", signal_event, pools);
        if (groups.size != std::array<uint32_t, 3>{abi_->group_size, 1, 1}) refuse("wrong group size");
        if (!groups.count.groupCountX || groups.count.groupCountY != 1 || groups.count.groupCountZ != 1)
            refuse("group count must be {n, 1, 1} with n > 0");
        if (args.size() != abi_->args.size()) refuse("wrong argument count");
        for (size_t i = 0; i < args.size(); ++i)
            if (!args[i].value || args[i].size != abi_->args[i].size) refuse("wrong size for argument " + std::to_string(i));

        const std::vector<size_t> bytes = abi_->extents(args, groups);
        for (size_t i = 0; i < args.size(); ++i) {
            if (!abi_->args[i].pointer) continue;
            const std::string at = "argument " + std::to_string(i);
            const uintptr_t p = arg_as<uintptr_t>(args[i]);
            if (!p || p % spike::kBufferAlign) refuse(at + " is null or not 64-byte aligned");
            for (size_t j = 0; j < args.size(); ++j) {
                if (!abi_->args[j].pointer || !abi_->args[j].written || i == j) continue;
                const uintptr_t w = arg_as<uintptr_t>(args[j]);
                // Compares distances, because an end address could wrap.
                if (bytes[i] && bytes[j] && ((p < w) ? (bytes[i] > w - p) : (bytes[j] > p - w)))
                    refuse(at + " overlaps the output");
            }
            if (mode_ == Validate::full) check_usm(at, p, bytes[i]);
        }
    }

    void check_event(const std::string& at, ze_event_handle_t event, std::span<const EventPool> pools) const {
        ze_event_pool_handle_t pool = nullptr;
        ZE_CALL(zeEventGetEventPool, event, &pool);
        const auto known = std::find_if(pools.begin(), pools.end(), [&](const EventPool& p) { return p.handle == pool; });
        if (!pool || known == pools.end()) refuse(at + " comes from an undeclared event pool");
        ze_context_handle_t owner = nullptr;
        ZE_CALL(zeEventPoolGetContextHandle, pool, &owner);
        if (owner != context_) refuse(at + " belongs to another context");
        const std::vector<ze_device_handle_t>& devices = known->devices;
        if (!devices.empty() && std::find(devices.begin(), devices.end(), device_) == devices.end())
            refuse(at + " is not accessible to this device");
    }

    void check_usm(const std::string& at, uintptr_t p, size_t bytes) const {
        const void* ptr = reinterpret_cast<const void*>(p);
        auto props = described<ze_memory_allocation_properties_t>(ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES);
        ze_device_handle_t owner = nullptr;
        ZE_CALL(zeMemGetAllocProperties, context_, ptr, &props, &owner);
        if (props.type == ZE_MEMORY_TYPE_UNKNOWN) refuse(at + " is not USM of this context");
        const bool on_device = props.type == ZE_MEMORY_TYPE_DEVICE || props.type == ZE_MEMORY_TYPE_SHARED;
        if (!on_device && props.type != ZE_MEMORY_TYPE_HOST) refuse(at + " is an unsupported kind of memory");
        // Shared memory without an owner is refused too: nothing says that this device may use it.
        if (on_device && owner != device_) refuse(at + " belongs to another device");
        void* base = nullptr;
        size_t size = 0;
        ZE_CALL(zeMemGetAddressRange, context_, ptr, &base, &size);
        const size_t skip = p - reinterpret_cast<uintptr_t>(base);
        if (skip > size || bytes > size - skip) refuse(at + " runs past its allocation");
    }

    ze_device_handle_t device_ = nullptr;
    ze_context_handle_t context_ = nullptr;
    ze_module_handle_t module_ = nullptr;
    ze_kernel_handle_t kernel_ = nullptr;
    const KernelAbi* abi_ = nullptr;
    ZeInfo info_;
    Validate mode_ = Validate::full;
    std::vector<bool> compute_groups_;  // by command queue group ordinal
    bool invalid_ = false;              // the kernel handle may still hold a caller's pointer
};

// ---- device lookup ----------------------------------------------------------------------------

struct Card {
    ze_driver_handle_t driver;
    ze_device_handle_t device;
    std::string bdf, bdf_source;
};

constexpr const char* kUnknownBdf = "unknown";

std::string format_bdf(uint32_t domain, uint32_t bus, uint32_t dev, uint32_t fn) {
    if (domain > 0xffff || bus > 0xff || dev > 0x1f || fn > 7) return kUnknownBdf;
    char s[32];
    std::snprintf(s, sizeof s, "%04x:%02x:%02x.%x", domain, bus, dev, fn);
    return s;
}

// The whole text must be one address: 0000:43:00.10 is not 0000:43:00.1.
std::string parse_bdf(const std::string& text) {
    std::string bdf = kUnknownBdf;
    if (text.size() == 12 && text[4] == ':' && text[7] == ':' && text[10] == '.') {
        const auto field = [&](size_t at, size_t n) {
            uint32_t v = 0;
            const char* end = text.data() + at + n;
            const auto [stop, error] = std::from_chars(text.data() + at, end, v, 16);
            return error == std::errc{} && stop == end ? v : ~0u;  // no field can hold ~0u
        };
        bdf = format_bdf(field(0, 4), field(5, 2), field(8, 2), field(11, 1));
    }
    if (bdf == kUnknownBdf) throw std::invalid_argument("'" + text + "' is not a PCI address like 0000:03:00.0");
    return bdf;
}

std::string sysfs_word(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    f >> s;
    return s;
}

// Without the PCI extension: Intel's device UUID holds {vendor, device, revision, domain (u16 each), bus, device,
// function (u8 each)}. That is a driver convention, so sysfs must show the same GPU at the address.
std::string bdf_from_uuid(const ze_device_properties_t& p) {
    uint16_t head[4];
    std::memcpy(head, p.uuid.id, sizeof head);
    const std::string bdf = format_bdf(head[3], p.uuid.id[8], p.uuid.id[9], p.uuid.id[10]);
    char vendor[16], device[16];
    std::snprintf(vendor, sizeof vendor, "0x%04x", p.vendorId);
    std::snprintf(device, sizeof device, "0x%04x", p.deviceId);
    const std::string dir = "/sys/bus/pci/devices/" + bdf;
    if (bdf == kUnknownBdf || head[0] != p.vendorId || head[1] != p.deviceId ||
        sysfs_word(dir + "/vendor") != vendor || sysfs_word(dir + "/device") != device)
        return kUnknownBdf;
    return bdf;
}

std::vector<Card> list_cards() {
    ZE_CALL(zeInit, ZE_INIT_FLAG_GPU_ONLY);
    uint32_t nd = 0;
    ZE_CALL(zeDriverGet, &nd, nullptr);
    std::vector<ze_driver_handle_t> drivers(nd);
    ZE_CALL(zeDriverGet, &nd, drivers.data());
    std::vector<Card> cards;
    for (ze_driver_handle_t driver : drivers) {
        uint32_t n = 0;
        ZE_CALL(zeDeviceGet, driver, &n, nullptr);
        std::vector<ze_device_handle_t> devices(n);
        ZE_CALL(zeDeviceGet, driver, &n, devices.data());
        for (ze_device_handle_t device : devices) {
            auto props = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            ZE_CALL(zeDeviceGetProperties, device, &props);
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            auto pci = described<ze_pci_ext_properties_t>(ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES);
            if (zeDevicePciGetPropertiesExt(device, &pci) == ZE_RESULT_SUCCESS)
                cards.push_back({driver, device,
                                 format_bdf(pci.address.domain, pci.address.bus, pci.address.device, pci.address.function),
                                 "pci_ext"});
            else
                cards.push_back({driver, device, bdf_from_uuid(props), "uuid+sysfs"});
        }
    }
    return cards;
}

// bdf comes from parse_bdf, so it can never select a card whose address is unknown.
Card find_card(const std::string& bdf) {
    std::string seen;
    for (const Card& c : list_cards()) {
        if (c.bdf == bdf) return c;
        seen += " " + c.bdf;
    }
    throw std::runtime_error("no Level Zero GPU at " + bdf + "; visible:" + (seen.empty() ? " none" : seen));
}

// ---- harness ----------------------------------------------------------------------------------

// Destroys handles in reverse order of creation. A failed step stops the rest: after a failed drain the
// GPU may still use them, and process exit is the safe way to release them.
class Teardown {
public:
    void add(const char* what, std::function<ze_result_t()> fn) { steps_.push_back({what, std::move(fn)}); }
    bool run() {
        while (!steps_.empty()) {
            const auto [what, fn] = std::move(steps_.back());
            steps_.pop_back();
            const ze_result_t r = fn();
            if (r != ZE_RESULT_SUCCESS) {
                std::fprintf(stderr, "teardown: %s failed: 0x%x\n", what, static_cast<unsigned>(r));
                steps_.clear();
                return ok_ = false;
            }
            ++done_;
        }
        return ok_;
    }
    ~Teardown() { run(); }
    int done() const { return done_; }

private:
    struct Step {
        const char* what;
        std::function<ze_result_t()> fn;
    };
    std::vector<Step> steps_;
    int done_ = 0;
    bool ok_ = true;
};

struct Options {
    std::string zebin, kernel, bdf, dump, json;
    bool immediate = true, list_devices = false, diagnostic = false;
    Validate validate = Validate::full;
    std::vector<int> offsets;
    int iters = 200, reps = 15;
};

// "a,b,c" with no empty entry, so neither an empty value nor a trailing comma passes.
std::vector<int> integer_list(const std::string& flag, const std::string& text) {
    std::vector<int> out;
    for (size_t at = 0;;) {
        const size_t comma = text.find(',', at);
        out.push_back(integer(flag, text.substr(at, comma == std::string::npos ? comma : comma - at), 0));
        if (comma == std::string::npos) return out;
        at = comma + 1;
    }
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--list-devices") {
            o.list_devices = true;
            continue;
        }
        if (flag == "--diagnostic") {
            o.diagnostic = true;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        const auto choice = [&](const char* yes, const char* no) {
            if (value != yes && value != no) throw std::invalid_argument(flag + " is " + yes + " or " + no);
            return value == yes;
        };
        if (flag == "--zebin") o.zebin = value;
        else if (flag == "--kernel") o.kernel = value;
        else if (flag == "--expect-bdf") o.bdf = parse_bdf(value);
        else if (flag == "--compare-dump") o.dump = value;
        else if (flag == "--json") o.json = value;
        else if (flag == "--list-mode") o.immediate = choice("imm", "reg");
        else if (flag == "--validate") o.validate = choice("full", "handles") ? Validate::full : Validate::handles;
        else if (flag == "--iters") o.iters = integer(flag, value, 1);
        else if (flag == "--reps") o.reps = integer(flag, value, 1);
        else if (flag == "--expect-offsets") o.offsets = integer_list(flag, value);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (!o.list_devices && (o.zebin.empty() || o.kernel.empty() || o.bdf.empty()))
        throw std::invalid_argument("--zebin, --kernel and --expect-bdf are required");
    if (o.validate != Validate::full && !o.diagnostic)
        throw std::invalid_argument("--validate handles needs --diagnostic: a qualifying run validates everything");
    return o;
}

double micros(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

double median(std::vector<double> v) {
    if (v.empty()) throw std::logic_error("median of nothing");
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            r += '\\';
            r += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char code[8];
            std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            r += code;
        } else {
            r += c;
        }
    }
    return r + '"';
}

std::vector<float> read_dump(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f || raw.size() != spike::kDumpFloats * sizeof(float))
        throw std::runtime_error(path + " is not a Tier A dump of " + std::to_string(spike::kDumpFloats) + " floats");
    std::vector<float> v(spike::kDumpFloats);
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
}

// One compute command list, immediate or regular. Launch order comes only from the event chain.
struct Lane {
    bool immediate = true;
    ze_command_list_handle_t list = nullptr;
    ze_command_queue_handle_t queue = nullptr;  // regular lists only

    void begin() const {
        if (!immediate) ZE_CALL(zeCommandListReset, list);
    }
    void submit() const {
        if (immediate) return;
        ZE_CALL(zeCommandListClose, list);
        ze_command_list_handle_t l = list;
        ZE_CALL(zeCommandQueueExecuteCommandLists, queue, 1, &l, nullptr);
    }
    ze_result_t drain() const {
        return immediate ? zeCommandListHostSynchronize(list, kWaitNs) : zeCommandQueueSynchronize(queue, kWaitNs);
    }
    void wait() const { ze(drain(), "waiting for the command list"); }
};

struct EventChain {
    std::vector<ze_event_handle_t> events;
    EventPool pool;
    void reset() const {
        for (ze_event_handle_t e : events) ZE_CALL(zeEventHostReset, e);
    }
};

uint32_t compute_ordinal(ze_device_handle_t device) {
    const auto groups = queue_groups(device);
    const auto it = std::find_if(groups.begin(), groups.end(), is_compute);
    if (it == groups.end()) throw std::runtime_error("no compute queue group");
    return static_cast<uint32_t>(it - groups.begin());
}

int run(const Options& o) {
    const std::vector<float> tier_a = o.dump.empty() ? std::vector<float>{} : read_dump(o.dump);
    const Card card = find_card(o.bdf);
    const ze_device_handle_t device = card.device;
    // The 1.2 structure type reports the timer in ticks per second; the older one rounds to whole ns per tick.
    auto dp = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2);
    ZE_CALL(zeDeviceGetProperties, device, &dp);
    auto drv = described<ze_driver_properties_t>(ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES);
    ZE_CALL(zeDriverGetProperties, card.driver, &drv);

    Teardown teardown;
    ze_context_handle_t context = nullptr;
    const auto cd = described<ze_context_desc_t>(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
    ZE_CALL(zeContextCreate, card.driver, &cd, &context);
    teardown.add("zeContextDestroy", [=] { return zeContextDestroy(context); });

    // Owned by the teardown, not by this scope: an exception must drain the GPU before the kernel goes, and
    // after a failed drain the plan is left to process exit.
    TierBPlan& plan = *new TierBPlan(TierBPlan::plan(device, context, o.zebin, o.kernel, o.offsets, o.validate));
    teardown.add("TierBPlan::destroy", [p = &plan] {
        const ze_result_t r = p->destroy();
        delete p;
        return r;
    });
    const bool rms = plan.abi().simd_size != 1;

    // Buffers.
    const auto alloc = [&](size_t floats, bool host) {
        const auto dd = described<ze_device_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        const auto hd = described<ze_host_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
        void* p = nullptr;
        if (host) ZE_CALL(zeMemAllocHost, context, &hd, floats * sizeof(float), spike::kBufferAlign, &p);
        else ZE_CALL(zeMemAllocDevice, context, &dd, floats * sizeof(float), spike::kBufferAlign, device, &p);
        teardown.add("zeMemFree", [=] { return zeMemFree(context, p); });
        return static_cast<float*>(p);
    };
    const size_t n0 = rms ? spike::kRmsFloats : spike::kVecN, n1 = rms ? spike::kRmsK : spike::kVecN, nout = n0;
    float* h0 = alloc(n0, true);
    float* h1 = alloc(n1, true);
    float* hout = alloc(nout, true);
    float* d0 = alloc(n0, false);
    float* d1 = alloc(n1, false);
    float* dout = alloc(nout, false);
    for (size_t i = 0; i < n0; ++i)
        h0[i] = rms ? spike::host::rms_x(static_cast<uint32_t>(i / spike::kRmsK), static_cast<uint32_t>(i % spike::kRmsK))
                    : spike::host::vec_x(static_cast<uint32_t>(i));
    for (size_t i = 0; i < n1; ++i)
        h1[i] = rms ? spike::host::rms_gamma(static_cast<uint32_t>(i)) : spike::host::vec_y(static_cast<uint32_t>(i));
    std::fill_n(hout, nout, std::numeric_limits<float>::quiet_NaN());  // a kernel that did not run cannot pass

    // Lists: a synchronous one for copies, and the measured one.
    auto qd = described<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
    qd.ordinal = compute_ordinal(device);
    qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t copies = nullptr;
    ZE_CALL(zeCommandListCreateImmediate, context, device, &qd, &copies);
    teardown.add("zeCommandListDestroy (copies)", [=] { return zeCommandListDestroy(copies); });
    const auto copy = [&](float* to, const float* from, size_t n) {
        ZE_CALL(zeCommandListAppendMemoryCopy, copies, to, from, n * sizeof(float), nullptr, 0, nullptr);
    };
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    Lane lane;
    lane.immediate = o.immediate;
    if (o.immediate) {
        ZE_CALL(zeCommandListCreateImmediate, context, device, &qd, &lane.list);
    } else {
        ZE_CALL(zeCommandQueueCreate, context, device, &qd, &lane.queue);
        teardown.add("zeCommandQueueDestroy", [q = lane.queue] { return zeCommandQueueDestroy(q); });
        auto ld = described<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
        ld.commandQueueGroupOrdinal = qd.ordinal;
        ZE_CALL(zeCommandListCreate, context, device, &ld, &lane.list);
    }
    teardown.add("zeCommandListDestroy", [l = lane.list] { return zeCommandListDestroy(l); });

    const uint32_t iters = static_cast<uint32_t>(o.iters);
    // False when the driver refuses the pool, which is only acceptable for timestamps.
    const auto make_events = [&](ze_context_handle_t owner, EventChain& chain, uint32_t count, ze_event_pool_flags_t extra) {
        auto pd = described<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | extra;
        pd.count = count;
        ze_event_pool_handle_t pool = nullptr;
        ze_device_handle_t dev = device;
        if (zeEventPoolCreate(owner, &pd, 1, &dev, &pool) != ZE_RESULT_SUCCESS) return false;
        teardown.add("zeEventPoolDestroy", [=] { return zeEventPoolDestroy(pool); });
        chain.pool = {pool, {device}};
        for (uint32_t i = 0; i < count; ++i) {
            auto ed = described<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
            ed.index = i;
            // Only the last launch of a burst has to make its writes visible to the host. Timestamp events
            // are read by the host one by one, and no host time is measured with them.
            ed.signal = extra || i + 1 == count ? ZE_EVENT_SCOPE_FLAG_HOST : 0;
            ze_event_handle_t e = nullptr;
            ZE_CALL(zeEventCreate, pool, &ed, &e);
            teardown.add("zeEventDestroy", [=] { return zeEventDestroy(e); });
            chain.events.push_back(e);
        }
        return true;
    };
    EventChain chain, stamps;
    if (!make_events(context, chain, iters, 0)) throw std::runtime_error("cannot create the event pool");
    const bool timestamps =
        dp.kernelTimestampValidBits != 0 && dp.timerResolution != 0 &&
        make_events(context, stamps, iters, ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP);
    // Runs before everything above is destroyed: the GPU may still be using it.
    teardown.add("drain", [lane] { return lane.drain(); });

    copy(d0, h0, n0);
    copy(d1, h1, n1);
    copy(dout, hout, nout);

    const Groups groups{{plan.abi().group_size, 1, 1},
                        {rms ? spike::kRmsRows : spike::kVecN / (spike::kVecTile * spike::kVecWg), 1, 1}};
    std::vector<Arg> args{arg(d0), arg(d1), arg(dout)};
    if (rms) args.insert(args.end(), {arg(spike::kRmsEps), arg(spike::kRmsK)});
    else args.push_back(arg(spike::kVecAlpha));

    // Each launch waits for the one before it, like the Tier A in-order queue.
    const auto burst = [&](const EventChain& c) {
        for (uint32_t i = 0; i < iters; ++i) {
            ze_event_handle_t before = i ? c.events[i - 1] : nullptr;
            plan.append(lane.list, context, device, groups, args, {&c.pool, 1},
                        i ? std::span<ze_event_handle_t>(&before, 1) : std::span<ze_event_handle_t>{}, c.events[i]);
        }
    };
    const auto one = [&] {
        lane.begin();
        plan.append(lane.list, context, device, groups, args, {&chain.pool, 1}, {}, chain.events.back());
        lane.submit();
        ZE_CALL(zeEventHostSynchronize, chain.events.back(), kWaitNs);
    };
    const auto read_back = [&] {
        copy(hout, dout, nout);
        return std::vector<float>(hout, hout + nout);
    };

    // Fail-closed self-test: each bad call must be refused, for its own reason, before anything is recorded.
    // These lists are never executed, so a call that slips through is counted and cannot reach the GPU.
    const auto idle_list = [&](uint32_t ordinal) {
        auto ld = described<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
        ld.commandQueueGroupOrdinal = ordinal;
        ze_command_list_handle_t list = nullptr;
        ZE_CALL(zeCommandListCreate, context, device, &ld, &list);
        teardown.add("zeCommandListDestroy (self-test)", [=] { return zeCommandListDestroy(list); });
        return list;
    };
    struct Call {
        ze_command_list_handle_t list;
        ze_context_handle_t context;
        ze_device_handle_t device;
        Groups groups;
        std::vector<Arg> args;
        std::vector<EventPool> pools;
        ze_event_handle_t signal;
    };
    const Call good{idle_list(qd.ordinal), context, device, groups, args, {chain.pool}, chain.events.back()};
    int refused = 0, refusals = 0;
    const auto must_refuse = [&](const char* why, const std::function<void(Call&)>& spoil) {
        Call c = good;
        spoil(c);
        ++refusals;
        std::string got = "accepted";
        try {
            plan.append(c.list, c.context, c.device, c.groups, c.args, c.pools, {}, c.signal);
        } catch (const std::invalid_argument& e) {
            got = e.what();
        }
        if (got.find(why) != std::string::npos) ++refused;
        else std::fprintf(stderr, "self-test: expected \"%s\", got \"%s\"\n", why, got.c_str());
    };
    const float* const null = nullptr;
    alignas(64) static const float foreign[16] = {};
    const float* const not_usm = foreign;
    const uint32_t wrapping_k = 2147549184u;  // k * 4 * 2147418114 groups is 524288 modulo 2^64
    must_refuse("wrong group size", [](Call& c) { c.groups.size[0] /= 2; });
    must_refuse("group count", [](Call& c) { c.groups.count.groupCountX = 0; });
    must_refuse("another context or device", [](Call& c) { c.context = nullptr; });
    must_refuse("another context or device", [](Call& c) { c.device = nullptr; });
    must_refuse("wrong argument count", [](Call& c) { c.args.pop_back(); });
    must_refuse("null or not 64-byte aligned", [&](Call& c) { c.args[0] = arg(null); });
    must_refuse("overlaps the output", [](Call& c) { c.args[2] = c.args[0]; });
    must_refuse("undeclared event pool", [](Call& c) { c.pools.clear(); });
    must_refuse("not accessible to this device", [&](Call& c) { c.pools[0].devices = {nullptr}; });
    if (rms)
        must_refuse("extent overflows", [&](Call& c) {
            c.args[4] = arg(wrapping_k);
            c.groups.count.groupCountX = 2147418114u;
        });
    const auto queues = queue_groups(device);
    const auto copy_only = std::find_if_not(queues.begin(), queues.end(), is_compute);
    if (copy_only != queues.end()) {
        const ze_command_list_handle_t list = idle_list(static_cast<uint32_t>(copy_only - queues.begin()));
        must_refuse("not on a compute queue", [&](Call& c) { c.list = list; });
    }
    {
        ze_context_handle_t other = nullptr;
        ZE_CALL(zeContextCreate, card.driver, &cd, &other);
        teardown.add("zeContextDestroy (self-test)", [=] { return zeContextDestroy(other); });
        EventChain elsewhere;
        if (!make_events(other, elsewhere, 1, 0)) throw std::runtime_error("cannot create the self-test event pool");
        must_refuse("signal event belongs to another context", [&](Call& c) {
            c.pools = {elsewhere.pool};
            c.signal = elsewhere.events[0];
        });
    }
    if (o.validate == Validate::full) {
        must_refuse("not USM of this context", [&](Call& c) { c.args[0] = arg(not_usm); });
        // Far past every allocation. The grown ranges may also meet the output, so either reason will do.
        must_refuse("append refused", [](Call& c) { c.groups.count.groupCountX *= 1u << 16; });
    }

    one();
    lane.wait();
    const std::vector<float> first = read_back();

    chain.reset();
    lane.begin();
    burst(chain);  // warm up clocks
    lane.submit();
    lane.wait();

    std::vector<double> single, submit, wall, stamped;
    for (int i = 0; i < kSingleSamples; ++i) {
        chain.reset();
        const auto t0 = Clock::now();
        one();
        single.push_back(micros(t0, Clock::now()));
        lane.wait();
    }
    for (int r = 0; r < o.reps; ++r) {
        chain.reset();
        lane.begin();
        const auto t0 = Clock::now();
        burst(chain);
        lane.submit();
        const auto t1 = Clock::now();
        ZE_CALL(zeEventHostSynchronize, chain.events.back(), kWaitNs);
        const auto t2 = Clock::now();
        lane.wait();
        submit.push_back(micros(t0, t1) / iters);
        wall.push_back(micros(t0, t2) / iters);
    }
    if (timestamps) {
        lane.begin();
        burst(stamps);
        lane.submit();
        lane.wait();
        const uint32_t bits = dp.kernelTimestampValidBits;
        const uint64_t mask = bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
        for (ze_event_handle_t e : stamps.events) {
            ze_kernel_timestamp_result_t t{};
            ZE_CALL(zeEventQueryKernelTimestamp, e, &t);
            const uint64_t ticks = (t.global.kernelEnd - t.global.kernelStart) & mask;
            stamped.push_back(static_cast<double>(ticks) * 1e6 / static_cast<double>(dp.timerResolution));
        }
    }
    const std::vector<float> last = read_back();

    std::vector<float> ref(nout);
    if (rms)
        for (uint32_t r = 0; r < spike::kRmsRows; ++r)
            spike::host::rms_norm_row_ref(h0 + size_t{r} * spike::kRmsK, h1, ref.data() + size_t{r} * spike::kRmsK,
                                          spike::kRmsEps, spike::kRmsK);
    else
        spike::host::vec_scale_add_ref(h0, h1, ref.data(), spike::kVecAlpha, spike::kVecN);

    const auto oracle = spike::host::compare_bits(first.data(), ref.data(), nout);
    const auto repeat = spike::host::compare_bits(first.data(), last.data(), nout);
    spike::host::BitDiff versus_a;
    if (!tier_a.empty())
        versus_a = spike::host::compare_bits(first.data(), tier_a.data() + (rms ? 0 : spike::kRmsFloats), nout);
    const std::string kernel_name = plan.abi().name;
    const std::vector<PayloadArg> payload = plan.info().payload;
    const bool torn_down = teardown.run();  // plan and every buffer are gone after this line
    const bool ok = !oracle.total && !repeat.total && !versus_a.total && refused == refusals && torn_down;

    std::ostringstream js;
    js << "{\n  \"tier\": \"B\", \"ok\": " << (ok ? "true" : "false")
       << ", \"qualifying\": " << (o.diagnostic ? "false" : "true") << ", \"kernel\": " << quoted(kernel_name)
       << ", \"zebin\": " << quoted(o.zebin) << ",\n  \"bdf\": " << quoted(card.bdf) << ", \"bdf_source\": "
       << quoted(card.bdf_source) << ", \"device\": " << quoted(dp.name) << ", \"driver_version\": " << drv.driverVersion
       << ",\n  \"list_mode\": \"" << (o.immediate ? "imm" : "reg") << "\", \"ordering\": \"event_chain\", \"validate\": \""
       << (o.validate == Validate::full ? "full" : "handles") << "\", \"single_samples\": " << kSingleSamples
       << ", \"iters\": " << o.iters << ", \"reps\": " << o.reps << ",\n  \"payload_arguments\": [";
    const char* sep = "";
    for (const PayloadArg& p : payload) {
        js << sep << "{\"type\": " << quoted(p.type) << ", \"index\": " << p.index << ", \"offset\": " << p.offset
           << ", \"size\": " << p.size << "}";
        sep = ", ";
    }
    js << "],\n  \"output_floats\": " << nout << ", \"compared_with_tier_a\": " << (tier_a.empty() ? "false" : "true")
       << ",\n  \"tier_a_bit_mismatches\": ";
    if (tier_a.empty()) js << "null";
    else
        js << versus_a.total << ", \"tier_a_signed_zero_mismatches\": " << versus_a.signed_zero
           << ", \"tier_a_nan_payload_mismatches\": " << versus_a.nan_payload;
    js << ",\n  \"oracle_bit_mismatches\": " << oracle.total << ", \"repeat_bit_mismatches\": " << repeat.total
       << ", \"bad_calls_refused\": " << refused << ", \"bad_calls\": " << refusals
       << ",\n  \"handles_destroyed\": " << teardown.done() << ", \"teardown_ok\": " << (torn_down ? "true" : "false")
       << ",\n  \"single_submit_wait_us_median\": " << median(single)
       << ", \"burst_host_submit_us_per_kernel\": " << median(submit)
       << ", \"burst_wall_us_per_kernel\": " << median(wall) << ", \"device_kernel_us\": ";
    if (timestamps) js << median(stamped);
    else js << "null";
    js << "\n}\n";
    const std::string text = js.str();
    std::fputs(text.c_str(), stdout);
    if (!o.json.empty()) {
        std::ofstream f(o.json, std::ios::trunc);
        f << text;
        f.close();
        if (!f) throw std::runtime_error("cannot write " + o.json);
    }
    if (versus_a.total)
        std::fprintf(stderr, "FAIL: %zu values differ from Tier A, first at %zu\n", versus_a.total, versus_a.first);
    else if (!ok)
        std::fprintf(stderr, "FAIL: oracle, repeat, refusal or teardown check\n");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        if (o.list_devices) {
            int ordinal = 0;
            for (const Card& c : list_cards()) std::printf("%d %s\n", ordinal++, c.bdf.c_str());
            return ordinal ? 0 : 2;
        }
        return run(o);
    } catch (const CheckFailed& e) {
        std::fprintf(stderr, "tier_b_l0_runner: FAIL: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_b_l0_runner: %s\n", e.what());
        return 2;
    }
}
