#pragma once
// Direct Level Zero kernel dispatch: load a sidecar .zebin / SPIR-V module and append its kernels straight onto an
// immediate command list, next to SYCL launches on the same in-order queue. Every entry point is resolved at run time
// through b70::ZeDynLoader (libze_loader.so.1 / ze_loader.dll): no link-time Level Zero dependency, no OS-specific
// code here, no SYCL in the core. Define B70_L0_ENABLE_SYCL_INTEROP before the FIRST include for the queue helpers.
//
// THREADS. The Level Zero spec says zeCommandListAppendLaunchKernelWithArguments "changes kernel state as if separate
// zeKernelSetGroupSize and zeKernelSetArgumentValue functions were called": it is NOT stateless on the kernel handle.
// So for BOTH launch() and launch_with_args():
//   - one L0Kernel per thread (clone() gives an independent handle over the same shared module);
//   - one command list per thread (a list is never thread safe). When the list belongs to a SYCL queue, no other
//     thread may submit to that queue at the same time: a direct append bypasses the UR queue lock.
// With that, launches take no lock in this header. L0KernelApi::get() and a loaded L0ZebinModule may be shared.
//
// LIFETIME. A kernel keeps its module alive. The caller keeps the L0KernelApi and ze_context alive, and must finish
// (host-synchronize) every launch of a kernel before destroying it.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <level_zero/ze_api.h>

#include "ze_dyn_loader.hpp"

namespace b70 {

using L0GroupSize = ze_group_size_t;
static_assert(sizeof(L0GroupSize) == 12 && alignof(L0GroupSize) == 4 &&
              std::is_standard_layout_v<L0GroupSize> && std::is_trivially_copyable_v<L0GroupSize>);

struct L0KernelApi {
    // decltype(&zeFoo) keeps ZE_APICALL and creates no link reference.
    decltype(&zeModuleCreate)                   module_create      = nullptr;
    decltype(&zeModuleDestroy)                  module_destroy     = nullptr;
    decltype(&zeModuleBuildLogGetString)        build_log_string   = nullptr; // the spec name of "zeModuleGetBuildLog"
    decltype(&zeModuleBuildLogDestroy)          build_log_destroy  = nullptr;
    decltype(&zeKernelCreate)                   kernel_create      = nullptr;
    decltype(&zeKernelDestroy)                  kernel_destroy     = nullptr;
    decltype(&zeKernelSetGroupSize)             set_group_size     = nullptr;
    decltype(&zeKernelSetArgumentValue)         set_arg            = nullptr;
    decltype(&zeKernelGetProperties)            kernel_props       = nullptr;
    decltype(&zeCommandListAppendLaunchKernel)  append_launch      = nullptr;
    using FnLaunchWithArgs = decltype(&zeCommandListAppendLaunchKernelWithArguments);
    FnLaunchWithArgs                            append_launch_args = nullptr; // optional

    bool ok = false;                   // every required entry point is present
    bool has_launch_with_args = false; // the loader exports the optional one; an old driver may still refuse the call

    // Recompute the flags after filling the pointers (resolve() or a test mock).
    void finalize() noexcept {
        ok = module_create && module_destroy && build_log_string && build_log_destroy && kernel_create &&
             kernel_destroy && set_group_size && set_arg && kernel_props && append_launch;
        has_launch_with_args = ok && append_launch_args != nullptr;
    }

    // `lib` must outlive every use of the returned table.
    [[nodiscard]] static L0KernelApi resolve(const ZeDynLoader& lib) noexcept {
        L0KernelApi a;
        const auto load = [&lib](auto& fn, const char* name) noexcept {
            fn = lib.symbol<std::remove_reference_t<decltype(fn)>>(name);
        };
        load(a.module_create,      "zeModuleCreate");
        load(a.module_destroy,     "zeModuleDestroy");
        load(a.build_log_string,   "zeModuleBuildLogGetString");
        load(a.build_log_destroy,  "zeModuleBuildLogDestroy");
        load(a.kernel_create,      "zeKernelCreate");
        load(a.kernel_destroy,     "zeKernelDestroy");
        load(a.set_group_size,     "zeKernelSetGroupSize");
        load(a.set_arg,            "zeKernelSetArgumentValue");
        load(a.kernel_props,       "zeKernelGetProperties");
        load(a.append_launch,      "zeCommandListAppendLaunchKernel");
        load(a.append_launch_args, "zeCommandListAppendLaunchKernelWithArguments");
        a.finalize();
        return a;
    }

    // Process-wide table. The loader is deliberately never unloaded, so kernels held by other statics can still be
    // destroyed at exit. The caller must have initialized Level Zero already (SYCL does, or call zeInit).
    [[nodiscard]] static const L0KernelApi& get() noexcept {
        static const L0KernelApi api = []() noexcept {
            static const ZeDynLoader* const lib = new (std::nothrow) ZeDynLoader;
            return lib ? resolve(*lib) : L0KernelApi{};
        }();
        return api;
    }
};

// Shared-local-memory argument: reserve `bytes` of SLM per work group.
struct L0Local { size_t bytes = 0; };

namespace l0_detail {

template <class T>
inline constexpr bool is_arg_v = std::is_same_v<T, L0Local> ||
    (std::is_trivially_copyable_v<T> && !std::is_array_v<T> && !std::is_null_pointer_v<T>);

// Pointers into the caller's arguments: valid only while those arguments live (one launch call).
template <size_t N>
struct ArgPack {
    std::array<size_t, N>      size{};
    std::array<const void*, N> value{};  // zeKernelSetArgumentValue form: SLM = (bytes, nullptr)
    std::array<void*, N>       direct{}; // WithArguments form: SLM = pointer to its size_t byte count
};

template <class... Args>
[[nodiscard]] ArgPack<sizeof...(Args)> pack_args(const Args&... args) noexcept {
    static_assert((is_arg_v<Args> && ...), "kernel arguments must be trivially copyable values, pointers or L0Local");
    ArgPack<sizeof...(Args)> p;
    [[maybe_unused]] size_t i = 0;
    [[maybe_unused]] const auto put = [&p, &i](const auto& a) noexcept {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(a)>, L0Local>) {
            p.size[i]   = a.bytes;
            p.value[i]  = nullptr;
            p.direct[i] = const_cast<size_t*>(&a.bytes);
        } else {
            p.size[i]   = sizeof(a);
            p.value[i]  = std::addressof(a);
            p.direct[i] = const_cast<void*>(static_cast<const void*>(std::addressof(a)));
        }
        ++i;
    };
    (put(args), ...);
    return p;
}

struct ModuleOwner {
    const L0KernelApi* api = nullptr;
    ze_module_handle_t handle = nullptr;
    ModuleOwner() = default;
    ModuleOwner(const ModuleOwner&) = delete;
    ModuleOwner& operator=(const ModuleOwner&) = delete;
    ~ModuleOwner() { if (handle) api->module_destroy(handle); }
};

} // namespace l0_detail

// Move-only owner of one device module. A failed load gives an invalid object with result() and build_log() set.
class L0ZebinModule {
    std::shared_ptr<l0_detail::ModuleOwner> mod_; // shared only with the kernels created from it
    std::string log_;
    ze_result_t rc_ = ZE_RESULT_ERROR_UNINITIALIZED;
    friend class L0Kernel;

    [[nodiscard]] static L0ZebinModule failure(ze_result_t rc, std::string why) {
        L0ZebinModule m;
        m.rc_ = rc;
        m.log_ = std::move(why);
        return m;
    }

public:
    L0ZebinModule() = default;
    L0ZebinModule(const L0ZebinModule&) = delete;
    L0ZebinModule& operator=(const L0ZebinModule&) = delete;
    L0ZebinModule(L0ZebinModule&& o) noexcept
        : mod_(std::move(o.mod_)), log_(std::move(o.log_)),
          rc_(std::exchange(o.rc_, ZE_RESULT_ERROR_UNINITIALIZED)) {}
    L0ZebinModule& operator=(L0ZebinModule&& o) noexcept {
        if (this != &o) {
            mod_ = std::move(o.mod_);
            log_ = std::move(o.log_);
            rc_  = std::exchange(o.rc_, ZE_RESULT_ERROR_UNINITIALIZED);
        }
        return *this;
    }

    // `format` must agree with the image: ELF for NATIVE, the SPIR-V magic for IL_SPIRV. `flags` is the driver build
    // option string (used when SPIR-V is compiled; a native image normally ignores it).
    [[nodiscard]] static L0ZebinModule load(const L0KernelApi& api, ze_context_handle_t ctx, ze_device_handle_t dev,
                                            const void* image, size_t bytes,
                                            ze_module_format_t format = ZE_MODULE_FORMAT_NATIVE,
                                            const char* flags = nullptr) {
        if (!api.ok) return failure(ZE_RESULT_ERROR_UNINITIALIZED, "Level Zero kernel API not available");
        if (!ctx || !dev) return failure(ZE_RESULT_ERROR_INVALID_NULL_HANDLE, "null context or device");
        if (!image || bytes < 4) return failure(ZE_RESULT_ERROR_INVALID_SIZE, "empty module image");
        ze_module_format_t found{};
        if (!detect_format(image, bytes, found) || found != format)
            return failure(ZE_RESULT_ERROR_INVALID_NATIVE_BINARY, "module image does not match the requested format");

        auto owner = std::make_shared<l0_detail::ModuleOwner>();
        owner->api = &api;
        ze_module_desc_t desc{};
        desc.stype        = ZE_STRUCTURE_TYPE_MODULE_DESC;
        desc.format       = format;
        desc.inputSize    = bytes;
        desc.pInputModule = static_cast<const uint8_t*>(image);
        desc.pBuildFlags  = flags;
        ze_module_build_log_handle_t log = nullptr;
        ze_module_handle_t handle = nullptr;
        const ze_result_t rc = api.module_create(ctx, dev, &desc, &handle, &log);
        L0ZebinModule m;
        m.rc_ = rc;
        if (rc == ZE_RESULT_SUCCESS) owner->handle = handle; // owned before anything below can throw
        if (log) {
            // Released on every path, including a throwing string allocation.
            struct LogGuard {
                const L0KernelApi& api; ze_module_build_log_handle_t h;
                ~LogGuard() { api.build_log_destroy(h); }
            } guard{api, log};
            size_t n = 0;
            if (api.build_log_string(log, &n, nullptr) == ZE_RESULT_SUCCESS && n > 1) {
                std::string text(n, '\0');
                if (api.build_log_string(log, &n, text.data()) == ZE_RESULT_SUCCESS) {
                    text.resize(std::strlen(text.c_str()));
                    m.log_ = std::move(text);
                }
            }
        }
        if (rc != ZE_RESULT_SUCCESS) return m;
        if (!handle) {
            m.rc_ = ZE_RESULT_ERROR_UNKNOWN;
            if (m.log_.empty()) m.log_ = "driver returned success without a module handle";
            return m;
        }
        m.mod_ = std::move(owner);
        return m;
    }

    // Reads the file and picks the format from its magic number.
    [[nodiscard]] static L0ZebinModule load_file(const L0KernelApi& api, ze_context_handle_t ctx,
                                                 ze_device_handle_t dev, const std::string& path,
                                                 const char* flags = nullptr) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        const std::streamoff n = f ? static_cast<std::streamoff>(f.tellg()) : std::streamoff{-1};
        if (n <= 0) return failure(ZE_RESULT_ERROR_INVALID_ARGUMENT, "cannot read module file: " + path);
        std::vector<char> data(static_cast<size_t>(n));
        f.seekg(0);
        if (!f.read(data.data(), n)) return failure(ZE_RESULT_ERROR_INVALID_ARGUMENT, "short read: " + path);
        ze_module_format_t format{};
        if (!detect_format(data.data(), data.size(), format))
            return failure(ZE_RESULT_ERROR_INVALID_NATIVE_BINARY, "neither a zebin (ELF) nor SPIR-V: " + path);
        return load(api, ctx, dev, data.data(), data.size(), format, flags);
    }

    [[nodiscard]] static bool detect_format(const void* image, size_t bytes, ze_module_format_t& out) noexcept {
        if (!image || bytes < 4) return false;
        const auto* b = static_cast<const unsigned char*>(image);
        if (b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F') { out = ZE_MODULE_FORMAT_NATIVE; return true; }
        if (b[0] == 0x03 && b[1] == 0x02 && b[2] == 0x23 && b[3] == 0x07) { out = ZE_MODULE_FORMAT_IL_SPIRV; return true; }
        return false;
    }

    explicit operator bool() const noexcept { return mod_ != nullptr; }
    [[nodiscard]] ze_module_handle_t handle() const noexcept { return mod_ ? mod_->handle : nullptr; }
    [[nodiscard]] ze_result_t result() const noexcept { return rc_; }
    [[nodiscard]] const std::string& build_log() const noexcept { return log_; }
};

struct L0KernelProperties {
    uint32_t numKernelArgs = 0, maxSubgroupSize = 0;
    uint32_t localMemSize = 0, privateMemSize = 0, spillMemSize = 0; // bytes: SLM per group, private/spill per thread
    uint32_t requiredGroupSizeX = 0, requiredGroupSizeY = 0, requiredGroupSizeZ = 0; // 0 = not fixed by the kernel
};

// Move-only owner of one kernel handle plus its launch state. Not thread safe: one per thread, see clone().
class L0Kernel {
    std::shared_ptr<l0_detail::ModuleOwner> mod_;
    ze_kernel_handle_t k_ = nullptr;
    L0KernelProperties props_{};
    L0GroupSize local_{}; // group size currently set on the handle; x == 0 means none
    std::string name_;
    ze_result_t rc_ = ZE_RESULT_ERROR_UNINITIALIZED;

    void reset() noexcept {
        if (k_) mod_->api->kernel_destroy(k_);
        k_ = nullptr;
        mod_.reset();
        props_ = {};
        local_ = {};
        rc_ = ZE_RESULT_ERROR_UNINITIALIZED;
    }

    void take(L0Kernel& o) noexcept {
        mod_   = std::move(o.mod_);
        k_     = std::exchange(o.k_, nullptr);
        props_ = std::exchange(o.props_, {});
        local_ = std::exchange(o.local_, {});
        name_  = std::move(o.name_);
        rc_    = std::exchange(o.rc_, ZE_RESULT_ERROR_UNINITIALIZED);
    }

    [[nodiscard]] static L0Kernel make(std::shared_ptr<l0_detail::ModuleOwner> mod, const std::string& name) {
        L0Kernel k;
        k.name_ = name;
        if (!mod) return k;
        const L0KernelApi& api = *mod->api;
        k.mod_ = std::move(mod);
        ze_kernel_desc_t desc{};
        desc.stype       = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        desc.pKernelName = k.name_.c_str();
        ze_kernel_handle_t h = nullptr;
        ze_result_t rc = api.kernel_create(k.mod_->handle, &desc, &h);
        if (rc == ZE_RESULT_SUCCESS && !h) rc = ZE_RESULT_ERROR_UNKNOWN;
        if (rc == ZE_RESULT_SUCCESS) {
            k.k_ = h;
            ze_kernel_properties_t p{};
            p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
            rc = api.kernel_props(h, &p);
            if (rc == ZE_RESULT_SUCCESS)
                k.props_ = {p.numKernelArgs, p.maxSubgroupSize, p.localMemSize, p.privateMemSize, p.spillMemSize,
                            p.requiredGroupSizeX, p.requiredGroupSizeY, p.requiredGroupSizeZ};
        }
        if (rc != ZE_RESULT_SUCCESS) k.reset(); // a kernel whose properties are unknown is not usable
        k.rc_ = rc;
        return k;
    }

    template <class... Args>
    [[nodiscard]] ze_result_t precheck(uint32_t gx, uint32_t gy, uint32_t gz) const noexcept {
        if (!k_) return ZE_RESULT_ERROR_UNINITIALIZED;
        if (sizeof...(Args) != props_.numKernelArgs) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        if (!local_.groupSizeX || !gx || !gy || !gz) return ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION;
        return ZE_RESULT_SUCCESS;
    }

public:
    L0Kernel() = default;
    L0Kernel(const L0Kernel&) = delete;
    L0Kernel& operator=(const L0Kernel&) = delete;
    L0Kernel(L0Kernel&& o) noexcept { take(o); }
    L0Kernel& operator=(L0Kernel&& o) noexcept {
        if (this != &o) { reset(); take(o); }
        return *this;
    }
    ~L0Kernel() { reset(); }

    [[nodiscard]] static L0Kernel create(const L0ZebinModule& m, const std::string& name) { return make(m.mod_, name); }

    // A second, independent handle on the same module (group size carried over, arguments not).
    [[nodiscard]] L0Kernel clone() const {
        L0Kernel k = make(mod_, name_);
        if (k && local_.groupSizeX) {
            const ze_result_t rc = k.set_group_size(local_.groupSizeX, local_.groupSizeY, local_.groupSizeZ);
            if (rc != ZE_RESULT_SUCCESS) { k.reset(); k.rc_ = rc; }
        }
        return k;
    }

    explicit operator bool() const noexcept { return k_ != nullptr; }
    [[nodiscard]] ze_kernel_handle_t handle() const noexcept { return k_; }
    [[nodiscard]] ze_result_t result() const noexcept { return rc_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const L0KernelProperties& properties() const noexcept { return props_; }

    // True only for a live kernel with no spill and at most `allow_private_bytes` of private memory.
    [[nodiscard]] bool verify_zero_spill(uint32_t allow_private_bytes = 0) const noexcept {
        return k_ && props_.spillMemSize == 0 && props_.privateMemSize <= allow_private_bytes;
    }

    // Work-group size for all later launches; repeating the current size makes no driver call.
    [[nodiscard]] ze_result_t set_group_size(uint32_t x, uint32_t y = 1, uint32_t z = 1) noexcept {
        if (!k_) return ZE_RESULT_ERROR_UNINITIALIZED;
        if (!x || !y || !z) return ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION;
        if (local_.groupSizeX == x && local_.groupSizeY == y && local_.groupSizeZ == z) return ZE_RESULT_SUCCESS;
        const ze_result_t rc = mod_->api->set_group_size(k_, x, y, z);
        local_ = rc == ZE_RESULT_SUCCESS ? L0GroupSize{x, y, z} : L0GroupSize{}; // unknown after a failure
        return rc;
    }

    // Set all arguments, in order. The driver checks each size here, so call it once before relying on
    // launch_with_args(), whose Level Zero entry point receives no sizes.
    template <class... Args>
    [[nodiscard]] ze_result_t bind(const Args&... args) noexcept {
        if (!k_) return ZE_RESULT_ERROR_UNINITIALIZED;
        if (sizeof...(Args) != props_.numKernelArgs) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        const auto p = l0_detail::pack_args(args...);
        for (size_t i = 0; i < sizeof...(Args); ++i) {
            const ze_result_t rc = mod_->api->set_arg(k_, static_cast<uint32_t>(i), p.size[i], p.value[i]);
            if (rc != ZE_RESULT_SUCCESS) return rc;
        }
        return ZE_RESULT_SUCCESS;
    }

    // Append gx*gy*gz work GROUPS of the size given to set_group_size(). No allocation, no event, nothing appended
    // unless every step before it succeeded. Ordering comes from the (in-order) command list.
    template <class... Args>
    [[nodiscard]] ze_result_t launch(ze_command_list_handle_t cl, uint32_t gx, uint32_t gy, uint32_t gz,
                                     const Args&... args) noexcept {
        if (const ze_result_t rc = precheck<Args...>(gx, gy, gz); rc != ZE_RESULT_SUCCESS) return rc;
        if (!cl) return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        if (const ze_result_t rc = bind(args...); rc != ZE_RESULT_SUCCESS) return rc;
        const ze_group_count_t groups{gx, gy, gz};
        return mod_->api->append_launch(cl, k_, &groups, nullptr, 0, nullptr);
    }

    // Same launch in one driver call. Overwrites the handle's arguments and group size exactly like launch(), so the
    // same one-kernel-per-thread rule applies. Argument types must match the kernel signature exactly (see bind()).
    template <class... Args>
    [[nodiscard]] ze_result_t launch_with_args(ze_command_list_handle_t cl, uint32_t gx, uint32_t gy, uint32_t gz,
                                               const Args&... args) noexcept {
        if (const ze_result_t rc = precheck<Args...>(gx, gy, gz); rc != ZE_RESULT_SUCCESS) return rc;
        if (!mod_->api->has_launch_with_args) return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
        if (!cl) return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        auto p = l0_detail::pack_args(args...);
        return mod_->api->append_launch_args(cl, k_, ze_group_count_t{gx, gy, gz}, local_,
                                             sizeof...(Args) ? p.direct.data() : nullptr,
                                             nullptr, nullptr, 0, nullptr);
    }
};

} // namespace b70

#if defined(B70_L0_ENABLE_SYCL_INTEROP)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <variant>

namespace b70 {

struct L0QueueHandles {
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_list_handle_t cl = nullptr;
    explicit operator bool() const noexcept { return ctx && dev && cl; }
};

// Native handles of an in-order Level Zero queue backed by an immediate command list; empty (false) otherwise. The
// queue keeps ownership. An out-of-order queue is refused: direct appends carry no events, so nothing would order them.
[[nodiscard]] inline L0QueueHandles l0_queue_handles(const sycl::queue& q) noexcept {
    constexpr auto ze = sycl::backend::ext_oneapi_level_zero;
    try {
        if (!q.is_in_order() || q.get_backend() != ze) return {};
        const auto native = sycl::get_native<ze>(q);
        const auto* cl = std::get_if<ze_command_list_handle_t>(&native);
        if (!cl) return {};
        return {sycl::get_native<ze>(q.get_context()), sycl::get_native<ze>(q.get_device()), *cl};
    } catch (...) {
        return {};
    }
}

} // namespace b70
#endif
