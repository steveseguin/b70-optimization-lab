#pragma once
// Host-only Level Zero symbol lookup. No SYCL or Level Zero headers, link-time
// driver dependency, device enumeration or zeInit. Missing APIs are optional.
#include <type_traits>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #undef OUT
  #undef small
  #undef near
  #include <bit>
#else
  #include <dlfcn.h>
#endif

namespace b70 {

// Keep this owner alive until the last call through any resolved pointer,
// including teardown. Use decltype(&zeFoo) to preserve ZE_APICALL on Windows.
class ZeDynLoader {
#ifdef _WIN32
    HMODULE handle_ = ::LoadLibraryA("ze_loader.dll");
#else
    void* handle_ = ::dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif

public:
    ZeDynLoader() noexcept = default;
    ZeDynLoader(const ZeDynLoader&) = delete;
    ZeDynLoader& operator=(const ZeDynLoader&) = delete;

    ~ZeDynLoader() {
        if (!handle_) return;
#ifdef _WIN32
        ::FreeLibrary(handle_);
#else
        ::dlclose(handle_);
#endif
    }

    explicit operator bool() const noexcept { return handle_ != nullptr; }

    template<class Fn>
    [[nodiscard]] Fn symbol(const char* name) const noexcept {
        static_assert(std::is_pointer_v<Fn> && std::is_function_v<std::remove_pointer_t<Fn>>);
        if (!handle_ || !name || !*name) return nullptr;
#ifdef _WIN32
        return std::bit_cast<Fn>(::GetProcAddress(handle_, name));
#else
        return reinterpret_cast<Fn>(::dlsym(handle_, name));
#endif
    }
};

} // namespace b70
