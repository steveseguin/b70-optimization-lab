cmake_minimum_required(VERSION 3.25)
project(Arcane LANGUAGES CXX)

option(B70_BUILD_ENGINE "Build the SYCL engine alongside the CPU tokenizer" ON)
option(B70_XE_LPG "Build only the SIMD dense worker for Intel GPUs without XMX" OFF)
set(default_target intel_gpu_bmg_g31)
if(DEFINED ENV{B70_AOT_TARGET})
    set(default_target "$ENV{B70_AOT_TARGET}")
endif()
set(B70_AOT_TARGET "${default_target}" CACHE STRING "Intel GPU AOT target or spir64 for JIT")
set(targets intel_gpu_bmg_g31 intel_gpu_bmg_g21 spir64)
set_property(CACHE B70_AOT_TARGET PROPERTY STRINGS ${targets})
if(NOT B70_AOT_TARGET IN_LIST targets)
    message(FATAL_ERROR "Unsupported B70_AOT_TARGET '${B70_AOT_TARGET}'. Choose one of ${targets}")
endif()
set(B70_LINK_JOBS 1 CACHE STRING "Parallel SYCL device link jobs")
if(NOT B70_LINK_JOBS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "B70_LINK_JOBS must be a positive integer")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(common_includes include include/runtime include/loaders)
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    # icx's CL front end otherwise ignores the raw -ffp-contract option.
    set(precise /fp:precise /clang:-ffp-contract=off -Wno-overriding-option)
    set(host_flags /O2 /EHsc /bigobj /utf-8 /W4)
else()
    set(precise -fp-model=precise -ffp-contract=off -Wno-overriding-option)
    set(host_flags -O2 -Wall -Wextra)
endif()
if(WIN32)
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Arcane needs an x64 compiler and SDK")
    endif()
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
endif()

# Host-only, including when the selected C++ driver is icpx.
add_executable(arcane_tokenizer tools/arcane_tokenizer.cpp)
if(WIN32)
    target_sources(arcane_tokenizer PRIVATE scripts/utf8.manifest)
endif()
target_include_directories(arcane_tokenizer PRIVATE ${common_includes})
target_compile_definitions(arcane_tokenizer PRIVATE B70_SHARED_HOST_ONLY=1)
target_compile_options(arcane_tokenizer PRIVATE ${host_flags})
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(arcane_tokenizer PRIVATE ${precise})
endif()
if(NOT B70_BUILD_ENGINE)
    return()
endif()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "Select oneAPI icx on Windows or icpx on Linux, or use -DB70_BUILD_ENGINE=OFF")
endif()

# Keep the order and source names in sync with scripts/build.sh TUS.
set(engine_sources
    src/models/inkling2_tu.cpp
    src/models/qwen4_tu.cpp
    src/models/qwen35_tu.cpp
    src/models/other_models_tu.cpp
    src/models/mla_moe_tu.cpp
    src/models/lfm3_tu.cpp
    src/models/muse_tu.cpp
    src/models/nemochonk_tu.cpp
    tools/b70_engine.cpp  # b70_engine_main
)
if(B70_XE_LPG)
    if(NOT B70_AOT_TARGET STREQUAL "spir64")
        message(FATAL_ERROR "B70_XE_LPG requires -DB70_AOT_TARGET=spir64 in a separate build directory")
    endif()
    set(engine_sources
        src/models/other_models_tu.cpp
        src/models/lfm3_tu.cpp
        src/models/muse_tu.cpp
        tools/b70_engine.cpp
    )
endif()
add_executable(b70_engine ${engine_sources})
if(B70_XE_LPG)
    target_compile_definitions(b70_engine PRIVATE B70_XE_LPG=1)
    if(WIN32)
        # Apply measured shape admission only to the model. Standalone probes
        # still exercise the raw R2 path at every width, including rejected ones.
        set_property(SOURCE src/models/muse_tu.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                     B70_XE_LPG_MUSE_SELECTIVE_R2=1)
    endif()
endif()
target_include_directories(b70_engine PRIVATE ${common_includes})
foreach(family IN ITEMS dpas moe attention ssm norm_hc quant sampling)
    target_include_directories(b70_engine PRIVATE include/kernels/${family})
endforeach()
set(sycl_flags -fsycl "-fsycl-targets=${B70_AOT_TARGET}" ${precise}
    -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
target_compile_options(b70_engine PRIVATE ${host_flags} ${sycl_flags})
set(device_split per_source)
if(WIN32)
    # IGC fails on combined Xe2 matrix images. On Xe-LPG a single image request
    # otherwise compiles hundreds of unrelated kernels with the projector settings.
    set(device_split per_kernel)
endif()
if(WIN32 AND NOT B70_XE_LPG)
    # icx -fsycl omits the host CPU feature helpers used by TPAllReduce.
    target_link_libraries(b70_engine PRIVATE clang_rt.builtins-x86_64)
endif()
# These are compiler driver arguments, including at final device link.
target_link_options(b70_engine PRIVATE ${sycl_flags} -fsycl-device-code-split=${device_split}
    "-fsycl-max-parallel-link-jobs=${B70_LINK_JOBS}")
find_package(Threads REQUIRED)
target_link_libraries(b70_engine PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

if(WIN32)
    target_sources(b70_engine PRIVATE scripts/utf8.manifest)
    # Keep the build target and existing launchers working with one binary.
    set_target_properties(b70_engine PROPERTIES OUTPUT_NAME arcane)
    add_custom_command(TARGET b70_engine POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E create_hardlink
                "$<TARGET_FILE:b70_engine>" "$<TARGET_FILE_DIR:b70_engine>/b70_engine.exe"
        BYPRODUCTS b70_engine.exe
        VERBATIM)

    # The vision readers and Inkling cache include <unistd.h> unconditionally.
    # Limit these CRT aliases to consumers of that header in this target.
    set(compat "${CMAKE_CURRENT_BINARY_DIR}/win32")
    target_include_directories(b70_engine PRIVATE "${compat}")
    file(GENERATE OUTPUT "${compat}/unistd.h" CONTENT [=[
#pragma once
#include "platform.hpp"
#include <cstring>
#include <sys/stat.h>
using ssize_t = std::ptrdiff_t;
#define stat _stat64
#define fstat _fstat64
#define S_ISREG(mode) (((mode) & _S_IFMT) == _S_IFREG)
// The only off_t uses here are casts. A UCRT off_t would narrow offsets.
#define off_t(value) static_cast<int64_t>(value)
#define O_CLOEXEC _O_NOINHERIT
#define O_NONBLOCK _O_BINARY
#define O_DIRECTORY 0
#define POSIX_FADV_DONTNEED 4
inline int posix_fadvise(int, int64_t, int64_t, int) { return ENOSYS; }
inline int fchmod(int, int) { errno = ENOSYS; return -1; }
inline int fsync(int fd) { return ::_commit(fd); }
inline int mkostemp(char* name, int flags) {
    if (::_mktemp_s(name, std::strlen(name) + 1)) return -1;
    return ::_open(name, flags | _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
}
// Only private synchronous CRT descriptors for RGB files and cache headers.
// Shared GGUFs use MappedFile::read_at and an independent event per caller.
inline ssize_t pread(int fd, void* dst, size_t n, int64_t off) {
    auto op = b70::MappedFile::read_position(off, nullptr);
    DWORD done = 0;
    if (!::ReadFile(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)), dst,
                    static_cast<DWORD>(n > INT_MAX ? INT_MAX : n), &done, &op)) {
        errno = EIO;
        return -1;
    }
    return done;
}
inline ssize_t pwrite(int fd, const void* src, size_t n, int64_t off) {
    auto op = b70::MappedFile::read_position(off, nullptr);
    DWORD done = 0;
    if (!::WriteFile(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)), src,
                     static_cast<DWORD>(n > INT_MAX ? INT_MAX : n), &done, &op)) {
        errno = EIO;
        return -1;
    }
    return done;
}
]=])
endif()

if(B70_XE_LPG)
    # Opt-in hardware test. Keep the production source manifest unchanged.
    add_executable(test_xe_lpg_projection_gpu EXCLUDE_FROM_ALL tests/test_xe_lpg_projection_gpu.cpp)
    set_target_properties(test_xe_lpg_projection_gpu PROPERTIES EXPORT_COMPILE_COMMANDS OFF)
    target_include_directories(test_xe_lpg_projection_gpu PRIVATE $<TARGET_PROPERTY:b70_engine,INCLUDE_DIRECTORIES>)
    target_compile_definitions(test_xe_lpg_projection_gpu PRIVATE B70_XE_LPG=1)
    target_compile_options(test_xe_lpg_projection_gpu PRIVATE ${host_flags} ${sycl_flags})
    target_link_options(test_xe_lpg_projection_gpu PRIVATE ${sycl_flags} -fsycl-device-code-split=per_source)
    target_link_libraries(test_xe_lpg_projection_gpu PRIVATE Threads::Threads)
endif()
