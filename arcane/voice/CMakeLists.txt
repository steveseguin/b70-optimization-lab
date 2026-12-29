# Arcane Voice CLI and CPU tests. Pure C++20, no third-party dependencies, no AVX-512.
#   cmake -S arcane/voice -B /tmp/arcane-voice-build && cmake --build /tmp/arcane-voice-build
cmake_minimum_required(VERSION 3.16)
project(arcane_voice LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ARCANE_VOICE_AVX2 "Enable runtime-dispatched AVX2+FMA+F16C kernels on x86-64 (OFF forces scalar only)" ON)
option(ARCANE_VOICE_NATIVE_AVX2 "Compile CLI TU with global -mavx2 (non-portable; target attributes are always used)" OFF)
option(ARCANE_VOICE_TESTS "Build the CPU test executables" ON)

find_package(Threads REQUIRED)

# Portable by default: AVX2 kernels carry ARCANE_VOICE_TARGET_AVX2 function attributes and
# dispatch through simd::has_avx2_fma_f16c() at runtime, so no global -mavx2 is needed.
add_library(arcane_voice_headers INTERFACE)
target_include_directories(arcane_voice_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(arcane_voice_headers INTERFACE cxx_std_20)
target_compile_options(arcane_voice_headers INTERFACE -Wall -Wextra)
target_link_libraries(arcane_voice_headers INTERFACE Threads::Threads)
if(NOT ARCANE_VOICE_AVX2 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_definitions(arcane_voice_headers INTERFACE ARCANE_VOICE_NO_AVX2=1)
endif()

add_executable(arcane-voice arcane_voice.cpp)
target_link_libraries(arcane-voice PRIVATE arcane_voice_headers)
set_target_properties(arcane-voice PROPERTIES CXX_EXTENSIONS OFF)
if(ARCANE_VOICE_NATIVE_AVX2 AND ARCANE_VOICE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(arcane-voice PRIVATE -mavx2 -mfma -mf16c)
endif()

if(ARCANE_VOICE_TESTS)
  enable_testing()
  foreach(name test_voice_foundation_cpu test_voice_p2d_cpu test_voice_p2e_cpu test_voice_p2f_cpu)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE arcane_voice_headers)
    set_target_properties(${name} PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  target_compile_definitions(test_voice_p2f_cpu PRIVATE ARCANE_VOICE_CLI_PATH="$<TARGET_FILE:arcane-voice>")
  add_dependencies(test_voice_p2f_cpu arcane-voice)
endif()
