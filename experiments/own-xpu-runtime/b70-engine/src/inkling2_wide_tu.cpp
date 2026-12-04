// inkling2_wide_tu.cpp — Isolated SYCL/ESIMD translation unit compiling Inkling-2-Mini Mega-Win #62 Wide
// (B=1..32 multi-sequence, Ring9, 2x B70 Split+Pipe, -multi-bench) directly into the unified b70_engine binary.
//
// Pre-includes all standard/SYCL headers before remapping namespace `ink` -> `ink_wide` so both the
// single/TP backend (namespace `ink`) and the wide backend (namespace `ink_wide`) coexist in ONE single
// executable with zero ODR violations and zero SYCL kernel symbol collisions.

#include "inkling2_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/sycl.hpp>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#define INK_WIDE_MULTI 1
#define INK_EMBEDDED_ENTRY b70_inkling2_wide_entry
#define ink ink_wide

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wignored-attributes"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wconstant-logical-operand"
#pragma clang diagnostic ignored "-Wpsabi"
#endif

#include "../../inkling2/tools/ink_run.cpp"

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#undef ink
#undef INK_EMBEDDED_ENTRY
#undef INK_WIDE_MULTI

namespace b70 {

int inkling2_wide_main(int argc, char** argv) {
    return b70_inkling2_wide_entry(argc, argv);
}

} // namespace b70
