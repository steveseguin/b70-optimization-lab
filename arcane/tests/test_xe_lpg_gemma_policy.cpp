// Portable compile-time checks. No oneAPI headers, driver or model required.
#include "../include/kernels/dpas/xe_lpg_gemma_policy.hpp"

using namespace b70::gemma_xe1;
constexpr auto e4b = choose(0x8086, 0x7d67, 64, true, 42, 2560, true);
constexpr auto g12b = choose(0x8086, 0x7d67, 64, true, 48, 3840, false);
static_assert(e4b == Profile::e4b && g12b == Profile::g12b);
static_assert(choose(0x8086, 0x7d67, 64, false, 42, 2560, true) == Profile::fallback);
static_assert(choose(0x8086, 0x7d67, 32, true, 42, 2560, true) == Profile::fallback);
static_assert(choose(0x8086, 0x7d68, 64, true, 42, 2560, true) == Profile::fallback);
static_assert(choose(0x1234, 0x7d67, 64, true, 42, 2560, true) == Profile::fallback);
static_assert(choose(0x8086, 0x7d67, 64, true, 42, 2560, false) == Profile::fallback);
static_assert(choose(0x8086, 0x7d67, 64, true, 48, 3840, true) == Profile::fallback);
static_assert(choose(0x8086, 0x7d67, 64, true, 48, 2560, true) == Profile::fallback);
static_assert(rows(Profile::fallback, 10240, 2560, 64) == 0);
static_assert(rows(e4b, 10240, 2560, 1) == 0);
static_assert(rows(e4b, 10240, 2560, 7) == 0);
static_assert(rows(e4b, 10240, 2560, 8) == 4);
static_assert(rows(e4b, 10240, 2560, 31) == 4);
static_assert(rows(e4b, 10240, 2560, 32) == 4);
static_assert(rows(e4b, 2560, 10240, 37) == 2);
static_assert(rows(g12b, 3840, 15360, 256) == 2);
static_assert(rows(g12b, 15360, 3840, 71) == 4);
static_assert(rows(g12b, 15360, 3840, 257) == 0);
static_assert(rows(g12b, 10240, 2560, 64) == 0);
static_assert(rows(e4b, 2560, 10239, 64) == 0);
static_assert(rows(e4b, 262144, 2560, 64) == 0);

int main() {}
