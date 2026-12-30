// Issue #385: Pure-host CPU boundary unit test for Windows Xe-LPG / SYCL device
// mass_width() and bit_ceil() non-greedy sampling math in arcane/src/models/muse_glimmer_sample.hpp.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       arcane/tests/test_muse_sample_win_math_385_cpu.cpp -o /tmp/test_muse_sample_win_math_385_cpu
//   /tmp/test_muse_sample_win_math_385_cpu

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(expr)) {                                                       \
            ++g_failures;                                                    \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);     \
        }                                                                    \
    } while (0)

// Exact software model of OpenCL/SYCL sycl::clz(uint32_t) and sycl::clz(uint64_t):
// returns 32 / 64 for input 0, matching Khronos SYCL / SPIR-V OpenCL.std clz semantics.
constexpr uint32_t sycl_clz_u32(uint32_t x) noexcept {
    return x == 0u ? 32u : static_cast<uint32_t>(std::countl_zero(x));
}

constexpr uint64_t sycl_clz_u64(uint64_t x) noexcept {
    return x == 0ull ? 64ull : static_cast<uint64_t>(std::countl_zero(x));
}

// Exact Windows device formulas from arcane/src/models/muse_glimmer_sample.hpp:36-41 and :431-436.
constexpr int win_mass_width(uint64_t x) noexcept {
    return 64 - static_cast<int>(sycl_clz_u64(x));
}

constexpr uint32_t win_bit_ceil_u32(uint32_t nc) noexcept {
    return nc <= 1u ? 1u : (1u << (32u - sycl_clz_u32(nc - 1u)));
}

// Exact mirror of b70::muse::fsample::top_p_target_u64 using the Windows device mass_width.
inline uint64_t top_p_target_u64_win(uint64_t total, float top_p) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(top_p);
    const uint32_t field = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x007FFFFFu;
    if (!total || (bits & 0x7FFFFFFFu) == 0 || (bits >> 31) || (field == 0xFFu && frac)) return 1;
    if (field == 0xFFu) return ~uint64_t(0);
    const uint64_t b = field ? (frac | 0x00800000u) : frac;
    int exp = int(field ? field : 1u) - 150;

    uint64_t a = total;
    if (const int drop = win_mass_width(total) - 53; drop > 0) {
        const uint64_t rest = total & ((uint64_t(1) << drop) - 1), half = uint64_t(1) << (drop - 1);
        a = total >> drop;
        a += rest > half || (rest == half && (a & 1));
        exp += drop;
    }
    const uint64_t low = (a & 0xFFFFFFFFu) * b;
    const uint64_t high = (a >> 32) * b + (low >> 32);
    uint64_t lo = (high << 32) | (low & 0xFFFFFFFFu);
    const uint64_t hi = high >> 32;
    const int width = hi ? 64 + win_mass_width(hi) : win_mass_width(lo);
    if (const int drop = width - 53; drop > 0) {
        const uint64_t rest = lo & ((uint64_t(1) << drop) - 1), half = uint64_t(1) << (drop - 1);
        lo = (lo >> drop) | (hi << (64 - drop));
        lo += rest > half || (rest == half && (lo & 1));
        exp += drop;
    }
    if (exp <= -64) return 1;
    if (exp < 0) lo >>= -exp;
    else if (exp + win_mass_width(lo) > 64) return ~uint64_t(0);
    else lo <<= exp;
    return lo ? lo : 1;
}

inline uint64_t top_p_target_fp64_ref(uint64_t total, float top_p) noexcept {
    if (!total || !(top_p > 0.0f) || std::isnan(top_p)) return 1;
    if (std::isinf(top_p)) return ~uint64_t(0);
    const double prod = static_cast<double>(total) * static_cast<double>(top_p);
    if (!(prod >= 1.0)) return 1;
    if (prod >= 18446744073709551616.0) return ~uint64_t(0);
    return static_cast<uint64_t>(prod);
}

void test_mass_width_parity() {
    CHECK(win_mass_width(0ull) == std::bit_width(0ull));
    CHECK(win_mass_width(1ull) == std::bit_width(1ull));
    CHECK(win_mass_width(std::numeric_limits<uint64_t>::max()) ==
          std::bit_width(std::numeric_limits<uint64_t>::max()));

    for (unsigned k = 0; k < 64; ++k) {
        const uint64_t p = uint64_t(1) << k;
        CHECK(win_mass_width(p) == std::bit_width(p));
        CHECK(win_mass_width(p - 1u) == std::bit_width(p - 1u));
        if (p < std::numeric_limits<uint64_t>::max()) {
            CHECK(win_mass_width(p + 1u) == std::bit_width(p + 1u));
        }
    }

    uint64_t x = 0x123456789ABCDEF1ull;
    for (int i = 0; i < 4096; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const uint64_t v = x * 0x2545F4914F6CDD1Dull;
        CHECK(win_mass_width(v) == std::bit_width(v));
    }
}

void test_bit_ceil_parity() {
    // Exhaustively test ALL nc in [0, 512], covering the entire ResolveAndGumbelKernel kWg=256 domain
    // and every power-of-2 boundary (0, 1, 2, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256).
    for (uint32_t nc = 0; nc <= 512; ++nc) {
        CHECK(win_bit_ceil_u32(nc) == std::bit_ceil(nc));
    }
    // Also test all 32-bit representable power-of-2 edges up to 2^31.
    for (unsigned k = 1; k <= 31; ++k) {
        const uint32_t p = uint32_t(1) << k;
        CHECK(win_bit_ceil_u32(p - 1u) == std::bit_ceil(p - 1u));
        CHECK(win_bit_ceil_u32(p) == std::bit_ceil(p));
        if (k < 31) CHECK(win_bit_ceil_u32(p + 1u) == std::bit_ceil(p + 1u));
    }
}

void test_top_p_target_u64_boundaries() {
    const std::vector<uint64_t> totals = {
        0ull, 1ull, 2ull, 3ull, 31ull, 32ull, 33ull, 63ull, 64ull, 65ull,
        (uint64_t(1) << 40),
        (uint64_t(1) << 40) + 1ull,
        (uint64_t(1) << 48) - 1ull,
        (uint64_t(1) << 53) - 1ull,
        (uint64_t(1) << 53),
        (uint64_t(1) << 53) + 1ull,
        (uint64_t(1) << 53) + 2ull,
        (uint64_t(1) << 53) + 3ull,
        (uint64_t(1) << 58) + 0x123456789ull,
        std::numeric_limits<uint64_t>::max() - 1ull,
        std::numeric_limits<uint64_t>::max(),
    };
    const std::vector<float> ps = {
        0.0f, -0.0f, -0.5f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::min(),
        1e-6f, 0.01f, 0.1f, 0.25f, 0.5f, 0.75f, 0.9f, 0.95f, 0.999999f, 1.0f,
    };

    for (uint64_t total : totals) {
        for (float p : ps) {
            CHECK(top_p_target_u64_win(total, p) == top_p_target_fp64_ref(total, p));
        }
    }
}

void test_source_wiring_lockstep() {
    std::ifstream f("arcane/src/models/muse_glimmer_sample.hpp");
    if (!f.good()) return; // allow running outside repo root
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("return 64 - int(sycl::clz(x));") != std::string::npos);
    CHECK(src.find("const uint32_t span = nc <= 1 ? 1u : 1u << (32 - sycl::clz(nc - 1u));") != std::string::npos);
}

} // namespace

int main() {
    test_mass_width_parity();
    test_bit_ceil_parity();
    test_top_p_target_u64_boundaries();
    test_source_wiring_lockstep();

    std::printf("MUSE_SAMPLE_WIN_MATH_385_CPU %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
