// Host-only CPU tests for #714 (Muse Wave-2AO actual hybrid FP4 KV layout & fail-closed guards).
// No SYCL or GPU required; compiles cleanly with g++ -fsanitize=address,undefined.
#include "../include/runtime/muse_kv_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

int checks = 0;

void check(bool cond, const char* expr, int line) {
    ++checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

template <class Fn>
void check_throws_invalid(Fn&& fn, const char* label, int line) {
    ++checks;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    } catch (...) {
        std::fprintf(stderr, "FAIL line %d: %s threw unexpected exception type\n", line, label);
        std::exit(1);
    }
    std::fprintf(stderr, "FAIL line %d: %s did not throw std::invalid_argument\n", line, label);
    std::exit(1);
}

#define CHECK_THROWS_INVALID(fn) check_throws_invalid((fn), #fn, __LINE__)

void test_actual_kv_layouts() {
    using namespace b70::muse::fp4kv;
    constexpr int kLayers = 52;
    constexpr int kSwa = 39;

    // 1. All-F16
    const auto all_f16 = describe_actual_kv_layout(/*q8_kv=*/false, /*hybrid_kv=*/false, std::nullopt, kLayers, kSwa);
    CHECK(all_f16.layout == "f16");
    CHECK(all_f16.scale.empty());

    // 2. All-Q8
    const auto all_q8 = describe_actual_kv_layout(/*q8_kv=*/true, /*hybrid_kv=*/false, std::nullopt, kLayers, kSwa);
    CHECK(all_q8.layout == "q8_0");
    CHECK(all_q8.scale.empty());

    // 3. Hybrid 39F16 + 13Q8
    const auto hyb_q8 = describe_actual_kv_layout(/*q8_kv=*/true, /*hybrid_kv=*/true, std::nullopt, kLayers, kSwa);
    CHECK(hyb_q8.layout == "hybrid(39f16+13q8)");
    CHECK(hyb_q8.scale.empty());

    // 4. Hybrid 39F16 + 13FP4 with F16 scales
    const auto hyb_fp4_f16 = describe_actual_kv_layout(/*q8_kv=*/true, /*hybrid_kv=*/true, Fp4ScaleFmt::F16, kLayers, kSwa);
    CHECK(hyb_fp4_f16.layout == "hybrid(39f16+13fp4)");
    CHECK(hyb_fp4_f16.scale == "f16");

    // 5. Hybrid 39F16 + 13FP4 with E8M0 scales
    const auto hyb_fp4_e8m0 = describe_actual_kv_layout(/*q8_kv=*/true, /*hybrid_kv=*/true, Fp4ScaleFmt::E8M0, kLayers, kSwa);
    CHECK(hyb_fp4_e8m0.layout == "hybrid(39f16+13fp4)");
    CHECK(hyb_fp4_e8m0.scale == "e8m0");

    // Verify per-layer formats match each layout.
    CHECK(layer_kv_fmt(false, false, false, 1024) == KvFmt::F16);
    CHECK(layer_kv_fmt(false, false, false, 0) == KvFmt::F16);
    CHECK(layer_kv_fmt(true, false, false, 1024) == KvFmt::Q8);
    CHECK(layer_kv_fmt(true, false, false, 0) == KvFmt::Q8);
    CHECK(layer_kv_fmt(true, true, false, 1024) == KvFmt::F16);
    CHECK(layer_kv_fmt(true, true, false, 0) == KvFmt::Q8);
    CHECK(layer_kv_fmt(true, true, true, 1024) == KvFmt::F16);
    CHECK(layer_kv_fmt(true, true, true, 0) == KvFmt::Fp4);
}

void test_fail_closed_fp4_guards() {
    using namespace b70::muse::fp4kv;

    // Allowed: non-lossless + q8_kv + TP=1.
    check_global_fp4(/*lossless=*/false, /*q8_kv=*/true, /*global_fp4=*/true, /*tp=*/1);
    // Disabled FP4 always allowed regardless of mode/kv/tp.
    check_global_fp4(/*lossless=*/true, /*q8_kv=*/false, /*global_fp4=*/false, /*tp=*/4);

    // Fail-closed guards: Lossless, F16 request, TP != 1.
    CHECK_THROWS_INVALID([] { check_global_fp4(true, true, true, 1); });
    CHECK_THROWS_INVALID([] { check_global_fp4(false, false, true, 1); });
    CHECK_THROWS_INVALID([] { check_global_fp4(true, false, true, 1); });
    CHECK_THROWS_INVALID([] { check_global_fp4(false, true, true, 2); });
    CHECK_THROWS_INVALID([] { check_global_fp4(false, true, true, 4); });

    // Env switch and scale format parsing.
    CHECK(!parse_fp4_switch(nullptr));
    CHECK(!parse_fp4_switch(""));
    CHECK(!parse_fp4_switch("0"));
    CHECK(!parse_fp4_switch("off"));
    CHECK(!parse_fp4_switch("FALSE"));
    CHECK(parse_fp4_switch("1"));
    CHECK(parse_fp4_switch("on"));
    CHECK(parse_fp4_switch("True"));
    CHECK_THROWS_INVALID([] { (void)parse_fp4_switch("2"); });
    CHECK_THROWS_INVALID([] { (void)parse_fp4_switch("maybe"); });

    CHECK(parse_fp4_fmt(nullptr) == Fp4ScaleFmt::F16);
    CHECK(parse_fp4_fmt("") == Fp4ScaleFmt::F16);
    CHECK(parse_fp4_fmt("f16") == Fp4ScaleFmt::F16);
    CHECK(parse_fp4_fmt("F16") == Fp4ScaleFmt::F16);
    CHECK(parse_fp4_fmt("e8m0") == Fp4ScaleFmt::E8M0);
    CHECK(parse_fp4_fmt("E8M0") == Fp4ScaleFmt::E8M0);
    CHECK_THROWS_INVALID([] { (void)parse_fp4_fmt("fp8"); });
}

} // namespace

int main() {
    test_actual_kv_layouts();
    test_fail_closed_fp4_guards();
    std::printf("MUSE_KV_LAYOUT_714 PASS (%d checks)\n", checks);
    return 0;
}
