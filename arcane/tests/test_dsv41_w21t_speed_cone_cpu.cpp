// Wave-21T Track C. Standalone CPU tests, no model or SYCL headers.
#include "../include/runtime/deepseek41_speed_cone.hpp"

#include <array>
#include <cstdio>
#include <numeric>

namespace {
using namespace b70::dsv41_speed_cone;
static_assert(kDsparkPMinSpeed == 0.30f);
int checks = 0, errors = 0;

void check(bool ok, int line) {
    ++checks;
    if (!ok && ++errors <= 10) std::fprintf(stderr, "FAIL line %d\n", line);
}
#define CHECK(x) check((x), __LINE__)

void test_prune() {
    unsetenv("B70_DSV41_SPEED_TOPK");
    constexpr std::int32_t ids[] = {383, 0, 92, 74, 120, 83, 1, 372};
    // Exact binary fractions summing to the router scale 1.5.
    constexpr std::array<float, 8> original{.375f, .25f, .25f, .1875f, .125f, .125f, .125f, .0625f};
    auto w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8) == 6);
    CHECK(w[6] == 0 && w[7] == 0 && w[0] > original[0]);
    CHECK(std::abs(std::accumulate(w.begin(), w.end(), 0.0) - 1.5) < 1e-6);
    CHECK(std::abs(w[0] / w[1] - 1.5f) < 1e-6f);

    // 6-slot EP6 packets default to top-5 unless overridden.
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 6) == 5);
    CHECK(w[5] == 0 && w[6] == original[6]);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 6, 0) == 6 && w == original);

    // The threshold is inclusive. Keep selection order even if bias reorders raw weights.
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 8, .25f, 4, false) == 7);
    CHECK(std::equal(w.begin(), w.begin() + 7, original.begin()) && w[7] == 0);
    w = original;
    w[4] = .03125f;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 8, .25f, 4, false) == 7);
    CHECK(w[4] == .03125f && w[6] == .125f);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 7, .01f, 5) == 5);
    CHECK(w[4] > 0 && w[5] == 0);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 1, .01f, -7, false) == 4);
    CHECK(w[3] == original[3] && w[4] == 0);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 90) == 8 && w == original);
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 4, .1f, 99) == 8 && w == original);
    for (float delta : {-1.0f, INFINITY, NAN})
        CHECK(prune_dsv41_speed_top6(ids, w.data(), 8, 8, delta) == 8 && w == original);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 6, 4, 0, 4, false) == 4);
    CHECK(w[4] == 0 && w[6] == original[6]);  // no writes into the next EP6 row
    CHECK(speed_topk() == 5 && speed_topk(0) == 6);
    CHECK(speed_topk(-1, 8) == 6 && speed_topk(0, 8) == 8);
    for (const char* invalid : {"", "abc", "7x", "-1", "99999999999999"}) {
        setenv("B70_DSV41_SPEED_TOPK", invalid, 1);
        CHECK(speed_topk() == 5 && speed_topk(-1, 8) == 6);
    }
    setenv("B70_DSV41_SPEED_TOPK", "2", 1);
    CHECK(speed_topk() == 4 && speed_topk(7) == 6 && speed_topk(7, 8) == 7);
    setenv("B70_DSV41_SPEED_TOPK", "4", 1);
    w = original;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 6) == 4);
    unsetenv("B70_DSV41_SPEED_TOPK");
    CHECK(speed_topk() == 5);

    w = original;
    CHECK(prune_dsv41_speed_top6(nullptr, w.data(), 8) == 0);
    CHECK(prune_dsv41_speed_top6(ids, nullptr, 8) == 0);
    for (int n : {-1, 0, 3, 9, std::numeric_limits<int>::max()})
        CHECK(prune_dsv41_speed_top6(ids, w.data(), n) == 0 && w == original);
    std::int32_t bad[] = {1, 2, 3, 4, -1};
    CHECK(prune_dsv41_speed_top6(bad, w.data(), 5, 4) == 0 && w == original);
    bad[4] = 384;
    CHECK(prune_dsv41_speed_top6(bad, w.data(), 5, 4) == 0 && w == original);
    for (float invalid : {-1.0f, INFINITY, NAN}) {
        w = original;
        w[7] = invalid;
        CHECK(prune_dsv41_speed_top6(ids, w.data(), 8) == 0 && w[0] == original[0] && w[6] == original[6]);
    }
    w.fill(0);
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8) == 6 && w[0] == 0);
    w[7] = 1;
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8) == 0 && w[7] == 1);
    w.fill(std::numeric_limits<float>::max());
    CHECK(prune_dsv41_speed_top6(ids, w.data(), 8) == 0 && std::isfinite(w[0]));
}

// Independently advance the earliest chunk with an exact output from each block.
// After a skip its ring is stale, so every input row must be exact for 127 positions
// before the next block can run. This includes cross-row mixing inside each chunk.
std::int64_t check_plan(int n, int base, bool ramp) {
    const auto chunks = build_causal_cone_chunks(n, base, ramp);
    std::array<int, 40> exact_from{};
    int pos = 0;
    std::int64_t work = 0;
    for (const auto& c : chunks) {
        const bool narrow = ramp && base == 512 && n > 2541 && n - pos < 2541 + 512;
        const int width = narrow ? 256 : base;
        CHECK(c.start == pos && c.end - pos == std::min(n - pos, width));
        CHECK(c.blocks >= 21 && c.blocks <= 40);
        if (n - c.end < 128) CHECK(c.blocks == 40);
        if (ramp && base == 512) {
            // Every non-final chunk covers the window. Each future chunk beyond the
            // first lets us skip one more block, through block 21 inclusive.
            const auto future = &chunks.back() - &c;
            CHECK(c.blocks == std::clamp(41 - int(future), 21, 40));
        } else {
            // Independent Wave-21S closed form for constant-width chunks.
            const int g = 1 + 126 / base;
            const int future = (n - c.end) / base + int((n - c.end) % base != 0);
            CHECK(c.blocks == std::clamp(41 - (future + g - 1) / g, 21, 40));
        }
        for (int b = 21; b < 40; ++b) {
            if (b >= c.blocks) exact_from[b] = c.end + 127;
            else CHECK(c.start >= exact_from[b - 1]);
        }
        work += std::int64_t(c.end - c.start) * c.blocks;
        pos = c.end;
    }
    CHECK(pos == n && !chunks.empty() && chunks.back().start >= exact_from[39]);
    return work;
}

void test_cone() {
    CHECK(build_causal_cone_chunks(0).empty() && build_causal_cone_chunks(-1).empty());
    CHECK(build_causal_cone_chunks(100, 0).empty() && build_causal_cone_chunks(100, -1).empty());
    for (int width : {1, 17, 64, 126, 127, 128, 256, 511, 512, 513, 600, 1023, 1024}) {
        for (int n : {1, 127, 128, 255, 256, 257, 511, 512, 513, 2540, 2541, 2542, 3052, 3053, 8193})
            check_plan(n, width, false);
    }
    check_plan(std::numeric_limits<int>::max(), std::numeric_limits<int>::max() - 1, true);
    for (int n = 1; n <= 16384; ++n) check_plan(n, 512, true);
    for (int n : {8192, 16384, 32768, 1048576}) {
        const auto fixed = check_plan(n, 512, false);
        const auto ramp = check_plan(n, 512, true);
        CHECK(ramp < fixed);
        std::printf("L=%d block_rows fixed=%lld ramp=%lld\n", n, static_cast<long long>(fixed),
                    static_cast<long long>(ramp));
    }
    setenv("B70_DSV41_CONE_RAMP256", "0", 1);
    CHECK(!cone_ramp256_enabled(cone_ramp256_setting(), true));
    CHECK(build_causal_cone_chunks(8192).size() == 16);
    setenv("B70_DSV41_CONE_RAMP256", "1", 1);
    CHECK(cone_ramp256_enabled(cone_ramp256_setting(), true));
    const auto chunks = build_causal_cone_chunks(8192);
    CHECK(chunks.size() == 21 && chunks.front().end == 512 && chunks.back().start == 8192 - 256);
    CHECK(chunks.front().blocks == 21 && chunks.back().blocks == 40);
    unsetenv("B70_DSV41_CONE_RAMP256");
    CHECK(!cone_ramp256_enabled(cone_ramp256_setting(), true));
    CHECK(cone_ramp256_enabled());
}
}  // namespace

int main() {
    test_prune();
    test_cone();
    std::printf("Wave-21T speed/cone CPU: %d checks, %d errors\n", checks, errors);
    return errors != 0;
}
