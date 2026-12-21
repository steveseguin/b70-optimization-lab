// Host only. Compile with C++20 and -Iarcane/include/runtime.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/qwen4_graph.hpp"

#include <cassert>
#include <cstdio>

using b70::QualityMode;
using b70::qwen4_wide::MoeBatch;

int main() {
    constexpr auto balanced = QualityMode::Balanced;
    constexpr auto lossless = QualityMode::Lossless;
    int cases = 0;
    for (int slots : {1, 8, 9, 15, 16, 17, 31, 32, 64}) {
        for (int m = 0; m <= 65; ++m) {
            for (bool wide : {false, true}) {
                for (bool spec : {false, true}) {
                    const MoeBatch batch{slots, m, wide, spec};
                    for (int tp : {1, 2, 4}) {
                        for (bool xe : {false, true}) {
                            const bool eligible = wide && !spec && m >= 16 && m <= 32 &&
                                                  m <= slots && tp == 1 && xe;
                            for (auto mode : {lossless, balanced, QualityMode::Speed, lossless}) {
                                const bool exact = batch.exact_decode(mode, xe, tp);
                                assert(exact == (eligible && mode == lossless));
                                {
                                    b70::VerifyScope guard(exact);
                                    assert(b70::dispatch_m(m) == (exact ? 1 : m));
                                }
                                assert(!b70::verify_mode_on());
                                for (bool enabled : {false, true}) {
                                    for (bool q8 : {false, true}) {
                                        const bool fast = batch.fast_hc(enabled, mode, q8, tp, xe, true,
                                                                        m, 2048, 4, 256);
                                        assert(fast == (eligible && enabled && q8 && mode != lossless));
                                        assert(!(fast && exact));
                                        if (fast) {
                                            assert(batch.grouped(enabled, mode, q8, tp, 2048, 512, 256, 8));
                                            assert(batch.grouped(enabled, mode, q8, tp, 2048, 512, 256, 6));
                                        }
                                        ++cases;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Include both full tiles and every partial second tile.
    for (int m = 16; m <= 32; ++m) {
        const MoeBatch b{32, m, true, false};
        assert(!b.fast_hc(true, balanced, true, 1, true, false, 32, 2048, 4, 256));
        assert(!b.fast_hc(true, balanced, true, 1, true, true, m - 1, 2048, 4, 256));
        assert(!b.fast_hc(true, balanced, true, 1, true, true, 32, 4096, 4, 256));
        assert(!b.fast_hc(true, balanced, true, 1, true, true, 32, 2048, 2, 256));
        assert(!b.fast_hc(true, balanced, true, 1, true, true, 32, 2048, 4, 128));
    }

    for (int n : {512, 1024, 8192, 12288})
        assert(MoeBatch::rotation_matches(101, 101, 128, 2048, 0, 2048, n));
    assert(!MoeBatch::rotation_matches(101, 102, 128, 2048, 0, 2048, 1024));
    assert(!MoeBatch::rotation_matches(101, 101, 64, 2048, 0, 2048, 1024));
    assert(!MoeBatch::rotation_matches(101, 101, 128, 4096, 0, 2048, 1024));
    assert(!MoeBatch::rotation_matches(101, 101, 128, 2048, 128, 2048, 1024));
    assert(!MoeBatch::rotation_matches(101, 101, 128, 2048, 0, 1024, 1024));
    assert(!MoeBatch::rotation_matches(101, 101, 128, 2048, 0, 2048, 0));
    assert(!MoeBatch::rotation_matches(101, 101, 128, 2048, 0, 2048, 1025));
    std::printf("W25J_QWEN4_WIDE_B32_CPU_PASS cases=%d\n", cases);
}
