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
    int cases = 0;
    for (int slots = 1; slots <= 64; ++slots) {
        for (int rows = 0; rows <= 65; ++rows) {
            for (bool wide : {false, true}) {
                for (bool spec : {false, true}) {
                    const MoeBatch batch{slots, rows, wide, spec};
                    const bool plain = wide && !spec && slots >= 9 &&
                                       rows >= 9 && rows <= std::min(32, slots);
                    assert(batch.plain() == plain);
                    for (bool enabled : {false, true}) {
                        for (bool q8 : {false, true}) {
                            // Same graph across live mode changes. Include Lossless
                            // with a forced Q8 flag to test the independent mode guard.
                            for (auto mode : {QualityMode::Lossless, QualityMode::Balanced,
                                              QualityMode::Speed, QualityMode::Lossless}) {
                                const bool fast = batch.grouped(enabled, mode, q8, 1, 2048, 512, 256, 8);
                                // Neither path reads the KV cache, so its precision does not matter.
                                assert(fast == (plain && enabled && mode != QualityMode::Lossless && rows >= 16));
                                const bool fast6 = batch.grouped(enabled, mode, q8, 1, 2048, 512, 256, 6);
                                assert(fast6 == fast);
                                const bool hc = batch.fast_hc(enabled, mode, q8, 1, true, true, 32, 2048, 4, 256);
                                assert(hc == fast);
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
    }

    constexpr auto bal = QualityMode::Balanced;
    for (int rows = 9; rows <= 32; ++rows) {
        const MoeBatch batch{32, rows, true, false};
        assert(!batch.grouped(true, bal, true, 2, 2048, 512, 256, 8));
        assert(!batch.grouped(true, bal, true, 1, 4096, 512, 256, 8));
        assert(!batch.grouped(true, bal, true, 1, 2048, 256, 256, 8));
        assert(!batch.grouped(true, bal, true, 1, 2048, 512, 128, 8));
        assert(!batch.grouped(true, bal, true, 1, 2048, 512, 256, 4));
        assert(!batch.grouped(true, bal, true, 1, 2048, 512, 256, 7));
        // A flattened verify can be wider than its live slot count.
        for (int slots = 1; slots <= 8; ++slots) {
            b70::VerifyScope verify;
            const MoeBatch wm{slots, rows, true, b70::verify_mode_on()};
            assert(!wm.grouped(true, bal, true, 1, 2048, 512, 256, 8));
        }
        assert(!b70::verify_mode_on());
    }
    std::printf("W25I_QWEN4_WIDE_DECODE_CPU_PASS cases=%d\n", cases);
}
