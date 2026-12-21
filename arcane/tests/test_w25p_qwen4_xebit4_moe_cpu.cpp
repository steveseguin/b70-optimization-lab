// Host-only dispatch and packed-address contract for the Qwen4 MT=1 path.
#define B70_SHARED_HOST_ONLY 1
#include "../src/models/qwen4_xebit4_moe_fast.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

using b70::qwen4_wide::use_grouped_mt1;

int main() {
    for (int m = 1; m <= 512; ++m) {
        for (int k : {4, 6, 7, 8}) {
            const bool tested = (m == 16 || m == 32) && (k == 6 || k == 8);
            for (int forced : {0, 1, 2, 4, 8}) {
                for (int chosen : {1, 2, 4}) {
                    const bool mt1 = (forced ? forced : chosen) == 1;
                    assert(use_grouped_mt1(m, k, 512, 2048, 0, 256, 256, forced, chosen) == (tested && mt1));
                }
            }
        }
    }
    static_assert(!use_grouped_mt1(16, 8, 256, 2048, 0, 256, 256, 0, 1));
    static_assert(!use_grouped_mt1(16, 8, 512, 4096, 0, 256, 256, 0, 1));
    static_assert(!use_grouped_mt1(16, 8, 512, 2048, 0, 128, 256, 0, 1));
    static_assert(!use_grouped_mt1(16, 8, 512, 2048, 1, 256, 256, 0, 1));
    static_assert(!use_grouped_mt1(16, 8, 512, 2048, 0, 256, 512, 0, 1));

    for (uint32_t n : {1024u, 2048u}) {
        const uint32_t k = n == 1024 ? 2048 : 512;
        const uint64_t bytes = n * k / 2 + n * k / 32 + 4 * n;
        assert(256 * bytes <= UINT32_MAX);
        for (uint32_t col = 0; col < n; ++col) {
            for (uint32_t t = 0, qi = 0, ui = 0; t < k; t += 64, qi += 8 * n, ui += n) {
                assert(ui + col == uint64_t(t / 64) * n + col);
                for (int j = 0; j < 8; ++j)
                    assert(qi + j * n + col == uint64_t(t / 8 + j) * n + col);
            }
        }
    }
    std::puts("W25P_QWEN4_MT1_PASS");
}
