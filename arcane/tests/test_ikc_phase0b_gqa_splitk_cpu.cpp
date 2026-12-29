// test_ikc_phase0b_gqa_splitk_cpu.cpp — Host-only (SYCL-free) boundary and sizing gates for the
// GQA Split-K pure sizing helpers in kernels/attention/xe2_gqa_splitk.hpp.
//
// Build & run (plain g++, no SYCL headers required):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined,leak
//       -DB70_SHARED_HOST_ONLY -Iarcane/include
//       arcane/tests/test_ikc_phase0b_gqa_splitk_cpu.cpp -o /tmp/test_ikc_phase0b_gqa_splitk_cpu
//   /tmp/test_ikc_phase0b_gqa_splitk_cpu
//
// Prints: test_ikc_phase0b_gqa_splitk_cpu: checks=<N> fails=0

#include "kernels/attention/xe2_gqa_splitk.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

long long g_checks = 0;
long long g_fails = 0;

void check(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 64) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        }
    }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)

size_t active_window(int max_seq_len, int swa_window) {
    const long long w = (swa_window > 0) ? (max_seq_len < swa_window ? max_seq_len : swa_window)
                                         : static_cast<long long>(max_seq_len);
    return w > 0 ? static_cast<size_t>(w) : 0u;
}

void test_row_splits() {
    namespace d = b70::detail;
    const int kRowLens[] = {0, -1, 64, 127, 128, 129, 256, 4096, INT_MAX};
    const int kNHeads[] = {0, -1, 10, 32, 64};
    const int kHds[] = {128, 256, 512};

    for (int row_len : kRowLens) {
        for (int n_heads : kNHeads) {
            for (int hd : kHds) {
                const int s = d::gqa_splitk_row_splits(row_len, n_heads, hd);
                CHECK(s >= 0);
                CHECK(s <= d::kGqaSplitkMaxSplits);
                const bool invalid = (row_len < 128 || n_heads <= 0 || hd <= 0);
                if (invalid) {
                    CHECK(s == 0);
                    continue;
                }
                const size_t min_floats = static_cast<size_t>(n_heads) * static_cast<size_t>(hd + 2);
                if (min_floats > d::kGqaSplitkRowCapFloats) {
                    CHECK(s == 0);
                } else {
                    CHECK(s >= 1);
                    CHECK(static_cast<size_t>(n_heads) * static_cast<size_t>(s) *
                                  static_cast<size_t>(hd + 2) <=
                              d::kGqaSplitkRowCapFloats);
                    // Split count never exceeds the minimum-key granularity of row_len.
                    CHECK(s <= (row_len / d::kGqaSplitkMinKeys > 1 ? row_len / d::kGqaSplitkMinKeys : 1));
                }
            }
        }
    }

    // Monotonic non-decreasing split count with row_len once past the 128-key minimum.
    for (int n_heads : {1, 2, 10, 32, 64, 128}) {
        for (int hd : kHds) {
            int prev = d::gqa_splitk_row_splits(128, n_heads, hd);
            for (int row_len = 129; row_len <= 65536; row_len += 97) {
                const int cur = d::gqa_splitk_row_splits(row_len, n_heads, hd);
                CHECK(cur >= prev);
                CHECK(cur <= d::kGqaSplitkMaxSplits);
                prev = cur;
            }
        }
    }

    // Huge n_heads where n_heads * (hd + 2) exceeds kGqaSplitkRowCapFloats (incl. INT_MAX overflow guard).
    for (int hd : kHds) {
        const size_t first_over_cap = d::kGqaSplitkRowCapFloats / static_cast<size_t>(hd + 2) + 1u;
        CHECK(first_over_cap < static_cast<size_t>(INT_MAX));
        CHECK(d::gqa_splitk_row_splits(4096, static_cast<int>(first_over_cap), hd) == 0);
        CHECK(d::gqa_splitk_row_splits(4096, static_cast<int>(first_over_cap) * 2, hd) == 0);
        CHECK(d::gqa_splitk_row_splits(4096, INT_MAX, hd) == 0);
        CHECK(d::gqa_splitk_row_splits(INT_MAX, INT_MAX, hd) == 0);
        // Largest n_heads that still fits a single row must return a positive in-cap split count.
        const int max_fit_heads = static_cast<int>(d::kGqaSplitkRowCapFloats / static_cast<size_t>(hd + 2));
        const int s_fit = d::gqa_splitk_row_splits(4096, max_fit_heads, hd);
        CHECK(s_fit >= 1);
        CHECK(static_cast<size_t>(max_fit_heads) * static_cast<size_t>(s_fit) *
                      static_cast<size_t>(hd + 2) <=
                  d::kGqaSplitkRowCapFloats);
    }

    // Non-positive head_dim / extreme row_len inputs fail closed without UB.
    CHECK(d::gqa_splitk_row_splits(4096, 32, 0) == 0);
    CHECK(d::gqa_splitk_row_splits(4096, 32, -1) == 0);
    CHECK(d::gqa_splitk_row_splits(INT_MIN, 32, 128) == 0);
}

void test_straddles_128() {
    namespace d = b70::detail;
    // Exact 127 -> 128 straddle inside window.
    CHECK(d::gqa_splitk_straddles_128(125, 4, 1024));   // ends 126,127,128,129
    CHECK(!d::gqa_splitk_straddles_128(125, 4, 127));   // SWA=127 caps every row at 127 (<128)
    CHECK(d::gqa_splitk_straddles_128(125, 4, 128));    // ends 126,127,128(window start 0, len 128),129(len 128) -> mixed
    CHECK(!d::gqa_splitk_straddles_128(0, 4, 1024));    // all rows < 128
    CHECK(d::gqa_splitk_straddles_128(0, 128, 0));      // rows 1..128 straddle
    CHECK(!d::gqa_splitk_straddles_128(0, 127, 0));     // rows 1..127 all < 128
    CHECK(!d::gqa_splitk_straddles_128(127, 2, 0));     // rows 128,129 all >= 128
    CHECK(d::gqa_splitk_straddles_128(126, 2, 0));      // rows 127,128 straddle
    CHECK(!d::gqa_splitk_straddles_128(125, 1, 1024));  // M <= 1 never straddles
    CHECK(!d::gqa_splitk_straddles_128(125, 0, 1024));
    CHECK(!d::gqa_splitk_straddles_128(125, -1, 1024));
    CHECK(!d::gqa_splitk_straddles_128(-1, 4, 1024));   // negative pos0 rejected
    CHECK(!d::gqa_splitk_straddles_128(125, 4, -1));    // negative swa_window rejected

    // Straddle near end-of-SWA window: rows reaching past swa_window are capped to swa_window.
    CHECK(d::gqa_splitk_straddles_128(124, 6, 129));    // window 129 > 128: len grows 125..129 then caps at 129
    CHECK(!d::gqa_splitk_straddles_128(124, 6, 127));   // capped at 127, never reaches 128

    // Overflow guards near INT_MAX.
    CHECK(!d::gqa_splitk_straddles_128(INT_MAX, 4, 1024));
    CHECK(!d::gqa_splitk_straddles_128(INT_MAX - 2, 4, 1024));
    CHECK(!d::gqa_splitk_straddles_128(INT_MAX - 4, 4, 1024));  // valid range, all row_len huge -> no straddle
    CHECK(!d::gqa_splitk_straddles_128(INT_MAX - 128, 4, 0));  // rows INT_MAX-127.. all >= 128

    // Exhaustive small-grid consistency against direct per-row window arithmetic in 64-bit.
    for (int swa : {0, 64, 127, 128, 129, 512}) {
        for (int pos0 = 0; pos0 < 260; ++pos0) {
            for (int M : {1, 2, 3, 4, 8, 16, 128, 130}) {
                bool has_ge128 = false, has_lt128 = false;
                for (int m = 0; m < M; ++m) {
                    const long long end = static_cast<long long>(pos0) + m + 1;
                    const long long start = (swa > 0 && end > swa) ? end - swa : 0;
                    const long long rl = end - start;
                    if (rl >= 128) has_ge128 = true;
                    else has_lt128 = true;
                }
                CHECK(d::gqa_splitk_straddles_128(pos0, M, swa) == (has_ge128 && has_lt128));
            }
        }
    }
}

void test_workspace_floats() {
    namespace d = b70::detail;
    const int kMaxM[] = {0, -1, 1, 8, 64, 512, INT_MAX};
    const int kMaxSeq[] = {0, -1, 64, 127, 128, 512, 4096, 16384};
    const int kSwa[] = {0, 127, 512, 4096};
    const int kNHeads[] = {10, 32};
    const int kHds[] = {128, 256, 512};

    for (int max_m : kMaxM) {
        for (int max_seq_len : kMaxSeq) {
            for (int swa_window : kSwa) {
                const size_t aw = active_window(max_seq_len, swa_window);
                for (int n_heads : kNHeads) {
                    for (int hd : kHds) {
                        const size_t w = b70::gqa_splitk_workspace_floats(
                            max_m, max_seq_len, n_heads, hd, swa_window);
                        CHECK(w <= d::kGqaSplitkRowCapFloats);
                        if (max_m <= 0 || max_seq_len <= 0 || aw < 128u) {
                            CHECK(w == 0);
                            continue;
                        }
                        const int splits = d::gqa_splitk_row_splits(
                            static_cast<int>(aw), n_heads, hd);
                        const size_t row_floats = static_cast<size_t>(n_heads) *
                                                  static_cast<size_t>(splits) *
                                                  static_cast<size_t>(hd + 2);
                        if (splits <= 0 || row_floats > d::kGqaSplitkRowCapFloats) {
                            CHECK(w == 0);
                            continue;
                        }
                        CHECK(w >= row_floats);
                        CHECK(w % row_floats == 0);
                        CHECK(w / row_floats >= 1u);
                        if (max_m == 1) {
                            CHECK(w == row_floats);
                        } else {
                            CHECK(w / row_floats <= static_cast<size_t>(max_m));
                        }
                    }
                }
            }
        }
    }

    // SWA capping: swa_window=512 on 16384 max_seq_len sizes identically to max_seq_len=512, swa_window=0.
    for (int max_m : kMaxM) {
        for (int n_heads : kNHeads) {
            for (int hd : kHds) {
                CHECK(b70::gqa_splitk_workspace_floats(max_m, 16384, n_heads, hd, 512) ==
                      b70::gqa_splitk_workspace_floats(max_m, 512, n_heads, hd, 0));
                CHECK(b70::gqa_splitk_workspace_floats(max_m, 16384, n_heads, hd, 4096) ==
                      b70::gqa_splitk_workspace_floats(max_m, 4096, n_heads, hd, 0));
                // max_seq_len smaller than swa_window uses max_seq_len as the active window.
                CHECK(b70::gqa_splitk_workspace_floats(max_m, 256, n_heads, hd, 4096) ==
                      b70::gqa_splitk_workspace_floats(max_m, 256, n_heads, hd, 0));
                // SWA smaller than 128 keys disables Split-K (active window < 128) on long sequences.
                CHECK(b70::gqa_splitk_workspace_floats(max_m, 16384, n_heads, hd, 127) == 0);
            }
        }
    }

    // Default swa_window argument is 0.
    CHECK(b70::gqa_splitk_workspace_floats(8, 4096, 32, 128) ==
          b70::gqa_splitk_workspace_floats(8, 4096, 32, 128, 0));

    // Huge / invalid n_heads and head_dim fail closed and never overflow size_t math.
    for (int hd : kHds) {
        CHECK(b70::gqa_splitk_workspace_floats(8, 4096, 0, hd, 0) == 0);
        CHECK(b70::gqa_splitk_workspace_floats(8, 4096, -1, hd, 0) == 0);
        CHECK(b70::gqa_splitk_workspace_floats(8, 4096, INT_MAX, hd, 0) == 0);
        const int over_cap_heads = static_cast<int>(d::kGqaSplitkRowCapFloats / (hd + 2) + 1);
        CHECK(b70::gqa_splitk_workspace_floats(8, 4096, over_cap_heads, hd, 0) == 0);
        CHECK(b70::gqa_splitk_workspace_floats(64, 4096, over_cap_heads, hd, 0) == 0);
        CHECK(b70::gqa_splitk_workspace_floats(INT_MAX, 16384, over_cap_heads, hd, 0) == 0);
    }
    CHECK(b70::gqa_splitk_workspace_floats(8, 4096, 32, 0, 0) == 0);
    CHECK(b70::gqa_splitk_workspace_floats(8, 4096, 32, -128, 0) == 0);
}

} // namespace

int main() {
    test_row_splits();
    test_straddles_128();
    test_workspace_floats();
    std::printf("test_ikc_phase0b_gqa_splitk_cpu: checks=%lld fails=%lld\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
