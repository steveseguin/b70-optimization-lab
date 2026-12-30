// Host-only CPU regression tests for Issue #733: gate Muse narrow Q8_0_P WK13/26 to single-rank (tp == 1).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/src/models arcane/tests/test_muse_narrow_wk_tp_cpu.cpp -o /tmp/test_muse_narrow_wk_tp_cpu
//   ASAN_OPTIONS=detect_leaks=0 /tmp/test_muse_narrow_wk_tp_cpu

#include "muse_narrow_wk_policy.hpp"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int checks = 0;
int failures = 0;

void check(bool cond, const char* msg, int line) {
    ++checks;
    if (!cond) {
        ++failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct MockNarrowGraph {
    int tp = 1;
    int configured_wk = 13;
    int q8p_min_m = 4;
    int max_k = 19968;
    bool is_lossless = false;
    bool kq_int8_on = true;
    bool stats_enabled = false;
    std::atomic<size_t> dispatches{0};

    int effective_wk() const noexcept { return muse::q8p::effective_narrow_wk(tp, configured_wk); }

    bool dispatch(bool is_q8p, bool gate_up, bool p32, int force_ks, int width, int K, int M) {
        const int eff = effective_wk();
        const bool ok = muse::q8p::narrow_wk_admitted(
            tp, configured_wk, is_lossless, kq_int8_on, is_q8p, gate_up, p32, force_ks, width, K, M, q8p_min_m, max_k);
        const bool counter_match = !is_lossless && kq_int8_on && M >= q8p_min_m && K <= max_k &&
                                   is_q8p && !gate_up && !p32 && force_ks == 0 &&
                                   muse::q8p::narrow_wk_shape(width, K, M, eff);
        CHECK(ok == counter_match);
        if (ok) dispatches.fetch_add(1, std::memory_order_relaxed);
        return ok;
    }

    size_t flush_stats(bool& printed) {
        const size_t n = dispatches.exchange(0, std::memory_order_relaxed);
        printed = stats_enabled;
        return n;
    }
};

} // namespace

int main() {
    using namespace muse::q8p;

    // 1. Exhaustive 108-case matrix: TP in {1,2,4} x {wk, wk+wv} x M in {1,4,5,8,16,17} x WK in {0,13,26}
    constexpr int kK = 6656; // 26 superblocks
    int raw_multirank_admitted = 0;
    int eff_multirank_admitted = 0;
    int tp1_admitted = 0;
    for (int tp : {1, 2, 4}) {
        const int widths[2] = {tp == 1 ? 256 : 128, tp == 1 ? 512 : 256};
        for (int width : widths) {
            for (int M : {1, 4, 5, 8, 16, 17}) {
                for (int wk : {0, 13, 26}) {
                    const bool raw_ok = narrow_wk_shape(width, kK, M, wk);
                    const int eff = effective_narrow_wk(tp, wk);
                    const bool eff_ok = narrow_wk_shape(width, kK, M, eff);
                    if (tp > 1) {
                        if (raw_ok) ++raw_multirank_admitted;
                        if (eff_ok) ++eff_multirank_admitted;
                        CHECK(eff == 0);
                        CHECK(!eff_ok);
                    } else {
                        CHECK(eff == wk);
                        CHECK(eff_ok == raw_ok);
                        if (eff_ok) ++tp1_admitted;
                    }
                }
            }
        }
    }
    CHECK(raw_multirank_admitted == 40); // TP2/4 raw shape without TP gate admits M={1,4,5,8,16} x 2 widths x 2 WK x 2 TPs = 40
    CHECK(eff_multirank_admitted == 0);  // Effective-WK TP=1 gate admits strictly 0 multi-rank cases
    CHECK(tp1_admitted == 20);           // TP=1 preserves all 20 valid W2AS cases

    // 2. Graph-level Balanced M5/M8/M16 across TP1/TP2/TP4 and explicit WK 0/13/26
    for (int tp : {1, 2, 4}) {
        for (int wk : {0, 13, 26}) {
            for (bool stats_on : {false, true}) {
                MockNarrowGraph g;
                g.tp = tp;
                g.configured_wk = wk;
                g.stats_enabled = stats_on;
                const int w_kv = (tp == 1) ? 512 : 256;
                for (int M : {5, 8, 16}) {
                    const bool got = g.dispatch(true, false, false, 0, w_kv, kK, M);
                    const bool want = (tp == 1 && (wk == 13 || wk == 26));
                    CHECK(got == want);
                }
                bool printed = false;
                const size_t count = g.flush_stats(printed);
                CHECK(printed == stats_on);
                CHECK(count == (tp == 1 && (wk == 13 || wk == 26) ? 3u : 0u));
            }
        }
    }

    // 3. Exclusions: Lossless, P32, gate_up, force_ks, kq_int8_on=false, non-Q8P, M<min_m, K>max_k
    {
        MockNarrowGraph g;
        g.tp = 1;
        g.configured_wk = 13;
        CHECK(g.dispatch(true, false, false, 0, 512, kK, 8)); // baseline control passes
        g.is_lossless = true;
        CHECK(!g.dispatch(true, false, false, 0, 512, kK, 8)); // Lossless excluded
        g.is_lossless = false;
        CHECK(!g.dispatch(true, false, true, 0, 512, kK, 8));  // P32 excluded
        CHECK(!g.dispatch(true, true, false, 0, 512, kK, 8));  // gate_up excluded
        CHECK(!g.dispatch(true, false, false, 2, 512, kK, 8)); // force_ks excluded
        CHECK(!g.dispatch(false, false, false, 0, 512, kK, 8)); // non-Q8_0_P excluded
        CHECK(!g.dispatch(true, false, false, 0, 512, kK, 3));  // below q8p_min_m
        g.kq_int8_on = false;
        CHECK(!g.dispatch(true, false, false, 0, 512, kK, 8));  // kq_int8 off
    }

    // 4. Invalid / unsupported shapes and WK values fail closed
    for (int bad_wk : {-13, -1, 0, 1, 7, 12, 14, 25, 27, 52}) {
        CHECK(effective_narrow_wk(1, bad_wk) == 0);
        CHECK(!narrow_wk_shape(256, kK, 8, bad_wk));
    }
    CHECK(!narrow_wk_shape(0, kK, 8, 13));
    CHECK(!narrow_wk_shape(15, kK, 8, 13));
    CHECK(!narrow_wk_shape(528, kK, 8, 13));
    CHECK(!narrow_wk_shape(4096, kK, 8, 13));
    CHECK(!narrow_wk_shape(256, 4096, 8, 13));
    CHECK(!narrow_wk_shape(256, 6400, 8, 13)); // 25 superblocks not divisible by 13
    CHECK(!narrow_wk_shape(256, 6656 + 128, 8, 13));
    CHECK(!narrow_wk_shape(256, kK, 0, 13));
    CHECK(!narrow_wk_shape(256, kK, 17, 13));

    // 5. Source wiring contract: verify muse_glimmer_graph.hpp wires effective_q8p_narrow_wk() into
    // both try_int8 launch and narrow_wk_shape counter check and logs configured vs effective on TP>1.
    std::ifstream ifs("arcane/src/models/muse_glimmer_graph.hpp");
    if (ifs) {
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string src = ss.str();
        CHECK(src.find("muse::q8p::effective_narrow_wk(tp_, q8p_narrow_wk_)") != std::string::npos);
        CHECK(src.find("eff_narrow_wk = effective_q8p_narrow_wk()") != std::string::npos);
        CHECK(src.find("try_int8(queue, m, x, s.prefill_packed, cap, K, M, same, 0, p32, eff_narrow_wk)") != std::string::npos);
        CHECK(src.find("narrow_wk_shape(m.width(), K, M, eff_narrow_wk)") != std::string::npos);
        CHECK(src.find("configured=%d, gated to 0 on tp=%d") != std::string::npos);
    }

    if (failures == 0) {
        std::printf("MUSE_NARROW_WK_TP_CPU_PASS checks=%d failures=0\n", checks);
        return 0;
    }
    std::fprintf(stderr, "MUSE_NARROW_WK_TP_CPU_FAIL checks=%d failures=%d\n", checks, failures);
    return 1;
}
