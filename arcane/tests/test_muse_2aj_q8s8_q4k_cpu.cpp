// Muse Glimmer Wave-2AJ Track A pure-CPU gate: q8_kv_s8_eligible truth table for lifting the
// stale !target_all_q4k_ guard under B70_MUSE_Q8_KV_S8_Q4K (default 1, rollback 0).
// Pure host C++20, no SYCL. Project header: muse_glimmer_graph.hpp (B70_SHARED_HOST_ONLY).
// Build & run (from repo root):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant -Iarcane/include/kernels/sampling arcane/tests/test_muse_2aj_q8s8_q4k_cpu.cpp -o /tmp/test_muse_2aj_q8s8_q4k_cpu
//   timeout 60 /tmp/test_muse_2aj_q8s8_q4k_cpu
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/muse_glimmer_graph.hpp"

#include <cstdio>

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what);
}

void test_q8_kv_s8_eligible_truth_table() {
    using b70::muse::q8_kv_s8_eligible;
    struct Row { bool dpas_env, target_all_q4k, allow_q4k, expected; };
    static constexpr Row kRows[8] = {
        {false, false, false, false},
        {false, false, true,  false},
        {false, true,  false, false},
        {false, true,  true,  false},
        {true,  false, false, true},
        {true,  false, true,  true},
        {true,  true,  false, false},  // default on pure Q4_K: s8 stays off until opt-in
        {true,  true,  true,  true},   // opt-in lifts the Q4_K guard
    };
    for (const auto& r : kRows) {
        check(q8_kv_s8_eligible(r.dpas_env, r.target_all_q4k, r.allow_q4k) == r.expected,
              "q8_kv_s8_eligible explicit truth-table row");
    }
    // Exhaustive cross-check and algebraic invariants across all 8 combinations.
    for (int mask = 0; mask < 8; ++mask) {
        const bool dpas = (mask & 4) != 0, q4k = (mask & 2) != 0, allow = (mask & 1) != 0;
        check(q8_kv_s8_eligible(dpas, q4k, allow) == (dpas && (!q4k || allow)), "q8_kv_s8_eligible formula");
        check(q8_kv_s8_eligible(false, q4k, allow) == false, "B70_MUSE_Q8_KV_S8_DPAS=0 always wins");
        if (!q4k) check(q8_kv_s8_eligible(dpas, false, allow) == dpas, "non-Q4K unaffected by allow_q4k");
        if (!allow) check(q8_kv_s8_eligible(dpas, true, false) == false, "default keeps Q4K s8 off");
    }
}

}  // namespace

int main() {
    test_q8_kv_s8_eligible_truth_table();
    if (failures) {
        std::printf("test_muse_2aj_q8s8_q4k_cpu: %d/%d FAILED\n", failures, checks);
        return 1;
    }
    std::printf("test_muse_2aj_q8s8_q4k_cpu: all %d checks passed\n", checks);
    return 0;
}
