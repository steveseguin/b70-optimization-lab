// Muse Glimmer Wave-2AK Track A pure-CPU gate: wiring predicates for I-quant band-permuted weights
// (muse_glimmer_iquant_fast.hpp) into muse_glimmer_graph.hpp.
// Pure host C++20, no SYCL. Includes the real muse_glimmer_graph.hpp under B70_SHARED_HOST_ONLY.
// Build & run (from repo root):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant -Iarcane/include/kernels/sampling arcane/tests/test_muse_2ak_iq_wiring_cpu.cpp -o /tmp/test_muse_2ak_iq_wiring_cpu && /tmp/test_muse_2ak_iq_wiring_cpu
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
    std::fprintf(stderr, "FAIL %s\n", what);
}

void test_iq_permute_eligible_truth_table() {
    using b70::muse::iq_permute_eligible;
    int true_rows = 0;
    for (int mask = 0; mask < 128; ++mask) {
        const bool allow_vnni = (mask & 64) != 0;
        const bool iq_fast_on = (mask & 32) != 0;
        const bool vnni_packed = (mask & 16) != 0;
        const bool kq_xmx = (mask & 8) != 0;
        const bool valid_shape = (mask & 4) != 0;
        const bool head_split_ok = (mask & 2) != 0;
        const bool loader_active = (mask & 1) != 0;
        const bool expected = allow_vnni && iq_fast_on && !vnni_packed && !kq_xmx &&
                              valid_shape && head_split_ok && loader_active;
        check(iq_permute_eligible(allow_vnni, iq_fast_on, vnni_packed, kq_xmx,
                                  valid_shape, head_split_ok, loader_active) == expected,
              "iq_permute_eligible exhaustive 128-row truth table");
        if (expected) ++true_rows;
    }
    // Exactly one combination (all seven true) is eligible.
    check(true_rows == 1, "iq_permute_eligible has a single eligible truth-table row");
    check(iq_permute_eligible(true, true, false, false, true, true, true), "all-true eligible");

    // Single-fault flips from the all-true row: each guard independently vetoes.
    check(!iq_permute_eligible(false, true, false, false, true, true, true),
          "allow_vnni=false (token_embd) blocks permute");
    check(!iq_permute_eligible(true, false, false, false, true, true, true),
          "B70_MUSE_IQ_FAST off blocks permute");
    check(!iq_permute_eligible(true, true, true, false, true, true, true),
          "vnni_packed=true mutually exclusive with iq_permuted");
    check(!iq_permute_eligible(true, true, false, true, true, true, true),
          "kq_xmx=true mutually exclusive with iq_permuted");
    check(!iq_permute_eligible(true, true, false, false, false, true, true),
          "valid_shape=false (Q4_K/Q5_K/Q6_K/Q8_0 or unaligned shape) blocks permute");
    check(!iq_permute_eligible(true, true, false, false, true, false, true),
          "head_split_ok=false (unaligned output shard) blocks permute");
    check(!iq_permute_eligible(true, true, false, false, true, true, false),
          "loader_active=false (fast loader unavailable) blocks permute");
}

void test_iq_use_dpas_truth_table() {
    using b70::muse::iq_use_dpas;
    int true_rows = 0;
    for (int mask = 0; mask < 4; ++mask) {
        const bool is_lossless = (mask & 2) != 0;
        const bool iq_dpas_on = (mask & 1) != 0;
        const bool expected = !is_lossless && iq_dpas_on;
        check(iq_use_dpas(is_lossless, iq_dpas_on) == expected, "iq_use_dpas exhaustive 4-row truth table");
        if (expected) ++true_rows;
    }
    check(true_rows == 1, "iq_use_dpas has a single true row");
    // Lossless NEVER uses DPAS even when B70_MUSE_IQ_DPAS=1.
    check(!iq_use_dpas(true, false), "Lossless + dpas off -> exact FP32");
    check(!iq_use_dpas(true, true), "Lossless + dpas on -> still exact FP32 (IQ_DPAS must not affect Lossless)");
    check(iq_use_dpas(false, true), "non-Lossless + dpas on -> fast DPAS");
    check(!iq_use_dpas(false, false), "non-Lossless + dpas off -> exact FP32");
}

void test_assistant_head_hook_needed_truth_table() {
    using b70::muse::assistant_head_hook_needed;
    struct Row { bool kq_xmx, iq_permuted, split, expected; };
    static constexpr Row kRows[8] = {
        {false, false, false, false},
        {false, false, true,  false},
        {false, true,  false, true},
        {false, true,  true,  false},
        {true,  false, false, true},
        {true,  false, true,  false},
        {true,  true,  false, true},
        {true,  true,  true,  false},
    };
    for (const auto& r : kRows) {
        check(assistant_head_hook_needed(r.kq_xmx, r.iq_permuted, r.split) == r.expected,
              "assistant_head_hook_needed explicit truth-table row");
    }
    for (int mask = 0; mask < 8; ++mask) {
        const bool kq = (mask & 4) != 0, iq = (mask & 2) != 0, split = (mask & 1) != 0;
        check(assistant_head_hook_needed(kq, iq, split) == ((kq || iq) && !split),
              "assistant_head_hook_needed exhaustive 8-row formula");
        check(!assistant_head_hook_needed(kq, iq, true), "split head never hooks (drafter uses its own slices)");
    }
}

} // namespace

int main() {
    test_iq_permute_eligible_truth_table();
    test_iq_use_dpas_truth_table();
    test_assistant_head_hook_needed_truth_table();
    std::printf("test_muse_2ak_iq_wiring_cpu: checks=%d failures=%d -> %s\n",
                checks, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
