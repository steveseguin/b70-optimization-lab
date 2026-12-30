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

void test_xmx_rollback_truth_tables() {
    using b70::QualityMode;
    using b70::muse::PermutedProjPath;
    using b70::muse::iq_permute_eligible;
    using b70::muse::iq_use_dpas;
    using b70::muse::k23_permute_eligible;
    using b70::muse::k23_use_dpas;
    using b70::muse::q4k_raw_use_dpas;
    using b70::muse::select_iq_proj_path;
    using b70::muse::select_k23_proj_path;
    using b70::muse::select_q4k_raw_proj_path;

    // #706: Exhaustive LL/Balanced/Speed x XMX 0/1 x IQ/K23/Q4K_raw DPAS 0/1 x M {1, 2, 8, 9}.
    for (QualityMode mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        const bool is_ll = (mode == QualityMode::Lossless);
        for (bool xmx : {false, true}) {
            for (bool dpas_on : {false, true}) {
                const bool want_dpas = !is_ll && xmx && dpas_on;
                check(iq_use_dpas(is_ll, dpas_on, xmx) == want_dpas,
                      "iq_use_dpas gates on !Lossless && dpas_on && quality_xmx");
                check(k23_use_dpas(dpas_on, is_ll, xmx) == want_dpas,
                      "k23_use_dpas gates on !Lossless && dpas_on && quality_xmx");
                check(q4k_raw_use_dpas(dpas_on, is_ll, xmx) == want_dpas,
                      "q4k_raw_use_dpas gates on !Lossless && dpas_on && quality_xmx");
                for (int M : {1, 2, 8, 9}) {
                    const PermutedProjPath want_path =
                        (M >= 2 && want_dpas) ? PermutedProjPath::FastDpas : PermutedProjPath::ExactFp32;
                    check(select_iq_proj_path(mode, xmx, dpas_on, M) == want_path,
                          "select_iq_proj_path LL/Bal/Spd x XMX x DPAS x M");
                    check(select_k23_proj_path(mode, xmx, dpas_on, M) == want_path,
                          "select_k23_proj_path LL/Bal/Spd x XMX x DPAS x M");
                    check(select_q4k_raw_proj_path(mode, xmx, dpas_on, M) == want_path,
                          "select_q4k_raw_proj_path LL/Bal/Spd x XMX x DPAS x M");
                }
            }
        }
    }

    // Explicit rollback invariant: B70_MUSE_XMX=0 suppresses DPAS everywhere while keeping exact permuted layout usable.
    check(iq_permute_eligible(true, true, false, false, true, true, true),
          "exact IQ permutation stays eligible independent of B70_MUSE_XMX=0");
    check(k23_permute_eligible(true, false, true, false, false),
          "exact K23 permutation stays eligible independent of B70_MUSE_XMX=0");
    for (QualityMode mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        for (int M : {1, 2, 8, 9}) {
            check(select_iq_proj_path(mode, /*quality_xmx=*/false, /*iq_dpas_on=*/true, M) == PermutedProjPath::ExactFp32,
                  "B70_MUSE_XMX=0 forces IQ exact FP32 fallback (never DPAS, never raw)");
            check(select_k23_proj_path(mode, /*quality_xmx=*/false, /*k23_dpas_on=*/true, M) == PermutedProjPath::ExactFp32,
                  "B70_MUSE_XMX=0 forces K23 exact FP32 fallback (never DPAS, never raw)");
        }
    }
    // M=1 stays exact FP32 even in Balanced/Speed with XMX=1 and DPAS=1.
    check(select_iq_proj_path(QualityMode::Balanced, true, true, 1) == PermutedProjPath::ExactFp32,
          "M=1 stays exact FP32 for IQ in Balanced");
    check(select_k23_proj_path(QualityMode::Speed, true, true, 1) == PermutedProjPath::ExactFp32,
          "M=1 stays exact FP32 for K23 in Speed");
}

} // namespace

int main() {
    test_iq_permute_eligible_truth_table();
    test_iq_use_dpas_truth_table();
    test_assistant_head_hook_needed_truth_table();
    test_xmx_rollback_truth_tables();
    std::printf("test_muse_2ak_iq_wiring_cpu: checks=%d failures=%d -> %s\n",
                checks, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
