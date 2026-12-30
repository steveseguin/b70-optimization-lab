// Pure host CPU unit tests for Muse FA2/GQA ABBA benchmark summary formatting (#689).
// Build & run under WSL GCC ASan+UBSan:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer arcane/tests/test_muse_2ab_summary_cpu.cpp -o /tmp/test_muse_2ab_summary_cpu && /tmp/test_muse_2ab_summary_cpu
#include "muse_bench_summary.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ms = b70::muse_bench_summary;

int g_checks = 0;

void check(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        throw std::runtime_error(std::string("CHECK failed: ") + expr + " at line " + std::to_string(line));
    }
}
#define CHECK(e) check((e), #e, __LINE__)

bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

bool contains(const std::string& s, const std::string& sub) {
    return s.find(sub) != std::string::npos;
}

void test_four_arm_distinguishable_and_all_permutations() {
    // Issue #689 example: oldQ8=120, V2=90, V3=80, F16=150 -> V2/V3=1.125, F16/V3=1.875, oldQ8/V3=1.500.
    std::vector<ms::ArmObservation> base_arms{
        {"oldQ8", false, ms::ArmRole::Reference, 120.0},
        {"V2", false, ms::ArmRole::Baseline, 90.0},
        {"V3", false, ms::ArmRole::Candidate, 80.0},
        {"F16", true, ms::ArmRole::Fp16Ref, 150.0},
    };
    std::vector<int> perm{0, 1, 2, 3};
    int count = 0;
    do {
        std::vector<ms::ArmObservation> arms;
        for (int idx : perm) arms.push_back(base_arms[size_t(idx)]);
        const auto rep = ms::build_summary("fa2 M=512 pos=16384", arms);
        CHECK(rep.ok);
        CHECK(rep.baseline_name == "V2");
        CHECK(rep.candidate_name == "V3");
        CHECK(rep.has_fp16 && rep.fp16_name == "F16");
        CHECK(near(rep.speedup_vs_baseline, 1.125));
        CHECK(near(rep.speedup_vs_fp16, 1.875));
        CHECK(near(rep.candidate_over_fp16_time, 80.0 / 150.0));
        CHECK(contains(rep.line, "speedup_vs_V2(V2/V3)=1.125x"));
        CHECK(contains(rep.line, "speedup_vs_oldQ8(oldQ8/V3)=1.500x"));
        CHECK(contains(rep.line, "s8_over_f16_time(V3/F16)=0.533"));
        CHECK(contains(rep.line, "speedup_vs_f16(F16/V3)=1.875x"));
        // Must never mislabel V3 (80us) as f16.
        CHECK(!contains(rep.line, "f16=80.00us"));
        ++count;
    } while (std::next_permutation(perm.begin(), perm.end()));
    CHECK(count == 24);
}

void test_four_arm_without_fp16_omits_fp16_ratios() {
    std::vector<ms::ArmObservation> arms{
        {"w2k-q8", false, ms::ArmRole::Reference, 120.0},
        {"s8-v2", false, ms::ArmRole::Baseline, 90.0},
        {"s8-v3", false, ms::ArmRole::Candidate, 80.0},
    };
    const auto rep = ms::build_summary("fa2 no-fp16", arms);
    CHECK(rep.ok);
    CHECK(!rep.has_fp16);
    CHECK(rep.fp16_name.empty());
    CHECK(near(rep.speedup_vs_baseline, 1.125));
    CHECK(contains(rep.line, "speedup_vs_s8-v2(s8-v2/s8-v3)=1.125x"));
    CHECK(contains(rep.line, "speedup_vs_w2k-q8(w2k-q8/s8-v3)=1.500x"));
    CHECK(!contains(rep.line, "s8_over_f16_time"));
    CHECK(!contains(rep.line, "speedup_vs_f16"));
}

void test_three_arm_legacy_control_and_permutations() {
    // Legacy 3-arm call with implicit roles (two non-FP16 + one unique f16_bytes arm).
    std::vector<ms::ArmObservation> legacy{
        {"w2k-q8", false, ms::ArmRole::Reference, 100.0},
        {"w2p-s8", false, ms::ArmRole::Reference, 50.0},
        {"f16-xmx", true, ms::ArmRole::Fp16Ref, 125.0},
    };
    const auto r_legacy = ms::build_summary("gqa M=16 pos=16384", legacy);
    CHECK(r_legacy.ok);
    CHECK(r_legacy.baseline_name == "w2k-q8" && r_legacy.candidate_name == "w2p-s8" && r_legacy.fp16_name == "f16-xmx");
    CHECK(near(r_legacy.speedup_vs_baseline, 2.0));
    CHECK(near(r_legacy.candidate_over_fp16_time, 0.4));
    CHECK(near(r_legacy.speedup_vs_fp16, 2.5));
    CHECK(contains(r_legacy.line, "f16(f16-xmx)=125.00us"));
    CHECK(contains(r_legacy.line, "speedup_vs_w2k-q8(w2k-q8/w2p-s8)=2.000x"));
    CHECK(contains(r_legacy.line, "s8_over_f16_time(w2p-s8/f16-xmx)=0.400"));
    CHECK(contains(r_legacy.line, "speedup_vs_f16(f16-xmx/w2p-s8)=2.500x"));

    // Explicit 3-arm roles under all 6 permutations produce identical numeric ratios.
    std::vector<ms::ArmObservation> explicit3{
        {"V2=0-w2p-s8", false, ms::ArmRole::Baseline, 100.0},
        {"V2=1-q8s8v2", false, ms::ArmRole::Candidate, 50.0},
        {"f16-xmx", true, ms::ArmRole::Fp16Ref, 125.0},
    };
    std::vector<int> perm{0, 1, 2};
    int count = 0;
    do {
        std::vector<ms::ArmObservation> arms;
        for (int idx : perm) arms.push_back(explicit3[size_t(idx)]);
        const auto rep = ms::build_summary("gqa16-s8", arms);
        CHECK(rep.ok);
        CHECK(rep.baseline_name == "V2=0-w2p-s8");
        CHECK(rep.candidate_name == "V2=1-q8s8v2");
        CHECK(rep.fp16_name == "f16-xmx");
        CHECK(near(rep.speedup_vs_baseline, 2.0));
        CHECK(near(rep.speedup_vs_fp16, 2.5));
        ++count;
    } while (std::next_permutation(perm.begin(), perm.end()));
    CHECK(count == 6);
}

void test_negative_and_error_cases() {
    // 4 arms with no explicit Baseline/Candidate roles must fail (no positional med[2] fallback!).
    {
        const auto rep = ms::build_summary("missing-roles", {
            {"a", false, ms::ArmRole::Reference, 120.0},
            {"b", false, ms::ArmRole::Reference, 90.0},
            {"c", false, ms::ArmRole::Reference, 80.0},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "missing explicit Baseline/Candidate"));
    }
    // Missing Baseline (Candidate only).
    {
        const auto rep = ms::build_summary("missing-base", {
            {"a", false, ms::ArmRole::Reference, 120.0},
            {"v3", false, ms::ArmRole::Candidate, 80.0},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "missing Baseline"));
    }
    // Missing Candidate (Baseline only).
    {
        const auto rep = ms::build_summary("missing-cand", {
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"a", false, ms::ArmRole::Reference, 120.0},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "missing Candidate"));
    }
    // Duplicate Baseline.
    {
        const auto rep = ms::build_summary("dup-base", {
            {"v1", false, ms::ArmRole::Baseline, 120.0},
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"v3", false, ms::ArmRole::Candidate, 80.0},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "duplicate Baseline"));
    }
    // Duplicate Candidate.
    {
        const auto rep = ms::build_summary("dup-cand", {
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"v3a", false, ms::ArmRole::Candidate, 80.0},
            {"v3b", false, ms::ArmRole::Candidate, 75.0},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "duplicate Candidate"));
    }
    // Duplicate FP16 arms.
    {
        const auto rep = ms::build_summary("dup-fp16", {
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"v3", false, ms::ArmRole::Candidate, 80.0},
            {"f16a", true, ms::ArmRole::Fp16Ref, 150.0},
            {"f16b", true, ms::ArmRole::Fp16Ref, 155.0},
        });
        CHECK(!rep.ok && contains(rep.error, "duplicate FP16"));
    }
    // Duplicate arm name.
    {
        const auto rep = ms::build_summary("dup-name", {
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"v2", false, ms::ArmRole::Candidate, 80.0},
        });
        CHECK(!rep.ok && contains(rep.error, "duplicate arm name"));
    }
    // Invalid observations: zero, negative, NaN, +Inf.
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        const auto rep = ms::build_summary("bad-obs", {
            {"v2", false, ms::ArmRole::Baseline, 90.0},
            {"v3", false, ms::ArmRole::Candidate, bad},
            {"f16", true, ms::ArmRole::Fp16Ref, 150.0},
        });
        CHECK(!rep.ok && contains(rep.error, "invalid"));
    }
    // Too few arms (< 2).
    {
        const auto rep = ms::build_summary("one-arm", {
            {"v3", false, ms::ArmRole::Candidate, 80.0},
        });
        CHECK(!rep.ok);
    }
}

}  // namespace

int main() {
    try {
        test_four_arm_distinguishable_and_all_permutations();
        test_four_arm_without_fp16_omits_fp16_ratios();
        test_three_arm_legacy_control_and_permutations();
        test_negative_and_error_cases();
        std::printf("MUSE_2AB_SUMMARY_CPU_PASS checks=%d\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MUSE_2AB_SUMMARY_CPU_FAIL: %s\n", e.what());
        return 1;
    }
}
