#pragma once
// Pure host benchmark summary formatter for Muse Q8/FP16 attention ABBA harnesses (#689).
// Replaces positional med[2] assumptions with explicit arm-name and role-based reporting.

#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

namespace b70::muse_bench_summary {

enum class ArmRole {
    Reference,  // Additional reference/older arm (printed with its own speedup vs candidate)
    Baseline,   // Primary comparator arm (denominator/baseline for speedup_vs_<baseline>)
    Candidate,  // New/tested arm
    Fp16Ref,    // Unique FP16 reference arm (must have f16_bytes == true)
};

struct ArmObservation {
    std::string name;
    bool f16_bytes = false;
    ArmRole role = ArmRole::Reference;
    double median_us = 0.0;
};

struct SummaryReport {
    bool ok = false;
    std::string error;
    std::string line;
    std::string baseline_name;
    std::string candidate_name;
    std::string fp16_name;
    bool has_fp16 = false;
    double speedup_vs_baseline = 0.0;       // baseline_us / candidate_us (>1 means candidate faster)
    double candidate_over_fp16_time = 0.0;  // candidate_us / fp16_us (<1 means candidate faster)
    double speedup_vs_fp16 = 0.0;           // fp16_us / candidate_us (>1 means candidate faster)
};

inline std::string fmt_fixed(const char* fmt, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), fmt, v);
    return buf;
}

inline SummaryReport build_summary(const std::string& label, const std::vector<ArmObservation>& arms) {
    SummaryReport out;
    if (arms.size() < 2) {
        out.error = "summary requires at least 2 arms";
        return out;
    }

    std::unordered_set<std::string> seen_names;
    std::vector<size_t> fp16_idx;
    std::vector<size_t> base_idx;
    std::vector<size_t> cand_idx;
    std::vector<size_t> non_fp16_idx;

    for (size_t i = 0; i < arms.size(); ++i) {
        const auto& a = arms[i];
        if (a.name.empty()) {
            out.error = "arm name must be non-empty";
            return out;
        }
        if (!seen_names.insert(a.name).second) {
            out.error = "duplicate arm name: " + a.name;
            return out;
        }
        if (!std::isfinite(a.median_us) || a.median_us <= 0.0) {
            out.error = "invalid non-positive or non-finite median for arm: " + a.name;
            return out;
        }
        if (a.role == ArmRole::Fp16Ref && !a.f16_bytes) {
            out.error = "Fp16Ref arm must set f16_bytes=true: " + a.name;
            return out;
        }
        if (a.f16_bytes) {
            if (a.role == ArmRole::Baseline || a.role == ArmRole::Candidate) {
                out.error = "FP16 arm cannot be Baseline or Candidate: " + a.name;
                return out;
            }
            fp16_idx.push_back(i);
        } else {
            non_fp16_idx.push_back(i);
            if (a.role == ArmRole::Baseline) base_idx.push_back(i);
            else if (a.role == ArmRole::Candidate) cand_idx.push_back(i);
        }
    }

    if (fp16_idx.size() > 1) {
        out.error = "duplicate FP16 reference arms (expected at most one unique f16_bytes arm)";
        return out;
    }
    if (base_idx.size() > 1) {
        out.error = "duplicate Baseline arms";
        return out;
    }
    if (cand_idx.size() > 1) {
        out.error = "duplicate Candidate arms";
        return out;
    }

    size_t b_i = 0;
    size_t c_i = 0;
    const bool has_fp16 = fp16_idx.size() == 1;
    const size_t f_i = has_fp16 ? fp16_idx[0] : 0;

    if (base_idx.size() == 1 && cand_idx.size() == 1) {
        b_i = base_idx[0];
        c_i = cand_idx[0];
    } else if (base_idx.empty() && cand_idx.empty()) {
        // Legacy 3-arm control only: exactly 2 non-FP16 arms + 1 unique FP16 arm.
        // Never infer positional roles for 4+ arms or missing comparator identity.
        if (arms.size() == 3 && has_fp16 && non_fp16_idx.size() == 2) {
            b_i = non_fp16_idx[0];
            c_i = non_fp16_idx[1];
        } else {
            out.error = "missing explicit Baseline/Candidate roles for multi-arm summary";
            return out;
        }
    } else {
        out.error = base_idx.empty() ? "missing Baseline arm" : "missing Candidate arm";
        return out;
    }

    const auto& base = arms[b_i];
    const auto& cand = arms[c_i];
    out.baseline_name = base.name;
    out.candidate_name = cand.name;
    out.speedup_vs_baseline = base.median_us / cand.median_us;
    out.has_fp16 = has_fp16;
    if (has_fp16) {
        const auto& f16 = arms[f_i];
        out.fp16_name = f16.name;
        out.candidate_over_fp16_time = cand.median_us / f16.median_us;
        out.speedup_vs_fp16 = f16.median_us / cand.median_us;
    }

    char prefix[128];
    std::snprintf(prefix, sizeof(prefix), "BENCH %-24s SUMMARY", label.c_str());
    std::string line(prefix);

    if (arms.size() == 3 && has_fp16) {
        // Retain historical 3-arm summary labels while using resolved roles (never positional med[2]).
        const auto& f16 = arms[f_i];
        line += " " + cand.name + "=" + fmt_fixed("%.2f", cand.median_us) + "us";
        line += " " + base.name + "=" + fmt_fixed("%.2f", base.median_us) + "us";
        line += " f16(" + f16.name + ")=" + fmt_fixed("%.2f", f16.median_us) + "us";
        line += " | speedup_vs_" + base.name + "(" + base.name + "/" + cand.name + ")="
              + fmt_fixed("%.3f", out.speedup_vs_baseline) + "x";
        line += "  s8_over_f16_time(" + cand.name + "/" + f16.name + ")="
              + fmt_fixed("%.3f", out.candidate_over_fp16_time);
        line += "  speedup_vs_f16(" + f16.name + "/" + cand.name + ")="
              + fmt_fixed("%.3f", out.speedup_vs_fp16) + "x";
    } else {
        for (const auto& a : arms) {
            line += " " + a.name + "=" + fmt_fixed("%.2f", a.median_us) + "us";
        }
        line += " | speedup_vs_" + base.name + "(" + base.name + "/" + cand.name + ")="
              + fmt_fixed("%.3f", out.speedup_vs_baseline) + "x";
        for (size_t i = 0; i < arms.size(); ++i) {
            if (i == b_i || i == c_i || (has_fp16 && i == f_i)) continue;
            const auto& ref = arms[i];
            line += "  speedup_vs_" + ref.name + "(" + ref.name + "/" + cand.name + ")="
                  + fmt_fixed("%.3f", ref.median_us / cand.median_us) + "x";
        }
        if (has_fp16) {
            const auto& f16 = arms[f_i];
            line += "  s8_over_f16_time(" + cand.name + "/" + f16.name + ")="
                  + fmt_fixed("%.3f", out.candidate_over_fp16_time);
            line += "  speedup_vs_f16(" + f16.name + "/" + cand.name + ")="
                  + fmt_fixed("%.3f", out.speedup_vs_fp16) + "x";
        }
    }

    out.line = std::move(line);
    out.ok = true;
    return out;
}

}  // namespace b70::muse_bench_summary
