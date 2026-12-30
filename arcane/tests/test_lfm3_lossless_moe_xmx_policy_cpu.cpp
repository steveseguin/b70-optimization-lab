// Track 1 CPU policy test: LFM3 raw MoE lossless / exact-FP32 MoE XMX launch policy.
// Covers ALL 3 XMX gates:
//   1. b70::detail::moe_ffn_allow_xmx       (fused launch_moe_ffn_xmx)
//   2. b70::detail::moe_stage_allow_xmx     (standalone launch_moe_gate_up_act_xmx & launch_moe_down_reduce_xmx)
//   3. b70::detail::lfm3_raw_moe_exact_fp32 (Lossless || verifying || verify_mode_on)
//
// Host-only, no SYCL headers. Build with plain g++ ASan+UBSan (single line):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iarcane/include/runtime arcane/tests/test_lfm3_lossless_moe_xmx_policy_cpu.cpp -o /tmp/test_lfm3_lossless_moe_xmx_policy_cpu

#include "moe_xmx_policy.hpp"
#include <cstdio>
#include <string>

namespace {

// Mirrors ALL 7 types in moe_iquant_xmx_type_supported() (xe2_gemv.hpp:11272-11275)
// plus all non-iquant XMX types (Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, Q4_K_P, Q5_K_P, Q6_K_P).
// Note: IQ4_XS is NOT accepted by moe_xmx_type_supported() and is included only as a non-iquant
// policy-table entry (FF_exp > 0 is enforced by launch_moe_ffn, not the pure helper).
enum class WeightType : int {
    Q8_0 = 0,
    BF16,
    F16,
    Q4_K,
    Q5_K,
    Q6_K,
    Q4_K_P,
    Q5_K_P,
    Q6_K_P,
    IQ4_XS,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    Count
};

const char* type_name(WeightType t) {
    switch (t) {
        case WeightType::Q8_0:    return "Q8_0";
        case WeightType::BF16:    return "BF16";
        case WeightType::F16:     return "F16";
        case WeightType::Q4_K:    return "Q4_K";
        case WeightType::Q5_K:    return "Q5_K";
        case WeightType::Q6_K:    return "Q6_K";
        case WeightType::Q4_K_P:  return "Q4_K_P";
        case WeightType::Q5_K_P:  return "Q5_K_P";
        case WeightType::Q6_K_P:  return "Q6_K_P";
        case WeightType::IQ4_XS:  return "IQ4_XS";
        case WeightType::IQ1_S:   return "IQ1_S";
        case WeightType::IQ1_M:   return "IQ1_M";
        case WeightType::IQ2_XXS: return "IQ2_XXS";
        case WeightType::IQ2_XS:  return "IQ2_XS";
        case WeightType::IQ2_S:   return "IQ2_S";
        case WeightType::IQ3_XXS: return "IQ3_XXS";
        case WeightType::IQ3_S:   return "IQ3_S";
        default:                  return "unknown";
    }
}

bool is_iquant_xmx_type(WeightType t) {
    switch (t) {
        case WeightType::IQ1_S:
        case WeightType::IQ1_M:
        case WeightType::IQ2_XXS:
        case WeightType::IQ2_XS:
        case WeightType::IQ2_S:
        case WeightType::IQ3_XXS:
        case WeightType::IQ3_S:
            return true;
        default:
            return false;
    }
}

// Pre-fix fused predicate: `!iquant_xmx` short-circuited `exact_fp32`.
bool old_fused_allow_xmx(bool use_xmx, bool use_moe_xmx, bool exact_fp32,
                         bool iquant_xmx, int family_rows, int ff_exp) {
    return use_xmx && use_moe_xmx && family_rows >= 4 && (ff_exp % 32 == 0) &&
           (!iquant_xmx || (!exact_fp32 && family_rows >= 64));
}

// Pre-fix standalone stage predicate inside launch_moe_gate_up_act / launch_moe_down_reduce:
// had NO exact_fp32 parameter — only checked `(wtype != GGML_IQ1_S || allow_iq1s_fp16)`.
bool old_stage_allow_xmx(bool use_xmx, bool use_moe_xmx, bool is_iq1s,
                         bool allow_iq1s_fp16, bool is_iquant_xmx, int family_rows) {
    return use_xmx && use_moe_xmx && family_rows >= 4 &&
           (!is_iq1s || allow_iq1s_fp16) &&
           (!is_iquant_xmx || family_rows >= 64);
}

// Models the full launch_moe_ffn -> {fused, standalone_gu, standalone_dn} dispatch decision
// under the OLD (P0-1 buggy) fallback vs the FIXED fallback passing exact_fp32 to both stages.
bool old_full_dispatch_any_xmx(bool use_xmx, bool use_moe_xmx, bool exact_fp32,
                               WeightType w_gu, WeightType w_dn, int family_rows, int ff_exp) {
    const bool iq_gu = is_iquant_xmx_type(w_gu);
    const bool iq_dn = is_iquant_xmx_type(w_dn);
    if (b70::detail::moe_ffn_allow_xmx(use_xmx, use_moe_xmx, exact_fp32, iq_gu || iq_dn, family_rows, ff_exp))
        return true; // fused XMX
    // Old fallback forced scalar ONLY when exact_fp32 && iquant_*, leaking non-iquant XMX!
    const bool allow_iq1s_fp16 = !exact_fp32;
    const bool gu_xmx = !(exact_fp32 && iq_gu) &&
        old_stage_allow_xmx(use_xmx, use_moe_xmx, w_gu == WeightType::IQ1_S, allow_iq1s_fp16, iq_gu, family_rows);
    const bool dn_xmx = !(exact_fp32 && iq_dn) &&
        old_stage_allow_xmx(use_xmx, use_moe_xmx, w_dn == WeightType::IQ1_S, allow_iq1s_fp16, iq_dn, family_rows);
    return gu_xmx || dn_xmx;
}

bool fixed_full_dispatch_any_xmx(bool use_xmx, bool use_moe_xmx, bool exact_fp32,
                                 WeightType w_gu, WeightType w_dn, int family_rows, int ff_exp) {
    const bool iq_gu = is_iquant_xmx_type(w_gu);
    const bool iq_dn = is_iquant_xmx_type(w_dn);
    if (b70::detail::moe_ffn_allow_xmx(use_xmx, use_moe_xmx, exact_fp32, iq_gu || iq_dn, family_rows, ff_exp))
        return true;
    const bool allow_iq1s_fp16 = !exact_fp32;
    const bool gu_xmx = b70::detail::moe_stage_allow_xmx(
        use_xmx, use_moe_xmx, exact_fp32, w_gu == WeightType::IQ1_S, allow_iq1s_fp16, iq_gu, family_rows);
    const bool dn_xmx = b70::detail::moe_stage_allow_xmx(
        use_xmx, use_moe_xmx, exact_fp32, w_dn == WeightType::IQ1_S, allow_iq1s_fp16, iq_dn, family_rows);
    return gu_xmx || dn_xmx;
}

struct Stats {
    size_t checks = 0;
    size_t failures = 0;
    static constexpr size_t kMaxPrinted = 40;

    void expect(bool ok, const std::string& msg) {
        ++checks;
        if (!ok) {
            if (failures < kMaxPrinted) std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
            ++failures;
        }
    }
};

} // namespace

int main() {
    using b70::detail::lfm3_raw_moe_exact_fp32;
    using b70::detail::moe_ffn_allow_xmx;
    using b70::detail::moe_stage_allow_xmx;

    Stats st;
    const bool tvals[2] = {false, true};
    const int family_rows_vals[] = {-8, 0, 1, 2, 3, 4, 8, 32, 63, 64, 102, 128, 256};
    const int ff_exp_vals[] = {-32, 0, 32, 48, 256};

    // 1. Negative controls on OLD fused predicate (non-iquant short-circuit).
    //    Includes all non-iquant types accepted by moe_xmx_type_supported().
    for (WeightType wt : {WeightType::Q8_0, WeightType::BF16, WeightType::F16,
                          WeightType::Q4_K, WeightType::Q5_K, WeightType::Q6_K,
                          WeightType::Q4_K_P, WeightType::Q5_K_P, WeightType::Q6_K_P}) {
        const bool iq = is_iquant_xmx_type(wt);
        st.expect(!iq, "expected non-iquant type");
        for (int rows : {4, 8, 64, 102, 128}) {
            st.expect(old_fused_allow_xmx(true, true, true, iq, rows, 256),
                      std::string("neg-ctrl: old fused must leak ") + type_name(wt));
            st.expect(!moe_ffn_allow_xmx(true, true, true, iq, rows, 256),
                      std::string("fixed fused must block ") + type_name(wt));
        }
    }

    // 2. Negative controls on OLD standalone fallback (P0-1 caught by Carbon & Astra):
    //    even WITH moe_ffn_allow_xmx fixed, supported non-iquant types leaked
    //    into launch_moe_gate_up_act_xmx / launch_moe_down_reduce_xmx at M=102 (exact_fp32=true).
    for (WeightType wt : {WeightType::Q8_0, WeightType::BF16, WeightType::F16,
                          WeightType::Q4_K, WeightType::Q5_K, WeightType::Q6_K,
                          WeightType::Q4_K_P, WeightType::Q5_K_P, WeightType::Q6_K_P}) {
        for (int rows : {4, 8, 64, 102, 128}) {
            st.expect(old_full_dispatch_any_xmx(true, true, true, wt, wt, rows, 256),
                      std::string("neg-ctrl P0-1: old fallback must leak standalone XMX for ") + type_name(wt));
            st.expect(!fixed_full_dispatch_any_xmx(true, true, true, wt, wt, rows, 256),
                      std::string("fixed full dispatch must block ALL 3 XMX paths for ") + type_name(wt));
        }
    }

    // 3. Mixed-quant-type negative controls (e.g. IQ1_S gate/up + Q8_0 down, Q8_0 gate/up + IQ3_S down).
    for (int gi = 0; gi < static_cast<int>(WeightType::Count); ++gi) {
        for (int di = 0; di < static_cast<int>(WeightType::Count); ++di) {
            const WeightType wg = static_cast<WeightType>(gi);
            const WeightType wd = static_cast<WeightType>(di);
            for (int rows : {4, 63, 64, 102, 128}) {
                // exact_fp32=true MUST block ALL 3 XMX paths for every (wg, wd) pair.
                st.expect(!fixed_full_dispatch_any_xmx(true, true, true, wg, wd, rows, 256),
                          std::string("mixed exact_fp32=1 leaked XMX: ") + type_name(wg) + "/" + type_name(wd));
                // If either stage is non-iquant, old fallback leaked it even if the other was IQ!
                if (!is_iquant_xmx_type(wg) || !is_iquant_xmx_type(wd)) {
                    st.expect(old_full_dispatch_any_xmx(true, true, true, wg, wd, rows, 256),
                              std::string("neg-ctrl mixed old fallback must leak: ") + type_name(wg) + "/" + type_name(wd));
                }
            }
        }
    }

    // 4. Negative controls: omitting `|| verifying || verify_mode_on()` in Balanced mode.
    for (bool verifying : tvals) {
        for (bool verify_mode_on : tvals) {
            if (!verifying && !verify_mode_on) continue;
            const bool exact = lfm3_raw_moe_exact_fp32(false, verifying, verify_mode_on);
            st.expect(exact, "Balanced verify must force exact_fp32=true");
            st.expect(!fixed_full_dispatch_any_xmx(true, true, exact, WeightType::Q8_0, WeightType::Q8_0, 102, 256),
                      "Balanced verify must block Q8_0 XMX on all 3 paths");
            st.expect(!fixed_full_dispatch_any_xmx(true, true, exact, WeightType::IQ3_S, WeightType::Q8_0, 102, 256),
                      "Balanced verify must block mixed IQ3_S/Q8_0 XMX on all 3 paths");
        }
    }

    // 5. Truth table for lfm3_raw_moe_exact_fp32.
    for (bool is_lossless : tvals) {
        for (bool verifying : tvals) {
            for (bool verify_mode_on : tvals) {
                const bool want = is_lossless || verifying || verify_mode_on;
                st.expect(lfm3_raw_moe_exact_fp32(is_lossless, verifying, verify_mode_on) == want,
                          "lfm3_raw_moe_exact_fp32 truth table mismatch");
            }
        }
    }

    // 6. Exhaustive sweep over all 14 quant types, rows (incl <=0), ff_exp (incl <=0), and flags.
    for (int ti = 0; ti < static_cast<int>(WeightType::Count); ++ti) {
        const WeightType wt = static_cast<WeightType>(ti);
        const bool iq = is_iquant_xmx_type(wt);
        const bool is_iq1s = (wt == WeightType::IQ1_S);
        for (int rows : family_rows_vals) {
            for (int ff_exp : ff_exp_vals) {
                for (bool use_xmx : tvals) {
                    for (bool use_moe_xmx : tvals) {
                        for (bool exact_fp32 : tvals) {
                            const bool f_got = moe_ffn_allow_xmx(use_xmx, use_moe_xmx, exact_fp32, iq, rows, ff_exp);
                            // Invariants (not duplicating formula):
                            if (exact_fp32) st.expect(!f_got, "fused must block exact_fp32");
                            if (rows < 4) st.expect(!f_got, "fused must block rows < 4");
                            if (iq && rows < 64) st.expect(!f_got, "fused must block iquant rows < 64");
                            if (!use_xmx || !use_moe_xmx) st.expect(!f_got, "fused must obey XMX switches");
                            if (ff_exp <= 0 || (ff_exp % 32 != 0)) {
                                if (ff_exp > 0) st.expect(!f_got, "fused must block ff_exp % 32 != 0");
                            }
                            const bool s_got = moe_stage_allow_xmx(
                                use_xmx, use_moe_xmx, exact_fp32, is_iq1s, !exact_fp32, iq, rows);
                            if (exact_fp32) st.expect(!s_got, "stage must block exact_fp32");
                            if (rows < 4) st.expect(!s_got, "stage must block rows < 4");
                            if (iq && rows < 64) st.expect(!s_got, "stage must block iquant rows < 64");
                            if (!use_xmx || !use_moe_xmx) st.expect(!s_got, "stage must obey XMX switches");
                            // Positive reachability: Balanced fast mode with valid dims MUST allow XMX.
                            if (!exact_fp32 && use_xmx && use_moe_xmx && rows >= (iq ? 64 : 4)) {
                                st.expect(s_got, "stage must remain enabled in non-exact mode");
                                if (ff_exp > 0 && ff_exp % 32 == 0)
                                    st.expect(f_got, "fused must remain enabled in non-exact mode");
                            }
                        }
                    }
                }
            }
        }
    }

    if (st.failures != 0) {
        std::printf("LFM3_LOSSLESS_MOE_XMX_POLICY_CPU FAIL checks=%zu failures=%zu\n",
                    st.checks, st.failures);
        return 1;
    }
    std::printf("LFM3_LOSSLESS_MOE_XMX_POLICY_CPU PASS checks=%zu failures=0\n", st.checks);
    return 0;
}
