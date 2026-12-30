#pragma once
// Pure-C++ (SYCL-free) launch policy helpers for MoE XMX exact-FP32 / Lossless gating.

namespace b70::detail {

// Exact-FP32 (Lossless / verify) must block launch_moe_ffn_xmx for ALL quant types
// (both iquant and non-iquant such as Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K).
inline constexpr bool moe_ffn_allow_xmx(
    bool use_xmx, bool use_moe_xmx, bool exact_fp32, bool iquant_xmx,
    int family_rows, int ff_exp) noexcept {
    return use_xmx && use_moe_xmx && !exact_fp32 &&
           family_rows >= 4 && (ff_exp % 32 == 0) &&
           (!iquant_xmx || family_rows >= 64);
}

// Exact-FP32 (Lossless / verify) must block standalone launch_moe_gate_up_act_xmx
// and launch_moe_down_reduce_xmx for ALL quant types as well (not just fused launch_moe_ffn_xmx
// and not just IQ1_S via allow_iq1s_fp16).
inline constexpr bool moe_stage_allow_xmx(
    bool use_xmx, bool use_moe_xmx, bool exact_fp32,
    bool is_iq1s, bool allow_iq1s_fp16, bool is_iquant_xmx,
    int family_rows) noexcept {
    return use_xmx && use_moe_xmx && !exact_fp32 &&
           family_rows >= 4 &&
           (!is_iq1s || allow_iq1s_fp16) &&
           (!is_iquant_xmx || family_rows >= 64);
}

// LFM3 raw (non-planar-Q8_0) MoE experts keep serial-exact FP32 arithmetic in
// Lossless mode AND during speculative verify (matching planar Q8_0 try_launch_moe_q8p).
inline constexpr bool lfm3_raw_moe_exact_fp32(
    bool is_lossless, bool verifying, bool verify_mode_on) noexcept {
    return is_lossless || verifying || verify_mode_on;
}

} // namespace b70::detail
