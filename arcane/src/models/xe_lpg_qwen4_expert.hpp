#pragma once
// Single-GPU Qwen4-35B-A3B UD-Q4_K_XL. Only include in the Windows Xe-LPG worker.
// Keep the raw GGUF layouts and call the SIMD16 templates directly. Even unreachable
// grouped XMX and packed Q6_K_P ESIMD branches can end up in the SYCL device link.
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Qwen4 Xe-LPG experts require the Windows SIMD worker"
#endif

#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"

namespace b70::xe_lpg_qwen4 {

constexpr int expert_count = 256;
constexpr int active_experts = 8;
constexpr int expert_width = 512;
constexpr int embedding = 2048;

inline bool supports(uint32_t gu_type, uint32_t down_type) {
    return (gu_type == GGML_Q4_K || gu_type == GGML_Q5_K) &&
           (down_type == GGML_Q5_K || down_type == GGML_Q6_K);
}

// One in-order queue, raw expert banks with no tensor parallelism. When W_up is
// null, each expert has FF_exp gate rows followed by FF_exp up rows in W_gate.
// X, output and activation scratch have M * E, M * E and M * top_k * FF_exp floats.
inline void launch_ffn(sycl::queue& q, uint32_t gu_type, uint32_t down_type,
                       const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
                       const float* X, const int32_t* exp_ids, const float* exp_wts,
                       float* d_moe_act_scratch, float* out, int M, int top_k, int FF_exp, int E) {
    if (!supports(gu_type, down_type))
        throw std::invalid_argument("Xe-LPG Qwen4 experts require Q4_K/Q5_K gate+up and Q5_K/Q6_K down");
    if (!q.is_in_order() || !W_gate || !W_down || !X || !exp_ids || !exp_wts || !d_moe_act_scratch || !out ||
        M < 1 || M > 256 || top_k != active_experts || FF_exp != expert_width || E != embedding)
        throw std::invalid_argument("Xe-LPG Qwen4 experts require an in-order queue and 1..256 rows, top-8, FF=512, E=2048");

    auto gate_up = [&]<uint32_t Type>() {
        launch_moe_gate_up_act_typed<Type, false>(q, W_gate, W_up, X, exp_ids, d_moe_act_scratch,
                                                  M, top_k, FF_exp, E, 0, expert_count);
    };
    auto down = [&]<uint32_t Type>() {
        launch_moe_down_reduce_typed<Type>(q, W_down, d_moe_act_scratch, exp_ids, exp_wts,
                                           out, M, top_k, E, FF_exp, false, 0, expert_count,
                                           kernel_plan::gemv_runtime_plan());
    };
    if (gu_type == GGML_Q4_K) gate_up.template operator()<GGML_Q4_K>();
    else gate_up.template operator()<GGML_Q5_K>();
    if (down_type == GGML_Q5_K) down.template operator()<GGML_Q5_K>();
    else down.template operator()<GGML_Q6_K>();
}

} // namespace b70::xe_lpg_qwen4
