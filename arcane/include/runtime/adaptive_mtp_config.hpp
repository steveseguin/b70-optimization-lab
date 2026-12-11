#pragma once
// shared/adaptive_mtp_config.hpp — Host-only AdaptiveMtpConfig (Wave-8Z: split out of xe2_ops.hpp so the CLI TU and
// b70-engine/src/engine.hpp can take it without pulling in device.hpp or any SYCL kernel header). xe2_ops.hpp includes
// this file, so every existing user sees the same definition.

namespace b70 {

// 100% Lossless Confidence-Gated Adaptive MTP configuration (stopping decision: xe2_ops.hpp
// adaptive_mtp_step_decision). Target trunk always verifies with exact greedy argmax over full vocab.
struct AdaptiveMtpConfig {
    bool  enabled     = false;
    float tau_step    = 0.70f; // stop drafting further once p_max_d < tau_step
    float tau_cum     = 0.30f; // stop drafting further once discounted cum_prob < tau_cum
    float tau_skip    = 0.0f;  // if > 0 and d == 0 && p_max_0 < tau_skip, skip draft 0 (verify M=1 only)
    float depth_decay = 0.70f; // per-step Markov confidence discount for recursive drafts d >= 1
    bool  drop_tail   = true;  // if true and stopping due to cum_prob < tau_cum (d > 0), drop low-conf tail draft d
};

} // namespace b70
