// models/qwen4_tu.cpp — Qwen4 (qwen4exp) model-family translation unit (Wave-8Z 4-TU split).
// The only TU that includes qwen4_graph.hpp; Qwen4Graph configures its own TP / XeBit4 multi-GPU state in both loaders.

#include "model_factories.hpp"
#include "qwen4_graph.hpp"

#include <memory>
#include <string>
#include <vector>

namespace b70 {

std::unique_ptr<ModelGraph> make_qwen4_graph_safetensors(const SafetensorsSet& sf, const std::vector<int>& cards,
                                                         int ctx_limit, bool use_q8_kv, int mtp_draft, int num_slots,
                                                         const AdaptiveMtpConfig& mtp_adaptive,
                                                         const std::string& dflash_dir, int spec_k) {
    return std::make_unique<Qwen4Graph>(sf, cards, ctx_limit, use_q8_kv, mtp_draft, num_slots, mtp_adaptive, dflash_dir,
                                        spec_k);
}

std::unique_ptr<ModelGraph> make_qwen4_graph_gguf(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                  bool use_q8_kv, int mtp_draft, int num_slots,
                                                  const AdaptiveMtpConfig& mtp_adaptive, const std::string& dflash_dir,
                                                  int spec_k) {
    return std::make_unique<Qwen4Graph>(gguf, cards, ctx_limit, use_q8_kv, mtp_draft, num_slots, mtp_adaptive,
                                        dflash_dir, spec_k);
}

bool qwen4_ple_vram_requested() { return ple_vram_mode_from_env() != PleVramMode::Off; }

} // namespace b70
