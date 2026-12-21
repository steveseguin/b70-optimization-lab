#include "model_factories.hpp"
#include "dsv41_wide_cache_api.hpp"
#include "mla_moe_graph.hpp"
#include "deepseek41_graph.hpp"  // Wave-17H: the only translation unit that includes the DeepSeek-V4.1 graph
namespace b70 {

bool dsv41_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const DeepSeek41Graph*>(g);
    return graph && graph->supports_wide_prefix_cache();
}

bool dsv41_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                    int lcp_hint, int& out_restored, int& out_lcp_target) {
    auto* graph = dynamic_cast<DeepSeek41Graph*>(g);
    return graph && graph->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target);
}

std::unique_ptr<ModelGraphBase> make_mla_moe_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                               bool use_q8_kv, int num_slots) {
    return std::make_unique<MlaMoeGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}
std::unique_ptr<ModelGraphBase> make_deepseek41_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                  int ctx_limit, bool use_q8_kv, int num_slots) {
    return std::make_unique<DeepSeek41Graph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}
} // namespace b70
