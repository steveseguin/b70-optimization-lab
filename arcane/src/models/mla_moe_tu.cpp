#include "model_factories.hpp"
#include "mla_moe_graph.hpp"
#include "deepseek41_graph.hpp"  // Wave-17H: the only translation unit that includes the DeepSeek-V4.1 graph
namespace b70 {
std::unique_ptr<ModelGraphBase> make_mla_moe_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                               bool use_q8_kv, int num_slots) {
    return std::make_unique<MlaMoeGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}
std::unique_ptr<ModelGraphBase> make_deepseek41_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                  int ctx_limit, bool use_q8_kv, int num_slots) {
    return std::make_unique<DeepSeek41Graph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}
} // namespace b70
