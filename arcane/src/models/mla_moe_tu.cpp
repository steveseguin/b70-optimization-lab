#include "model_factories.hpp"
#include "dsv41_wide_cache_api.hpp"
#include "mla_moe_graph.hpp"
#include "deepseek41_graph.hpp"  // Wave-17H: the only translation unit that includes the DeepSeek-V4.1 graph
#include <cstdlib>
#include <optional>
#include <string_view>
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
    // Wave-28Y: let DeepSeek41Graph see Balanced/Speed before loading experts onto cards (B70_DSV41_EP_PLACE_AUTO).
    std::optional<QualityMode> initial_mode;
    if (const char* m = std::getenv("B70_DSV41_INITIAL_MODE"); m && *m) {
        const std::string_view sv(m);
        if (sv == "balanced") initial_mode = QualityMode::Balanced;
        else if (sv == "speed") initial_mode = QualityMode::Speed;
    }
    return std::make_unique<DeepSeek41Graph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, initial_mode);
}
} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::mla_moe,
    .make_mla_moe_graph = b70::make_mla_moe_graph,
    .make_deepseek41_graph = b70::make_deepseek41_graph,
    .dsv41_supports_wide_prefix_cache = b70::dsv41_supports_wide_prefix_cache,
    .dsv41_restore_wide_slot_prefix = b70::dsv41_restore_wide_slot_prefix,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
