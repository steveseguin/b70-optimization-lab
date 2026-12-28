#include "model_factories.hpp"
#include "nemochonk_graph.hpp"

namespace b70 {

std::unique_ptr<ModelGraphBase> make_nemochonk_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                 bool use_q8_kv, int num_slots) {
    if (cards.size() != 1 || num_slots != 1)
        throw std::invalid_argument("nemochonk requires exactly one GPU and one sequence slot");
    if (use_q8_kv) throw std::invalid_argument("nemochonk supports FP16 KV only (--kv f16)");
    return std::make_unique<NemoChonkGraph>(gguf, cards.front(), ctx_limit);
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::nemochonk,
    .make_nemochonk_graph = b70::make_nemochonk_graph,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
