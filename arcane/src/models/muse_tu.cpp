#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"

namespace b70 {

void check_muse_dflash_file(const std::string& draft_path) {
    GGUFFile draft(draft_path, GGUFFile::SingleFileOnly{});
    muse::df2::validate(draft);
}

std::unique_ptr<ModelGraphBase> make_muse_glimmer_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                       int ctx_limit, bool use_q8_kv, int num_slots,
                                                       const std::string& draft_path, int spec_k) {
    const std::string vision_path = std::getenv("B70_MUSE_VISION_PATH") ? std::getenv("B70_MUSE_VISION_PATH") : "";
    if (draft_path.empty()) {
        if (spec_k != -1 && spec_k != 0)
            throw std::invalid_argument("Muse DFlash-2 requires --draft to set the depth");
        return std::make_unique<MuseGlimmerGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, nullptr, 0, true,
                                                  vision_path);
    }
    GGUFFile draft(draft_path, GGUFFile::SingleFileOnly{});
    const bool spec_explicit = (spec_k != -1);
    return std::make_unique<MuseGlimmerGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, &draft,
                                              spec_k == -1 ? 3 : spec_k, spec_explicit,
                                              vision_path);
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::muse,
    .check_muse_dflash_file = b70::check_muse_dflash_file,
    .make_muse_glimmer_graph = b70::make_muse_glimmer_graph,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
