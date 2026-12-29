#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include "muse_wide_cache_api.hpp"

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

#ifndef B70_XE_LPG
bool muse_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const MuseGlimmerGraph*>(g);
    return graph && graph->supports_wide_prefix_cache();
}
bool muse_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                   int lcp_hint, int& out_restored, int& out_lcp_target) {
    auto* graph = dynamic_cast<MuseGlimmerGraph*>(g);
    return graph && graph->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target);
}
bool muse_supports_wide_sampling(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const MuseGlimmerGraph*>(g);
    return graph && graph->supports_wide_sampling();
}
void muse_set_slot_sampling(ModelGraphBase* g, int slot, const sampler::SamplingParams& p) {
    auto* graph = dynamic_cast<MuseGlimmerGraph*>(g);
    if (!graph) throw std::runtime_error("Muse: slot sampling needs a Muse graph");
    graph->set_slot_sampling(slot, p);
}
void muse_reset_slot_sampling(ModelGraphBase* g, int slot) {
    auto* graph = dynamic_cast<MuseGlimmerGraph*>(g);
    if (!graph) throw std::runtime_error("Muse: slot sampling needs a Muse graph");
    graph->reset_slot_sampling(slot);
}
#else   // one slot
bool muse_supports_wide_prefix_cache(const ModelGraphBase*) noexcept { return false; }
bool muse_restore_wide_slot_prefix(ModelGraphBase*, int, const int32_t*, int, int, int&, int&) { return false; }
bool muse_supports_wide_sampling(const ModelGraphBase*) noexcept { return false; }
void muse_set_slot_sampling(ModelGraphBase*, int, const sampler::SamplingParams&) {
    throw std::runtime_error("Muse: slot sampling is not available on Xe-LPG");
}
void muse_reset_slot_sampling(ModelGraphBase*, int) {
    throw std::runtime_error("Muse: slot sampling is not available on Xe-LPG");
}
#endif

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
