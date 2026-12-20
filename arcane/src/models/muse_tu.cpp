#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"

namespace b70 {

int default_muse_dflash_spec(QualityMode mode) {
    const bool xmx = env_flag("B70_MUSE_XMX", true);
#ifndef B70_XE_LPG
    const bool bf16x2 = env_flag("B70_MUSE_BF16X2_DPAS", true);
#else
    const bool bf16x2 = false;
#endif
    return muse::df2::resolve_spec_policy(int(mode), true, false, 3, std::getenv("B70_MUSE_DEPTH_ADAPT"),
                                          std::getenv("B70_MUSE_BAL_SPEC"), bf16x2, xmx).start;
}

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
