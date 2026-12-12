#include "model_factories.hpp"
#include "lfm3_graph.hpp"

namespace b70 {

std::unique_ptr<ModelGraphBase> make_lfm3_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                            bool use_q8_kv, int num_slots) {
    // Wave-16P: b70_engine sets this from --vision <mmproj.gguf> (LFM2-VL, clip.projector_type lfm2 / lfm2v).
    // Read and cleared before the load so a failed load never leaves it behind.
    const char* vis_env = std::getenv("B70_LFM_VISION_PATH");
    const std::string vis_path = (vis_env && *vis_env) ? std::string(vis_env) : std::string();
#if defined(__linux__)
    unsetenv("B70_LFM_VISION_PATH");
#endif
    if (cards.size() != 1 || num_slots != 1)
        throw std::invalid_argument(gguf.cfg.arch + " requires exactly one GPU and one sequence slot");
    auto g = std::make_unique<Lfm3Graph>(gguf, cards.front(), ctx_limit, use_q8_kv);
    if (!vis_path.empty()) {
        g->attach_vision(vis_path);
        std::fprintf(stderr, "[b70_engine] LFM2-VL image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                     vis_path.c_str(), cards.front(), double(g->vision_vram_bytes()) / double(1u << 20),
                     g->max_picture_rows());
    }
    return g;
}

} // namespace b70
