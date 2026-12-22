#include "model_factories.hpp"
#include "lfm3_graph.hpp"

#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)

namespace b70 {

namespace {

// Removes a private CLI-to-factory handoff variable on every platform (Issue #417: the Windows Xe-LPG worker
// passes --vision this way too). _putenv_s with an empty value deletes the variable from the CRT environment.
void clear_env_var(const char* key) noexcept {
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
}

} // namespace

std::unique_ptr<ModelGraphBase> make_lfm3_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                            bool use_q8_kv, int num_slots) {
    // Wave-16P: b70_engine sets this from --vision <mmproj.gguf> (LFM2-VL, clip.projector_type lfm2 / lfm2v).
    // Read, then cleared on every exit (a successful load, a rejected topology or a throwing graph / encoder load),
    // so a failed load never leaves it behind for a later graph.
    struct ClearOnExit {
        ~ClearOnExit() { clear_env_var("B70_LFM_VISION_PATH"); }
    } clear_vision;
    const char* vis_env = std::getenv("B70_LFM_VISION_PATH");
    const std::string vis_path = (vis_env && *vis_env) ? std::string(vis_env) : std::string();
    clear_env_var("B70_LFM_VISION_PATH");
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

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::lfm3,
    .make_lfm3_graph = b70::make_lfm3_graph,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
