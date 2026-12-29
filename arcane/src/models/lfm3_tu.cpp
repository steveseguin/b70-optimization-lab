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
    // Issue #716: --draft <LFM2.5-24B-A2B-DSpark gguf> [--spec 1..7] arrives the same way.
    struct ClearOnExit {
        ~ClearOnExit() {
            for (const char* key : {"B70_LFM_VISION_PATH", "B70_LFM3_DSPARK_DRAFT", "B70_LFM3_DSPARK_K"}) clear_env_var(key);
        }
    } clear_handoffs;
    auto take = [](const char* key, const char* env) {   // copy before the clear: env points into the environment
        const std::string value = env ? env : "";
        clear_env_var(key);
        return value;
    };
    const std::string vis_path = take("B70_LFM_VISION_PATH", std::getenv("B70_LFM_VISION_PATH"));
    const std::string dspark_path = take("B70_LFM3_DSPARK_DRAFT", std::getenv("B70_LFM3_DSPARK_DRAFT"));
    const std::string dspark_k_env = take("B70_LFM3_DSPARK_K", std::getenv("B70_LFM3_DSPARK_K"));
    if (cards.size() != 1 || num_slots != 1)
        throw std::invalid_argument(gguf.cfg.arch + " requires exactly one GPU and one sequence slot");
    if (!vis_path.empty() && !dspark_path.empty())
        throw std::invalid_argument("LFM: --vision cannot be combined with a DSpark --draft");
#ifdef B70_XE_LPG
    if (!dspark_path.empty()) throw std::invalid_argument("Xe-LPG does not support an LFM DSpark --draft");
#else
    int dspark_k = 7;
    if (!dspark_path.empty()) {
        // Checked before the target's weights load: the depth, then the sidecar's size, metadata and tensor table.
        if (!dspark_k_env.empty()) {
            if (dspark_k_env.size() != 1 || dspark_k_env[0] < '1' || dspark_k_env[0] > '7')
                throw std::invalid_argument("B70_LFM3_DSPARK_K must be 1..7, got " + dspark_k_env);
            dspark_k = dspark_k_env[0] - '0';
        }
        (void)lfm3::dspark::Gguf(dspark_path);
    }
#endif
    auto g = std::make_unique<Lfm3Graph>(gguf, cards.front(), ctx_limit, use_q8_kv);
    if (!vis_path.empty()) {
        g->attach_vision(vis_path);
        std::fprintf(stderr, "[b70_engine] LFM2-VL image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                     vis_path.c_str(), cards.front(), double(g->vision_vram_bytes()) / double(1u << 20),
                     g->max_picture_rows());
    }
#ifndef B70_XE_LPG
    if (!dspark_path.empty()) g->attach_dspark(dspark_path, dspark_k);   // prints its own load line
#endif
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
