// models/other_models_tu.cpp — Dense / Gemma4 / Qwen3.5 model-family translation unit (Wave-8Z 4-TU split).
// Also owns the engine's XeBit4 runtime switches (xe2_xebit4.hpp stays out of the CLI TU). Their state lives in
// function-local statics of inline functions (xebit4_multi_gpu_flag, xebit4_int8_prefill_storage), which the linker
// merges across TUs, so a switch set here is the one every model TU's kernels read.

#include "model_factories.hpp"
#include "dense_graph.hpp"
#include "gemma4_graph.hpp"
#include "qwen35_graph.hpp"
#include "lfm3_graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

std::unique_ptr<ModelGraph> make_dense_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                             bool use_q8_kv, int num_slots) {
    // Wave-16C: LFM2.5 dense (lfm2) and MoE (lfm2moe) share the native LFM3 hybrid graph.
    if (gguf.cfg.arch == "lfm3" || gguf.cfg.arch == "lfm2" || gguf.cfg.arch == "lfm2moe") {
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
    return std::make_unique<DenseGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}

std::unique_ptr<ModelGraph> make_gemma4_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv, int num_slots) {
    // Wave-12A: the official gemma4-assistant MTP drafter. b70_engine sets these from --draft / --spec / --mtp.
    // Wave-13B: read (and cleared) before the target load, which needs to know whether TP > 1 keeps the drafter's
    // shared K/V layers whole on rank 0.
    const char* draft_env = std::getenv("B70_GEMMA4_MTP_DRAFT");
    const std::string draft = (draft_env && *draft_env) ? std::string(draft_env) : std::string();
    const char* k_env = std::getenv("B70_GEMMA4_MTP_K");
    const std::string ks = (k_env && *k_env) ? std::string(k_env) : std::string();
    const char* vision_env = std::getenv("B70_GEMMA4_VISION_PATH");
    const std::string vision_path = vision_env ? vision_env : "";
#if defined(__linux__)
    unsetenv("B70_GEMMA4_MTP_DRAFT");
    unsetenv("B70_GEMMA4_MTP_K");
    unsetenv("B70_GEMMA4_VISION_PATH");
#endif
    int k = 3;
    if (!draft.empty() && !ks.empty()) {
        char* end = nullptr;
        const long v = std::strtol(ks.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v > Gemma4Mtp::MAX_DRAFT)
            throw std::invalid_argument(std::string("B70_GEMMA4_MTP_K must be 0..4 (got '") + ks + "')");
        k = static_cast<int>(v);
    }
    auto g = std::make_unique<Gemma4Graph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, !draft.empty());
    if (!draft.empty()) g->attach_mtp(draft, k);
    if (!vision_path.empty()) {
        g->attach_vision(vision_path);
        std::fprintf(stderr, "[b70_engine] gemma4uv image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                     vision_path.c_str(), cards.front(), double(g->vision_vram_bytes()) / double(1u << 20),
                     g->max_picture_rows());
    }
    return g;
}

std::unique_ptr<ModelGraph> make_qwen35_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv) {
    // Wave-12C: b70_engine sets these from --draft <mtp-Qwen3.8-*.gguf> / --spec / --mtp (signature unchanged).
    // Read and cleared before the (slow) target load so a failed load never leaves them behind.
    const char* draft_env = std::getenv("B70_QWEN35_MTP_DRAFT");
    const std::string draft = (draft_env && *draft_env) ? std::string(draft_env) : std::string();
    const char* k_env = std::getenv("B70_QWEN35_MTP_K");
    const std::string ks = (k_env && *k_env) ? std::string(k_env) : std::string();
#if defined(__linux__)
    unsetenv("B70_QWEN35_MTP_DRAFT");
    unsetenv("B70_QWEN35_MTP_K");
#endif
    // Wave-14B: b70_engine sets this from --vision <mmproj.gguf> (Qwen3-VL image encoder, qwen3vl_merger).
    const char* vis_env = std::getenv("B70_QWEN35_VISION_PATH");
    const std::string vis_path = (vis_env && *vis_env) ? std::string(vis_env) : std::string();
#if defined(__linux__)
    unsetenv("B70_QWEN35_VISION_PATH");
#endif
    int k = 3;
    if (!ks.empty()) {
        char* end = nullptr;
        const long v = std::strtol(ks.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v > Qwen35Mtp::MAX_DRAFT)
            throw std::invalid_argument(std::string("B70_QWEN35_MTP_K must be 0..4 (got '") + ks + "')");
        k = static_cast<int>(v);
    }
    auto g = std::make_unique<Qwen35Graph>(gguf, cards, ctx_limit, use_q8_kv);
    if (!draft.empty()) {
        g->attach_mtp(draft, k);
    } else if (!ks.empty() && k > 0) {
        if (gguf.cfg.nextn_predict_layers <= 0)
            throw std::invalid_argument("Qwen35 embedded MTP requested (--mtp / --spec > 0), but model has no embedded nextn block (pass --draft <mtp.gguf>)");
        g->attach_embedded_mtp(gguf, k);
    }
    if (!vis_path.empty()) {
        g->attach_vision(vis_path);
        std::fprintf(stderr, "[b70_engine] Qwen3-VL image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                     vis_path.c_str(), cards.empty() ? -1 : cards[0], double(g->vision_vram_bytes()) / double(1u << 20),
                     g->max_picture_rows());
    }
    return g;
}

void engine_set_shared_multi_gpu(const std::vector<int>& cards) {
    bool all_neo_2644 = false;
    if (cards.size() > 1) {
        try {
            auto gpus = enumerate_intel_gpus();
            all_neo_2644 = !cards.empty();
            for (int c : cards) {
                if (c < 0 || c >= static_cast<int>(gpus.size()) || !l0_driver_at_least_neo_26_44(gpus[c])) {
                    all_neo_2644 = false;
                    break;
                }
            }
        } catch (...) {
            all_neo_2644 = false;
        }
    }
    xebit4_set_multi_gpu(cards.size() > 1, all_neo_2644);
}

void engine_apply_xebit4_int8_prefill(QualityMode m) {
    set_xebit4_int8_prefill_enabled(xebit4_int8_prefill_for_mode(m));
}

} // namespace b70
