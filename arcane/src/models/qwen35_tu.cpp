#include "model_factories.hpp"
#include "qwen35_graph.hpp"

#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)

namespace b70 {

namespace {
void clear_env_var(const char* key) noexcept {
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
}
} // namespace

std::unique_ptr<ModelGraphBase> make_qwen35_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv) {
    // Wave-12C: b70_engine sets these from --draft <mtp-Qwen3.8-*.gguf> / --spec / --mtp (signature unchanged).
    // Read and cleared before the (slow) target load so a failed load never leaves them behind.
    const char* draft_env = std::getenv("B70_QWEN35_MTP_DRAFT");
    const std::string draft = (draft_env && *draft_env) ? std::string(draft_env) : std::string();
    const char* k_env = std::getenv("B70_QWEN35_MTP_K");
    const std::string ks = (k_env && *k_env) ? std::string(k_env) : std::string();
    clear_env_var("B70_QWEN35_MTP_DRAFT");
    clear_env_var("B70_QWEN35_MTP_K");
    // Wave-14B: b70_engine sets this from --vision <mmproj.gguf> (Qwen3-VL qwen3vl_merger, or MiniCPM-o 5.5 minicpmo5).
    const char* vis_env = std::getenv("B70_QWEN35_VISION_PATH");
    const std::string vis_path = (vis_env && *vis_env) ? std::string(vis_env) : std::string();
    clear_env_var("B70_QWEN35_VISION_PATH");
    // Wave-75M4A2: b70_engine sets this from --audio <audio.gguf> (MiniCPM-o 5.5 audio encoder).
    const char* aud_env = std::getenv("B70_QWEN35_AUDIO_PATH");
    const std::string audio_path = (aud_env && *aud_env) ? std::string(aud_env) : std::string();
    clear_env_var("B70_QWEN35_AUDIO_PATH");
    // Wave-75M4B2: b70_engine sets these from --tts <tts.gguf> and --token2wav <directory> (MiniCPM-o 5.5 speech output).
    const char* tts_env = std::getenv("B70_QWEN35_TTS_PATH");
    const std::string tts_path = (tts_env && *tts_env) ? std::string(tts_env) : std::string();
    clear_env_var("B70_QWEN35_TTS_PATH");
    const char* t2w_env = std::getenv("B70_QWEN35_TOKEN2WAV_DIR");
    const std::string token2wav_dir = (t2w_env && *t2w_env) ? std::string(t2w_env) : std::string();
    clear_env_var("B70_QWEN35_TOKEN2WAV_DIR");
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
        std::fprintf(stderr, "[b70_engine] %s image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                     g->is_minicpmo_vision() ? "MiniCPM-o 5.5" : "Qwen3-VL", vis_path.c_str(),
                     cards.empty() ? -1 : cards[0], double(g->vision_vram_bytes()) / double(1u << 20),
                     g->max_picture_rows());
    }
    if (!audio_path.empty()) {
        g->attach_audio(audio_path);
        std::fprintf(stderr, "[b70_engine] MiniCPM-o audio encoder %s on card %d (%.0f MiB)\n", audio_path.c_str(),
                     cards.empty() ? -1 : cards[0], double(g->audio_vram_bytes()) / double(1u << 20));
    }
    if (!tts_path.empty()) {
        g->attach_tts(tts_path);
        std::fprintf(stderr, "[b70_engine] MiniCPM-o TTS talker %s on card %d (%.0f MiB)\n", tts_path.c_str(),
                     cards.empty() ? -1 : cards[0], double(g->tts_vram_bytes()) / double(1u << 20));
    }
    if (!token2wav_dir.empty()) {
        g->attach_token2wav(token2wav_dir);
        std::fprintf(stderr, "[b70_engine] MiniCPM-o token2wav %s on card %d (%.0f MiB)\n", token2wav_dir.c_str(),
                     cards.empty() ? -1 : cards[0], double(g->token2wav_vram_bytes()) / double(1u << 20));
    }
    return g;
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::qwen35,
    .make_qwen35_graph = b70::make_qwen35_graph,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
