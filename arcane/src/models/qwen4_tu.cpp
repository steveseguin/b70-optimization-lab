// models/qwen4_tu.cpp — Qwen4 (qwen4exp) model-family translation unit (Wave-8Z 4-TU split).
// The only TU that includes qwen4_graph.hpp; Qwen4Graph configures its own TP / XeBit4 multi-GPU state in both loaders.

#include "model_factories.hpp"
#include "qwen4_wide_cache_api.hpp"
#include "qwen4_graph.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)
#include <string>
#include <vector>

namespace b70 {

bool qwen4_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Qwen4Graph*>(g);
    return graph && graph->supports_wide_prefix_cache();
}

WidePrefixRestoreResult qwen4_restore_wide_slot_prefix(
    ModelGraphBase* g, int slot, const int32_t* tokens, int n, int lcp_hint) {
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    return graph ? graph->restore_wide_slot_prefix(slot, tokens, n, lcp_hint) : WidePrefixRestoreResult{};
}

// K1 phase 2: layer-sliced prompt chunks behind WCS and WCA. The engine does not offer them on Xe-LPG or behind the pack ABI.
bool qwen4_supports_prefill_slice(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Qwen4Graph*>(g);
    return graph && graph->supports_prefill_slice();
}

bool qwen4_prefill_slot_slice_step(ModelGraphBase* g, int slot, int pos0, const int32_t* tokens, int M, bool compute_logits,
                                   Qwen4PrefillSliceStepResult& out) {
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    out = {};
    try {
        return graph && graph->prefill_slot_slice_step(slot, pos0, tokens, M, compute_logits, out);
    } catch (const Qwen4PrefillSliceRefused& e) {
        out = {};
        out.refused = true;
        std::snprintf(out.refused_msg, sizeof(out.refused_msg), "%s", e.what());
        return true;
    }
}

bool qwen4_abort_prefill_slot_slice(ModelGraphBase* g) noexcept {
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    return graph && graph->abort_prefill_slot_slice();
}

bool qwen4_abort_prefill_slot_slice_checked(ModelGraphBase* g, bool* rollback_failed) noexcept {
    if (rollback_failed) *rollback_failed = false;
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    return graph && graph->abort_prefill_slot_slice(rollback_failed);
}

bool qwen4_has_active_prefill_slice(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Qwen4Graph*>(g);
    return graph && graph->has_active_prefill_slice();
}

// Check every tensor before GPU allocation. Kernels size their reads from the target's config.
void validate_qwen4_mtp_layer(const Qwen4MtpWeights& weights, const ModelConfig& cfg) {
    const std::string prefix = "blk.40.";
    auto expect = [&](const std::string& name, uint64_t k, uint64_t n = 1, uint64_t e = 1) {
        const auto& t = weights.require(prefix + name + ".weight");
        if (t.ne[0] != k || t.ne[1] != n || t.ne[2] != e || t.ne[3] != 1)
            throw std::invalid_argument("--mtp-weights has incompatible dimensions for " + t.name);
        if (n == 1 && e == 1 && t.type != GGML_BF16 && t.type != GGML_F16 && t.type != GGML_F32)
            throw std::invalid_argument("--mtp-weights requires a floating-point vector for " + t.name);
        return t.type;
    };
    auto fused = [&](const std::string& combined, const std::string& first, const std::string& second) {
        if (!weights.find(prefix + combined + ".weight")) return false;
        if (weights.find(prefix + first + ".weight") || weights.find(prefix + second + ".weight"))
            throw std::invalid_argument("--mtp-weights contains both fused and split tensors for " + combined);
        return true;
    };
    const uint64_t emb = cfg.n_embd, hc = cfg.hc_mult, lr = cfg.hc_low_rank;
    const uint64_t hdim = cfg.head_dim, qdim = hdim * cfg.n_heads, kvdim = hdim * cfg.n_kv_heads;
    const uint64_t ff = cfg.expert_ff_len, ex = cfg.expert_count;
    const uint64_t sff = cfg.expert_shared_ff_len ? cfg.expert_shared_ff_len : ff;
    const uint64_t idim = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : 128;
    const uint64_t iqdim = idim * (cfg.indexer_n_head > 0 ? cfg.indexer_n_head : 4);

    if (fused("nextn.eh_proj", "nextn.fc_embedding", "nextn.fc_hidden")) {
        expect("nextn.eh_proj", 2 * emb, emb);
    } else {
        expect("nextn.fc_embedding", emb, emb);
        expect("nextn.fc_hidden", emb, emb);
    }
    expect("nextn.enorm", emb);
    expect("nextn.hnorm", hc * emb);
    expect("nextn.hc_head_norm", hc * emb);
    expect("nextn.hc_head_down", hc * emb, lr);
    expect("nextn.hc_head_up", lr, hc * emb);
    for (const std::string mixer : {"hc_attn", "hc_ffn"}) {
        expect(mixer + "_norm", hc * emb);
        expect(mixer + "_up", lr, hc * emb);
        if (fused(mixer + "_down_inject", mixer + "_down", mixer + "_inject")) {
            expect(mixer + "_down_inject", hc * emb, lr + hc);
        } else {
            expect(mixer + "_down", hc * emb, lr);
            expect(mixer + "_inject", hc * emb, hc);
        }
    }
    expect("attn_q", emb, 2 * qdim);
    expect("attn_k", emb, kvdim);
    expect("attn_v", emb, kvdim);
    expect("attn_output", qdim, emb);
    expect("attn_q_norm", hdim);
    expect("attn_k_norm", hdim);
    if (fused("indexer.qk_proj", "indexer.q_proj", "indexer.k_proj")) {
        expect("indexer.qk_proj", emb, iqdim + idim);
    } else {
        expect("indexer.q_proj", emb, iqdim);
        expect("indexer.k_proj", emb, idim);
    }
    expect("indexer.q_norm", idim);
    expect("indexer.k_norm", idim);
    expect("ffn_gate_inp", emb, ex);
    if (fused("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps")) {
        expect("ffn_gate_up_exps", emb, 2 * ff, ex);
    } else {
        const auto gate_type = expect("ffn_gate_exps", emb, ff, ex);
        if (expect("ffn_up_exps", emb, ff, ex) != gate_type)
            throw std::invalid_argument("--mtp-weights routed gate and up expert types must match");
    }
    expect("ffn_down_exps", ff, emb, ex);
    expect("ffn_gate_inp_shexp", emb);
    if (fused("ffn_gate_up_shexp", "ffn_gate_shexp", "ffn_up_shexp")) {
        expect("ffn_gate_up_shexp", emb, 2 * sff);
    } else {
        expect("ffn_gate_shexp", emb, sff);
        expect("ffn_up_shexp", emb, sff);
    }
    expect("ffn_down_shexp", sff, emb);
}

namespace {
void clear_env_var(const char* key) noexcept {
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
}

// Wave-16O Track B: b70_engine sets B70_QWEN4_VISION_PATH from --vision <mmproj.gguf> on qwen4exp. Consumed (and
// cleared) before the weights load so a failed launch never leaks the path into a later factory.
std::string take_qwen4_vision_path() {
    const char* env = std::getenv("B70_QWEN4_VISION_PATH");
    std::string path = (env && *env) ? std::string(env) : std::string();
    clear_env_var("B70_QWEN4_VISION_PATH");
    return path;
}
} // namespace

std::unique_ptr<ModelGraphBase> make_qwen4_graph_safetensors(const SafetensorsSet& sf, const std::vector<int>& cards,
                                                         int ctx_limit, bool use_q8_kv, int mtp_draft, int num_slots,
                                                         const AdaptiveMtpConfig& mtp_adaptive,
                                                         const std::string& dflash_dir, int spec_k) {
    const std::string vis_path = take_qwen4_vision_path();
    auto g = std::make_unique<Qwen4Graph>(sf, cards, ctx_limit, use_q8_kv, mtp_draft, num_slots, mtp_adaptive,
                                          dflash_dir, spec_k);
    if (!vis_path.empty()) g->attach_vision(vis_path);
    return g;
}

std::unique_ptr<ModelGraphBase> make_qwen4_graph_gguf(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                  bool use_q8_kv, int mtp_draft, int num_slots,
                                                  const AdaptiveMtpConfig& mtp_adaptive, const std::string& dflash_dir,
                                                  int spec_k) {
    const std::string vis_path = take_qwen4_vision_path();
    auto g = std::make_unique<Qwen4Graph>(gguf, cards, ctx_limit, use_q8_kv, mtp_draft, num_slots, mtp_adaptive,
                                          dflash_dir, spec_k);
    if (!vis_path.empty()) {
        // Some GGUFs put <|image_pad|> only in the vocabulary. Resolve it once at attach.
        const auto ple_id = gguf.meta_i.find(gguf.cfg.arch + ".ple.image_token_id");
        if (ple_id == gguf.meta_i.end() || ple_id->second <= 0 || ple_id->second >= g->cfg.vocab_size) {
            int32_t id = -1;
            try {
                id = GGUFTokenizer::from_gguf(gguf.file.path).token_id("<|image_pad|>");
            } catch (const std::runtime_error& e) {
                if (!std::string_view(e.what()).starts_with("GGUFTokenizer: missing tokenizer.ggml.tokens in ")) throw;
            }
            g->cfg.ple_image_token_id = id >= 0 && id < g->cfg.vocab_size ? id : 0;
        } else {
            g->cfg.ple_image_token_id = static_cast<int32_t>(ple_id->second);
        }
        g->attach_vision(vis_path);
    }
    return g;
}

#ifndef ARCANE_DYNAMIC_PACKS
bool qwen4_ple_vram_requested() { return ple_vram_mode_from_env() != PleVramMode::Off; }
#endif

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::qwen4,
    .make_qwen4_graph_safetensors = b70::make_qwen4_graph_safetensors,
    .make_qwen4_graph_gguf = b70::make_qwen4_graph_gguf,
    .validate_qwen4_mtp_layer = b70::validate_qwen4_mtp_layer,
    .qwen4_supports_wide_prefix_cache = b70::qwen4_supports_wide_prefix_cache,
    .qwen4_restore_wide_slot_prefix = b70::qwen4_restore_wide_slot_prefix,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
