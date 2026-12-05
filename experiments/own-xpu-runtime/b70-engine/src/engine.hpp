#pragma once
// engine.hpp — Unified Xe2 B70 Runtime Façade
// Dispatches GGUF models onto thin per-architecture graphs backed by experiments/own-xpu-runtime/shared/:
//   - DenseGraph  : llama, qwen2, qwen3, phi3, qwen3moe  (1x/2x/4x TP, XMX prefill, wide batch B<=32)
//   - Gemma4Graph : gemma4 dense (12B) & MoE (26B-A4B)   (1x, SWA+Global HD=512, XMX prefill, wide batch B<=32)
//   - Qwen35Graph : qwen35 (9B/27B) & qwen35moe (35B-A3B)(1x/2x/4x TP/EP, 3:1 GDN+Full Attn, XMX prefill)
//   - Qwen4Graph  : qwen4exp (Qwen4-35B-A3B)             (1x/2x/4x TP/EP, HC=4, PLE, GDN+QSA, MoE XMX, MTP)

#include "../../shared/gguf.hpp"
#include "../../shared/safetensors.hpp"
#include "models/dense_graph.hpp"
#include "models/gemma4_graph.hpp"
#include "models/qwen35_graph.hpp"
#include "models/qwen4_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class UniversalEngine {
public:
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    ModelConfig cfg;
    std::vector<int> cards;
    int max_ctx = 8192;
    int wide_slots = 1;
    bool q8_kv = false;
    int cur_pos = 0;
    size_t total_vram_bytes = 0;

    std::unique_ptr<ModelGraph> graph;

    // dflash_dir (Wave-8B): native Qwen4 DFlash-2 drafter directory; spec_k = max drafts 1..7 (-1 -> 7).
    // Only qwen4exp supports it; any other architecture throws.
    UniversalEngine(const std::string& gguf_path, const std::vector<int>& card_list,
                    int ctx_limit, bool use_q8_kv, int num_slots = 1,
                    const std::string& ple_path = "", int mtp_draft = -1,
                    const AdaptiveMtpConfig& mtp_adaptive = {},
                    const std::string& dflash_dir = "", int spec_k = -1)
        : cards(card_list.empty() ? std::vector<int>{0} : card_list),
          wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))),
          q8_kv(use_q8_kv) {
        auto t0 = std::chrono::steady_clock::now();
        const int df2_spec = dflash_dir.empty() ? -1 : spec_k;
        auto reject_dflash = [&](const std::string& arch) {
            if (!dflash_dir.empty())
                throw std::runtime_error("--dflash supports only qwen4exp targets (got arch=" + arch + ")");
        };
        if (is_safetensors_dir(gguf_path)) {
            SafetensorsSet sf(gguf_path, ple_path);
            cfg = sf.cfg;
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (cfg.arch == "qwen4exp") {
                graph = std::make_unique<Qwen4Graph>(sf, cards, max_ctx, q8_kv, mtp_draft, wide_slots, mtp_adaptive,
                                                     dflash_dir, df2_spec);
            } else {
                throw std::runtime_error("Unsupported safetensors architecture for b70_engine: " + cfg.arch);
            }
        } else {
            GGUFFile gguf(gguf_path, ple_path);
            cfg = gguf.cfg;
            // Qwen4 configures its own TP kernels in both standalone loaders.
            // The other graphs share the BF16 decode launchers as well.
            if (cfg.arch != "qwen4exp") xebit4_set_multi_gpu(cards.size() > 1);
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (cfg.arch != "qwen4exp") reject_dflash(cfg.arch);

            if (cfg.arch == "llama" || cfg.arch == "qwen2" || cfg.arch == "qwen3" ||
                cfg.arch == "phi3"  || cfg.arch == "qwen3moe") {
                graph = std::make_unique<DenseGraph>(gguf, cards, max_ctx, q8_kv, wide_slots);
            } else if (cfg.arch == "gemma4") {
                if (cards.size() != 1) {
                    throw std::runtime_error("gemma4 currently runs on 1 card (got " + std::to_string(cards.size()) + ")");
                }
                graph = std::make_unique<Gemma4Graph>(gguf, cards[0], max_ctx, q8_kv, wide_slots);
            } else if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe") {
                graph = std::make_unique<Qwen35Graph>(gguf, cards, max_ctx, q8_kv);
            } else if (cfg.arch == "qwen4exp") {
                graph = std::make_unique<Qwen4Graph>(gguf, cards, max_ctx, q8_kv, mtp_draft, wide_slots, mtp_adaptive,
                                                     dflash_dir, df2_spec);
            } else {
                throw std::runtime_error("Unsupported architecture for b70_engine: " + cfg.arch);
            }
        }
        if (!graph->supports_wide_batch()) {
            wide_slots = graph->max_wide_slots();
        }
        if (graph->slot_ctx_limit() > 0) {
            max_ctx = graph->slot_ctx_limit();
        }

        total_vram_bytes = graph->total_vram_bytes();
        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();

        std::string card_s;
        for (size_t i = 0; i < cards.size(); ++i) {
            if (i) card_s += ",";
            card_s += std::to_string(cards[i]);
        }
        std::string mtp_s = std::to_string(graph->mtp_draft_count());
        if (std::string(graph->spec_kind()) == "dflash2") {
            mtp_s = "0 spec=dflash2(k=" + std::to_string(graph->mtp_draft_count()) + ")";
        } else if (graph->mtp_is_adaptive()) {
            char mbuf[96];
            std::snprintf(mbuf, sizeof(mbuf), "%d(adapt tau=%.2f,cum=%.2f)",
                          graph->mtp_draft_count(), graph->mtp_tau_step(), graph->mtp_tau_cum());
            mtp_s = mbuf;
        }
        std::fprintf(
            stderr,
            "[b70_engine] Loaded %s (arch=%s%s, L=%d, E=%d, FF=%d, H=%d/%d, HD=%d, V=%d) on card(s) %s (TP=%zu) | "
            "ctx=%d slots=%d kv=%s mtp=%s | VRAM=%.2f GiB | %.2fs\n",
            cfg.name.c_str(), cfg.arch.c_str(),
            cfg.expert_count > 0 ? (" MoE " + std::to_string(cfg.expert_count) + "x" + std::to_string(cfg.expert_used_count)).c_str() : "",
            cfg.n_layers, cfg.n_embd, cfg.n_ff,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size,
            card_s.c_str(), cards.size(),
            max_ctx, wide_slots, q8_kv ? "q8_0 (balanced)" : "f16 (lossless)",
            mtp_s.c_str(),
            static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0), load_s
        );
    }

    UniversalEngine(const std::string& gguf_path, int card, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : UniversalEngine(gguf_path, std::vector<int>{card}, ctx_limit, use_q8_kv, num_slots) {}

    int mtp_draft_count() const { return graph ? graph->mtp_draft_count() : 0; }
    bool mtp_is_adaptive() const { return graph && graph->mtp_is_adaptive(); }
    const char* spec_kind() const { return graph ? graph->spec_kind() : "none"; }
    void set_spec_stats(bool on) { if (graph) graph->set_spec_stats(on); }
    bool set_runtime_option(const std::string& key, int val) {
        if (key == "verify_chunk") {
            ::b70::set_verify_chunk_width(val);
            return true;
        }
        return graph ? graph->set_runtime_option(key, val) : false;
    }

    void reset() {
        graph->reset();
        cur_pos = 0;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        int32_t tok = graph->forward_chunk(tokens, M, compute_logits);
        cur_pos = graph->current_pos();
        return tok;
    }

    int32_t prefill(const std::vector<int32_t>& toks) {
        if (toks.empty()) return -1;
        const int g_max = graph ? graph->max_prefill_chunk() : MAX_PREFILL_CHUNK;
        const int max_chunk = std::max(1, std::min(g_max, env_int("B70_PREFILL_CHUNK", g_max)));
        size_t off = 0;
        int32_t next_tok = -1;
        while (off < toks.size()) {
            int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), toks.size() - off));
            bool is_last = (off + chunk == toks.size());
            next_tok = forward_chunk(toks.data() + off, chunk, is_last);
            off += chunk;
        }
        return next_tok;
    }

    int32_t decode_step(int32_t tok) {
        return forward_chunk(&tok, 1, true);
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) {
        graph->decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
        cur_pos = graph->current_pos();
    }

    void decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                     const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next) {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() ||
            tokens.size() > MAX_WIDE_BATCH) {
            throw std::invalid_argument("decode_wide: invalid token, slot or position vector length");
        }
        const int B = static_cast<int>(tokens.size());
        out_next.resize(B);
        graph->forward_wide_batch(tokens.data(), slots.data(), pos_arr.data(), B, out_next.data());
    }
};

} // namespace b70
