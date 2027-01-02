#pragma once
// engine.hpp — Unified Xe2 B70 Runtime Façade
// Dispatches GGUF models onto thin per-architecture graphs backed by experiments/own-xpu-runtime/shared/.
// Host-only: the graphs live in their own translation units (src/models/*_tu.cpp, Wave-8Z) and are reached through
// models/model_factories.hpp, so this header pulls in no SYCL kernel header:
//   - DenseGraph  : llama, qwen2, qwen3, phi3, qwen3moe  (1x/2x/4x TP, XMX prefill, wide batch B<=32)
//   - Gemma4Graph : gemma4 dense (12B) & MoE (26B-A4B)   (1x, SWA+Global HD=512, XMX prefill, wide batch B<=32)
//   - Qwen35Graph : qwen35 (9B/27B) & qwen35moe (35B-A3B)(1x/2x/4x TP/EP, 3:1 GDN+Full Attn, XMX prefill)
//   - Qwen4Graph  : qwen4exp (Qwen4-35B-A3B)             (1x/2x/4x TP/EP, HC=4, PLE, GDN+QSA, MoE XMX, MTP)
//   - MlaMoeGraph : deepseek2 / glm4moelite (DeepSeek-Coder-V2-Lite, GLM-4.7-Flash; 1x/2x/4x TP, absorbed MLA)
//   - NemoChonkGraph  : nemochonk (NemoChonk-Nano-95B-A7B; 1x, HC-3, GDP + MQA/DSA, host-RAM MXFP4 experts)
//   - DeepSeek41Graph : deepseek41 (DeepSeek-V4.1-Flash 748B-A16B; 6x EP, HC=4, CSA/HCA sparse attention, Engram)

#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "platform.hpp"
#include "pci_bdf.hpp"
#include "safetensors.hpp"
#include "qwen4_mtp_preflight.hpp"
#include "adaptive_mtp_config.hpp"
#include "dense_prefix_ckpt.hpp"
#include "loopres_guard.hpp"
#include "../include/runtime/dsv41_kv_mode.hpp"
#include "../include/runtime/gguf_m2_rope_policy.hpp"
#include "models/model_factories.hpp"
#include "models/model_graph.hpp"
#ifdef ARCANE_DYNAMIC_PACKS
#include "pack_registry.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace b70 {

// One per loaded serving engine, shared by the Universal and native Inkling
// worker paths. Only the graph owns a mutable sequence cursor. The tokenizer
// is borrowed during construction and never consulted on a J command.
class EngineJson {
    using Stops = std::vector<int32_t>;
    ModelGraphBase& graph_;
    const int32_t logits_vocab_;
    std::shared_ptr<const json_schema::VocabBase> base_;
    Stops defaults_, active_stops_;
    // logits_vocab_ is fixed for this load. Keep the default overlay and a
    // bounded number of distinct stop sets, all sharing the same piece table.
    std::map<Stops, json_schema::Vocabulary> vocabularies_;
    std::optional<json_schema::Schema> object_, schema_;
    std::string schema_text_;

    static void normalize(Stops& ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    const json_schema::Vocabulary& vocabulary(const Stops& stops) {
        auto it = vocabularies_.find(stops);
        if (it != vocabularies_.end()) return it->second;
        auto vocab = json_schema::Vocabulary::from_base(base_, logits_vocab_, stops);
        if (vocabularies_.size() >= 8) {
            auto victim = vocabularies_.begin();
            if (victim->first == defaults_) ++victim;
            vocabularies_.erase(victim);
        }
        return vocabularies_.emplace(stops, std::move(vocab)).first->second;
    }
    void install(const json_schema::Schema& schema, Stops stops) {
        if (!supported()) throw std::invalid_argument("json mask: unsupported");
        if (stops.empty()) stops = defaults_;
        else normalize(stops);
        // Fully validate the new overlay and construct the cursor before
        // replacing either the current constraint or the G/G2 stop contract.
        const auto& vocab = vocabulary(stops);
        auto next = std::make_unique<json_schema::Engine>(vocab, schema);
        graph_.set_json_mode(std::move(next), vocab.size());
        active_stops_ = std::move(stops);
    }

public:
    template<class Tokenizer>
    EngineJson(ModelGraphBase& graph, const ModelConfig& cfg, const Tokenizer* tok)
        : graph_(graph), logits_vocab_(cfg.vocab_size) {
        if (!tok || !graph.supports_json_schema()) return;
        try {
            base_ = json_schema::VocabBase::from_arcane(*tok);
            if (cfg.eos_id >= 0) defaults_.push_back(cfg.eos_id);
            if (cfg.eot_id >= 0) defaults_.push_back(cfg.eot_id);
            normalize(defaults_);
            vocabulary(defaults_);
        } catch (const std::exception& e) {
            // A tokenizer with missing byte fallbacks can still serve text.
            base_.reset();
            std::fprintf(stderr, "[b70_engine] JSON output unavailable: %s\n", e.what());
        }
    }
    bool supported() const { return bool(base_); }
    bool active() const { return graph_.json_active(); }
    bool complete() const { return graph_.json_complete(); }
    void clear() {
        graph_.set_json_mode(nullptr);
        active_stops_.clear();
    }
    void json_object(Stops stops = {}) {
        if (!object_) object_ = json_schema::Schema::json_object();
        install(*object_, std::move(stops));
    }
    void json_schema_text(std::string text, Stops stops = {}) {
        if (!schema_ || schema_text_ != text) {
            auto compiled = json_schema::Schema::compile(text);
            schema_text_ = std::move(text);
            schema_ = std::move(compiled);
        }
        install(*schema_, std::move(stops));
    }
    bool match_stops(Stops& stops) const {
        if (stops.empty()) stops = defaults_;
        else normalize(stops);
        return stops == active_stops_;
    }
};

// Keep static builds on direct calls, including Xe-LPG's smaller factory set.
// Dynamic mode must also read/write the inline quality flags in the model DSO.
#ifdef ARCANE_DYNAMIC_PACKS
#define ARCANE_ENGINE_OP(name) active_pack_->name
#else
#define ARCANE_ENGINE_OP(name) ::b70::name
#endif

class UniversalEngine {
public:
#ifdef ARCANE_DYNAMIC_PACKS
    const arcane::PackV1* active_pack_ = nullptr;
#endif
#ifdef B70_XE_LPG
    // Issue #385 (dense Gemma 4) and #417 (dense LFM2 / LFM2-VL) join the Dense SIMD families.
    static void check_xe_lpg_target(const std::string& arch, size_t card_count) {
        if (card_count != 1 || (arch != "llama" && arch != "qwen2" && arch != "qwen3" && arch != "phi3" &&
                                arch != "minicpm5" && arch != "gemma4" && arch != "lfm2" && arch != "muse-glimmer"))
            throw std::invalid_argument(
                "Xe-LPG requires one GPU and a dense Llama, Qwen2/3, Phi3, MiniCPM5, dense Gemma4, Muse Glimmer, or "
                "LFM2 GGUF (got " + (arch.empty() ? std::string("unknown") : arch) + " on " +
                std::to_string(card_count) + (card_count == 1 ? " GPU)" : " GPUs)"));
    }
#endif
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    ModelConfig cfg;
    std::vector<int> cards;
    std::vector<std::string> pci_bdfs;
    int max_ctx = 8192;
    int wide_slots = 1;
    bool q8_kv = false;
    // Wave-31: DeepSeek-V4.1 FP4 KV opt-in (--kv fp4). q8_kv stays false so Q8_0 KV paths never see it.
    bool fp4_kv = false;
    // Wave-8E quality/speed mode (shared/dispatch_m.hpp). The KV format (q8_kv) is fixed at load; the
    // ESIMD hc_up toggle, MoE pruning and relaxed speculative acceptance switch at runtime (`O mode`).
    QualityMode mode = QualityMode::Lossless;
    int cur_pos = 0;
    size_t total_vram_bytes = 0;
    PrefillCacheStats last_prefill{};

    std::unique_ptr<ModelGraphBase> graph;

    // Issue #418: the full weight-revision digest a --prefix-cache-dir worker binds its checkpoints to
    // (pckpt::gguf_loaded_weights_digest over the loaded GGUFFile). Computed only when the constructor was asked
    // for it (want_prefix_ckpt) and the Dense graph can hold prefix checkpoints; otherwise no extra work at all.
    bool has_weights_digest = false;
    uint64_t weights_total_bytes = 0;
    uint32_t weights_shard_count = 0;
    std::array<uint8_t, 32> weights_full_digest{};
    std::string weights_digest_err;

    // DFlash-2 accepts a Qwen4 directory or the Muse assistant GGUF.
    // spec_k is the maximum number of drafts, 1..7 (-1 selects the model default).
    UniversalEngine(const std::string& gguf_path, const std::vector<int>& card_list,
                    int ctx_limit, bool use_q8_kv, int num_slots = 1,
                    const std::string& ple_path = "", int mtp_draft = -1,
                    const AdaptiveMtpConfig& mtp_adaptive = {},
                    const std::string& dflash_dir = "", int spec_k = -1,
                    QualityMode quality = QualityMode::Lossless,
                    int speed_topk_cfg = -1, float speed_delta_cfg = kSpeedDeltaDefault,
                    DecodeWire decode_wire = DecodeWire::Auto, const std::string& mtp_weights = {},
                    bool serve_mode = false, bool want_prefix_ckpt = false)
        : cards(card_list.empty() ? std::vector<int>{0} : card_list),
          wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))),
          q8_kv(use_q8_kv) {
        auto t0 = std::chrono::steady_clock::now();
        const bool want_fp4_kv = dsv41_kv_fp4_requested();
        set_dsv41_kv_fp4(false);
#ifndef B70_XE_LPG
        const int df2_spec = dflash_dir.empty() ? -1 : spec_k;
#endif
        auto reject_dflash = [&](const std::string& arch) {
            if (!dflash_dir.empty())
                throw std::runtime_error("--dflash supports only qwen4exp targets (got arch=" + arch + ")");
        };
        if (!mtp_weights.empty() && !dflash_dir.empty())
            throw std::invalid_argument("--mtp-weights and --dflash are mutually exclusive");
#ifdef B70_XE_LPG
        if (!mtp_weights.empty() || mtp_draft > 0 || is_safetensors_dir(gguf_path))
            throw std::invalid_argument("Xe-LPG requires a dense GGUF without MTP");
        GGUFFile gguf(gguf_path, ple_path);
        {
            const auto m2_rope_res = b70::m2_rope::check_m2_rope_section_order(
                gguf.cfg.arch, gguf.cfg.rope_sections, gguf.meta_s);
            if (m2_rope_res.status == b70::m2_rope::SectionOrderStatus::WarnDefaultZyxt)
                std::fprintf(stderr, "[M2] WARN: %s\n", m2_rope_res.message.c_str());
            else if (m2_rope_res.status == b70::m2_rope::SectionOrderStatus::Conflict ||
                     m2_rope_res.status == b70::m2_rope::SectionOrderStatus::InvalidString)
                throw std::runtime_error("[M2] " + m2_rope_res.message);
        }
        loopres_guard::check_gguf(gguf, gguf_path);
        cfg = gguf.cfg;
        if (want_fp4_kv) throw std::invalid_argument("--kv fp4 is not supported on Xe-LPG");
#ifdef _WIN32
        if (!dflash_dir.empty() && (cfg.arch != "muse-glimmer" || spec_k < 1 || spec_k > 3 ||
                                    q8_kv || quality != QualityMode::Lossless || serve_mode || mtp_adaptive.enabled))
            throw std::invalid_argument("Xe-LPG Muse drafting requires lossless FP16 KV, depth 1..3 and one-shot mode");
#else
        reject_dflash(cfg.arch);
#endif
        check_xe_lpg_target(cfg.arch, cards.size());
        if (cfg.expert_count > 0)
            throw std::invalid_argument("Xe-LPG supports only dense GGUFs without MoE experts (got " + cfg.arch +
                                        " with " + std::to_string(cfg.expert_count) + " experts)");
        if ((cfg.arch == "gemma4" || cfg.arch == "lfm2" || cfg.arch == "muse-glimmer") && wide_slots != 1)
            throw std::invalid_argument("Xe-LPG " + cfg.arch + " requires --slots 1");
        if (ctx_limit > cfg.max_ctx_train)
            std::fprintf(stderr, "[b70_engine] WARN: --ctx %d clamped to model context_length=%d\n",
                         ctx_limit, cfg.max_ctx_train);
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (cfg.arch == "gemma4") graph = make_gemma4_graph(gguf, cards, max_ctx, q8_kv, wide_slots);
#ifdef _WIN32
        else if (cfg.arch == "muse-glimmer")
            graph = make_muse_glimmer_graph(gguf, cards, max_ctx, q8_kv, wide_slots, dflash_dir, spec_k);
#else
        else if (cfg.arch == "muse-glimmer") graph = make_muse_glimmer_graph(gguf, cards, max_ctx, q8_kv, wide_slots);
#endif
        else build_dense_graph(gguf, want_prefix_ckpt, quality);
#else
        auto apply_mtp = [&](auto& reader) {
            if (mtp_weights.empty()) return;
            if (reader.cfg.arch != "qwen4exp")
                throw std::invalid_argument("--mtp-weights supports only qwen4exp (got " + reader.cfg.arch + ")");
            size_t count;
            try {
                check_qwen4_mtp_trunk(reader.cfg);
                count = reader.load_mtp_override(mtp_weights);
                validate_qwen4_mtp_layer_host(reader.mtp_override, reader.cfg);
            } catch (const std::runtime_error& err) {
                throw std::invalid_argument("--mtp-weights " + mtp_weights + ": " + err.what());
            }
            std::fprintf(stderr, "[b70_engine] MTP weights override loaded from %s (%zu blk.40 tensors)\n",
                         mtp_weights.c_str(), count);
        };
        if (is_safetensors_dir(gguf_path)) {
            loopres_guard::check_safetensors_dir(gguf_path);
            if (!mtp_weights.empty() && safetensors_target_arch(gguf_path) != "qwen4exp")
                throw std::invalid_argument("--mtp-weights supports only qwen4exp safetensors targets");
            SafetensorsSet sf(gguf_path, ple_path);
            apply_mtp(sf);
            cfg = sf.cfg;
            if (want_fp4_kv)
                throw std::invalid_argument("--kv fp4 is supported only on deepseek41 GGUF models");
            if (ctx_limit > cfg.max_ctx_train)
                std::fprintf(stderr, "[b70_engine] WARN: --ctx %d clamped to model context_length=%d\n",
                             ctx_limit, cfg.max_ctx_train);
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (cfg.arch == "qwen4exp") {
#ifdef ARCANE_DYNAMIC_PACKS
                active_pack_ = arcane::load_pack(arcane::family_for_arch(cfg.arch));
#endif
                graph = ARCANE_ENGINE_OP(make_qwen4_graph_safetensors)(
                    sf, cards, max_ctx, q8_kv, mtp_draft, wide_slots, mtp_adaptive, dflash_dir, df2_spec);
            } else {
                throw std::runtime_error("Unsupported safetensors architecture for b70_engine: " + cfg.arch);
            }
        } else {
            GGUFFile gguf(gguf_path, ple_path);
            {
                const auto m2_rope_res = b70::m2_rope::check_m2_rope_section_order(
                    gguf.cfg.arch, gguf.cfg.rope_sections, gguf.meta_s);
                if (m2_rope_res.status == b70::m2_rope::SectionOrderStatus::WarnDefaultZyxt)
                    std::fprintf(stderr, "[M2] WARN: %s\n", m2_rope_res.message.c_str());
                else if (m2_rope_res.status == b70::m2_rope::SectionOrderStatus::Conflict ||
                         m2_rope_res.status == b70::m2_rope::SectionOrderStatus::InvalidString)
                    throw std::runtime_error("[M2] " + m2_rope_res.message);
            }
            loopres_guard::check_gguf(gguf, gguf_path);
            apply_mtp(gguf);
            cfg = gguf.cfg;
            if (want_fp4_kv && cfg.arch != "deepseek41")
                throw std::invalid_argument("--kv fp4 is supported only on deepseek41 (got arch=" + cfg.arch + ")");
            if (want_fp4_kv && quality == QualityMode::Lossless)
                throw std::invalid_argument("--kv fp4 is lossy and requires --mode balanced or speed");
#ifdef ARCANE_DYNAMIC_PACKS
            if (want_fp4_kv)
                throw std::invalid_argument("--kv fp4 is not supported with dynamic packs (use static unified arcane binary)");
#endif
            // Qwen35 VMM, DeepSeek41 and Muse preflight free memory before committing pages.
            // Request Sysman before TP discovery, honoring an explicit caller setting.
            if (((cfg.arch == "qwen35" || is_qwen35_alias_arch(cfg.arch)) && !q8_kv && cards.size() <= 2 && cfg.n_embd == 5120) ||
                cfg.arch == "deepseek41" || cfg.arch == "muse-glimmer")
                b70::set_env_if_unset("ZES_ENABLE_SYSMAN", "1");
            const bool dense = cfg.arch == "llama" || cfg.arch == "qwen2" || cfg.arch == "qwen3" ||
                               cfg.arch == "phi3" || cfg.arch == "mistral3" || cfg.arch == "qwen3moe" ||
                               cfg.arch == "minicpm5";
#ifdef ARCANE_DYNAMIC_PACKS
            const auto family = arcane::family_for_arch(cfg.arch);
            if (family == arcane::Family::inkling2 ||
                (family == arcane::Family::other_models && !dense && cfg.arch != "gemma4"))
                throw std::runtime_error("Unsupported architecture for b70_engine: " + cfg.arch);
            active_pack_ = arcane::load_pack(family);
#endif
            // Qwen4 configures its own TP kernels in both standalone loaders.
            // The other graphs share the BF16 decode launchers as well.
            if (cfg.arch != "qwen4exp") ARCANE_ENGINE_OP(engine_set_shared_multi_gpu)(cards);
            if (ctx_limit > cfg.max_ctx_train)
                std::fprintf(stderr, "[b70_engine] WARN: --ctx %d clamped to model context_length=%d\n",
                             ctx_limit, cfg.max_ctx_train);
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (cfg.arch != "qwen4exp" && cfg.arch != "muse-glimmer") reject_dflash(cfg.arch);

#ifdef ARCANE_DYNAMIC_PACKS
            // LFM has its own factory and never participates in Dense checkpoint hashing.
            if (family == arcane::Family::lfm3) {
                graph = active_pack_->make_lfm3_graph(gguf, cards, max_ctx, q8_kv, wide_slots);
            } else if (dense) {
#else
            if (dense || cfg.arch == "lfm3" || cfg.arch == "lfm2" || cfg.arch == "lfm2moe") {
#endif
                build_dense_graph(gguf, want_prefix_ckpt, quality);
            } else if (cfg.arch == "gemma4") {
                // Wave-13B: TP over cards.size() ranks; Gemma4Graph validates slots / head / FFN / expert divisibility.
                graph = ARCANE_ENGINE_OP(make_gemma4_graph)(gguf, cards, max_ctx, q8_kv, wide_slots);
            } else if (cfg.arch == "muse-glimmer") {
                if (mtp_draft < -1 || mtp_draft > 0 || mtp_adaptive.enabled || !mtp_weights.empty())
                    throw std::invalid_argument("Muse Glimmer has no MTP head. Use a DFlash-2 GGUF and --spec.");
#ifdef ARCANE_DYNAMIC_PACKS
                if (!dflash_dir.empty()) active_pack_->check_muse_dflash_file(dflash_dir);
#endif
                graph = ARCANE_ENGINE_OP(make_muse_glimmer_graph)(
                    gguf, cards, max_ctx, q8_kv, wide_slots, dflash_dir, spec_k);
            } else if (cfg.arch == "nemochonk") {
                // Raw num_slots: the graph refuses anything but one slot instead of running a clamped count.
                if (mtp_draft > 0 || mtp_adaptive.enabled)
                    throw std::invalid_argument("nemochonk has no MTP drafting yet (Wave-NC3)");
                graph = ARCANE_ENGINE_OP(make_nemochonk_graph)(gguf, cards, max_ctx, q8_kv, num_slots);
            } else if (is_qwen35_family_arch(cfg.arch)) {
                graph = ARCANE_ENGINE_OP(make_qwen35_graph)(gguf, cards, max_ctx, q8_kv);
            } else if (cfg.arch == "deepseek2" || cfg.arch == "glm4moelite") {
                graph = ARCANE_ENGINE_OP(make_mla_moe_graph)(gguf, cards, max_ctx, q8_kv, wide_slots);
            } else if (cfg.arch == "deepseek41") {
                // Wave-17H: DeepSeek41Graph validates and preflights cards/slots; --kv fp4 travels via dsv41_kv_mode.hpp
                // so the 5-argument factory ABI stays unchanged. The flag remains live for this FP4 graph's lifetime.
                fp4_kv = want_fp4_kv;
                Dsv41KvFp4Scope fp4_call_scope(false);
                set_dsv41_kv_fp4(fp4_kv);
                // Wave-35: pass raw num_slots so DeepSeek41Graph enforces 1..128 (or 64/32 rollback) without clamping to 64.
                graph = ARCANE_ENGINE_OP(make_deepseek41_graph)(gguf, cards, max_ctx, q8_kv, std::max(1, num_slots));
                set_dsv41_kv_fp4(false);
                wide_slots = graph->max_wide_slots();
            } else if (cfg.arch == "qwen4exp") {
                graph = ARCANE_ENGINE_OP(make_qwen4_graph_gguf)(
                    gguf, cards, max_ctx, q8_kv, mtp_draft, wide_slots, mtp_adaptive, dflash_dir, df2_spec);
            } else {
                throw std::runtime_error("Unsupported architecture for b70_engine: " + cfg.arch);
            }
        }
#endif
        if (!graph->supports_wide_batch()) {
            wide_slots = graph->max_wide_slots();
        }
        if (graph->slot_ctx_limit() > 0) {
            max_ctx = graph->slot_ctx_limit();
        }

        // Wave-8E: lossless leaves every lever at its default (identical to the pre-mode engine).
        // Q8_0 KV can never be labelled lossless (the CLI already maps it to balanced).
        if (q8_kv && quality == QualityMode::Lossless) quality = QualityMode::Balanced;
        if (!apply_quality_mode(quality, speed_topk_cfg, speed_delta_cfg)) {
            std::fprintf(stderr,
                         "[b70_engine] WARN: --mode %s: arch=%s has no MoE pruning / relaxed speculative decoding; "
                         "running as balanced\n", quality_mode_name(quality), cfg.arch.c_str());
            apply_quality_mode(QualityMode::Balanced, speed_topk_cfg, speed_delta_cfg);
        }
        // Wave-8G TP decode wire (Qwen4Graph implements BF16; auto is every graph's default). An explicit bf16
        // never runs lossless: fail closed instead of relabelling the mode.
        if (decode_wire != DecodeWire::Auto && !graph->set_runtime_option("decode_wire", static_cast<int>(decode_wire))) {
            if (decode_wire == DecodeWire::BF16 && !decode_wire_allowed(decode_wire, mode)) {
                throw std::runtime_error("--decode-wire bf16 rounds the TP partial sums, so it cannot run --mode lossless "
                                         "(use --mode balanced or speed)");
            }
            if (decode_wire == DecodeWire::BF16 && cards.size() > 1) {
                std::fprintf(stderr, "[b70_engine] WARN: --decode-wire bf16: arch=%s has no BF16 decode wire; using f32\n",
                             cfg.arch.c_str());
            }
        }

        if (graph) graph->set_serve_mode(serve_mode);
        total_vram_bytes = graph->total_vram_bytes();
        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();

        if (graph) {
            graph->stop_pci_bdf_recording();
            pci_bdfs = graph->loaded_pci_bdfs();
        }
        std::string mtp_s = std::to_string(graph->mtp_draft_count());
        if (std::string(graph->spec_kind()) == "dflash2") {
            mtp_s = "0 spec=dflash2(k=" + std::to_string(graph->mtp_draft_count()) + ")";
        } else if (std::string(graph->spec_kind()) == "dspark") {
            mtp_s = "0 spec=dspark(k=" + std::to_string(graph->mtp_draft_count()) + ")";
        } else if (graph->mtp_is_adaptive()) {
            char mbuf[96];
            std::snprintf(mbuf, sizeof(mbuf), "%d(adapt tau=%.2f,cum=%.2f)",
                          graph->mtp_draft_count(), graph->mtp_tau_step(), graph->mtp_tau_cum());
            mtp_s = mbuf;
        }
        std::fprintf(
            stderr,
            "[b70_engine] Loaded %s (arch=%s%s, L=%d, E=%d, FF=%d, H=%d/%d, HD=%d, V=%d) on card(s) %s (TP=%zu) | "
            "ctx=%d slots=%d kv=%s%s %s%s mtp=%s | VRAM=%.2f GiB | %.2fs\n",
            cfg.name.c_str(), cfg.arch.c_str(),
            cfg.expert_count > 0 ? (" MoE " + std::to_string(cfg.expert_count) + "x" + std::to_string(cfg.expert_used_count)).c_str() : "",
            cfg.n_layers, cfg.n_embd, cfg.n_ff,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size,
            format_card_load_tag(cards, pci_bdfs).c_str(), cards.size(),
            max_ctx, wide_slots, kv_name(), kv_layout_desc(" ").c_str(), quality_desc(" ").c_str(), wire_desc(" ").c_str(),
            mtp_s.c_str(),
            static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0), load_s
        );
    }

private:
    // Builds the Dense-family graph (make_dense_graph). With want_prefix_ckpt it also computes the weights digest
    // (Issue #418) when this launch can hold prefix checkpoints. Issue #422: on the eligible DenseGraph archs the
    // digest streams through the upload (pckpt::StreamedWeightsDigest, same bytes, same digest), so the weights are
    // read from disk once; B70_PCKPT_OVERLAP_DIGEST=0 hashes after the load instead. B70_PCKPT_PROFILE=1 adds one
    // profile line (load + digest wall time, storage bytes read, peak RSS) for comparing the two.
    static bool is_prefix_ckpt_eligible_arch(std::string_view arch) {
        return arch == "llama" || arch == "qwen2" || arch == "qwen3" ||
               arch == "phi3" || arch == "minicpm5";
    }

    void build_dense_graph(const GGUFFile& gguf, bool want_prefix_ckpt, QualityMode quality) {
        if (!want_prefix_ckpt) {
            graph = ARCANE_ENGINE_OP(make_dense_graph)(gguf, cards, max_ctx, q8_kv, wide_slots);
            return;
        }
        const QualityMode ckpt_eff_quality = (q8_kv && quality == QualityMode::Lossless) ? QualityMode::Balanced : quality;
        const bool eligible_ckpt_arch = is_prefix_ckpt_eligible_arch(cfg.arch);
        const bool eligible = eligible_ckpt_arch && cards.size() == 1 && wide_slots == 1 && !q8_kv &&
                              ckpt_eff_quality == QualityMode::Lossless && cfg.expert_count == 0;
        const bool profile = pckpt::profile_digest_enabled();
        const long long read0 = profile ? pckpt::io_read_bytes() : -1;
        const auto t0 = std::chrono::steady_clock::now();
        auto report = [&](const char* mode, double hash_wait_ms) {
            if (!profile) return;
            const long long read1 = pckpt::io_read_bytes();
            std::fprintf(stderr,
                         "[b70_engine] prefix checkpoints profile: mode=%s elapsed_s=%.3f hash_wait_ms=%.1f "
                         "read_bytes_delta=%lld vm_hwm_kib=%lld\n",
                         mode, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                         hash_wait_ms, (read0 >= 0 && read1 >= 0) ? read1 - read0 : -1LL, pckpt::vm_hwm_kib());
        };
        if (eligible && pckpt::overlap_digest_enabled()) {
            // Declared after `gguf` (the caller's), so it is joined before any shard is unmapped, also on a throw.
            pckpt::StreamedWeightsDigest streamer;
            std::string init_err;
            const bool init_ok = streamer.init_from_gguf(gguf, init_err);
            graph = ARCANE_ENGINE_OP(make_dense_graph_with_ckpt_digest)(
                gguf, cards, max_ctx, q8_kv, wide_slots, init_ok ? &streamer : nullptr);
            if (streamer.started()) {
                if (graph->supports_vision() || graph->mtp_draft_count() != 0) return;   // ~streamer aborts it
                has_weights_digest = streamer.finish(gguf, weights_total_bytes, weights_shard_count,
                                                     weights_full_digest, weights_digest_err);
                if (has_weights_digest) {
                    std::fprintf(stderr,
                                 "[b70_engine] prefix checkpoints: weights digest over %llu bytes in %u file(s), "
                                 "%.2fs (overlapped)\n",
                                 static_cast<unsigned long long>(weights_total_bytes), weights_shard_count,
                                 streamer.hash_ms() / 1000.0);
                    if (profile)
                        std::fprintf(stderr,
                                     "[b70_engine] prefix checkpoints overlap: hash_ms=%.1f join_wait_ms=%.1f "
                                     "backpressure_waits=%llu peak_ahead_windows=%zu early_released_windows=%llu "
                                     "tensors=%llu/%llu sha_ni=%d\n",
                                     streamer.hash_ms(), streamer.join_wait_ms(),
                                     static_cast<unsigned long long>(streamer.backpressure_waits()),
                                     streamer.peak_unreleased_hashed(),
                                     static_cast<unsigned long long>(streamer.early_released_windows()),
                                     static_cast<unsigned long long>(streamer.uploaded_tensors()),
                                     static_cast<unsigned long long>(streamer.expected_tensors()),
                                     streamer.uses_sha_ni() ? 1 : 0);
                    report("overlap", streamer.hash_wait_ms());
                    return;
                }
                std::fprintf(stderr, "[b70_engine] prefix checkpoints: overlapped weights digest failed (%s); "
                             "hashing after the load\n", weights_digest_err.c_str());
                weights_digest_err.clear();
            } else if (!init_ok) {
                std::fprintf(stderr, "[b70_engine] prefix checkpoints: overlapped weights digest unavailable (%s); "
                             "hashing after the load\n", init_err.c_str());
            }
        } else {
            graph = ARCANE_ENGINE_OP(make_dense_graph)(gguf, cards, max_ctx, q8_kv, wide_slots);
        }
        digest_weights_for_prefix_ckpt(gguf, quality);
        if (has_weights_digest) report("post_load", 0.0);
    }

    // Issue #418: hash every loaded weight byte once, right after the Dense graph is built, when this launch can
    // hold prefix checkpoints (the same eligibility open_prefix_ckpt checks again before it opens a session).
    void digest_weights_for_prefix_ckpt(const GGUFFile& gguf, QualityMode quality) {
        if (cards.size() != 1 || wide_slots != 1 || q8_kv || quality != QualityMode::Lossless || cfg.expert_count != 0 ||
            !is_prefix_ckpt_eligible_arch(cfg.arch) || !graph || graph->supports_vision() ||
            graph->mtp_draft_count() != 0)
            return;
        const auto t0 = std::chrono::steady_clock::now();
        has_weights_digest = pckpt::gguf_loaded_weights_digest(gguf, weights_total_bytes, weights_shard_count,
                                                               weights_full_digest, weights_digest_err);
        if (has_weights_digest)
            std::fprintf(stderr, "[b70_engine] prefix checkpoints: weights digest over %llu bytes in %u file(s), %.2fs\n",
                         static_cast<unsigned long long>(weights_total_bytes), weights_shard_count,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    int prefill_chunk_rows() const {
        const int g_max = graph ? graph->max_prefill_chunk() : MAX_PREFILL_CHUNK;
        return std::max(1, std::min(g_max, env_int("B70_PREFILL_CHUNK", g_max)));
    }
    // A prefill records its whole prompt before it samples. After a cancel keep only the tokens the graph committed.
    void rewind_sampling_history(std::vector<int32_t>&& prior, const int32_t* toks, size_t committed) {
        if (!graph || !graph->sampling_active()) return;
        graph->sampling_history = std::move(prior);
        graph->sampling_history_append(toks, committed);
    }

public:
    UniversalEngine(const std::string& gguf_path, int card, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : UniversalEngine(gguf_path, std::vector<int>{card}, ctx_limit, use_q8_kv, num_slots) {}

    int mtp_draft_count() const { return graph ? graph->mtp_draft_count() : 0; }
    bool supports_wide_mtp() const { return graph && graph->supports_wide_mtp(); }
    bool mtp_is_adaptive() const { return graph && graph->mtp_is_adaptive(); }
    const char* spec_kind() const { return graph ? graph->spec_kind() : "none"; }
    void set_spec_stats(bool on) { if (graph) graph->set_spec_stats(on); }
    bool set_runtime_option(const std::string& key, int val) {
        if (key == "verify_chunk") {
            ARCANE_ENGINE_OP(set_verify_chunk_width)(val);
            return true;
        }
        // Wave-8E: `O mode 0|1|2` (lossless|balanced|speed; KV format stays as allocated),
        // `O esimd_hc_up 0|1`; `O speed_topk` / `O speed_delta_milli` go to the graph.
        // Quality controls change only on an empty sequence (`R` first), and the mode label always
        // follows the lossiest active lever: lossless is refused with Q8_0 KV, active pruning /
        // relaxed acceptance label the engine speed, ESIMD hc_up lifts lossless to balanced.
        // Wave-8G: `O decode_wire 0|1|2` (f32|bf16|auto) is a quality control too; bf16 is refused in lossless
        // and lossless is refused while bf16 is requested (both enforced by the graph).
        const bool quality_key = (key == "mode" || key == "speed_topk" || key == "speed_delta_milli" ||
                                  key == "esimd_hc_up" || key == "decode_wire");
        if (quality_key && (!graph || graph->current_pos() > 0 || cur_pos > 0)) return false;
        if (key == "mode") {
            if (val < 0 || val > 2) return false;
            if (val == static_cast<int>(QualityMode::Lossless) && (q8_kv || fp4_kv)) return false;
            return apply_quality_mode(static_cast<QualityMode>(val), -1, -1.0f);
        }
        if (key == "esimd_hc_up") {
            const bool on = (val != 0);
            if (on && mode == QualityMode::Lossless) {
                if (!graph->set_quality_mode(static_cast<int>(QualityMode::Balanced), -1, -1.0f)) return false;
                mode = QualityMode::Balanced;
            }
            ARCANE_ENGINE_OP(set_esimd_hc_up_enabled)(on);
            return true;
        }
        if (!graph || !graph->set_runtime_option(key, val)) return false;
        if ((key == "speed_topk" && val >= 1 && val < cfg.expert_used_count) ||
            (key == "speed_delta_milli" && val > 0)) {
            mode = QualityMode::Speed;
        }
        return true;
    }

    // Switch the runtime levers of a mode (speed_topk_cfg / speed_delta_cfg < 0 keep the stored speed
    // settings; speed_topk_cfg 0 = every expert). Returns false, changing nothing, when the graph cannot
    // run the mode.
    bool apply_quality_mode(QualityMode m, int speed_topk_cfg, float speed_delta_cfg) {
        if (m == QualityMode::Lossless && (q8_kv || fp4_kv)) return false;
        if (!graph || !graph->set_quality_mode(static_cast<int>(m), speed_topk_cfg, speed_delta_cfg)) return false;
        ARCANE_ENGINE_OP(set_esimd_hc_up_enabled)(esimd_hc_up_for_mode(m));
        ARCANE_ENGINE_OP(engine_apply_xebit4_int8_prefill)(m);
        // Wave-16U: 1-pass BF16/FP16 ViT XMX GEMM in balanced / speed; lossless keeps the exact 2-pass split.
        // The vision encoders tag their picture-cache identity with it, so a mode switch never reuses rows.
        ARCANE_ENGINE_OP(set_vit_fast_fp16)(m != QualityMode::Lossless);
#ifndef B70_XE_LPG   // Xe-LPG encoders run SIMT FP32 only (Issue #417): there is no 1-pass GEMM to warn about
        if (m == QualityMode::Lossless && ARCANE_ENGINE_OP(vit_fast_fp16_enabled)())
            std::fprintf(stderr, "[b70_engine] WARN: B70_VIT_FAST_FP16 forces the 1-pass ViT GEMM under --mode "
                                 "lossless; picture rows are not bit-exact\n");
#endif
        mode = m;
        return true;
    }

    const char* kv_name() const { return fp4_kv ? "fp4" : (q8_kv ? "q8_0" : "f16"); }
    // Wave-2AO (#714): actual allocated KV layout & optional scale format emitted from the loaded graph,
    // kept distinct from legacy requested/engine-level kv_name().
    std::string actual_kv_layout() const {
        if (graph) {
            std::string layout = graph->actual_kv_layout();
            if (!layout.empty()) return layout;
        }
        return kv_name();
    }
    std::string actual_kv_scale() const {
        return graph ? graph->actual_kv_scale() : std::string{};
    }
    std::string kv_layout_desc(const char* sep) const {
        std::string out = std::string(sep) + "kv_layout=" + actual_kv_layout();
        const std::string scale = actual_kv_scale();
        if (!scale.empty()) out += std::string(sep) + "kv_scale=" + scale;
        return out;
    }
    // Wave-8G: "<sep>wire=f32|bf16" (the TP decode allreduce wire in force) on TP > 1, "" on one card.
    const char* decode_wire_active() const { return graph ? graph->decode_wire_active() : "f32"; }
    std::string wire_desc(const char* sep) const {
        return (cards.size() > 1) ? std::string(sep) + "wire=" + decode_wire_active() : std::string();
    }
    int active_moe_top_k() const { return graph ? graph->active_moe_top_k() : 0; }
    float active_speed_delta() const { return graph ? graph->active_speed_delta() : 0.0f; }

    // "mode=lossless" | "mode=balanced" | "mode=speed<sep>topk=6<sep>delta=1.50" (topk/delta only in speed).
    std::string quality_desc(const char* sep) const {
        std::string d = std::string("mode=") + quality_mode_name(mode);
        if (mode == QualityMode::Speed) {
            char buf[96];
            const int tk = active_moe_top_k();
            std::snprintf(buf, sizeof(buf), "%stopk=%d%sdelta=%.2f", sep, tk > 0 ? tk : cfg.expert_used_count,
                          sep, static_cast<double>(active_speed_delta()));
            d += buf;
        }
        return d;
    }

    void reset() {
        graph->reset();
        graph->sampling_history.clear();
        cur_pos = 0;
        last_prefill = {};
    }

    void finish_request() {
        if (graph) graph->finish_request();
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        int32_t tok = graph->forward_chunk(tokens, M, compute_logits);
        cur_pos = graph->current_pos();
        return tok;
    }

    // Wave-10C pictures, forwarded to the graph (ModelGraphBase::add_picture / is_picture): any architecture whose graph
    // carries an image encoder serves `I` and takes its picture ids in prompts with no serve-loop change.
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) {
        if (!graph) throw NoVisionError();
        graph->add_picture(key, w, h, path, reply);
    }
    void add_video(int key, int n_frames, int w, int h, const std::string& path, std::string& reply) {
        if (!graph) throw NoVisionError();
        graph->add_video(key, n_frames, w, h, path, reply);
    }
    bool is_picture(int32_t id) const noexcept { return graph && graph->is_picture(id); }

    int32_t prefill(const std::vector<int32_t>& toks) {
        if (graph && !toks.empty()) graph->prepare_kv_append(toks.size());
        last_prefill = {};
        if (graph) graph->set_last_prefill_cancelled(false);
        if (toks.empty()) return -1;
        const int start = graph ? graph->current_pos() : 0;
        std::vector<int32_t> prior_history;
        if (graph && graph->sampling_active()) {
            if (start == 0) graph->sampling_history.clear();
            prior_history = graph->sampling_history;
            graph->sampling_history_append(toks.data(), toks.size());
        }
        const int max_chunk = prefill_chunk_rows();
        if (graph && graph->supports_host_prefill()) {
            const int32_t next_tok = graph->prefill_tokens(toks.data(), toks.size(), max_chunk);
            cur_pos = graph->current_pos();
            last_prefill = graph->last_prefill_stats();
            if (graph->last_prefill_cancelled()) {
                // Whatever path the graph took (host cache, PC resume, pictures): restored + evaluated == new rows.
                const size_t committed = static_cast<size_t>(std::max(0, cur_pos - start));
                last_prefill.restored = std::min(last_prefill.restored, committed);
                last_prefill.evaluated = committed - last_prefill.restored;
                rewind_sampling_history(std::move(prior_history), toks.data(), committed);
                return -1;
            }
            return next_tok;
        }
        struct PrefillFutureGuard {
            ModelGraphBase* g;
            ~PrefillFutureGuard() {
                if (g) {
                    g->set_prefill_future_tokens(0);
                    g->set_prof_prefill(false);
                }
            }
        } future_guard{graph.get()};
        if (graph) graph->set_prof_prefill(true);
        size_t off = 0;
        int32_t next_tok = -1;
        bool cancelled = false;
        while (off < toks.size() && !(cancelled = graph && graph->cancel_requested())) {
            int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), toks.size() - off));
            bool is_last = (off + chunk == toks.size());
            const size_t rem = toks.size() - (off + static_cast<size_t>(chunk));
            if (graph) {
                graph->set_prefill_future_tokens(
                    rem > static_cast<size_t>(std::numeric_limits<int>::max())
                        ? std::numeric_limits<int>::max()
                        : static_cast<int>(rem));
            }
            next_tok = forward_chunk(toks.data() + off, chunk, is_last);
            off += chunk;
        }
        if (cancelled || (graph && graph->cancel_requested())) {   // the second poll: an X during the last chunk
            graph->set_last_prefill_cancelled(true);
            last_prefill.restored = 0;
            last_prefill.evaluated = off;
            last_prefill.restore_ms = 0.0;
            rewind_sampling_history(std::move(prior_history), toks.data(), off);
            return -1;
        }
        last_prefill.restored = 0;
        last_prefill.evaluated = toks.size();
        return next_tok;
    }

    // Wave-P0 (serve `KP`): evaluate suffix[0, n) behind the live rows [0, cur_pos), without a reset, a host-cache
    // lookup or a snapshot. A cancel keeps the chunks already committed: cur_pos == last_prefill.restored + evaluated.
    // No set_prefill_future_tokens hint: graphs use it to skip drafter rows, and a cancel can end the prompt anywhere.
    // It bypasses prefill_tokens() and so a graph's in_prefill state, which on TP Dense / MLA-MoE picks the FP32 wire
    // for a one-row chunk: the caller checks that the graph has none (serve_append_ok in b70_engine.cpp).
    int32_t prefill_append(const int32_t* suffix, size_t n) {
        last_prefill = {};
        graph->set_last_prefill_cancelled(false);
        if (!suffix || n == 0) return -1;
        const int orig_pos = graph->current_pos();
        if (n > static_cast<size_t>(std::max(0, max_ctx - orig_pos)))
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        graph->prepare_kv_append(n);
        std::vector<int32_t> prior_history;
        if (graph->sampling_active()) {
            prior_history = graph->sampling_history;
            graph->sampling_history_append(suffix, n);
        }
        struct ProfPrefillGuard {
            ModelGraphBase* g;
            ~ProfPrefillGuard() { if (g) g->set_prof_prefill(false); }
        } prof_prefill_guard{graph.get()};
        graph->set_prof_prefill(true);
        const size_t eff_chunk = static_cast<size_t>(prefill_chunk_rows());
        size_t off = 0;
        int32_t next_tok = -1;
        bool cancelled = false;
        while (off < n && !(cancelled = graph->cancel_requested())) {
            const size_t chunk = std::min(eff_chunk, n - off);
            next_tok = forward_chunk(suffix + off, static_cast<int>(chunk), off + chunk == n);   // also sets cur_pos
            off += chunk;
        }
        if (cancelled || graph->cancel_requested()) {   // the second poll: an X during the last chunk
            graph->set_last_prefill_cancelled(true);
            next_tok = -1;
            rewind_sampling_history(std::move(prior_history), suffix, off);
        }
        last_prefill = {.restored = static_cast<size_t>(orig_pos), .evaluated = off, .restore_ms = 0.0, .keep_ms = 0.0};
        return next_tok;
    }

    int32_t decode_step(int32_t tok) {
        graph->prepare_kv_append(1);
        graph->sampling_history_append(&tok, 1);
        return forward_chunk(&tok, 1, true);
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) {
        if (max_new > 0) {
            graph->prepare_kv_append(1, max_new);
            graph->sampling_history_append(&cur_tok, 1);
        }
        graph->decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
        // Every emitted token but the last (the next cur_tok) is already committed to the sequence.
        if (out_tokens.size() > 1) graph->sampling_history_append(out_tokens.data(), out_tokens.size() - 1);
        cur_pos = graph->current_pos();
    }

    std::string wide_request_error(const std::vector<int32_t>& /*tokens*/,
                                   const std::vector<int32_t>& /*slots*/,
                                   const std::vector<int32_t>& /*pos_arr*/) const {
        if (!graph || !graph->supports_wide_batch())
            return "wide decode is not supported for this configuration";
        return {};
    }

    void decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                     const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next) {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() ||
            tokens.size() > static_cast<size_t>(std::max(1, wide_slots))) {
            throw std::invalid_argument("decode_wide: invalid token, slot or position vector length");
        }
        const int B = static_cast<int>(tokens.size());
        out_next.resize(B);
        graph->forward_wide_batch(tokens.data(), slots.data(), pos_arr.data(), B, out_next.data());
        cur_pos = graph->current_pos();
    }

    // Wave-14A (#128): W with a per-row logits mask (rows with need 0 may come back as -1).
    void decode_wide_masked(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                            const std::vector<int32_t>& pos_arr, const std::vector<uint8_t>& needs_logits,
                            std::vector<int32_t>& out_next) {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() ||
            needs_logits.size() != tokens.size() || tokens.size() > static_cast<size_t>(std::max(1, wide_slots))) {
            throw std::invalid_argument("decode_wide_masked: invalid token, slot, position or mask vector length");
        }
        const int B = static_cast<int>(tokens.size());
        out_next.resize(B);
        graph->forward_wide_batch_masked(tokens.data(), slots.data(), pos_arr.data(), B, needs_logits.data(),
                                         out_next.data());
        cur_pos = graph->current_pos();
    }

    // Wave-14A (#128): M contiguous prompt tokens for one wide slot.
    int32_t prefill_slot_chunk(int slot, int pos0, const std::vector<int32_t>& tokens, bool compute_logits) {
        if (tokens.empty()) throw std::invalid_argument("prefill_slot_chunk: empty chunk");
        const int32_t next = graph->prefill_slot_chunk(slot, pos0, tokens.data(), static_cast<int>(tokens.size()),
                                                       compute_logits);
        cur_pos = graph->current_pos();
        return next;
    }

    // #242 P0-2: prompt chunks of several distinct wide slots in one pass.
    void prefill_slots_batch(const std::vector<SlotPrefillItem>& items, std::vector<int32_t>& out_next) {
        if (items.empty() || items.size() > static_cast<size_t>(std::max(1, wide_slots))) {
            throw std::invalid_argument("prefill_slots_batch: invalid batch size");
        }
        std::vector<int32_t> staged(items.size(), -1);
        graph->prefill_slots_batch(items.data(), static_cast<int>(items.size()), staged.data());
        out_next.swap(staged);
        cur_pos = graph->current_pos();
    }

    void decode_wide_mtp(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                         const std::vector<int32_t>& pos_arr, const std::vector<int32_t>& max_new_arr,
                         std::vector<std::vector<int32_t>>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr) {
        const size_t count = tokens.size();
        if (count == 0 || count > static_cast<size_t>(wide_slots) || slots.size() != count ||
            pos_arr.size() != count || max_new_arr.size() != count) {
            throw std::invalid_argument("decode_wide_mtp: invalid batch or input vector length");
        }
        graph->forward_wide_batch_mtp(tokens.data(), slots.data(), pos_arr.data(), max_new_arr.data(),
                                      static_cast<int>(count), out_tokens, out_drafted, out_accepted);
        cur_pos = graph->current_pos();
    }
};

#undef ARCANE_ENGINE_OP

} // namespace b70
