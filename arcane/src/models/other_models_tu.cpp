// models/other_models_tu.cpp — Dense / Gemma4 model-family translation unit.
// Also owns the engine's XeBit4 runtime switches (xe2_xebit4.hpp stays out of the CLI TU). Their state lives in
// function-local statics of inline functions (xebit4_multi_gpu_flag, xebit4_int8_prefill_storage), which the linker
// merges across TUs, so a switch set here is the one every model TU's kernels read.

#include "model_factories.hpp"
#include "dense_graph.hpp"
#include "dense_prefix_ckpt.hpp"
#include "gemma4_graph.hpp"   // Issue #385: also the Xe-LPG dense Gemma 4 path
#include "other_models_wide_cache_api.hpp"
#include "xebit4_int8_mode.hpp"
#include "xebit4_tp_mode.hpp"

#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)

namespace b70 {

namespace {

// Removes a private CLI-to-factory handoff variable on every platform. _putenv_s with an empty value deletes the
// variable from the CRT environment, so std::getenv returns nullptr afterwards.
void clear_env_var(const char* key) noexcept {
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
}

} // namespace

std::unique_ptr<ModelGraphBase> make_dense_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                             bool use_q8_kv, int num_slots) {
#ifndef ARCANE_DYNAMIC_PACKS
#ifdef B70_XE_LPG
    // Issue #417: dense LFM2 / LFM2-VL only (Lfm3Graph rejects lfm3, lfm2moe and non-SIMD weight types itself).
    if (gguf.cfg.arch == "lfm2") return make_lfm3_graph(gguf, cards, ctx_limit, use_q8_kv, num_slots);
#else
    // Wave-16C: LFM2.5 dense (lfm2) and MoE (lfm2moe) share the native LFM3 hybrid graph.
    if (gguf.cfg.arch == "lfm3" || gguf.cfg.arch == "lfm2" || gguf.cfg.arch == "lfm2moe") {
        return make_lfm3_graph(gguf, cards, ctx_limit, use_q8_kv, num_slots);
    }
#endif
#endif
    return std::make_unique<DenseGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}

// Issue #422: the DenseGraph with the prefix-checkpoint weights digest streamed through its upload. Any family
// make_dense_graph routes elsewhere (LFM) loads unchanged and leaves the digest unstarted, so finish() reports that and
// the engine hashes after the load instead.
std::unique_ptr<ModelGraphBase> make_dense_graph_with_ckpt_digest(const GGUFFile& gguf, const std::vector<int>& cards,
                                                                  int ctx_limit, bool use_q8_kv, int num_slots,
                                                                  pckpt::StreamedWeightsDigest* ckpt_digest) {
    const std::string& arch = gguf.cfg.arch;
#ifdef ARCANE_DYNAMIC_PACKS
    if (arch == "lfm3" || arch == "lfm2" || arch == "lfm2moe")
        throw std::invalid_argument("LFM architecture must be routed to libarcane_lfm3.so, not other_models");
#endif
    if (!ckpt_digest || arch == "lfm3" || arch == "lfm2" || arch == "lfm2moe")
        return make_dense_graph(gguf, cards, ctx_limit, use_q8_kv, num_slots);
    return std::make_unique<DenseGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, ckpt_digest);
}

std::unique_ptr<ModelGraphBase> make_gemma4_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv, int num_slots) {
#ifdef B70_XE_LPG
    // Issue #385: dense Gemma 4 (E4B / 12B class) on one card and one sequence. The handoff variables are
    // read so an inherited value is reported instead of silently ignored, and cleared on every platform first.
    const auto env_set = [](const char* key) {
        const char* v = std::getenv(key);
        return v && *v;
    };
    const bool draft = env_set("B70_GEMMA4_MTP_DRAFT");
    const char* path = std::getenv("B70_GEMMA4_VISION_PATH");
    const std::string vision = path ? path : "";
    clear_env_var("B70_GEMMA4_MTP_DRAFT");
    clear_env_var("B70_GEMMA4_MTP_K");
    clear_env_var("B70_GEMMA4_VISION_PATH");
    if (draft) throw std::invalid_argument("Xe-LPG does not support Gemma 4 MTP (--draft)");
    if (gguf.cfg.expert_count > 0 || cards.size() != 1 || num_slots != 1)
        throw std::invalid_argument("Xe-LPG Gemma 4 runs only dense (non-MoE) GGUFs on one GPU with --slots 1 (got " +
                                    std::to_string(gguf.cfg.expert_count) + " experts, " +
                                    std::to_string(cards.size()) + " GPUs, " + std::to_string(num_slots) +
                                    " slots)");
    auto graph = std::make_unique<Gemma4Graph>(gguf, cards, ctx_limit, use_q8_kv, num_slots, false);
    if (!vision.empty()) graph->attach_vision(vision);
    return graph;
#else
    // Wave-12A: the official gemma4-assistant MTP drafter. b70_engine sets these from --draft / --spec / --mtp.
    // Wave-13B: read (and cleared) before the target load, which needs to know whether TP > 1 keeps the drafter's
    // shared K/V layers whole on rank 0.
    const char* draft_env = std::getenv("B70_GEMMA4_MTP_DRAFT");
    const std::string draft = (draft_env && *draft_env) ? std::string(draft_env) : std::string();
    const char* k_env = std::getenv("B70_GEMMA4_MTP_K");
    const std::string ks = (k_env && *k_env) ? std::string(k_env) : std::string();
    const char* vision_env = std::getenv("B70_GEMMA4_VISION_PATH");
    const std::string vision_path = vision_env ? vision_env : "";
    clear_env_var("B70_GEMMA4_MTP_DRAFT");
    clear_env_var("B70_GEMMA4_MTP_K");
    clear_env_var("B70_GEMMA4_VISION_PATH");
    int k = 4;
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
#endif
}

#ifndef ARCANE_DYNAMIC_PACKS
#ifndef B70_XE_LPG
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
#endif

#if defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
std::vector<std::string> engine_card_bdfs(const std::vector<int>& cards) noexcept {
    try {
        if (cards.empty()) return enumerate_intel_gpu_pci_bdfs();
        const auto gpus = enumerate_intel_gpus();
        std::vector<std::string> bdfs;
        for (const int c : cards) {
            bdfs.push_back(c >= 0 && size_t(c) < gpus.size() ? l0_device_pci_bdf(gpus[c]) : std::string{});
        }
        return bdfs;
    } catch (...) { return {}; }
}
#endif

void engine_apply_xebit4_int8_prefill(QualityMode m) {
    set_xebit4_int8_prefill_enabled(xebit4_int8_prefill_for_mode(m));
}
#endif

// ---- Wave-P2A: the slot fork behind b70_engine's FK. Not on Xe-LPG, and the pack ABI has no hook for it.
bool other_supports_fork_slot_kv(const ModelGraphBase* g) noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (const auto* dense = dynamic_cast<const DenseGraph*>(g)) return dense->supports_fork_slot_kv();
    if (const auto* gemma = dynamic_cast<const Gemma4Graph*>(g)) return gemma->supports_fork_slot_kv();
#endif
    (void)g;
    return false;
}

bool other_fork_slot_kv(ModelGraphBase* g, int src_slot, int n_pos, const int* dst_slots, int n_dst, bool copy_swa_tail) {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (auto* dense = dynamic_cast<DenseGraph*>(g)) return dense->fork_slot_kv(src_slot, n_pos, dst_slots, n_dst, copy_swa_tail);
    if (auto* gemma = dynamic_cast<Gemma4Graph*>(g)) return gemma->fork_slot_kv(src_slot, n_pos, dst_slots, n_dst, copy_swa_tail);
#endif
    (void)g; (void)src_slot; (void)n_pos; (void)dst_slots; (void)n_dst; (void)copy_swa_tail;
    return false;
}

// ---- Wave-H1B: saved prefixes of single slots behind WR. Not on Xe-LPG, and the pack ABI has no hook for it.
static_assert(hc_glue::ChecksSnapshots<DenseGraph>, "DenseGraph would restore saved K/V without checking it");
static_assert(hc_glue::ChecksSnapshots<Gemma4Graph>, "Gemma4Graph would restore saved K/V without checking it");
bool other_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (const auto* dense = dynamic_cast<const DenseGraph*>(g)) return dense->supports_wide_prefix_cache();
    if (const auto* gemma = dynamic_cast<const Gemma4Graph*>(g)) return gemma->supports_wide_prefix_cache();
#endif
    (void)g;
    return false;
}

bool other_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n, int lcp_hint, int& out_restored,
                                    int& out_lcp_target) {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (auto* dense = dynamic_cast<DenseGraph*>(g))
        return dense->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target);
    if (auto* gemma = dynamic_cast<Gemma4Graph*>(g))
        return gemma->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target);
#endif
    (void)g; (void)slot; (void)tokens; (void)n; (void)lcp_hint; (void)out_restored; (void)out_lcp_target;
    return false;
}

// ---- Wave-H1B: PARK and UNPARK of a DenseGraph.
struct ParkedDenseHandle {
    DenseGraph::ParkedImage image;
};

bool other_supports_park(const ModelGraphBase* g) {
    const auto* dense = dynamic_cast<const DenseGraph*>(g);
    return dense && dense->supports_park();
}

bool other_park_dense_weights(ModelGraphBase* g, ParkedDenseHandle** out_handle, size_t* out_bytes) {
    if (!out_handle || !out_bytes) throw std::invalid_argument("park: null result");
    auto* dense = dynamic_cast<DenseGraph*>(g);
    if (!dense || !dense->supports_park()) return false;
    auto handle = std::make_unique<ParkedDenseHandle>();
    dense->park_weights(handle->image);
    *out_bytes = handle->image.anonymous_bytes;
    *out_handle = handle.release();
    return true;
}

std::unique_ptr<ModelGraphBase> other_unpark_dense_graph(ParkedDenseHandle* h, const std::vector<int>& cards, int max_ctx, bool q8_kv,
                                                         int slots, QualityMode mode) {
    if (!h) throw std::invalid_argument("unpark: null handle");
    return std::make_unique<DenseGraph>(h->image, cards, max_ctx, q8_kv, slots, mode);
}

void other_park_destroy(ParkedDenseHandle* h) noexcept { delete h; }

// ---- Wave-18N (Issue #416): the DenseGraph behind b70_engine's PC save|load (runtime/dense_prefix_ckpt.hpp).
static_assert(DenseGraph::kCkptFlagEsimdHcUp == pckpt::kFlagEsimdHcUp &&
              DenseGraph::kCkptFlagXebit4Int8 == pckpt::kFlagXebit4Int8 &&
              DenseGraph::kCkptFlagRopeShort == pckpt::kFlagRopeShort &&
              DenseGraph::kCkptFlagRopeLong == pckpt::kFlagRopeLong,
              "DenseGraph and dense_prefix_ckpt.hpp must agree on the prefill flag bits");

namespace {

// Every Dense kernel is instantiated in this TU, so its build stamp changes whenever their arithmetic can: a checkpoint
// written by another build is an option_mismatch, never a silent reuse.
#ifdef B70_XE_LPG
constexpr char kDenseCkptEngineTag[] = "dense/xe-lpg " __DATE__ " " __TIME__;
#else
constexpr char kDenseCkptEngineTag[] = "dense/xe2 " __DATE__ " " __TIME__;
#endif

class DensePrefixCkptOps final : public pckpt::GraphOps {
public:
    explicit DensePrefixCkptOps(DenseGraph& g) : g_(g) { g_.ckpt_enable(true); }
    ~DensePrefixCkptOps() override { g_.ckpt_enable(false); }
    DensePrefixCkptOps(const DensePrefixCkptOps&) = delete;
    DensePrefixCkptOps& operator=(const DensePrefixCkptOps&) = delete;

    std::string runtime_block() const override { return g_.ckpt_runtime_block(); }
    int current_pos() const override { return g_.current_pos(); }
    int max_ctx() const override { return g_.hc_max_ctx(); }
    int vocab_size() const override { return g_.cfg.vocab_size; }
    size_t history_size() const override { return g_.ckpt_hist_.size(); }
    uint32_t prefill_flags() const override { return g_.ckpt_prefill_flags(); }
    std::string engine_tag() const override { return kDenseCkptEngineTag; }
    uint64_t payload_bytes(uint32_t positions) override { return g_.ckpt_payload_bytes(positions); }
    void snapshot(uint32_t positions, std::vector<int32_t>& tokens, PageAlignedBuffer<uint8_t>& payload) override {
        g_.ckpt_snapshot(positions, tokens, payload);
    }
    void arm(uint32_t positions, std::vector<int32_t>&& tokens, PageAlignedBuffer<uint8_t>&& payload,
             double io_ms) override {
        DenseGraph::PrefixCkptArmed a;
        a.positions = positions;
        a.prefill_flags = g_.ckpt_prefill_flags();
        a.tokens = std::move(tokens);
        a.payload = std::move(payload);
        a.io_ms = io_ms;
        g_.ckpt_arm(std::move(a));
    }
    void disarm() noexcept override { g_.ckpt_disarm(); }
    bool armed() const noexcept override { return g_.ckpt_armed(); }

private:
    DenseGraph& g_;
};

} // namespace

std::unique_ptr<pckpt::GraphOps> pckpt::make_dense_graph_ops(ModelGraphBase& graph, std::string& why) {
    auto* g = dynamic_cast<DenseGraph*>(&graph);
    if (!g) {
        why = "this architecture does not run on the Dense graph";
        return nullptr;
    }
    if (std::string block = g->ckpt_static_block(); !block.empty()) {
        why = std::move(block);
        return nullptr;
    }
    if (graph.supports_vision()) {
        why = "prefix checkpoints are not available with an image encoder";
        return nullptr;
    }
    if (g->quality_mode_ != QualityMode::Lossless) {
        why = "prefix checkpoints need --mode lossless";
        return nullptr;
    }
    if (g->mtp_draft_count() != 0) {
        why = "prefix checkpoints need prompt lookup off";
        return nullptr;
    }
    return std::make_unique<DensePrefixCkptOps>(*g);
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::other_models,
    .make_dense_graph = b70::make_dense_graph,
    .make_dense_graph_with_ckpt_digest = b70::make_dense_graph_with_ckpt_digest,
    .make_gemma4_graph = b70::make_gemma4_graph,
    .make_dense_graph_ops = b70::pckpt::make_dense_graph_ops,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
