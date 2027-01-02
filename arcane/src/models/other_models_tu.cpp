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
#include <limits>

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

constexpr size_t kCappedKvVmmPageBytes = size_t{2} << 20;   // VmmKvPool 2 MiB granule
constexpr size_t kCappedKvMinVmmBytes = size_t{8} << 20;    // conservative floor for uncommitted VMM KV (>= 4 pages)

size_t capped_kv_page_round_2mib(size_t bytes) noexcept {
    if (bytes > std::numeric_limits<size_t>::max() - (kCappedKvVmmPageBytes - 1))
        return std::numeric_limits<size_t>::max();
    return (bytes + (kCappedKvVmmPageBytes - 1)) & ~(kCappedKvVmmPageBytes - 1);
}

bool capped_kv_is_vmm_lazy(const ModelConfig& cfg, bool q8_kv, size_t num_cards) noexcept {
    if (cfg.arch == "gemma4" || cfg.arch == "deepseek41" || cfg.arch == "muse-glimmer" ||
        cfg.arch == "qwen4" || cfg.arch == "qwen3next" || cfg.arch == "lfm2" ||
        cfg.arch == "lfm2moe" || cfg.arch == "lfm3" || cfg.arch == "inkling2") return true;
    return (cfg.arch == "qwen35" || is_qwen35_alias_arch(cfg.arch)) && !q8_kv &&
           num_cards <= 2 && cfg.n_embd == 5120;
}

size_t capped_kv_heads_per_rank(size_t kvh, size_t num_cards) noexcept {
    return std::max<size_t>(1, kvh / std::max<size_t>(1, num_cards));
}

// Minimum KV bytes still to be committed on one rank AFTER graph construction. Eager static-KV graphs already
// committed their KV during construction (returns 1: only *headroom > 0 is required, never subtracting kv256 twice).
// VMM-lazy graphs commit physical pages lazily on demand, so budget page-rounded (2 MiB granule) 256-token KV for the
// VMM-paged layers per rank with a conservative >= 8 MiB floor.
size_t capped_kv_min_uncommitted_per_rank(const ModelConfig& cfg, bool q8_kv, long double bytes_per_elem,
                                          size_t num_cards) noexcept {
    if (!capped_kv_is_vmm_lazy(cfg, q8_kv, num_cards)) return size_t{1};
    if (cfg.arch == "deepseek41" || cfg.arch == "muse-glimmer")
        return std::max<size_t>(kCappedKvMinVmmBytes, capped_kv_page_round_2mib(2 * kCappedKvVmmPageBytes));

    const size_t global_hd = static_cast<size_t>(cfg.head_dim > 0 ? cfg.head_dim : 128);
    const size_t default_kvh = static_cast<size_t>(std::max(1, cfg.n_kv_heads));
    long double raw = 0.0L;
    if (cfg.arch == "gemma4") {
        const size_t n_layers = static_cast<size_t>(std::max(1, cfg.n_layers));
        const int shared = std::max(0, std::min(static_cast<int>(n_layers), cfg.shared_kv_layers));
        const size_t owners = n_layers - static_cast<size_t>(shared);
        for (size_t l = 0; l < owners; ++l) {
            const bool swa = l < cfg.layer_is_swa.size() ? cfg.layer_is_swa[l] : false;
            if (swa) continue;   // SWA owners on the native ring are static; global layers are VMM-paged
            size_t kvh = default_kvh;
            if (l < cfg.layer_kv_heads.size() && cfg.layer_kv_heads[l] > 0)
                kvh = static_cast<size_t>(cfg.layer_kv_heads[l]);
            const long double plane_raw = static_cast<long double>(capped_kv_heads_per_rank(kvh, num_cards)) *
                                          global_hd * bytes_per_elem * 256.0L;
            const size_t plane_bytes = plane_raw >= static_cast<long double>(std::numeric_limits<size_t>::max())
                                           ? std::numeric_limits<size_t>::max()
                                           : capped_kv_page_round_2mib(static_cast<size_t>(plane_raw));
            const size_t pair_bytes = plane_bytes > std::numeric_limits<size_t>::max() / 2
                                          ? std::numeric_limits<size_t>::max()
                                          : plane_bytes * 2;
            const size_t cur = raw >= static_cast<long double>(std::numeric_limits<size_t>::max())
                                   ? std::numeric_limits<size_t>::max()
                                   : static_cast<size_t>(raw);
            raw = pair_bytes > std::numeric_limits<size_t>::max() - cur
                      ? static_cast<long double>(std::numeric_limits<size_t>::max())
                      : static_cast<long double>(cur + pair_bytes);
        }
    } else {
        // qwen35 27B FP16 VMM: non-recurrent full-attention trunk layers (head-sharded across TP ranks).
        // Round EACH K and V plane separately to the 2 MiB VMM page granule (e.g. 16 layers = 32 planes = 64 MiB).
        const size_t n_trunk = cfg.n_trunk_layers() > 0
                                   ? static_cast<size_t>(cfg.n_trunk_layers())
                                   : static_cast<size_t>(std::max(1, cfg.n_layers));
        const size_t interval = static_cast<size_t>(std::max(1, cfg.full_attn_interval));
        for (size_t l = 0; l < n_trunk; ++l) {
            bool rec = (l + 1) % interval != 0;
            if (l < cfg.layer_is_recurrent.size()) rec = cfg.layer_is_recurrent[l];
            if (rec) continue;
            const long double plane_raw = static_cast<long double>(capped_kv_heads_per_rank(default_kvh, num_cards)) *
                                          global_hd * bytes_per_elem * 256.0L;
            const size_t plane_bytes = plane_raw >= static_cast<long double>(std::numeric_limits<size_t>::max())
                                           ? std::numeric_limits<size_t>::max()
                                           : capped_kv_page_round_2mib(static_cast<size_t>(plane_raw));
            const size_t pair_bytes = plane_bytes > std::numeric_limits<size_t>::max() / 2
                                          ? std::numeric_limits<size_t>::max()
                                          : plane_bytes * 2;
            const size_t cur = raw >= static_cast<long double>(std::numeric_limits<size_t>::max())
                                   ? std::numeric_limits<size_t>::max()
                                   : static_cast<size_t>(raw);
            raw = pair_bytes > std::numeric_limits<size_t>::max() - cur
                      ? static_cast<long double>(std::numeric_limits<size_t>::max())
                      : static_cast<long double>(cur + pair_bytes);
        }
    }
    if (raw >= static_cast<long double>(std::numeric_limits<size_t>::max()))
        return std::numeric_limits<size_t>::max();
    return std::max<size_t>(kCappedKvMinVmmBytes, static_cast<size_t>(raw));
}

} // namespace

// Load-time guard for simulated smaller cards (B70_VRAM_CAP_MIB). Compiled into this TU in normal, dynamic-pack
// and Xe-LPG builds alike; never returns a device handle to the host-only CLI TU.
bool check_capped_vram_min_kv(const ModelConfig& cfg, const std::vector<int>& cards, bool q8_kv, bool fp4_kv,
                              const std::vector<size_t>& graph_min_uncommitted_kv_per_rank) {
    const char* raw = std::getenv("B70_VRAM_CAP_MIB");
    if (!raw || !*raw) return true;   // normal non-capped loads are untouched
    try {
        const auto caps_mib = parse_vram_cap_mib(raw, cards.size(), "B70_VRAM_CAP_MIB");
        const auto gpus = enumerate_intel_gpus();
        const long double bytes_per_elem = fp4_kv ? 0.5625L : (q8_kv ? 1.0625L : 2.0L);
        const bool fallback_vmm_lazy = capped_kv_is_vmm_lazy(cfg, q8_kv, cards.size());
        const size_t fallback_min_kv_bytes = capped_kv_min_uncommitted_per_rank(cfg, q8_kv, bytes_per_elem, cards.size());
        const size_t reserve = DeviceContext::reserve_bytes();
        for (size_t r = 0; r < caps_mib.size() && r < cards.size(); ++r) {
            const int c = cards[r];
            if (c < 0 || c >= static_cast<int>(gpus.size())) continue;
            const sycl::device& dev = gpus[static_cast<size_t>(c)];
            const size_t hw_total = dev.get_info<sycl::info::device::global_mem_size>();
            const size_t cap_bytes = compute_vram_cap_bytes(caps_mib[r], hw_total);
            if (cap_bytes == 0) continue;   // cap >= hardware VRAM is not an active cap on this rank
            if (!dev.has(sycl::aspect::ext_intel_free_memory)) {
                std::fprintf(stderr,
                             "[b70_engine] FATAL: card %d has an active B70_VRAM_CAP_MIB cap (%u MiB) but does not "
                             "report ext_intel_free_memory; refusing @@READY (cannot verify capped free VRAM above "
                             "the engine reserve).\n",
                             c, static_cast<unsigned>(caps_mib[r]));
                return false;
            }
            const bool have_graph_exact = r < graph_min_uncommitted_kv_per_rank.size() &&
                                          graph_min_uncommitted_kv_per_rank[r] != std::numeric_limits<size_t>::max();
            const size_t min_kv_bytes = have_graph_exact ? graph_min_uncommitted_kv_per_rank[r] : fallback_min_kv_bytes;
            const bool vmm_lazy = have_graph_exact ? (min_kv_bytes > 0) : fallback_vmm_lazy;
            const size_t hw_free = dev.get_info<sycl::ext::intel::info::device::free_memory>();
            const auto headroom = capped_vram_kv_headroom_bytes(hw_total, hw_free, caps_mib[r], reserve);
            if (!headroom) continue;
            const bool fits = vmm_lazy ? (*headroom >= min_kv_bytes) : (*headroom > 0);
            if (!fits) {
                const size_t vram_limit = compute_vram_limit(compute_total_mem(hw_total, cap_bytes), reserve);
                std::fprintf(stderr,
                             "[b70_engine] FATAL: B70_VRAM_CAP_MIB=%s leaves only %.2f MiB free above the engine "
                             "VRAM reserve on card %d (capped vram_limit=%.2f MiB), cannot fit minimum viable KV "
                             "(%.2f MiB%s); increase B70_VRAM_CAP_MIB or reduce model/context size.\n",
                             raw, double(*headroom) / (1024.0 * 1024.0), c,
                             double(vram_limit) / (1024.0 * 1024.0), double(min_kv_bytes) / (1024.0 * 1024.0),
                             vmm_lazy ? " uncommitted for 256 tokens" : "");
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[b70_engine] FATAL: B70_VRAM_CAP_MIB load-time VRAM check failed: %s\n", e.what());
        return false;
    }
}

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

// ---- Wave-10B (K1 phase 2): layer-sliced prompt chunks behind WCS and WCA. Not on Xe-LPG, and the pack ABI has no hook for it.
bool other_supports_prefill_slice(const ModelGraphBase* g) noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (const auto* gemma = dynamic_cast<const Gemma4Graph*>(g)) return gemma->supports_prefill_slice();
#endif
    (void)g;
    return false;
}

bool other_prefill_slot_slice_step(ModelGraphBase* g, int slot, int pos0, const int32_t* tokens, int M, bool compute_logits,
                                   PrefillSliceStepResult& out) {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (auto* gemma = dynamic_cast<Gemma4Graph*>(g)) return gemma->prefill_slot_slice_step(slot, pos0, tokens, M, compute_logits, out);
#endif
    (void)g; (void)slot; (void)pos0; (void)tokens; (void)M; (void)compute_logits; (void)out;
    return false;
}

bool other_abort_prefill_slot_slice(ModelGraphBase* g) noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (auto* gemma = dynamic_cast<Gemma4Graph*>(g)) return gemma->abort_prefill_slot_slice();
#endif
    (void)g;
    return false;
}

bool other_has_active_prefill_slice(const ModelGraphBase* g) noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    if (const auto* gemma = dynamic_cast<const Gemma4Graph*>(g)) return gemma->has_active_prefill_slice();
#endif
    (void)g;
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
