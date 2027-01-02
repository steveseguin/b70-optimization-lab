#pragma once
// models/model_factories.hpp — Light, host-only entry points into the model-family translation units (Wave-8Z).
//
// b70_engine.cpp and engine.hpp include ONLY this header (plus host-only shared headers), never a graph header, so the
// CLI translation unit instantiates no SYCL device kernels and compiles in seconds. Each family lives in its own TU:
//   - qwen4_tu.cpp        : Qwen4Graph (qwen4exp; GGUF and safetensors)
//   - inkling2_tu.cpp     : Inkling2Graph + Inkling2WideGraph behind NativeInklingEngine (inkling2 / inkling2_loop)
//   - qwen35_tu.cpp       : Qwen35Graph (Qwen3.5 / Qwen3.8 / Ornith / Bonsai)
//   - lfm3_tu.cpp         : Lfm3Graph (LFM3 / LFM2 / LFM2-VL)
//   - other_models_tu.cpp : DenseGraph, Gemma4Graph + the shared XeBit4 runtime switches
//   - muse_tu.cpp         : MuseGlimmerGraph (Muse Glimmer 1.5 text)
//   - nemochonk_tu.cpp    : NemoChonkGraph (NemoChonk-Nano-95B-A7B-Preview, host-RAM MXFP4 experts, Wave-NC1)
//   - mla_moe_tu.cpp      : MlaMoeGraph (deepseek2 / glm4moelite absorbed-latent MLA + sparse MoE, Wave-16B) and
//                           DeepSeek41Graph (deepseek41, six-card EP, Wave-17H)
// Editing one family's graph header recompiles only that family's object (scripts/build.sh B70_REUSE_OBJ=1).
//
// Do NOT include device.hpp, xe2_*.hpp, tp_*.hpp or any *_graph.hpp / inkling2_*.hpp here.

// Standalone pack inspectors need the declarations only. Production builds
// supply the sampling include path for the inline graph methods below.
#if __has_include("sampler_params.hpp")
#include "model_graph.hpp"
#endif
#include "dispatch_m.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace b70 {

class ModelGraphBase;
class GGUFFile;
class SafetensorsSet;
struct AdaptiveMtpConfig;

// ---- qwen4_tu.cpp -------------------------------------------------------------------------------------------------
void validate_qwen4_mtp_layer(const Qwen4MtpWeights& weights, const ModelConfig& cfg);
std::unique_ptr<ModelGraphBase> make_qwen4_graph_safetensors(const SafetensorsSet& sf, const std::vector<int>& cards,
                                                         int ctx_limit, bool use_q8_kv, int mtp_draft, int num_slots,
                                                         const AdaptiveMtpConfig& mtp_adaptive,
                                                         const std::string& dflash_dir, int spec_k);
std::unique_ptr<ModelGraphBase> make_qwen4_graph_gguf(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                  bool use_q8_kv, int mtp_draft, int num_slots,
                                                  const AdaptiveMtpConfig& mtp_adaptive, const std::string& dflash_dir,
                                                  int spec_k);
// R3 --ple-vram: B70_PLE_VRAM parses to something other than off (ple_vram_mode_from_env(), with its warning).
#ifdef ARCANE_DYNAMIC_PACKS
// Preflight runs before any pack is loaded. Match ple_vram_mode_from_env()
// including case folding, numeric aliases and the warning for unknown values.
inline bool qwen4_ple_vram_requested() {
    const char* v = std::getenv("B70_PLE_VRAM");
    if (!v || !*v) return false;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "partial" || s == "2" || s == "1" || s == "on" || s == "true" || s == "yes" || s == "full")
        return true;
    if (s != "0" && s != "off" && s != "false" && s != "no")
        std::fprintf(stderr, "[qwen4] B70_PLE_VRAM=%s not understood (1|full|partial|0); --ple-vram stays off\n", v);
    return false;
}
#else
bool qwen4_ple_vram_requested();
#endif

// ---- qwen35_tu.cpp ------------------------------------------------------------------------------------------------
std::unique_ptr<ModelGraphBase> make_qwen35_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv);

// ---- lfm3_tu.cpp --------------------------------------------------------------------------------------------------
std::unique_ptr<ModelGraphBase> make_lfm3_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                            bool use_q8_kv, int num_slots);

// ---- muse_tu.cpp --------------------------------------------------------------------------------------------------
void check_muse_dflash_file(const std::string& draft_path);
std::unique_ptr<ModelGraphBase> make_muse_glimmer_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                       int ctx_limit, bool use_q8_kv, int num_slots,
                                                       const std::string& draft_path = {}, int spec_k = -1);

// ---- nemochonk_tu.cpp (Wave-NC1) -----------------------------------------------------------------------------------
// NemoChonk: HC-3 trunk, GDP r=3 / NoPE MQA-16 + DSA mixers, latent MoE with the MXFP4 experts kept in host RAM. One card,
// one sequence, FP16 KV, no drafter; anything else throws std::invalid_argument before a device is opened.
std::unique_ptr<ModelGraphBase> make_nemochonk_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                 bool use_q8_kv, int num_slots);

// ---- other_models_tu.cpp ------------------------------------------------------------------------------------------
// Pure standard-library B70_VRAM_CAP_MIB headroom above VmmKvPool's reserve. Under an active cap, VmmKvPool admits
// pages only while physical free memory exceeds hw_total - vram_limit. Returns nullopt when cap_mib does not shrink
// this card (no active cap on that rank).
inline std::optional<size_t> capped_vram_kv_headroom_bytes(size_t hw_total, size_t hw_free, uint32_t cap_mib,
                                                           size_t reserve_bytes) noexcept {
    const size_t cap_bytes = static_cast<size_t>(cap_mib) << 20;
    if (cap_mib == 0 || cap_bytes >= hw_total) return std::nullopt;
    const size_t vram_limit = cap_bytes > reserve_bytes ? cap_bytes - reserve_bytes : size_t{0};
    const size_t vmm_reserve = hw_total - std::min(hw_total, vram_limit);
    if (vram_limit == 0 || hw_free <= vmm_reserve) return size_t{0};
    return std::min(vram_limit, hw_free - vmm_reserve);
}
// Defined in other_models_tu.cpp (device queries stay out of the host-only CLI TU). Returns false when any
// actively capped card cannot fit the minimum KV budget above the engine reserve (or lacks free-VRAM telemetry).
// graph_min_uncommitted_kv_per_rank: per-rank exact uncommitted KV bytes (0 = static KV committed; empty/SIZE_MAX = fallback).
bool check_capped_vram_min_kv(const ModelConfig& cfg, const std::vector<int>& cards, bool q8_kv, bool fp4_kv,
                              const std::vector<size_t>& graph_min_uncommitted_kv_per_rank = {});
std::unique_ptr<ModelGraphBase> make_dense_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                             bool use_q8_kv, int num_slots);
// Wave-13B: one card per TP rank (TP = cards.size(); TP > 1 needs one slot and dims divisible by TP).
std::unique_ptr<ModelGraphBase> make_gemma4_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                              bool use_q8_kv, int num_slots);
// The non-Qwen4 graphs share the XeBit4 / BF16 decode launchers: TP > 1 flag, lifted WG cap when every selected card
// runs NEO >= 26.44 (xebit4_set_multi_gpu). Qwen4 configures its own in both loaders.
void engine_set_shared_multi_gpu(const std::vector<int>& cards);
// Defined in inkling2_tu.cpp. Preserve rank order and keep SYCL out of the host CLI.
std::vector<std::string> engine_card_bdfs(const std::vector<int>& cards) noexcept;
// set_xebit4_int8_prefill_enabled(xebit4_int8_prefill_for_mode(m)): process-wide (function-local static) switch.
void engine_apply_xebit4_int8_prefill(QualityMode m);

// ---- mla_moe_tu.cpp (Wave-16B) ------------------------------------------------------------------------------------
// DeepSeek-V2 / Coder-V2-Lite and GLM-4.7-Flash: absorbed-latent MLA (one [pos, kv_lora + rope] latent row per layer,
// FP16 when lossless, Q8_0 with use_q8_kv) and leading-dense + shared-expert MoE. TP = cards.size() in {1, 2, 4}
// (heads, routed experts, the dense FFN and the vocabulary split across ranks); one sequence slot.
std::unique_ptr<ModelGraphBase> make_mla_moe_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                               bool use_q8_kv, int num_slots);
// Wave-17H: DeepSeek-V4.1-Flash (deepseek41, 748B-A16B) on exactly six cards: EP=6 routed experts (64 per card for
// every block), contiguous block owners 0-7 / 8-13 / 14-19 / 20-27 / 28-31 / 32-39, embedding on rank 4, head on
// rank 5, Engram rows read from NVMe on the host. Lossless only (FP16 KV); one sequence slot. Also in mla_moe_tu.cpp.
std::unique_ptr<ModelGraphBase> make_deepseek41_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                  int ctx_limit, bool use_q8_kv, int num_slots);

// ---- inkling2_tu.cpp ----------------------------------------------------------------------------------------------
// The clean-room Inkling graphs behind the part of b70::UniversalEngine's interface the CLI paths use, so --serve,
// --prompt / --chat / --tokens and --wide-bench run the same code for every model:
//   - b70::Inkling2Graph: one sequence on 1 card or tensor-parallel over 2 / 4 cards, optional DFlash-2 drafter;
//   - b70::Inkling2WideGraph: 1..32 sequences on one card (--slots > 1, --wide, --wide-bench).
// Lossless by default: FP16 KV and the unchanged model's greedy output (DFlash-2 commits only the target's own
// choices; expert-sharded TP adds in the one-card order). The one lossy lever, partial TP sums (INK_TP_EXACT=0), runs
// only under an explicit non-lossless --mode and is then reported as that mode plus tp_sums=partial on the load
// banner, @@READY, the generation report and `O mode`.
class NativeInklingEngine {
public:
    ModelConfig cfg;
    std::vector<int> cards;
    std::vector<std::string> pci_bdfs;
    int max_ctx = 8192;
    int wide_slots = 1;
    bool q8_kv = false;
    int cur_pos = 0;
    QualityMode mode = QualityMode::Lossless;   // effective mode (lossless unless partial sums run)
    bool partial_sums = false;
    std::unique_ptr<ModelGraphBase> graph;

    // spec_k: the DFlash-2 draft ceiling (1..7) when draft_path is set. requested: --mode; a non-lossless mode is
    // used only to admit partial TP sums (and then reported), otherwise the engine runs and reports lossless.
    // vision_path: the image encoder (mmproj GGUF) on the first card. cache_load / cache_save: a prefix state file read
    // before the first prompt (served: held as the snapshot) / written after it. serve_mode: snapshots (INK_SNAP).
    NativeInklingEngine(const std::string& path, const std::vector<int>& card_list, int ctx_limit, int slots,
                        bool wide, const std::string& draft_path, int spec_k, QualityMode requested,
                        const std::string& vision_path = {}, const std::string& cache_load = {},
                        const std::string& cache_save = {}, bool serve_mode = false);
    ~NativeInklingEngine();
    NativeInklingEngine(const NativeInklingEngine&) = delete;
    NativeInklingEngine& operator=(const NativeInklingEngine&) = delete;

private:
    // Prefix-state files and snapshots (cache paths, the held --cache-load state, the INK_SNAP snapshot). Declared
    // after `graph` so it is destroyed before the graph, as the members it replaces were.
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    // The last prefill(): positions restored from a cache file or snapshot (restore_ms: that restore), positions the
    // model evaluated, and keep_ms: saving a cache file or keeping a snapshot. PREFILL / @@FED report them apart so a
    // restored prefix never counts as evaluated throughput.
    struct PrefillStats {
        size_t restored = 0, evaluated = 0;
        double restore_ms = 0.0, keep_ms = 0.0;
    };
    PrefillStats last_prefill;

    bool host_cache_active() const;
    const char* kv_name() const { return "f16"; }
    int mtp_draft_count() const;
    bool mtp_is_adaptive() const;
    const char* spec_kind() const;
    void set_spec_stats(bool on);
    // The serve loop's end of a G request: the request's DFlash-2 summary (set_spec_stats) while its counters remain.
    void finish_request();
    // No other quality levers: `O mode <m>` is accepted only for the mode this engine runs (lossless, or the mode that
    // admitted partial TP sums) on an empty sequence; every other mode is refused.
    bool set_runtime_option(const std::string& key, int val);
    std::string quality_desc(const char* sep) const {
        std::string d = std::string("mode=") + quality_mode_name(mode);
        if (partial_sums) d += std::string(sep) + "tp_sums=partial";
        return d;
    }
    std::string wire_desc(const char* sep) const {
        return cards.size() > 1 ? std::string(sep) + "wire=f32" : std::string();   // FP32 partial sums
    }

    void reset();
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits);
    // ---- Pictures and prefix state (one-sequence Inkling2Graph) ----
    bool is_picture(int32_t id) const;
    // Encode an 8-bit RGB picture file (w x h, rows top first) and register its rows (serve: I). Geometry, key range
    // and the file (regular, exactly w x h x 3 bytes, opened without blocking) are checked before anything is read or
    // encoded; std::invalid_argument for a bad request.
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply);
    // INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>: encode one picture, save its rows (F32), stop.
    int image_test(const std::string& spec);

    int32_t prefill(const std::vector<int32_t>& toks);
    // #819: pre-reset KP probe (INK_SAME_SLOT=1). True when live full-attention VMM KV planes were reused.
    bool try_prefill_keep_prefix(const std::vector<int32_t>& toks, int32_t& out_next_tok);
    int32_t feed(const std::vector<int32_t>& toks, size_t from);
    int32_t decode_step(int32_t tok) { return forward_chunk(&tok, 1, true); }
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr);
    // "" or why a wide step cannot run, checked before anything changes: sizes, slots in range and distinct, tokens in
    // the vocabulary, and (native wide graph) each position either the slot's next one or 0. Position 0 on a slot that
    // holds a sequence starts a new one there: universal_server's scheduler hands a finished request's slot to the
    // next request at position 0.
    std::string wide_request_error(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                                   const std::vector<int32_t>& pos_arr) const;
    void decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                     const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next);
    // Wave-16Y (#128 arm A): WN, decode_wide with a per-row logits mask (needs_logits 0|1, one per row). The same
    // checks and per-slot reuse resets as decode_wide, then Inkling2WideGraph::forward_wide_batch_masked: a tick whose
    // rows all have need 0 skips the vocabulary head and returns -1 for every row.
    void decode_wide_masked(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                            const std::vector<int32_t>& pos_arr, const std::vector<uint8_t>& needs_logits,
                            std::vector<int32_t>& out_next);
};

#if __has_include("sampler_params.hpp")
inline int NativeInklingEngine::mtp_draft_count() const { return graph->mtp_draft_count(); }
inline bool NativeInklingEngine::mtp_is_adaptive() const { return graph->mtp_is_adaptive(); }
inline const char* NativeInklingEngine::spec_kind() const { return graph->spec_kind(); }
inline void NativeInklingEngine::set_spec_stats(bool on) { graph->set_spec_stats(on); }
inline bool NativeInklingEngine::set_runtime_option(const std::string& key, int val) {
    if (key == "mode") return val == static_cast<int>(mode) && graph->current_pos() == 0 && cur_pos == 0;
    return graph->set_runtime_option(key, val);
}
inline void NativeInklingEngine::reset() {
    graph->reset();
    graph->sampling_history.clear();
    cur_pos = 0;
}
inline int32_t NativeInklingEngine::forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
    if (M > 0) graph->sampling_history_append(tokens, static_cast<size_t>(M));
    const int32_t tok = graph->forward_chunk(tokens, M, compute_logits);
    cur_pos = graph->current_pos();
    return tok;
}
inline void NativeInklingEngine::decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                     int* out_drafted, int* out_accepted,
                     const std::vector<int32_t>* stop_ids) {
    if (max_new > 0) graph->sampling_history_append(&cur_tok, 1);
    graph->decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
    // The final prediction is the next input. Only its accepted predecessors have been fed.
    if (out_tokens.size() > 1) graph->sampling_history_append(out_tokens.data(), out_tokens.size() - 1);
    cur_pos = graph->current_pos();
}
#endif

} // namespace b70
