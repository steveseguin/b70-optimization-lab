#pragma once
// Muse Glimmer 1.5 30B, native Q4_K target. The GGUF already folds the norm
// offsets and QK scale into its F32 weights. See the Dec 18 integration design.
#include "gguf.hpp"
#include "dense_tp_layout.hpp"
#include "tp_row_gather.hpp"
#include "dispatch_m.hpp"
#include "prompt_lookup.hpp"
#include "xe2_q4k_uniform.hpp"
#include "xe2_q4k_muse_bf16x2_dpas.hpp"
#include "xe2_q4k_muse_vnni_dpas.hpp"
#include "muse_glimmer_int8_fast.hpp"
#include "ram_integrity.hpp"
#include "xe2_host_cache.hpp"
#include "prefix_lcp_tracker.hpp"
#include "muse_glimmer_dflash.hpp"
#include "muse_glimmer_multislot.hpp"
#include "muse_glimmer_fp4_kv.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#if defined(_WIN32) && defined(B70_XE_LPG)
// Keep Windows dispatch separate from the B70 graph.
// Preserve byte offsets in this file. The G31 ESIMD bitcode embeds them even for Windows-only dispatch edits.
#include "../../windows/xe_lpg_muse.hpp"
#endif
#ifndef B70_SHARED_HOST_ONLY
#include "model_sampling.hpp"
#include "pinned_host_store.hpp"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include "device.hpp"
#include "xe2_ops.hpp"
#include "gemma4_ple_ops.hpp"
#include "muse_glimmer_fa2_128.hpp"
#include "muse_glimmer_fused.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#include "muse_glimmer_gqa16_policy.hpp"
#include "muse_glimmer_kq_int8.hpp"
#include "muse_glimmer_shadow_head.hpp"
#include "muse_glimmer_norm_fast.hpp"
#include "muse_glimmer_q8p_int8.hpp"
#include "muse_glimmer_sample.hpp"
#include "muse_glimmer_loader.hpp"
#include "muse_glimmer_iquant_fast.hpp"
#ifndef B70_XE_LPG
#include "muse_glimmer_k23_fast.hpp"
#include "muse_glimmer_iq_strip_q8p.hpp"
#include "muse_glimmer_iq_m16_int8.hpp"
#include "muse_glimmer_q4k_raw_fast.hpp"
#endif
#include "muse_glimmer_vision.hpp"
#endif
#include "gemma4_swa_kv_ring.hpp"
#include "gemma4_softcap_argmax.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::muse {

inline constexpr float kPostNormEps = 1e-8f;
// Rows of the prompt buffers, and of one prompt chunk where the int8 kernels run. Every other chunk has at most kPrefillBf16
// rows (prefill_rows()): the BF16 kernels take no more, and Lossless keeps the chunks, and with them the bits, it had.
inline constexpr int kPrefillBf16 = 256;
#ifndef B70_XE_LPG
inline constexpr int kPrefill = 512;
#else
inline constexpr int kPrefill = kPrefillBf16;   // no int8 kernels
#endif
static_assert(kPrefill <= df2::ring && kPrefill <= gemma4_ring::ring_max_m(df2::window));

// Muse Glimmer's DFlash-2 draft block is 16 rows (1 anchor + 15 drafts). A wide tree verifies up to 32.
// Keep dispatch_m.hpp's kVerifyChunkMax=8 untouched for TU isolation.
inline int muse_verify_chunk_width() noexcept {
    const int base = b70::verify_chunk_width();
    if (base < kVerifyChunkMax) return base;
    static const int width = [] {
        const char* s = std::getenv("B70_VERIFY_CHUNK");
        if (!s || !*s) return df2::kVerifyTreeMaxRows;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end || errno == ERANGE) return df2::kVerifyTreeMaxRows;
        return (v < 1) ? 1 : ((v > df2::kVerifyTreeMaxRows) ? df2::kVerifyTreeMaxRows : int(v));
    }();
    return width;
}

// vmax: 16 rows, and kVerifyTreeMaxRows where a wide tree may come through (B70_MUSE_WIDE_TREE).
inline int muse_verify_chunk_cap(int chunk, int vmax = df2::max_rows) noexcept {
    if (!verify_mode_on()) return chunk;
    const int w = muse_verify_chunk_width();
    const int cap = (w < vmax) ? w : vmax;
    return (chunk < cap) ? chunk : cap;
}

// Wave-2AI Track A: pure host predicates for the Balanced K=15 (M=16 verify) draft-depth override.
// bal_m16_q4k stays separate from has_kq_or_q8p_target_ so uniform Q4_K never leaks into
// ll_adapt_env_ or wide_q8_kv eligibility.
// verify_chunk_width >= 16 matches the width predicate of use_dpas_verify(16): muse_verify_chunk_cap(16, vmax) == 16
// requires muse_verify_chunk_width() >= 16 (and vmax >= 16), so M=16 verify is not split into narrow chunks.
inline bool bal_m16_q4k_eligible(bool uniform_q4k, size_t vnni_matrices, bool int8_on, int int8_min_m,
                                 int verify_chunk_width) noexcept {
    return uniform_q4k && vnni_matrices > 0 && int8_on && int8_min_m <= 16 && verify_chunk_width >= 16;
}

// Bypass proposal ceiling: explicit DDTree node ceilings exclude the anchor already, so cap at ddtree_nodes_cfg
// (never ddtree_nodes_cfg - 1, and =1 caps to 1 rather than bypassing).
inline int bypass_proposal_cap(int cap, bool ddtree_active, bool ddtree_nodes_explicit, int ddtree_nodes_cfg) noexcept {
    return (ddtree_active && ddtree_nodes_explicit && ddtree_nodes_cfg >= 1) ? std::min(cap, ddtree_nodes_cfg) : cap;
}

// Single graph-side WindowBypass proposal bound helper (#695): combines B70_MUSE_PL_BYPASS rollback,
// assistant presence, depth / remaining output / remaining context capacities, explicit DDTree node ceiling,
// and df2::proposals upper bound so CPU tests and decode_step_mtp() share the exact same bound calculation.
inline int bypass_proposal_bound(bool pl_bypass_env, bool has_assistant, int depth, int max_new, int ctx, int pos,
                                 bool ddtree_active, bool ddtree_nodes_explicit, int ddtree_nodes_cfg) noexcept {
    if (!pl_bypass_env || !has_assistant) return 0;
    const int cap = std::min({depth, max_new - 1, ctx - pos - 1});
    if (cap <= 0) return 0;
    return std::min(bypass_proposal_cap(cap, ddtree_active, ddtree_nodes_explicit, ddtree_nodes_cfg),
                    df2::proposals);
}

// Wave-2AJ Track A: Q8 K/V s8 DPAS eligibility. A Q4_K target opts in via B70_MUSE_Q8_KV_S8_Q4K;
// B70_MUSE_Q8_KV_S8_DPAS=0 still disables it everywhere. Callers only invoke this on Q8_0 K/V paths.
inline bool q8_kv_s8_eligible(bool dpas_env, bool target_all_q4k, bool allow_q4k) noexcept {
    return dpas_env && (!target_all_q4k || allow_q4k);
}

// Wave-2AK: I-quant band-permuted weights (muse_glimmer_iquant_fast.hpp). Pure host predicates so CPU tests
// exercise the exact graph policy. allow_vnni is false for token_embd; loader_active gates CPU-side permute upload.
inline bool iq_permute_eligible(bool allow_vnni, bool iq_fast_on, bool vnni_packed, bool kq_xmx,
                                bool valid_shape, bool head_split_ok, bool loader_active) noexcept {
    return allow_vnni && iq_fast_on && !vnni_packed && !kq_xmx && valid_shape && head_split_ok && loader_active;
}
// Lossless never rounds activations to FP16, and B70_MUSE_XMX=0 acts as a global projection DPAS rollback (#706):
// DPAS is Balanced/Speed + XMX only; exact permuted FP32 fallback remains usable without reading permuted weights as raw.
inline bool iq_use_dpas(bool is_lossless, bool iq_dpas_on, bool quality_xmx = true) noexcept {
    return !is_lossless && iq_dpas_on && quality_xmx;
}
// launch_gemm cannot read permuted tiles: hook the DFlash-2 head projection whenever the head is not split.
inline bool assistant_head_hook_needed(bool kq_xmx, bool iq_permuted, bool split,
                                       bool k23_permuted = false, bool q4k_raw_permuted = false) noexcept {
    return (kq_xmx || iq_permuted || k23_permuted || q4k_raw_permuted) && !split;
}
// Wave-2AM: Q4_K raw-fallback band-permuted weights (muse_glimmer_q4k_raw_fast.hpp, 0 B LUT VRAM, opt-in default off).
// Pure host predicates mirroring k23_*. already_packed covers vnni_packed || kq_xmx || iq_permuted || k23_permuted
// (and the caller folds target_q4k_pack() != nullptr into the veto so const_sm / uniform VNNI Q4_K is never touched).
inline bool q4k_raw_permute_eligible(bool q4k_raw_fast_on, bool is_xe_lpg, bool supported_shape,
                                     bool already_packed, bool has_row_alias_or_embed_skip) noexcept {
    return q4k_raw_fast_on && !is_xe_lpg && supported_shape && !already_packed && !has_row_alias_or_embed_skip;
}
// Lossless never uses activation-rounding DPAS on permuted q4k_raw tiles, and B70_MUSE_XMX=0 disables DPAS (#706).
inline bool q4k_raw_use_dpas(bool q4k_raw_dpas_on, bool is_lossless, bool quality_xmx = true) noexcept {
    return q4k_raw_dpas_on && !is_lossless && quality_xmx;
}
// Wave-2AL: Q3_K / Q2_K band-permuted weights (muse_glimmer_k23_fast.hpp, 0 B LUT VRAM). Pure host predicates.
// already_packed covers vnni_packed || kq_xmx || iq_permuted; has_row_alias_or_embed_skip covers token_embd
// (allow_vnni=false), unaligned output row shards (!head_split_ok) and inactive fast loader.
inline bool k23_permute_eligible(bool k23_fast_on, bool is_xe_lpg, bool supported_shape,
                                 bool already_packed, bool has_row_alias_or_embed_skip) noexcept {
    return k23_fast_on && !is_xe_lpg && supported_shape && !already_packed && !has_row_alias_or_embed_skip;
}
// Lossless never uses activation-rounding DPAS on permuted K23 tiles, and B70_MUSE_XMX=0 disables DPAS (#706).
inline bool k23_use_dpas(bool k23_dpas_on, bool is_lossless, bool quality_xmx = true) noexcept {
    return k23_dpas_on && !is_lossless && quality_xmx;
}

// Effective permuted projection dispatch path across M (#706): M==1 always runs exact FP32, and M>=2 uses
// fast DPAS only in Balanced/Speed with both quality_.xmx and the per-format DPAS flag enabled.
enum class PermutedProjPath : uint8_t { ExactFp32 = 0, FastDpas = 1 };

inline constexpr PermutedProjPath select_iq_proj_path(QualityMode mode, bool quality_xmx, bool iq_dpas_on, int M) noexcept {
    return (M >= 2 && mode != QualityMode::Lossless && iq_dpas_on && quality_xmx)
        ? PermutedProjPath::FastDpas : PermutedProjPath::ExactFp32;
}
inline constexpr PermutedProjPath select_k23_proj_path(QualityMode mode, bool quality_xmx, bool k23_dpas_on, int M) noexcept {
    return (M >= 2 && mode != QualityMode::Lossless && k23_dpas_on && quality_xmx)
        ? PermutedProjPath::FastDpas : PermutedProjPath::ExactFp32;
}
inline constexpr PermutedProjPath select_q4k_raw_proj_path(QualityMode mode, bool quality_xmx, bool q4k_raw_dpas_on, int M) noexcept {
    return (M >= 2 && mode != QualityMode::Lossless && q4k_raw_dpas_on && quality_xmx)
        ? PermutedProjPath::FastDpas : PermutedProjPath::ExactFp32;
}

inline bool bal_m16_reapply_needed(bool packed_m16, bool old_packed_m16,
                                   bool q4k_m16, bool old_q4k_m16) noexcept {
    return packed_m16 != old_packed_m16 || q4k_m16 != old_q4k_m16;
}

inline bool bal_m16_override_eligible(bool bal_m16_env, bool has_kq_or_q8p_target, bool bal_m16_q4k,
                                      QualityMode mode, bool quality_xmx, bool int8_path_on,
                                      int spec_k, bool spec_explicit,
                                      const char* adapt_env, const char* bal_spec_env) noexcept {
    const bool custom_env = (adapt_env && *adapt_env) || (bal_spec_env && *bal_spec_env);
    return bal_m16_env && (has_kq_or_q8p_target || bal_m16_q4k) &&
           mode == QualityMode::Balanced && quality_xmx && int8_path_on &&
           spec_k != 0 && !spec_explicit && !custom_env;
}

// Pure host helper for Wave-2AE StepKCalib initial gear selection (#694): choose the greatest allowed
// discrete gear in {15, 7, 3} within [lo, hi] that does not exceed desired_start (fallback: lo).
inline constexpr int stepk_initial_gear(int lo, int hi, int desired_start) noexcept {
    for (int g : {15, 7, 3})
        if (g >= lo && g <= hi && g <= desired_start) return g;
    return lo;
}

struct GraphSpecPolicyResult {
    df2::SpecPolicy policy{};
    bool stepk_policy = false;
    bool bal_m16 = false;
};

// Pure host shared graph-side spec policy resolver (#694): mirrors apply_spec_policy() end-to-end so
// production and CPU tests exercise identical Bal-M16, StepKCalib initial-gear, and LL-adapt selection.
inline GraphSpecPolicyResult resolve_graph_spec_policy(
    QualityMode mode, int spec_k, bool spec_explicit,
    const char* adapt_env, const char* bal_spec_env, const char* speed_spec_env, const char* ddtree_env,
    bool bf16x2_dpas, bool xmx,
    bool bal_m16_env, bool has_kq_or_q8p_target, bool bal_m16_q4k, bool int8_path_on,
    bool stepk_calib_env, bool ll_adapt_env,
    bool ddtree_nodes_explicit, int ddtree_nodes_override,
    bool is_xe_lpg = false) {
    const char* adapt = adapt_env ? adapt_env : "";
    const char* bal_spec = bal_spec_env ? bal_spec_env : "";
    const char* speed_spec = speed_spec_env ? speed_spec_env : "";
    const char* ddtree = ddtree_env ? ddtree_env : "";
    GraphSpecPolicyResult res{};
    res.policy = df2::resolve_spec_policy(
        int(mode), spec_k != 0, spec_explicit, spec_k, adapt, bal_spec, bf16x2_dpas, xmx, speed_spec);
    if (is_xe_lpg) return res;

    res.bal_m16 = bal_m16_override_eligible(
        bal_m16_env, has_kq_or_q8p_target, bal_m16_q4k, mode, xmx, int8_path_on,
        spec_k, spec_explicit, adapt, bal_spec);
    if (res.bal_m16) res.policy = {15, 15, 15, false};

    const bool lossless = mode == QualityMode::Lossless;
    const bool stepk_mode_ok = lossless ? (ll_adapt_env && has_kq_or_q8p_target)
                                        : (bf16x2_dpas && xmx);
    const bool ddtree_auto = (!*ddtree || std::strcmp(ddtree, "auto") == 0);
    const bool ddtree_on = df2::ddtree_enabled(int(mode), ddtree) ||
                           (ll_adapt_env && has_kq_or_q8p_target && lossless && spec_k != 0 &&
                            !spec_explicit && !*adapt && ddtree_auto);
    res.stepk_policy = stepk_calib_env && spec_k != 0 && !spec_explicit && !*adapt && !*bal_spec &&
                       !*speed_spec && stepk_mode_ok;
    if (res.stepk_policy) {
        // A depth beyond B70_MUSE_DDTREE_NODES would never be drafted in full, and so never be measured.
        int hi = lossless ? 7 : df2::proposals;
        if (ddtree_nodes_explicit && ddtree_on)
            hi = std::min(hi, ddtree_nodes_override);
        if (hi < 3) {
            res.stepk_policy = false;
        } else {
            const int lo = 3;
            const int desired_start = lossless ? lo : hi;
            const int start = stepk_initial_gear(lo, hi, desired_start);
            res.policy = {start, lo, hi, lo < hi};   // Lossless starts where B70_MUSE_LL_ADAPT does
        }
    }
    if (ll_adapt_env && has_kq_or_q8p_target && lossless && spec_k != 0 &&
        !spec_explicit && !*adapt && !res.stepk_policy) {
        res.policy = {3, 3, 7, true};
    }
    return res;
}

struct Quality {
    const bool q8_kv;
    QualityMode mode;
    const bool xmx = env_flag("B70_MUSE_XMX", true);
#ifndef B70_XE_LPG
    const bool bf16x2_dpas = env_flag("B70_MUSE_BF16X2_DPAS", true);
#else
    const bool bf16x2_dpas = false;
#endif

    explicit Quality(bool q8 = false) : q8_kv(q8), mode(q8 ? QualityMode::Balanced : QualityMode::Lossless) {}
    bool set(int value) {
        if (value < int(QualityMode::Lossless) || value > int(QualityMode::Speed) ||
            (q8_kv && value == int(QualityMode::Lossless))) return false;
        mode = static_cast<QualityMode>(value);
        return true;
    }
    bool use_dpas_verify(int M, bool uniform, int vmax = df2::max_rows) const {
        // Lossless keeps the serial arithmetic at every verification width.
        return mode != QualityMode::Lossless && xmx && uniform && verify_mode_on() &&
               M >= 1 && M <= vmax && muse_verify_chunk_cap(M, vmax) == M;
    }
};

struct Layout {
    DenseTpLayout heads;
    int ff_start, ff_local;
};

// Preserve 256-column FF groups. At TP4 the 78 groups split 20/20/19/19,
// and each KV head is read by two ranks. Every projection uses the full K.
inline Layout layout(const ModelConfig& cfg, int tp, int rank) {
    const auto heads = compute_tp_layout(cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, tp);
    if (!heads || (tp != 1 && tp != 2 && tp != 4) || rank < 0 || rank >= tp ||
        cfg.n_ff < 256 * tp || cfg.n_ff % 256)
        throw std::invalid_argument("Muse: invalid TP layout");
    const int blocks = cfg.n_ff / 256;
    const int base = blocks / tp, extra = blocks % tp;
    return {*heads, 256 * (rank * base + std::min(rank, extra)), 256 * (base + (rank < extra))};
}

struct LayerPlan {
    int window, kv_rows;
    bool uses_rope() const { return window != 0; }
};

inline LayerPlan layer_plan(const ModelConfig& cfg, int layer, int ctx) {
    if (cfg.layer_is_swa.at(layer)) return {cfg.swa_window, gemma4_ring::ring_rows(cfg.swa_window)};
    return {0, ctx};  // Full attention, NoPE.
}

inline void validate_config(const ModelConfig& c) {
    if (c.arch != "muse-glimmer" || c.n_layers != 52 || c.n_embd != 6656 || c.n_ff != 19968 ||
        c.n_heads != 32 || c.n_kv_heads != 2 || c.head_dim != 128 || c.head_dim_swa != 128 ||
        c.rope_dim != 128 || c.rope_dim_swa != 128 || c.rope_neox || c.vocab_size != 202048 ||
        c.max_ctx_train <= 0 || c.max_ctx_train > 1048576 || c.swa_window != 2048 ||
        c.layer_is_swa.size() != 52 || std::count(c.layer_is_swa.begin(), c.layer_is_swa.end(), true) != 39 ||
        !std::all_of(c.layer_kv_heads.begin(), c.layer_kv_heads.end(), [](int n) { return n == 2; }) ||
        c.rms_eps != 1e-5f || c.rope_theta_swa != 500000.0f || c.final_logit_softcap != 20.0f ||
        !std::isfinite(c.logit_scale) || c.logit_scale <= 0.0f)
        throw std::invalid_argument("Muse: expected Muse Glimmer 1.5 30B text geometry and attention metadata");
}

// Validate every tensor before creating the device context. No dereference
// of the mapped weight data here, so host-only tests exercise the same gate.
// Wave-2AG: the GGUF types that launch_gemm runs, so never a runtime layout (1008 and up).
inline constexpr bool muse_matrix_type_ok(uint32_t t) noexcept {
    switch (t) {
        case GGML_Q4_0: case GGML_Q5_0: case GGML_Q8_0:
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
        case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4: case GGML_F16: case GGML_BF16: case GGML_F32:
            return true;
        case GGML_IQ1_S: case GGML_IQ1_M: case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S:
        case GGML_IQ3_XXS: case GGML_IQ3_S: case GGML_Q2_0:
#ifndef B70_XE_LPG
            return true;
#elif defined(_WIN32)
            return xe_lpg_muse::raw_iquant(t);
#endif
        default: return false;
    }
}
// token_embd is only ever read by launch_embed_lookup.
inline constexpr bool muse_embed_type_ok(uint32_t t) noexcept { return is_embed_lookup_supported(t); }

// The packer that gives the tiles of these Q4_K rows, or null: they stay raw. const_sm (B70_MUSE_TARGET_CONST_SM, default true)
// also takes blocks with one scale and one minimum code other than scale code 1. Their d*s and -(dmin*m) products are exact in
// FP32. On M<=32 Lossless chunks the packed tiles run exact 24-bit FP32 SIMT, matching pure FP32 ref (B70_XMX_PREFILL=0) and
// avoiding raw launch_gemm's 2-plane BF16 XMX rounding; M>32 runs 2-plane BF16 XMX. B70_MUSE_TARGET_CONST_SM=0 keeps raw rows.
using Q4kPack = bool (*)(const uint8_t*, int, int, uint8_t*);
inline Q4kPack target_q4k_pack(const uint8_t* raw, int n, int k, bool const_sm) {
    if (q4k_muse_vnni::uniform_rows(raw, n, k)) return q4k_muse_vnni::pack_uniform_q4k_rows_to_vnni;
    if (const_sm && df2::uniform_const_sm_rows(raw, n, k)) return df2::pack_const_sm_q4k_rows_to_vnni;
    return nullptr;
}

inline size_t validate_weights(const GGUFFile& file) {
    const auto& c = file.cfg;
    validate_config(c);
    const auto pattern = file.meta_ia.find("muse-glimmer.attention.sliding_window_pattern");
    const auto width = file.meta_i.find("muse-glimmer.attention.value_length");
    if (!file.meta_f.count("muse-glimmer.logit_scale") || pattern == file.meta_ia.end() ||
        pattern->second.size() != size_t(c.n_layers) || width == file.meta_i.end() || width->second != c.head_dim)
        throw std::invalid_argument("Muse: invalid logit scale, window pattern or value width");
    size_t bytes = 0;
    auto check = [&](const std::string& name, int k, int n = 0) {
        const auto& t = file.require(name + ".weight");
        const bool type_ok = !n ? t.type == GGML_F32 : name == "token_embd" ? muse_embed_type_ok(t.type) : muse_matrix_type_ok(t.type);
        const bool dims_ok = t.n_dims >= (n ? 2u : 1u) && t.n_dims <= 4u &&
                             t.ne[0] == uint64_t(k) &&
                             (n ? t.ne[1] == uint64_t(n) : t.ne[1] == 1) &&
                             t.ne[2] == 1 && t.ne[3] == 1;
        if (!type_ok || !dims_ok || t.ne[0] % ggml_block_elems(t.type))   // type_ok first: ggml_block_elems() throws on others
            throw std::invalid_argument("Muse: unexpected type or shape for " + t.name +
                                        (type_ok ? "" : std::string(" (unsupported type ") + ggml_type_name(t.type) +
                                                            "=" + std::to_string(t.type) + ")"));
        const size_t expect = n ? ggml_row_bytes(t.type, k) * size_t(n) : size_t(k) * sizeof(float);
        if (t.nbytes != expect)
            throw std::invalid_argument("Muse: unexpected size for " + t.name);
        bytes += t.nbytes;
    };
    const int E = c.n_embd, Q = c.n_heads * c.head_dim, KV = c.n_kv_heads * c.head_dim;
    check("token_embd", E, c.vocab_size);
    check("output_norm", E);
    check("output", E, c.vocab_size);
    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* norm : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            check(p + norm, E);
        check(p + "attn_q_norm", c.head_dim);
        check(p + "attn_k_norm", c.head_dim);
        check(p + "attn_q", E, Q);
        check(p + "attn_gate", E, Q);
        check(p + "attn_k", E, KV);
        check(p + "attn_v", E, KV);
        check(p + "attn_output", Q, E);
        check(p + "ffn_gate", E, c.n_ff);
        check(p + "ffn_up", E, c.n_ff);
        check(p + "ffn_down", c.n_ff, E);
    }
    return bytes;
}

// The input embedding stays raw. Rank zero owns the full head. Extra
// head slices and assistant allocations are accounted for in preflight.
inline size_t projection_bytes(int k, int n, bool vnni, uint32_t wtype = GGML_Q4_K) {
    return vnni && wtype == GGML_Q4_K && n % 16 == 0 && k % 256 == 0 ? q4k_muse_vnni::packed_bytes(n, k)
                                                                      : ggml_row_bytes(wtype, k) * size_t(n);
}

// host_embed: token_embd stays in host memory (B70_MUSE_HOST_EMBED) and takes no room on the card, see host_embed_bytes().
inline size_t shard_bytes(const ModelConfig& c, const Layout& shard, int tp, int rank, bool vnni = false, bool host_embed = false) {
    const auto& h = shard.heads;
    const int E = c.n_embd;
    auto matrix = [vnni](int k, int n) { return projection_bytes(k, n, vnni, GGML_Q4_K); };
    const size_t tables = (host_embed ? 0 : projection_bytes(E, c.vocab_size, false, GGML_Q4_K)) +
                          (rank == 0 ? matrix(E, c.vocab_size) + E * sizeof(float) : 0);
    const size_t block = (4 * E + 2 * c.head_dim) * sizeof(float) +
        2 * matrix(E, h.q_dim_loc) + 2 * matrix(E, h.kv_dim_loc) + matrix(h.q_dim_full, E / tp) +
        2 * matrix(E, shard.ff_local) + matrix(c.n_ff, E / tp);
    return tables + c.n_layers * block;
}

inline size_t shard_bytes(const GGUFFile& file, const Layout& shard, int tp, int rank, bool vnni = false, bool host_embed = false) {
    const auto& c = file.cfg;
    const auto& h = shard.heads;
    const int E = c.n_embd;
    auto mtype = [&](const std::string& name) { return file.require(name + ".weight").type; };
    auto matrix = [&](const std::string& name, int k, int n, bool allow_vnni = true) {
        return projection_bytes(k, n, allow_vnni && vnni, mtype(name));
    };
    size_t total = (host_embed ? 0 : matrix("token_embd", E, c.vocab_size, false)) +
                   (rank == 0 ? matrix("output", E, c.vocab_size) + size_t(E) * sizeof(float) : 0);
    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        total += size_t(4 * E + 2 * c.head_dim) * sizeof(float);
        total += matrix(p + "attn_q", E, h.q_dim_loc);
        total += matrix(p + "attn_gate", E, h.q_dim_loc);
        total += matrix(p + "attn_k", E, h.kv_dim_loc);
        total += matrix(p + "attn_v", E, h.kv_dim_loc);
        total += matrix(p + "attn_output", h.q_dim_full, E / tp);
        total += matrix(p + "ffn_gate", E, shard.ff_local);
        total += matrix(p + "ffn_up", E, shard.ff_local);
        total += matrix(p + "ffn_down", c.n_ff, E / tp);
    }
    return total;
}

// B70_MUSE_HOST_EMBED: whether token_embd can stay in host memory. One card, and whole rows of a type that
// launch_embed_lookup reads. Only then may the ggml_ helpers be asked: they throw on others.
inline bool host_embed_ok(bool wanted, int tp, uint32_t type, int embd, size_t row_bytes) noexcept {
    return wanted && tp == 1 && embd > 0 && is_embed_lookup_supported(type) && size_t(embd) % ggml_block_elems(type) == 0 &&
           row_bytes == ggml_row_bytes(type, uint64_t(embd));
}
// What it takes on the card instead: the rows of one chunk and their numbers.
inline constexpr size_t host_embed_bytes(size_t row_bytes) noexcept { return size_t(kPrefill) * (row_bytes + sizeof(int32_t)); }
// The rows of these tokens, one after the other. A token outside the table gives zero bytes, which
// some types read as -0.0f (Q4_0, Q6_K): lookup_host_embed() clears the floats of such a row.
inline void gather_embed_rows(const uint8_t* table, size_t row_bytes, int vocab, const int32_t* ids, int rows, uint8_t* out) noexcept {
    for (int i = 0; i < rows; ++i) {
        uint8_t* const to = out + size_t(i) * row_bytes;
        if (ids[i] >= 0 && ids[i] < vocab) std::memcpy(to, table + size_t(ids[i]) * row_bytes, row_bytes);
        else std::memset(to, 0, row_bytes);
    }
}

// B70_MUSE_HYBRID_KV: with --kv q8_0, the layers with a sliding window keep FP16 K/V and only the global ones take Q8_0. FP16 K/V
// stays FP16 throughout, so the switch changes nothing in Lossless, which has no Q8_0.
inline constexpr bool hybrid_kv_enabled(bool q8_kv, bool wanted) noexcept { return q8_kv && wanted; }
inline constexpr bool is_q8_kv_layer(bool q8_kv, bool hybrid_kv, int window) noexcept {
    return q8_kv && (!hybrid_kv || window == 0);
}
// K and V of so many values each.
inline size_t kv_pair_bytes(size_t elems, bool q8) {
    const size_t per_side = q8 ? elems + (elems / 32) * sizeof(uint16_t) : elems * sizeof(uint16_t);
    const size_t max_side = std::numeric_limits<size_t>::max() / 2;
    if ((q8 ? per_side < elems : elems > max_side / sizeof(uint16_t)) || per_side > max_side)
        throw std::overflow_error("Muse: KV byte size overflow");
    return 2 * per_side;
}
// The same for a layer. global_fp4: Wave 2AO, the scale format of the global layers when they have FP4 K/V (B70_MUSE_GLOBAL_KV_FP4).
inline size_t layer_kv_pair_bytes(size_t elems, bool q8, bool hybrid, const fp4kv::GlobalFp4& global_fp4, int window) {
    const fp4kv::KvFmt fmt = fp4kv::layer_kv_fmt(q8, hybrid, global_fp4.has_value(), window);
    return fmt == fp4kv::KvFmt::Fp4 ? fp4kv::fp4_pair_bytes(elems, *global_fp4) : kv_pair_bytes(elems, fmt == fp4kv::KvFmt::Q8);
}
inline size_t kv_bytes(const ModelConfig& cfg, const Layout& shard, int ctx, bool q8 = false, bool hybrid = false,
                       const fp4kv::GlobalFp4& global_fp4 = {}) {
    size_t total = 0;
    const size_t kv_dim = size_t(shard.heads.kv_dim_loc);
    for (int l = 0; l < cfg.n_layers; ++l) {
        const LayerPlan plan = layer_plan(cfg, l, ctx);
        const size_t rows = size_t(plan.kv_rows);
        if (kv_dim && rows > std::numeric_limits<size_t>::max() / kv_dim)
            throw std::overflow_error("Muse: KV element count overflow");
        const size_t add = layer_kv_pair_bytes(rows * kv_dim, q8, hybrid, global_fp4, plan.window);
        if (add > std::numeric_limits<size_t>::max() - total)
            throw std::overflow_error("Muse: KV total byte overflow");
        total += add;
    }
    return total;
}
// The same for `slots` sequences of ctx tokens each. One slot has the buffers it always had, without the padding of a slice.
inline SlotKvLayout slot_kv_layout(const LayerPlan& plan, int slots, int kv_dim, bool q8_layer) noexcept {
    return {slots, plan.kv_rows, kv_dim, q8_layer};
}
inline size_t slots_kv_bytes(const ModelConfig& cfg, const Layout& shard, int ctx, int slots, bool q8 = false, bool hybrid = false,
                             const fp4kv::GlobalFp4& global_fp4 = {}) {
    if (slots == 1) return kv_bytes(cfg, shard, ctx, q8, hybrid, global_fp4);
    size_t total = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const LayerPlan plan = layer_plan(cfg, l, ctx);
        const fp4kv::KvFmt fmt = fp4kv::layer_kv_fmt(q8, hybrid, global_fp4.has_value(), plan.window);
        const size_t add = fmt == fp4kv::KvFmt::Fp4
            ? fp4kv::Fp4SlotLayout{slots, plan.kv_rows, shard.heads.kv_dim_loc, *global_fp4}.total_bytes()
            : slot_kv_layout(plan, slots, shard.heads.kv_dim_loc, fmt == fp4kv::KvFmt::Q8).total_bytes();
        if (add > std::numeric_limits<size_t>::max() - total) throw std::overflow_error("Muse: KV total byte overflow");
        total += add;
    }
    return total;
}

namespace hc_plan {
inline size_t rank_snapshot_bytes(const ModelConfig& cfg, const Layout& shard, int pos,
                                  bool q8_kv, bool include_df2 = false, int df2_rows = 0, bool hybrid = false,
                                  const fp4kv::GlobalFp4& global_fp4 = {}) {
    if (pos < 0) throw std::invalid_argument("Muse HC: negative snapshot position");
    const size_t kv_dim = size_t(shard.heads.kv_dim_loc);
    size_t total = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const bool swa = cfg.layer_is_swa.at(l);
        const size_t rows = size_t(swa ? std::min(pos, cfg.swa_window) : pos);
        if (kv_dim && rows > std::numeric_limits<size_t>::max() / kv_dim)
            throw std::overflow_error("Muse HC: KV element count overflow");
        const size_t add = layer_kv_pair_bytes(rows * kv_dim, q8_kv, hybrid, global_fp4, swa ? cfg.swa_window : 0);
        if (add > std::numeric_limits<size_t>::max() - total)
            throw std::overflow_error("Muse HC: snapshot byte overflow");
        total += add;
    }
    if (include_df2) total += df2_snapshot_bytes(df2_rows);
    return total;
}
// HostCacheKey::decode_wire_req. Bit 0: Megatron wire, bit 1: hybrid K/V, whose snapshots differ from those of all-Q8_0 K/V.
// Bits [2..31]: Muse vision_epoch (0 = text-only; 1..0x3fffffff = image-bearing for one projector generation).
inline constexpr uint32_t kVisionEpochMax = 0x3fffffffu;
inline constexpr uint32_t kVisionEpochShift = 2;

inline constexpr uint32_t next_vision_epoch(uint32_t epoch) noexcept {
    return (epoch == 0u || epoch >= kVisionEpochMax) ? 1u : epoch + 1u;
}
inline constexpr int32_t with_vision_epoch(int32_t base_wire, uint32_t vision_epoch) noexcept {
    return static_cast<int32_t>((static_cast<uint32_t>(base_wire) & 3u) |
                                ((vision_epoch & kVisionEpochMax) << kVisionEpochShift));
}
inline constexpr uint32_t vision_epoch_from_wire(int32_t wire) noexcept {
    return (static_cast<uint32_t>(wire) >> kVisionEpochShift) & kVisionEpochMax;
}
inline constexpr int32_t key_bits(bool megatron, bool hybrid_kv, uint32_t vision_epoch = 0) noexcept {
    const uint32_t low = (megatron ? 1u : 0u) | (hybrid_kv ? 2u : 0u);
    return with_vision_epoch(static_cast<int32_t>(low), vision_epoch);
}

// Picture token range guard independent of picture-cache residency: evicted picture IDs stay sanitized.
inline constexpr int32_t kPictureTokenId0 = 1 << 29;
inline constexpr bool is_picture_token_range(int32_t t) noexcept {
    return t >= kPictureTokenId0 && t < (1 << 30);
}
inline constexpr int32_t sanitize_lookup_token(int32_t t) noexcept {
    return (t >= kPictureTokenId0 && t < (1 << 30)) ? -1 : t;
}
inline size_t first_picture_token(const int32_t* tokens, size_t n) noexcept {
    if (!tokens) return n;
    for (size_t i = 0; i < n; ++i)
        if (is_picture_token_range(tokens[i])) return i;
    return n;
}
inline size_t first_picture_token(const std::vector<int32_t>& tokens) noexcept {
    return first_picture_token(tokens.data(), tokens.size());
}

struct HcTextFallbackPlan {
    bool use_text = false;
    size_t text_n = 0;
    bool allow_exact_without_next = false;
};
inline bool hc_image_hit_usable(size_t best_len, size_t first_img) noexcept {
    return best_len > first_img;
}
inline HcTextFallbackPlan plan_hc_text_fallback(size_t lookup_n, size_t first_img, size_t prompt_n,
                                               bool sampling, bool have_image_hit) noexcept {
    if (have_image_hit) return {};
    const size_t text_n = (first_img < lookup_n) ? first_img : lookup_n;
    return {text_n > 0, text_n, sampling || text_n < prompt_n};
}

// Pinned HC DMA staging plans: bulk global planes get one contiguous slice per chunk slot; SWA planes
// pack many slices per chunk so all tiny copies share one DMA completion wait. Pure host data structures.
inline constexpr size_t kHcStageBytes = size_t(32) << 20;

struct HcStageSlice {
    size_t piece = 0;
    size_t piece_off = 0;
    size_t host_off = 0;
    size_t stage_off = 0;
    size_t bytes = 0;
};
struct HcStageChunk {
    size_t first_slice = 0;
    size_t slice_count = 0;
    size_t bytes = 0;
};
struct HcStagePlan {
    size_t capacity = kHcStageBytes;
    std::vector<HcStageChunk> chunks;
    std::vector<HcStageSlice> slices;
};

template <class Span>
inline HcStagePlan make_bulk_stage_plan(const std::vector<Span>& spans, size_t capacity = kHcStageBytes) {
    if (capacity == 0) throw std::invalid_argument("Muse HC: zero staging capacity");
    HcStagePlan plan;
    plan.capacity = capacity;
    plan.chunks.reserve(spans.size());
    plan.slices.reserve(spans.size());
    for (size_t pi = 0; pi < spans.size(); ++pi) {
        const size_t h0 = spans[pi].host_off, total = spans[pi].bytes;
        if (total > std::numeric_limits<size_t>::max() - h0)
            throw std::overflow_error("Muse HC: bulk span host range overflow");
        for (size_t off = 0; off < total;) {
            const size_t n = std::min(capacity, total - off);
            const size_t first = plan.slices.size();
            plan.slices.push_back(HcStageSlice{pi, off, h0 + off, 0, n});
            plan.chunks.push_back(HcStageChunk{first, 1, n});
            off += n;
        }
    }
    return plan;
}

template <class Span>
inline HcStagePlan make_packed_stage_plan(const std::vector<Span>& spans, size_t capacity = kHcStageBytes) {
    if (capacity == 0) throw std::invalid_argument("Muse HC: zero staging capacity");
    HcStagePlan plan;
    plan.capacity = capacity;
    plan.slices.reserve(spans.size());
    size_t cur_first = 0, cur_slices = 0, cur_used = 0;
    auto flush = [&]() {
        if (cur_slices != 0) {
            plan.chunks.push_back(HcStageChunk{cur_first, cur_slices, cur_used});
            cur_first = plan.slices.size();
            cur_slices = 0;
            cur_used = 0;
        }
    };
    for (size_t pi = 0; pi < spans.size(); ++pi) {
        const size_t h0 = spans[pi].host_off, total = spans[pi].bytes;
        if (total > std::numeric_limits<size_t>::max() - h0)
            throw std::overflow_error("Muse HC: packed span host range overflow");
        for (size_t poff = 0; poff < total;) {
            if (cur_used == capacity) flush();
            const size_t n = std::min(capacity - cur_used, total - poff);
            plan.slices.push_back(HcStageSlice{pi, poff, h0 + poff, cur_used, n});
            ++cur_slices;
            cur_used += n;
            poff += n;
            if (cur_used == capacity) flush();
        }
    }
    flush();
    return plan;
}

template <class Span>
inline bool validate_stage_plan(const std::vector<Span>& spans, const HcStagePlan& plan) noexcept {
    if (plan.capacity == 0 || (plan.slices.empty() != plan.chunks.empty())) return false;
    size_t expect_first = 0;
    for (const HcStageChunk& ch : plan.chunks) {
        if (ch.slice_count == 0 || ch.first_slice != expect_first || ch.first_slice > plan.slices.size() ||
            ch.slice_count > plan.slices.size() - ch.first_slice || ch.bytes == 0 || ch.bytes > plan.capacity)
            return false;
        size_t used = 0;
        for (size_t j = 0; j < ch.slice_count; ++j) {
            const HcStageSlice& sl = plan.slices[ch.first_slice + j];
            if (sl.piece >= spans.size() || sl.bytes == 0 || sl.stage_off != used ||
                used > ch.bytes || sl.bytes > ch.bytes - used)
                return false;
            const Span& sp = spans[sl.piece];
            if (sl.piece_off > sp.bytes || sl.bytes > sp.bytes - sl.piece_off ||
                sl.piece_off > std::numeric_limits<size_t>::max() - sp.host_off ||
                sl.host_off != sp.host_off + sl.piece_off)
                return false;
            used += sl.bytes;
        }
        if (used != ch.bytes) return false;
        expect_first += ch.slice_count;
    }
    return expect_first == plan.slices.size();
}

template <class Span>
inline void check_stage_slice_bounds(const HcStagePlan& plan, const HcStageSlice& sl,
                                    const std::vector<Span>& spans, size_t host_capacity) {
    if (sl.bytes == 0 || sl.stage_off > plan.capacity || sl.bytes > plan.capacity - sl.stage_off ||
        sl.host_off > host_capacity || sl.bytes > host_capacity - sl.host_off)
        throw std::logic_error("Muse HC: staging slice capacity exceeded");
    if (sl.piece >= spans.size() || sl.piece_off > spans[sl.piece].bytes ||
        sl.bytes > spans[sl.piece].bytes - sl.piece_off)
        throw std::logic_error("Muse HC: staging slice piece bounds exceeded");
}

template <class Span>
inline void stage_chunk_from_host(const HcStagePlan& plan, size_t ci, uint8_t* stage, size_t stage_capacity,
                                 const std::vector<Span>& spans, const uint8_t* src, size_t src_capacity) {
    if (ci >= plan.chunks.size() || !stage || !src)
        throw std::logic_error("Muse HC: invalid staging gather arguments");
    const HcStageChunk& ch = plan.chunks[ci];
    if (stage_capacity < plan.capacity)
        throw std::logic_error("Muse HC: staging buffer smaller than plan capacity");
    for (size_t j = 0; j < ch.slice_count; ++j) {
        const HcStageSlice& sl = plan.slices[ch.first_slice + j];
        check_stage_slice_bounds(plan, sl, spans, src_capacity);
        std::memcpy(stage + sl.stage_off, src + sl.host_off, sl.bytes);
    }
}

template <class Span>
inline void stage_chunk_to_host(const HcStagePlan& plan, size_t ci, const uint8_t* stage, size_t stage_capacity,
                               const std::vector<Span>& spans, uint8_t* dst, size_t dst_capacity) {
    if (ci >= plan.chunks.size() || !stage || !dst)
        throw std::logic_error("Muse HC: invalid staging scatter arguments");
    const HcStageChunk& ch = plan.chunks[ci];
    if (stage_capacity < plan.capacity)
        throw std::logic_error("Muse HC: staging buffer smaller than plan capacity");
    for (size_t j = 0; j < ch.slice_count; ++j) {
        const HcStageSlice& sl = plan.slices[ch.first_slice + j];
        check_stage_slice_bounds(plan, sl, spans, dst_capacity);
        std::memcpy(dst + sl.host_off, stage + sl.stage_off, sl.bytes);
    }
}
} // namespace hc_plan

// Wave-P1B: when a slot saves the prefix it shares with its peers (serve `WR`). The rules of ink_wide_cache_detail.
namespace wide_cache {
// Rows after which WC has to stop for a checkpoint, 0 for none. At least one row of the prompt stays behind it.
inline int lcp_target(size_t planned, size_t restored, int n, size_t minimum, int hint, int ctx, bool enabled) noexcept {
    if (!enabled || n < 2 || ctx < 2) return 0;
    const size_t lo = std::max(minimum, restored + PrefixLcpTracker::kMinGainTokens);
    const size_t hi = size_t(std::min(n, ctx) - 1);
    if (lo > hi) return 0;
    if (hint > 0) planned = std::max(planned, std::clamp(size_t(hint), lo, hi));
    return planned >= lo && planned <= hi ? int(planned) : 0;
}
// A chunk at 0 keeps the target of a WR just before it that restored nothing. Anything else restarts the slot.
inline constexpr bool clear_lcp_on_pos0(bool armed, size_t saved) noexcept { return !armed || saved > 0; }
// Length of the longest saved prefix of a prompt, itself excluded: a peer may have saved the shared one since the WR of this slot, and
// the snapshot of the whole prompt must not evict it. HostPrefixCache has no lookup that leaves its hits() and misses() alone: each call
// here counts as one of them in B70_HOST_CACHE_STATS, but does not change the order of eviction.
inline size_t shared_prefix(HostPrefixCache& cache, const HostCacheKey& key, const std::vector<int32_t>& ids) {
    if (ids.size() < 2) return 0;
    const HostCacheEntry* hit = cache.find_longest_prefix(key, ids.data(), ids.size() - 1, /*touch=*/false, /*allow_exact_without_next=*/true);
    return hit ? hit->tokens.size() : 0;
}
// Whether a slot can go back to target_pos. A snapshot of `pos` tokens brings the ring rows from restore_floor = max(0, pos - window) on, and
// those before it may be of an earlier request. The query at target_pos reads from live_lo(target_pos) on, and the later ones from no
// earlier: after a restore of 3000 with a window of 2048 the floor is 952, so 2999 is fine and 2998 is not. A restart at 0 reads no old row.
inline constexpr bool restore_floor_ok(int target_pos, int restore_floor, int window) noexcept {
    return restore_floor <= 0 || target_pos <= 0 || gemma4_ring::live_lo(target_pos, window) >= restore_floor;
}
// Room for `add` more tokens, so that appending them cannot throw. Grows as push_back() does, not by one token per step.
inline void reserve_append(std::vector<int32_t>& hist, size_t add) {
    if (hist.capacity() - hist.size() < add) hist.reserve(std::max(hist.size() + add, 2 * hist.size()));
}
} // namespace wide_cache

struct TreeDeviceMeta;
struct TreeWideMeta;
} // namespace b70::muse

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

class MuseGlimmerGraph final : public ModelGraph {
#ifdef ARCANE_MUSE_TEST_PROBE
    friend struct MuseGlimmerProbe;
    // Standalone diagnostic TU only. Snapshot after embedding and each residual block.
    void (*observe_)(sycl::queue&, const float*, int, int, int) = nullptr;
    bool observed_split_ = false;
#endif
    struct MuseWeight : DevWeight {
        bool vnni_packed = false;
        // The kernels of muse::kq and muse::q8p run it, by type: Q5_K / Q6_K in the tiles of muse_glimmer_kq_int8.hpp, which
        // launch_gemm cannot read, or Q8_0_P, a former Q8_0 (muse_glimmer_q8p_int8.hpp). Never together with vnni_packed.
        bool kq_xmx = false;
        // I-quant halfword tiles of muse_glimmer_iquant_fast.hpp; only launch_exact_fp32 / launch_fast_dpas read it.
        // Mutually exclusive with vnni_packed and kq_xmx.
        bool iq_permuted = false;
        // Q3_K / Q2_K band-permuted halfwords of muse_glimmer_k23_fast.hpp; only launch_exact_fp32 / launch_fast_dpas read it.
        // Mutually exclusive with vnni_packed, kq_xmx and iq_permuted.
        bool k23_permuted = false;
        // Q4_K raw-fallback band-permuted halfwords of muse_glimmer_q4k_raw_fast.hpp; only q4kraw launches read it.
        // Mutually exclusive with vnni_packed, kq_xmx, iq_permuted and k23_permuted. Opt-in only (B70_MUSE_Q4K_RAW_FAST=1).
        bool q4k_raw_permuted = false;
    };
    struct Layer {
        muse::LayerPlan plan;
        MuseWeight wq, wk, wv, gate, wo, wo_kshard, ff_gate, up, down, down_kshard;
        float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm;
        sycl::half *keys = nullptr, *values = nullptr, *k_sc = nullptr, *v_sc = nullptr;
        int8_t *k_q8 = nullptr, *v_q8 = nullptr;
        // Wave 2AO: codes and scales of a global layer with FP4 K/V. All of the above are null then.
        uint8_t *k_fp4 = nullptr, *k_fp4_sc = nullptr, *v_fp4 = nullptr, *v_fp4_sc = nullptr;
        // Several slots: values and scales (FP4: bytes of scales) from one slot's slice to the next. The pointers above are those of slot 0, but in a
        // SlotView. 0 with one slot.
        size_t slot_kv = 0, slot_sc = 0;
    };

#ifndef B70_XE_LPG
    using Bf16x2Scratch = muse::df2::Bf16x2Scratch;
#endif
    struct Rank {
        muse::Layout layout;
        b70::GqaSplitKWorkspace gqa_splitk_ws;
        DevWeight embedding;
        std::vector<Layer> layers;
        float *x, *norm, *q, *k, *v, *gate, *attn, *ff_gate, *up, *full;
        int32_t* tokens;
#ifndef B70_XE_LPG
        Bf16x2Scratch bf16x2;
        muse::kq::ScratchTag kq_tag;   // whose rounded rows are in bf16x2.prefill_packed. Its address is its mark there
        muse::exact_team::ExactPTag exact_p_tag;   // whose BF16 planes are in xmx_scratch_pool(). Empty outside kq_qkv_gate()
        // One per layer with FP16 or Q8_0 K/V, and one per layer with FP4.
        muse::MuseLayerKvDesc* d_kv_descs_ = nullptr;
        muse::fp4kv::MuseLayerFp4KvDesc* d_fp4_descs_ = nullptr;
        int kv_descs_ = 0, fp4_descs_ = 0;
        muse::iqfast::MuseIquantLuts iq_luts;
#endif
    };

    ModelConfig cfg_;
    int ctx_, pos_ = 0, tp_;
    // Wave-2AN, --slots 2..16 on one card without drafter, prompt lookup or pictures: independent sequences of up to ctx_ tokens.
    // slot_pos_ and slot_ring_ stay empty with one slot. Otherwise pos_ and ring_ are those of slot 0, but in a SlotView.
    int slots_ = 1;
    muse::Quality quality_;
    // Wave-2AO, B70_MUSE_GLOBAL_KV_FP4 = 0 (default) | 1 with B70_MUSE_GLOBAL_KV_FP4_FMT = f16 (default) | e8m0: FP4 K/V in the global
    // layers, lossy. Throws unless --kv q8_0 on one card; Lossless is out of reach from there (Quality::set). The sliding-window layers
    // keep FP16 then, as with B70_MUSE_HYBRID_KV=1.
    const muse::fp4kv::GlobalFp4 global_fp4_ = [this] {
        const muse::fp4kv::GlobalFp4 fmt = muse::fp4kv::env_global_fp4();
        muse::fp4kv::check_global_fp4(quality_.mode == QualityMode::Lossless, quality_.q8_kv, fmt.has_value(), tp_);
#ifdef B70_XE_LPG
        if (fmt) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 is not available on Xe-LPG");
#endif
        return fmt;
    }();
    // Wave-2H, B70_MUSE_HYBRID_KV = 0 (default) | 1, only with --kv q8_0: see muse::is_q8_kv_layer().
    const bool hybrid_kv_ = [this] {
        const bool wanted = env_flag("B70_MUSE_HYBRID_KV", false);
        if (wanted && !quality_.q8_kv)
            std::fprintf(stderr, "[Muse] warning: B70_MUSE_HYBRID_KV=1 requires --kv q8_0; ignoring under --kv f16 (lossless-safe)\n");
        return muse::hybrid_kv_enabled(quality_.q8_kv, wanted || global_fp4_.has_value());
    }();
    muse::fp4kv::KvFmt layer_kv_fmt(const muse::LayerPlan& plan) const noexcept {
        return muse::fp4kv::layer_kv_fmt(quality_.q8_kv, hybrid_kv_, global_fp4_.has_value(), plan.window);
    }
    bool layer_q8_kv(const muse::LayerPlan& plan) const noexcept { return layer_kv_fmt(plan) == muse::fp4kv::KvFmt::Q8; }
    bool layer_fp4_kv(const muse::LayerPlan& plan) const noexcept { return layer_kv_fmt(plan) == muse::fp4kv::KvFmt::Fp4; }
    muse::fp4kv::ActualKvLayout muse_actual_kv_info() const {
        const int swa = int(std::count(cfg_.layer_is_swa.begin(), cfg_.layer_is_swa.end(), true));
        return muse::fp4kv::describe_actual_kv_layout(quality_.q8_kv, hybrid_kv_, global_fp4_, cfg_.n_layers, swa);
    }
    std::string actual_kv_layout() const override { return muse_actual_kv_info().layout; }
    std::string actual_kv_scale() const override { return muse_actual_kv_info().scale; }
    muse::df2::PrefillWindow prefill_;
    gemma4_ring::Config ring_;
    std::vector<int> slot_pos_;                      // tokens in the K/V of each slot
    std::vector<gemma4_ring::Config> slot_ring_;
    std::vector<DeviceContext> devs_;
    std::vector<Rank> ranks_;
    // Release peer imports before DeviceContext frees the exported buffers.
    std::unique_ptr<TpRowGather> gather_;
    std::optional<TpColumnPlan> q_columns_, ff_columns_, out_columns_;
    MuseWeight head_;
    // Greedy head split across TP ranks: rank r scores vocabulary rows
    // [start, start + w.N) with the same projection and softcap scan; the host
    // folds the per-part maxima with the kernel's rule (larger value, then the
    // lower ID), which gives the single-card pick.
    struct HeadSlice {
        MuseWeight w;
        const float* norm = nullptr;
        float *logits = nullptr, *part_vals = nullptr;
        int32_t* part_ids = nullptr;
        uint32_t* pinned_vals = nullptr;
        int32_t* pinned_ids = nullptr;
        int start = 0;
        std::array<float, muse::df2::max_rows * kGemma4ArgmaxParts> host_vals{};
        std::array<int32_t, muse::df2::max_rows * kGemma4ArgmaxParts> host_ids{};
    };
    std::array<HeadSlice, 4> head_slices_{};
    bool head_split_ = false;
    bool last_split_head_ = false;
    int last_scores_ = 0;
    float *output_norm_, *logits_, *part_vals_;
    int32_t *part_ids_, *picks_;
    int32_t* picks_pinned_ = nullptr;
    // Wave-2I, B70_MUSE_HOST_EMBED = 0 (default) | 1, one card: the rows of token_embd stay in pageable host memory and go to the card as
    // they are needed. 1.33 GiB less on the card, the same bits in every mode.
    bool host_embed_ = false;
    size_t host_embed_row_ = 0;
    std::vector<uint8_t> host_embed_data_, host_embed_tmp_;
    uint8_t* host_embed_stage_ = nullptr;
    int32_t* host_embed_ids_ = nullptr;   // 0, 1, 2, ..
    RuntimePromptLookup lookup_;
    int lookup_k_ = 0;
    bool uniform_q4k_ = false, uniform_prefill_ = false;
    // Every target matrix but the embedding is Q4_K in the file. uniform_q4k_ is narrower: B70_MUSE_UNIFORM_Q4K=0 and irregular blocks clear it.
    bool target_all_q4k_ = false;
    size_t vnni_matrices_ = 0, const_sm_matrices_ = 0;   // const_sm: those of vnni_matrices_ with a scale code other than 1
    // Wave-2AG, B70_MUSE_TARGET_CONST_SM = 1 (default) | 0: also pack target Q4_K whose blocks have one scale and one minimum code of
    // any value (target_q4k_pack()), as B70_MUSE_DFLASH_CONST_SM does for the drafter. 0 keeps them raw.
    const bool target_const_sm_ = env_flag("B70_MUSE_TARGET_CONST_SM", true);
#ifndef B70_XE_LPG
    int bf16x2_max_k_ = 0;
    const int vnni_min_m_ = env_int("B70_MUSE_VNNI_MIN_M", 5);
    const bool one_plane_dpas_ = env_flag("B70_MUSE_1PLANE_DPAS", false);
    const bool xmx_prefill_ = env_flag("B70_XMX_PREFILL", true);
    const bool uniform_prefill_on_ = xmx_prefill_ && env_flag("B70_MUSE_UNIFORM_PREFILL", true);
    const bool vnni_repack_ = env_flag("B70_MUSE_XMX", true) &&
                              env_flag("B70_MUSE_UNIFORM_Q4K", true) &&
                              env_flag("B70_MUSE_VNNI_Q4K", true);
    // Wave-1B: 8-bit activations on the packed Q4_K tiles, in Balanced and Speed. B70_MUSE_INT8_DPAS=0 turns them off.
    // Wave-1D: B70_MUSE_PREFILL_TEAM_KS, auto | 1 | 0: 16-column work-groups for their long prompt chunks, the same bits.
    // Wave-1F: B70_MUSE_INT8_BW_TUNE, opt-in 1 | 0 (default off; live 1-knob isolation showed trajectory shift & -0.7% P2048):
    // alternate splits of gate / up and down up to 16 and 32 rows (other bits) and gate / up team in Speed prompt chunks.
    const muse::i8fast::Config int8_ = [] {
        auto c = muse::i8fast::env_config();
        if (muse::env_auto_switch("B70_MUSE_PREFILL_TEAM_KS")) c.team = muse::i8fast::Team::balanced;
        c.tune = env_flag("B70_MUSE_INT8_BW_TUNE", false);
        return c;
    }();
    // Wave-1C, auto | 1 | 0. FA2: prompt attention in Balanced and Speed with FP16 K/V. GQA16: decode and verification
    // attention in every mode; Lossless keeps the split schedule of the kernels it replaces, and with it their bits.
    const bool fa2_128_ = muse::env_auto_switch("B70_MUSE_FA2_128");
    const bool gqa16_decode_ = muse::env_auto_switch("B70_MUSE_GQA16_DECODE");
    // Wave-1F, auto | 1 | 0: up to 16 rows on the XMX units in Balanced and Speed with FP16 K/V. Lossless keeps the kernels above.
    // B70_MUSE_GQA16_DECODE=0 turns this one off too.
    const bool gqa16_xmx_ = gqa16_decode_ && muse::env_auto_switch("B70_MUSE_GQA16_XMX");
    // Wave-2K, auto | 1 | 0: the same two on layers with Q8_0 K/V, in Balanced and Speed. Each needs its switch above.
    const bool fa2_128_q8_ = fa2_128_ && muse::env_auto_switch("B70_MUSE_FA2_128_Q8");
    const bool gqa16_xmx_q8_ = gqa16_xmx_ && muse::env_auto_switch("B70_MUSE_GQA16_XMX_Q8");
    // Wave-2P, 1 (default) | 0: those two multiply the int8 values themselves (s8 DPAS). 0 keeps the FP16 products of Wave-2K.
    const bool q8_kv_s8_dpas_ = env_flag("B70_MUSE_Q8_KV_S8_DPAS", true);
    // Wave-2AJ: B70_MUSE_Q8_KV_S8_Q4K = 1 (default) | 0 keeps pure Q4_K targets on Wave-2K FP16 products.
    const bool q8_kv_s8_q4k_ = env_flag("B70_MUSE_Q8_KV_S8_Q4K", true);
    // Wave-2AO, B70_MUSE_GQA16_M1_FAST = 1 (default) | 0: one-row steps on Q8_0 K/V run EsimdGqa16M1S8Kernel, and those on FP4
    // K/V their counterpart of it. 0: the Q8_0 kernel for several rows (B70_MUSE_GQA16_Q8_SLM_V2 = 0, the default: Wave-2Y SLM; 1: Roles), and
    // the FP4 verification kernel. SLM_V2 does not turn it off; the switches in Gqa16M1Switches do.
    const bool gqa16_m1_fast_ = muse::gqa16_m1_fast_enabled();
    // Whether a step of this graph can reach either kernel. For the banner; the dispatch asks gqa16_m1_fast_takes_step().
    bool gqa16_m1_fast_active() const noexcept {
        return muse::gqa16_m1_fast_reachable(muse::gqa16_m1_switches(gqa16_m1_fast_, detail::gqa_splitk_enabled()), global_fp4_.has_value(),
                                             quality_.q8_kv, tp_, quality_.xmx, gqa16_xmx_q8_, q8_kv_s8_on());
    }
    bool q8_kv_s8_on() const noexcept { return muse::q8_kv_s8_eligible(q8_kv_s8_dpas_, target_all_q4k_, q8_kv_s8_q4k_); }
    // Wave-2M, auto | 1 | 0. FA2_128_EXACT: prompt attention with FP16 K/V in Lossless, with the bits of the kernel it replaces, which
    // B70_FA_XMX=0 and B70_FA_XMX_EXT=0 turn off. DF2_FAST_DRAFT: in Lossless the drafter alone runs its Balanced kernels. The target
    // still checks every draft with the exact ones, so the tokens stay the same.
    const bool fa2_128_exact_ = muse::env_auto_switch("B70_MUSE_FA2_128_EXACT") && env_flag("B70_FA_XMX", true) && env_flag("B70_FA_XMX_EXT", true);
    const bool df2_fast_draft_ = muse::env_auto_switch("B70_MUSE_DF2_FAST_DRAFT");
    // Wave-1E, auto | 1 | 0. POST_NORM_FAST: the residual add and the next norm in ESIMD, with the bits of the SIMT kernel, in
    // every mode. The other two hand their result to the next int8 launch as its rounded rows, so they need one: Balanced and
    // Speed only.
    const bool post_norm_fast_ = muse::env_auto_switch("B70_MUSE_POST_NORM_FAST");
    const bool post_norm_quant_ = muse::env_auto_switch("B70_MUSE_POST_NORM_QUANT");
    const bool attn_gate_quant_ = muse::env_auto_switch("B70_MUSE_ATTN_GATE_QUANT");
    // Wave-1H, auto | 1 | 0: the merge behind GQA16_XMX writes the records of ATTN_GATE_QUANT itself, with the same bits. It needs both.
    const bool merge_gate_quant_ = attn_gate_quant_ && muse::env_auto_switch("B70_MUSE_MERGE_GATE_QUANT");
    // Wave-1G, opt-in 1 (auto and 0: off): gate / up of p32 prompt chunks writes the rounded rows of `down` itself. The same bits,
    // but slower on card 0, 0.94x at 256 and 0.95x at 512 rows of the pair (test_muse_1x_w1g_gpu.cpp).
    const bool p32_direct_ff_ = env_flag("B70_MUSE_P32_DIRECT_FF", false);
    // Wave-2C, B70_MUSE_KQ_XMX = 1 (default) | 0: Q5_K and Q6_K matrices as XMX tiles in their own memory. 0 keeps them raw, on
    // launch_gemm. The exact kernels on the tiles have the bits of launch_gemm and run in every mode; Balanced and Speed take
    // 8-bit activations from B70_MUSE_KQ_MIN_M rows on. Below 4 rows the exact ones are about as fast on Q5_K and up to 1.3x
    // faster on Q6_K (card 0). Wave-P1A: 4 instead of 5, for 4 slots of UD-Q5_K_XL in Balanced: 98.95 instead of 87.08 tok/s, 40.42 ms per
    // step instead of 45.94. It holds for every pass of 4 rows, a draft of 3 with one slot too. 5 is the old threshold.
    const bool kq_xmx_on_ = env_flag("B70_MUSE_KQ_XMX", true);
    const int kq_min_m_ = env_int("B70_MUSE_KQ_MIN_M", 4);
    size_t kq_q5k_ = 0, kq_q6k_ = 0;
    // Wave-2N, B70_MUSE_BAL_M16 = 1 (default) | 0: a target with Q5_K, Q6_K or Q8_0 projections drafts 15 deep in Balanced, as in Speed: on
    // UD-Q5_K_XL a step of 16 rows takes 47.4 ms and one of 8 rows 46.7. 0, --spec, B70_MUSE_DEPTH_ADAPT and B70_MUSE_BAL_SPEC keep theirs.
    const bool bal_m16_env_ = env_flag("B70_MUSE_BAL_M16", true);   // Wave-2AI: also gates uniform Q4_K bal_m16_q4k_
    // Wave-2S, opt-in B70_MUSE_LL_ADAPT = 1 (default 0): 0-ULP Lossless adaptive depth 3..7 with DDTree on a kq/q8p target.
    [[maybe_unused]] const bool ll_adapt_env_ = env_flag("B70_MUSE_LL_ADAPT", false);
    // Wave-2AE, opt-in B70_MUSE_STEPK_CALIB = 1 (default 0): the draft depth is the one of 3, 7, 15 with the most tokens per ms, from the
    // acceptance and the wall time of the steps so far. --spec, B70_MUSE_DEPTH_ADAPT, B70_MUSE_BAL_SPEC and B70_MUSE_SPEED_SPEC keep
    // theirs, and Lossless its fixed depth unless B70_MUSE_LL_ADAPT is on (then 3 and 7). It follows the clock: outside Lossless, where
    // the kernels depend on the rows of a step, two runs may differ in their bits.
    const bool stepk_calib_env_ = muse::df2::parse_stepk_calib_env(std::getenv("B70_MUSE_STEPK_CALIB"));
    bool stepk_policy_ = false;           // set by apply_spec_policy()
    muse::df2::StepKCalib stepk_calib_;
    bool stepk_calib_active() const { return stepk_policy_ && assistant_ && adaptive_draft_; }
    // Wave-2AE, B70_MUSE_PL_BYPASS = auto | 1 (default since Wave-2AF) | 0: where the context repeats a passage that the drafter's window of
    // 2048 tokens no longer holds, what followed it there is the draft, and the drafter does not run. The target checks it like any other
    // draft. It starts on a match of ..._ENTER tokens (default 8, 3 .. 32) and goes on while ..._STAY (default 3, 1 .. 16) match and are kept.
    const bool pl_bypass_env_ = muse::df2::parse_pl_bypass_env(std::getenv("B70_MUSE_PL_BYPASS"));
    muse::df2::WindowBypassPolicy pl_bypass_;   // its history is that of the K/V, tokens 0 .. pos_ - 1; no memory before the first of them
    bool has_kq_or_q8p_target_ = false;   // from the file: the first apply_spec_policy() runs before the weights are loaded
    bool bal_m16_q4k_ = false;            // post-load uniform Q4_K + VNNI + int8; never folded into has_kq_or_q8p_target_
    bool bal_m16_logged_ = false;         // the override is on, and the log says so
    // Wave-2E, B70_MUSE_KQ_FUSE_QUANT = 1 (default) | 0: POST_NORM_QUANT, ATTN_GATE_QUANT and MERGE_GATE_QUANT also for the int8
    // kernels on Q5_K / Q6_K / Q8_0_P, with the bits of the separate launches. Each needs its switch above, and has one of its own,
    // B70_MUSE_KQ_*: auto | 1 | 0. As above, the merge needs the gate.
    const bool kq_fuse_quant_ = env_flag("B70_MUSE_KQ_FUSE_QUANT", true);
    const bool kq_post_norm_quant_ = kq_fuse_quant_ && post_norm_quant_ && muse::env_auto_switch("B70_MUSE_KQ_POST_NORM_QUANT");
    const bool kq_attn_gate_quant_ = kq_fuse_quant_ && attn_gate_quant_ && muse::env_auto_switch("B70_MUSE_KQ_ATTN_GATE_QUANT");
    const bool kq_merge_gate_quant_ = kq_attn_gate_quant_ && merge_gate_quant_ && muse::env_auto_switch("B70_MUSE_KQ_MERGE_GATE_QUANT");
    // Wave-2F, B70_MUSE_KQ_FUSE_GU_DOWN = 1 (default) | 0: up to 16 rows, or 32 with B70_MUSE_KQ_GU32_P32, the int8 gate / up of Q5_K / Q6_K tiles leaves its result as
    // rounded rows for `down`, with one scale per 32 K instead of 256. Other bits than 0, and closer to FP32. Not in Lossless.
    const bool kq_fuse_gu_down_ = env_flag("B70_MUSE_KQ_FUSE_GU_DOWN", true);
    // Wave-2G, B70_MUSE_KQ_P32_ALL = 0 (default) | 1: up to 32 rows, every int8 projection on Q5_K / Q6_K / Q8_0_P reads rows with one
    // scale per 32 K (1.6-2.4x lower relL2), and 17 .. 32 rows fold the weights once; FUSE_GU_DOWN then also holds for those.
    // Default 0 keeps p256 on qkv/wo/gate_up/head (faster live at M<=16) and p32 on `down` via FUSE_GU_DOWN. Not in Lossless.
    const bool kq_p32_all_ = env_flag("B70_MUSE_KQ_P32_ALL", false);
    bool kq_use_p32(int M) const noexcept { return kq_p32_all_ && muse::kq::p32_shape_ok(M, 256); }
    // Wave-2H, B70_MUSE_KQ_MIXED_QKV = 1 (default) | 0: up to 16 rows, or 32 with B70_MUSE_KQ_M32_SPLIT, with a scale per 256 K,
    // Q, K, V of one type and the attention gate of another in one launch, for the pairs of muse::q8p::mixed_ks. The FP32 sums over K
    // may run in another order than with 0. Not in Lossless.
    const bool kq_mixed_qkv_ = env_flag("B70_MUSE_KQ_MIXED_QKV", true);
    // Wave-2I, B70_MUSE_KQ_HEAD_ARGMAX = 1 (default) | 0: greedy verification of 2 .. 32 rows leaves the picks and no logits, the same
    // picks as with 0. Not in Lossless, and not with a scale per 32 K.
    const bool kq_head_argmax_ = env_flag("B70_MUSE_KQ_HEAD_ARGMAX", true);
    // B70_MUSE_KQ_FUSE_HEAD_NORM = 1 (default) | 0: the last layer adds its residual, normalizes for the head and rounds in one launch, as
    // the other layers do for their successor. The same bits.
    const bool kq_fuse_head_norm_ = env_flag("B70_MUSE_KQ_FUSE_HEAD_NORM", true);
    bool last_fused_head_ = false;   // logits_ holds partials of the last forward
    // Wave-2D, B70_MUSE_Q8P_XMX = 1 (default) | 0: Q8_0 projections planar, in the same number of bytes, on muse::q8p. 0 keeps them
    // raw, on launch_gemm, with the same bits in Lossless. 8-bit activations from B70_MUSE_Q8P_MIN_M rows on
    // (4 since Wave-P1A, with B70_MUSE_KQ_MIN_M; 5 before).
    const bool q8p_xmx_on_ = env_flag("B70_MUSE_Q8P_XMX", true);
    const int q8p_min_m_ = env_int("B70_MUSE_Q8P_MIN_M", 4);
    // Wave-2AS, B70_MUSE_Q8P_NARROW_WK = 0 | 13 (default) | 26: narrow Q8_0_P (width <= 512, K > 4096, K/256 divisible by WK, up to 16 rows)
    // splits 256-K tiles over 13 or 26 threads with AHEAD=true prefetch. Balanced/Speed only (Lossless never runs q8p int8). 0 = legacy.
    const int q8p_narrow_wk_ = [] {
        const char* s = std::getenv("B70_MUSE_Q8P_NARROW_WK");
        if (!s || !*s) return 13;
        const bool leading_ws = (*s == ' ' || (*s >= '\t' && *s <= '\r'));
        char* end = nullptr;
        errno = 0;
        const long v = leading_ws ? 0L : std::strtol(s, &end, 10);
        if (!leading_ws && end != s && !*end && errno != ERANGE && (v == 0 || v == 13 || v == 26)) return int(v);
        std::fprintf(stderr, "[Muse] WARN: B70_MUSE_Q8P_NARROW_WK=%s is invalid (want 0, 13 or 26); using 13\n", s);
        return 13;
    }();
    // Issue #733: gate narrow Q8 WK13/26 to single-rank (tp_ == 1) until TP safety is qualified.
    int effective_q8p_narrow_wk() const noexcept {
        return muse::q8p::effective_narrow_wk(tp_, q8p_narrow_wk_);
    }
    // Wave-2L, auto | 1 | 0, for the exact kernels on prompt chunks of 8 rows and more, that is for Lossless. The bits stay the same.
    // EXACT_TEAM_PREFILL: Q5_K / Q6_K tiles and Q8_0_P in work-groups that share the weights through SLM. EXACT_REUSE_P: Q, K, V and
    // the attention gate read one BF16 split of their x, raw Q5_K among them.
    const bool exact_team_prefill_ = muse::env_auto_switch("B70_MUSE_EXACT_TEAM_PREFILL");
    const bool exact_reuse_p_ = muse::env_auto_switch("B70_MUSE_EXACT_REUSE_P");
    size_t q8p_matrices_ = 0;
    // Wave-2AK: B70_MUSE_IQ_FAST / B70_MUSE_IQ_DPAS (both default on, =0 rollback), read once at graph construction.
    // No-FMA builds use separate multiply/add roundings: keep iq_permuted and k23_permuted loads off.
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    static constexpr bool iq_fast_on_ = false;
#else
    const bool iq_fast_on_ = muse::iqfast::env_iq_fast_enabled();
#endif
    const bool iq_dpas_on_ = muse::iqfast::env_iq_dpas_enabled();
    size_t iq_permuted_matrices_ = 0;
    // Wave-2AL: B70_MUSE_K23_FAST / B70_MUSE_K23_DPAS (both default on, =0 rollback), read once at graph construction.
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    static constexpr bool k23_fast_on_ = false;
#else
    const bool k23_fast_on_ = muse::k23fast::env_k23_fast_enabled();
#endif
    const bool k23_dpas_on_ = muse::k23fast::env_k23_dpas_enabled();
    size_t k23_permuted_matrices_ = 0;
    // Wave-P1A, B70_MUSE_WIDE_FAST_PATHS = 1 (default) | 0: with several slots, IQ_STRIP_Q8P and FP4_PF_SLAB below also for the prompt chunks of a
    // slot, and IQ_M16_FAST for these and for the steps of 2 to 16 slots. All three borrow activation buffers, which the slots share and none
    // keeps from one pass to the next (0 B). 0: one slot only, as before. Nothing in Lossless, and nothing changes with one slot.
    const bool wide_fast_paths_ = env_flag("B70_MUSE_WIDE_FAST_PATHS", true);
    bool slots_fast_paths() const noexcept { return slots_ == 1 || wide_fast_paths_; }
    // Wave-2AP, B70_MUSE_IQ_STRIP_Q8P = 1 (default) | 0: from B70_MUSE_IQ_STRIP_Q8P_MIN_M (default 256) rows on, permuted I-quant, Q2_0 and Q3_K
    // (v2: and Q2_K) matrices run on 8-bit activations and a strip of int8 weights in dead activation buffers (muse_glimmer_iq_strip_q8p.hpp, 0 B). One card,
    // several slots only with WIDE_FAST_PATHS, not in Lossless, never to decode or verify, and only where the FP16 DPAS kernels would run, which take whatever it refuses.
    const bool iq_strip_q8p_ = env_flag("B70_MUSE_IQ_STRIP_Q8P", true);
    const int iq_strip_min_m_ = [] {
        const char* s = std::getenv("B70_MUSE_IQ_STRIP_Q8P_MIN_M");
        if (!s || !*s) return muse::iqstrip::kMinRows;
        const bool leading_ws = (*s == ' ' || (*s >= '\t' && *s <= '\r'));
        char* end = nullptr;
        errno = 0;
        const long v = leading_ws ? 0L : std::strtol(s, &end, 10);
        if (!leading_ws && end != s && !*end && errno != ERANGE && v >= 2 && v <= std::numeric_limits<int>::max()) return int(v);
        std::fprintf(stderr, "[Muse] WARN: B70_MUSE_IQ_STRIP_Q8P_MIN_M=%s is invalid or < 2; using %d\n",
                     s, muse::iqstrip::kMinRows);
        return muse::iqstrip::kMinRows;
    }();
    // Wave-2AQ, B70_MUSE_IQ_STRIP_V2 = 1 (default) | 0: Q3_K with a scale of x per 256 K instead of 32 K (p256), Q2_K matrices too, and x rounded once
    // for those of Q, K, V and gate, and of ff_gate and up, that have the same arithmetic. I-quants and Q2_0 stay on 32 K (p32) but for CHAIN_ALL. 0 is
    // Wave-2AP. B70_MUSE_IQ_STRIP_P32 = 0 (default) | 1: p32 for Q3_K also in v2, and so without Q2_K. p256 of the banner is this switch.
    const bool iq_strip_v2_ = env_flag("B70_MUSE_IQ_STRIP_V2", true);
    const bool iq_strip_p32_ = !iq_strip_v2_ || env_flag("B70_MUSE_IQ_STRIP_P32", false);
    // Wave-2AR, B70_MUSE_IQ_STRIP_CHAIN_ALL = 1 (default) | 0: p256 for the I-quants and Q2_0 too, whose WEIGHTS are then rounded to int8 on a scale per
    // 256 K. All matrices of a group share one rounded x. 0 is Wave-2AQ. Nothing without v2 or with P32 = 1.
    const bool iq_strip_chain_all_ = iq_strip_v2_ && !iq_strip_p32_ && env_flag("B70_MUSE_IQ_STRIP_CHAIN_ALL", true);
    // Wave-2AT, B70_MUSE_IQ_STRIP_GEMM_V2 = 1 (default) | 0: other strips and earlier scale loads for the GEMM of p256, with the same bits. 0 is Wave-2AS.
    const bool iq_strip_gemm_v2_ = env_flag("B70_MUSE_IQ_STRIP_GEMM_V2", true);
    size_t q2k_permuted_matrices_ = 0;     // of k23_permuted_matrices_
    // The rounded x that the borrowed buffer holds (single-rank only; TP workers never touch it). Only between the projections of one group in layer():
    // cleared before a.norm is new and before anything else can write a.up or a.gate, and by every non-permuted projection.
    muse::iqstrip::ActKey iq_strip_act_{};
    void invalidate_iq_strip_act() noexcept {
        if (tp_ == 1) iq_strip_act_ = {}, iq_m16_act_ = {};
    }
    // Wave-2AT, B70_MUSE_IQ_M16_FAST = 1 (default) | 0: 2 to 16 rows of x, decoding with a drafter and its verification among them, on the permuted
    // I-quant, Q2_0, Q3_K and Q2_K matrices go through muse_glimmer_iq_m16_int8.hpp, with x packed once per group in dead activation buffers (0 B).
    // One card, several slots only with WIDE_FAST_PATHS, not in Lossless, and only where the FP16 DPAS kernels would run, which take whatever it refuses. One row stays there too.
    const bool iq_m16_fast_ = env_flag("B70_MUSE_IQ_M16_FAST", true);
    muse::iqm16::PackKey iq_m16_act_{};    // the packed x of a group. As iq_strip_act_, and cleared with it
    // B70_MUSE_IQ_M16_STATS = 0 (default) | 1: a line per request with the projections that took this path, 0 of them included.
    const bool iq_m16_stats_ = env_flag("B70_MUSE_IQ_M16_STATS", false);
    size_t iq_m16_dispatches_ = 0;         // since the last report
    // Wave-2AV, B70_MUSE_IQ_M16_V2 = 1 (default) | 0: if Q, K, V and the attention gate of a layer do not agree on FP16 or INT8 x, the first pack
    // leaves both in a.up, for the same bits with a launch less. 0 is Wave-2AT. B70_MUSE_IQ_M16_V2_STATS = 0 (default) | 1: a line per request.
    const bool iq_m16_v2_ = env_flag("B70_MUSE_IQ_M16_V2", true);
    const bool iq_m16_v2_stats_ = env_flag("B70_MUSE_IQ_M16_V2_STATS", false);
    muse::iqm16::V2Stats iq_m16_v2_seen_{};   // since the last report
    bool iq_m16_both_ = false;             // of the Q, K, V and gate of now
    void set_iq_m16_both(const Layer& w) noexcept {
        if (tp_ != 1) return;   // as iq_m16_act_
        iq_m16_both_ = false;
        const MuseWeight* const in[4] = {&w.wq, &w.wk, &w.wv, &w.gate};
        for (const MuseWeight* a : in)
            for (const MuseWeight* b : in)
                iq_m16_both_ |= iq_m16_v2_ && (a->iq_permuted || a->k23_permuted) && (b->iq_permuted || b->k23_permuted) &&
                                muse::iqm16::worth_it(a->type, a->N, a->K) && muse::iqm16::worth_it(b->type, b->N, b->K) &&
                                muse::iqm16::two_ariths(a->type, b->type);
    }
    // B70_MUSE_IQ_STRIP_STATS = 0 (default) | 1: a line per request with the projections that took this path, 0 of them included.
    const bool iq_strip_stats_ = env_flag("B70_MUSE_IQ_STRIP_STATS", false);
    size_t iq_strip_dispatches_ = 0;       // since the last report
    bool iq_strip_ran_ = false;            // forward() has run since then
    bool iq_strip_logged_active_ = false;  // what the last banner said
    // Whether prompt chunks of min_m rows can take it in the mode of now.
    bool iq_strip_active() const noexcept {
        return iq_strip_q8p_ && slots_fast_paths() && tp_ == 1 && quality_.mode != QualityMode::Lossless && quality_.xmx &&
               ((iq_permuted_matrices_ > 0 && iq_dpas_on_) ||
                (k23_permuted_matrices_ > (iq_strip_p32_ ? q2k_permuted_matrices_ : 0) && k23_dpas_on_));
    }
    void log_iq_strip() {
        iq_strip_logged_active_ = iq_strip_active();
        std::fprintf(stderr, "[Muse] IQ strip: iq_strip_q8p=%d (v2=%d, p256=%d, chain_all=%d, q2k=%d, min_m=%d, active=%d, iq_mats=%zu, k23_mats=%zu; Balanced/Speed prefill only, Lossless excluded)\n",
                     int(iq_strip_q8p_), int(iq_strip_v2_), int(!iq_strip_p32_), int(iq_strip_chain_all_), int(!iq_strip_p32_ && q2k_permuted_matrices_ > 0), iq_strip_min_m_,
                     int(iq_strip_logged_active_), iq_permuted_matrices_, k23_permuted_matrices_);
    }
    // At the end of a request, or of the graph. One line per request, whichever of finish_request(), reset() and the destructor comes first.
    const bool q8p_narrow_stats_ = env_flag("B70_MUSE_Q8P_NARROW_STATS", false);
    std::atomic<size_t> q8p_narrow_dispatches_{0};     // since the last report
    // Wave-2AU, B70_MUSE_FP4_PF_SLAB = 1 (default) | 0: with FP4 K/V (F16 scales), prompt chunks of 32 to 512 rows unpack the cache by slabs into a.up,
    // which is dead there (0 B), and attend to those, with the bits of the kernel that unpacks per tile. One card, several slots
    // only with WIDE_FAST_PATHS, not in Lossless.
    // B70_MUSE_FP4_PF_SLAB_STATS = 0 (default) | 1: a line per request with the attention steps that took this path, 0 of them included.
    const bool fp4_pf_slab_ = env_flag("B70_MUSE_FP4_PF_SLAB", true);
    const bool fp4_pf_slab_stats_ = env_flag("B70_MUSE_FP4_PF_SLAB_STATS", false);
    size_t fp4_pf_slab_dispatches_ = 0;    // since the last report
    // Wave-2AV, B70_MUSE_DF2_SHADOW_STATS = 0 (default) | 1: a line per request with the launches of the drafter's shadow head (B70_MUSE_DF2_SHADOW_HEAD), 0
    // of them included, and how many of these were for the pool of a sampled draft, one of 16 candidates included.
    const bool df2_shadow_stats_ = env_flag("B70_MUSE_DF2_SHADOW_STATS", false);
    size_t df2_shadow_dispatches_ = 0, df2_shadow_pool_dispatches_ = 0;   // since the last report
    void report_iq_strip() noexcept {
        if (iq_strip_stats_ && iq_strip_ran_) std::fprintf(stderr, "[Muse] iq_strip_stats: dispatches=%zu\n", iq_strip_dispatches_);
        const size_t q8p_narrow = q8p_narrow_dispatches_.exchange(0, std::memory_order_relaxed);
        if ((iq_strip_stats_ || q8p_narrow_stats_) && iq_strip_ran_)
            std::fprintf(stderr, "[Muse] q8p_narrow_stats: dispatches=%zu\n", q8p_narrow);
        if (iq_m16_stats_ && iq_strip_ran_) std::fprintf(stderr, "[Muse] iq_m16_stats: dispatches=%zu\n", iq_m16_dispatches_);
        if (fp4_pf_slab_stats_ && iq_strip_ran_) std::fprintf(stderr, "[Muse] fp4_pf_slab_stats: dispatches=%zu\n", fp4_pf_slab_dispatches_);
        fp4_pf_slab_dispatches_ = 0;
        if (iq_m16_v2_stats_ && iq_strip_ran_)
            std::fprintf(stderr, "[Muse] iq_m16_v2_stats: dispatches=%zu packs_saved=%zu\n", iq_m16_v2_seen_.dispatches, iq_m16_v2_seen_.packs_saved);
        iq_m16_v2_seen_ = {};
        if (df2_shadow_stats_ && iq_strip_ran_)
            std::fprintf(stderr, "[Muse] df2_shadow_stats: dispatches=%zu pool_dispatches=%zu\n", df2_shadow_dispatches_, df2_shadow_pool_dispatches_);
        df2_shadow_dispatches_ = df2_shadow_pool_dispatches_ = 0;
        iq_m16_dispatches_ = 0;
        iq_strip_dispatches_ = 0;
        iq_strip_ran_ = false;
    }
    // Wave-2AM / Wave-2AS: B70_MUSE_Q4K_RAW_FAST stays default OFF (opt-in =1) to preserve historical Lossless M>=8 two-plane BF16 XMX
    // prefill arithmetic (Astra P1-1). B70_MUSE_Q4K_RAW_DPAS stays default off (lossy FP16 activation DPAS, Balanced/Speed only).
    // Both are read here in the graph header, never inside q4k_raw_fast.hpp.
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    static constexpr bool q4k_raw_fast_on_ = false;
#else
    const bool q4k_raw_fast_on_ = env_flag("B70_MUSE_Q4K_RAW_FAST", false);
#endif
    const bool q4k_raw_dpas_on_ = q4k_raw_fast_on_ && env_flag("B70_MUSE_Q4K_RAW_DPAS", false);
    const bool q4k_dpas_mt16_ = env_flag("B70_MUSE_IQ_DPAS_MT16", false);
    size_t q4k_raw_permuted_matrices_ = 0;
    // B70_MUSE_KQ_PREFILL_512 = 1 (default) | 0: prompt chunks of 512 rows for Q5_K / Q6_K / Q8_0_P targets, as for Q4_K. Not in Lossless.
    const bool kq_prefill_512_ = env_flag("B70_MUSE_KQ_PREFILL_512", true);
#else
    static constexpr bool vnni_repack_ = false;
#endif
    const int tp_bf16_policy_ = parse_muse_tp_bf16_mode(std::getenv("B70_MUSE_TP_BF16"));
    bool tp_bf16_active() const noexcept { return muse_tp_bf16_active(int(quality_.mode), tp_bf16_policy_); }
    const bool tp_megatron_req_ = parse_muse_tp_megatron_mode(std::getenv("B70_MUSE_TP_MEGATRON"));
    bool tp_megatron_ = false;
    bool tp_megatron_active() const noexcept { return tp_megatron_ && quality_.mode != QualityMode::Lossless; }
    int max_gather_shard() const noexcept { return ff_columns_ ? std::max(ff_columns_->peak, cfg_.n_embd) : cfg_.n_embd; }
    size_t megatron_rank_bytes([[maybe_unused]] int r, [[maybe_unused]] const GGUFFile& file) const {
#ifndef B70_XE_LPG
        if (!gather_ || !vnni_repack_ || !tp_megatron_req_) return 0;
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto wo = file.tensors.find(p + "attn_output.weight");
            const auto dn = file.tensors.find(p + "ffn_down.weight");
            if (wo == file.tensors.end() || dn == file.tensors.end() ||
                wo->second.type != GGML_Q4_K || dn->second.type != GGML_Q4_K)
                return 0;
        }
        return size_t(cfg_.n_layers) *
               (q4k_muse_vnni::packed_bytes(cfg_.n_embd, q_columns_->width[r]) +
                q4k_muse_vnni::packed_bytes(cfg_.n_embd, ff_columns_->width[r]));
#else
        return 0;
#endif
    }
    const bool df2_gumbel_stats_ = env_flag("B70_MUSE_DF2_GUMBEL_STATS", false);
    bool df2_gumbel_ran_ = false;           // forward() has run since the last report
    std::unique_ptr<muse::df2::Assistant> assistant_;
    // One line per request (mirrors report_iq_strip): prints dispatches (0 included for G0) once after forward,
    // never a duplicate trailing zero line at reset/destruction, and nothing when assistant_ is null.
    void report_df2_gumbel_stats() noexcept {
        if (!df2_gumbel_stats_ || !assistant_) return;
        const size_t n = assistant_->take_gumbel_dispatches();
        if (n > 0 || df2_gumbel_ran_)
            std::fprintf(stderr, "[Muse] df2_gumbel_stats: dispatches=%zu\n", n);
        df2_gumbel_ran_ = false;
    }
    std::unique_ptr<muse::vision::MuseVisionEncoder> vision_;
    size_t vision_reserve_ = 0;
    int spec_k_ = 0;
    bool spec_explicit_ = true;
    [[maybe_unused]] const bool assistant_requested_;
    std::string adapt_env_, bal_spec_env_, speed_spec_env_;
    // Increase depth after a full keep, decrease it after losing two or more.
    int depth_ = 0, depth_lo_ = 0, depth_hi_ = 0;
    int hot_streak_ = 0, cold_streak_ = 0;
    bool adaptive_draft_ = false;
    // Wave-AK (#590): opt-in default-OFF full trained 16-row DFlash-2 forward geometry with shorter verify prefix.
    static bool df2_full_forward_flag() noexcept {
        static const bool on = muse::df2::parse_df2_full_forward_env(std::getenv("B70_MUSE_DFLASH_FULL_FORWARD"));
        return on;
    }
    const bool df2_full_forward_ = df2_full_forward_flag();
    // Wave-2AP Track B: shared-seed Gumbel DFlash-2 proposal selector (B70_MUSE_DF2_GUMBEL=0 exact rollback).
    const bool df2_gumbel_enabled_ = muse::df2::parse_df2_gumbel_enabled(std::getenv("B70_MUSE_DF2_GUMBEL"));
    const int df2_gumbel_pool_ = muse::df2::parse_df2_gumbel_pool(std::getenv("B70_MUSE_DF2_GUMBEL_POOL"));
    const float df2_gumbel_temp_ = muse::df2::parse_df2_gumbel_temp(std::getenv("B70_MUSE_DF2_GUMBEL_TEMP"));
    muse::df2::Df2GumbelParams df2_gumbel_params() const {
        return muse::df2::make_df2_gumbel_params(
            df2_gumbel_enabled_, sampling_.temperature, sampling_.top_p, sampling_.top_k, sampling_.min_p,
            sampling_.seed, uint64_t(std::max(pos_, 0)), sampling_.is_greedy(),
            sampling_.repetition_penalty != 1.0f, sampling_.n_banned, df2_gumbel_pool_, df2_gumbel_temp_);
    }
#ifndef B70_XE_LPG
    std::string ddtree_env_;
    bool ddtree_active_ = false;
    const float ddtree_cut_ = muse::df2::parse_ddtree_cut(std::getenv("B70_MUSE_DDTREE_CUT"));
    const float ddtree_temp_ = muse::df2::parse_ddtree_temp(std::getenv("B70_MUSE_DDTREE_TEMP"));
    const int ddtree_nodes_override_ = muse::df2::parse_ddtree_nodes(std::getenv("B70_MUSE_DDTREE_NODES"));
    const bool ddtree_nodes_explicit_ = ddtree_nodes_override_ > 0;
    int ddtree_nodes_cfg_ = 0;
    // Wave-1I, B70_MUSE_WIDE_TREE = 0 (default) | 1 | 25 .. 32: verify trees of that many rows, 1 for 32, instead of at most 16.
    // Balanced and Speed on one card with FP16 K/V, or with Q8 K/V on a kq/q8p target when B70_MUSE_WIDE_Q8_KV is on. The BF16 kernels
    // stop at 16 rows, so every matrix must run on the int8 ones. B70_MUSE_WIDE_SAMPLED (default auto/on) also allows sampled chat on
    // a kq head. With B70_MUSE_WIDE_TREE=0 (default) wide_rows_ stays 0, so both add 0 B of default VRAM.
    const int wide_env_ = muse::df2::parse_wide_tree(std::getenv("B70_MUSE_WIDE_TREE"));
    const bool wide_sampled_on_ = muse::env_auto_switch("B70_MUSE_WIDE_SAMPLED");
    const bool wide_q8_kv_on_ = muse::env_auto_switch("B70_MUSE_WIDE_Q8_KV");
    int wide_rows_ = 0;   // wide_env_, or 0 where this graph can never run such a tree. The buffers follow it.
    bool wide_eligible() const {
        const bool kv_ok = !quality_.q8_kv || (wide_q8_kv_on_ && gqa16_xmx_q8_ && has_kq_or_q8p_target_);
        return assistant_requested_ && tp_ == 1 && kv_ok && gqa16_xmx_ && detail::gqa_splitk_enabled() && vnni_repack_ &&
               quality_.xmx && quality_.bf16x2_dpas && int8_.on && !ddtree_nodes_explicit_ &&
               muse::df2::ddtree_enabled(int(QualityMode::Speed), ddtree_env_.c_str()) &&
               muse::muse_verify_chunk_width() >= wide_env_;
    }
    bool wide_tree_active() const {
        return wide_rows_ && ddtree_active_ && quality_.mode != QualityMode::Lossless && int8_.enabled(quality_.mode) &&
               (!sampling_active() || (head_.kq_xmx && wide_sampled_on_));
    }
    // Wave-2Q, B70_MUSE_WIDE_ADAPT = auto (on iff wide tree active) | 1 | 0: clip a wide tree back to 16 rows when the
    // first 16 nodes already hold nearly all the mass. B70_MUSE_WIDE_ADAPT_RATIO (default 1.12, [1, 4]) is E_all / E_16.
    const bool wide_adapt_on_ = muse::env_auto_switch("B70_MUSE_WIDE_ADAPT");
    const float wide_adapt_ratio_ = muse::df2::parse_wide_adapt_ratio(std::getenv("B70_MUSE_WIDE_ADAPT_RATIO"));
    bool wide_adapt_active() const {
        return head_.kq_xmx && wide_tree_active() && wide_adapt_on_;
    }

    // Wave-2O, for targets whose head is in the tiles of muse::kq or muse::q8p (kq_xmx): one with a Q4_K head keeps its trees and its path.
    // B70_MUSE_DF2_HEAD_TOPK = 0 (default) | 1: a Q5_K / Q6_K head and the drafter's top 16 in one int8 launch without logits. Drafts only.
    // B70_MUSE_DF2_HEAD_SHORTLIST = auto | 0 (all) | 16384 .. 202048: it scores that many rows and the active context bands of 16 rows.
    // Wave-2U, B70_MUSE_DF2_HEAD_FREQ_FILE = unset (muse-vocab-freq.txt in share) | a file | none: the most frequent tokens first, one id a
    // line. With it those rows are the most frequent ones, copied from the head (auto: 49152, 215 MiB of Q5_K, or 30720, 134 MiB, where that
    // does not fit), and 30720 hold 98 to 99.9% of code/math/prose tokens. Without it they are the first 49152, which miss 4 to 11%.
    const bool df2_head_topk_env_ = env_flag("B70_MUSE_DF2_HEAD_TOPK", false);
    // Wave-2Y, B70_MUSE_DF2_EXTRA_LRU = 1 (default) | 0: when the context has more bands than a launch takes, a new one replaces the one
    // not seen for the longest time. 0: the first ones stay until the next request, and new ones are not scored.
    const bool df2_extra_lru_ = env_flag("B70_MUSE_DF2_EXTRA_LRU", true);
    // Wave-2W, B70_MUSE_DF2_HEAD_FAST_LL = 1 (default) | 0: under B70_MUSE_DF2_FAST_DRAFT=1 in Lossless, allow the drafter's head
    // projection to use kq_int8 (target verification remains 100% exact 0-ULP). Small rows < min_m stay on SimtXmx.
    const bool df2_head_fast_ll_ = env_flag("B70_MUSE_DF2_HEAD_FAST_LL", true);
    // Wave-2AF, B70_MUSE_DF2_SHADOW_HEAD = 0 (default) | 1, q2 | 2, q1: a 2-bit (357 MB) or 1-bit (179 MB) copy of the head (Q5_K, IQ4_XS or uniform Q4_K) chooses bands of 16
    // rows, and the head itself scores these. Drafts only: a band that the copy misses can cost a draft, never change a token of the target.
    // ..._BM (default 32 with q2 and 64 with q1, 16 .. 128): bands per row. ..._CAP (default 512, 64 .. 512): bands of all rows together. It takes the
    // place of B70_MUSE_DF2_HEAD_TOPK and needs its room on the card on top of 64 MiB, or it stays off.
    const muse::kq::Shadow df2_shadow_mode_ = muse::kq::parse_shadow_mode(std::getenv("B70_MUSE_DF2_SHADOW_HEAD"));
    const int df2_shadow_bm_ = muse::kq::parse_shadow_bm(std::getenv("B70_MUSE_DF2_SHADOW_BM"), df2_shadow_mode_);
    const int df2_shadow_cap_ = muse::kq::parse_shadow_cap(std::getenv("B70_MUSE_DF2_SHADOW_CAP"));
    uint8_t* df2_shadow_buf_ = nullptr;   // belongs to devs_[0], which frees it. Null: off
    // In which of the formats that a shadow can be made of the head is, if in any.
    std::optional<muse::kq::ShadowSrc> df2_shadow_src() const noexcept {
        if (head_.kq_xmx && head_.type == GGML_Q5_K) return muse::kq::ShadowSrc::q5k_kq;
        if (head_.iq_permuted && head_.type == GGML_IQ4_XS) return muse::kq::ShadowSrc::iq4xs_perm;
        if (head_.vnni_packed && head_.type == GGML_Q4_K) return muse::kq::ShadowSrc::q4k_vnni;
        return std::nullopt;
    }
    int df2_shortlist_ = 0;   // parsed only once head_topk is eligible (never breaks Q4_K / disabled configs)
    // B70_MUSE_DDTREE_FILL = 0 (default) | 1: a wide tree uses all its rows, unless B70_MUSE_DDTREE_CUT is set.
    // B70_MUSE_DDTREE_GRAFT = 1 (default) | 0: what followed the last tokens earlier in this context becomes a branch of the tree.
    const bool ddtree_fill_env_ = env_flag("B70_MUSE_DDTREE_FILL", false);
    const bool ddtree_graft_env_ = env_flag("B70_MUSE_DDTREE_GRAFT", true);
    const bool ddtree_cut_explicit_ = [] {
        const char* s = std::getenv("B70_MUSE_DDTREE_CUT");
        return s && *s;
    }();
    float ddtree_cut() const {
        return head_.kq_xmx && wide_tree_active() && ddtree_fill_env_ && !ddtree_cut_explicit_ ? 0.f : ddtree_cut_;
    }
    bool graft_on() const {
        return ddtree_graft_env_ && assistant_ && head_.kq_xmx && (quality_.mode != QualityMode::Lossless || df2_fast_draft_);
    }

    int df2_base_bands_ = 0;                  // 0: no launch that reads bands
    // The bands of 16 rows that the context added to the shortlist, each once, with its skip mask (see Df2HeadTopKArgs).
    // The launch copies its lists from host memory after it returned, so it never gets the lists that touch() and reset() change, but a
    // snapshot of them. propose_with() drains the queue on every path, so a snapshot is long read when the ring comes back to it.
    class Df2ExtraBands {
    public:
        static constexpr int kCap = muse::kq::kDf2HeadMaxExtraBands, kSlots = 4;
        struct View {
            const uint16_t* bands;
            const uint16_t* skip;
            int count;
        };
        void init(int vocab_bands, bool lru) {
            at_.assign(size_t(vocab_bands), kNone);
            lru_ = lru;
            reset();
        }
        bool enabled() const { return !at_.empty(); }
        void reset() {
            std::fill(at_.begin(), at_.end(), kNone);
            count_ = 0;
            newest_ = oldest_ = kNone;
        }
        // pinned counts when the band is new: it then stays until reset().
        void touch(size_t band, uint16_t skip, bool pinned) {
            if (band >= at_.size()) return;
            uint16_t e = at_[band];
            if (e != kNone) {
                if (!lru_ || pinned_[e] || e == newest_) return;
                unlink(e);
            } else {
                if (count_ < kCap) {
                    e = uint16_t(count_++);
                } else {
                    if (!lru_ || oldest_ == kNone) return;
                    e = oldest_;
                    unlink(e);
                    at_[band_[e]] = kNone;
                }
                at_[band] = e;
                band_[e] = uint16_t(band);
                skip_[e] = skip;
                pinned_[e] = pinned;
                if (pinned) return;   // never in the list, so never the oldest
            }
            older_[e] = newest_;
            newer_[e] = kNone;
            (newest_ == kNone ? oldest_ : newer_[newest_]) = e;
            newest_ = e;
        }
        // Valid for the next kSlots - 1 calls.
        View snapshot() {
            slot_ = (slot_ + 1) % kSlots;
            std::copy_n(band_.begin(), count_, ring_[slot_].bands.begin());
            std::copy_n(skip_.begin(), count_, ring_[slot_].skip.begin());
            return {ring_[slot_].bands.data(), ring_[slot_].skip.data(), count_};
        }

    private:
        static constexpr uint16_t kNone = 0xFFFF;
        using List = std::array<uint16_t, size_t(kCap)>;
        struct Slot {
            List bands{}, skip{};
        };
        void unlink(uint16_t e) {
            (newer_[e] == kNone ? newest_ : older_[newer_[e]]) = older_[e];
            (older_[e] == kNone ? oldest_ : newer_[older_[e]]) = newer_[e];
        }
        bool lru_ = true;
        int count_ = 0;
        std::vector<uint16_t> at_;   // [vocab / 16]: the entry of a band
        List band_{}, skip_{}, newer_{}, older_{};   // by entry
        std::array<bool, size_t(kCap)> pinned_{};
        uint16_t newest_ = kNone, oldest_ = kNone;
        std::array<Slot, size_t(kSlots)> ring_{};
        int slot_ = 0;
    };
    Df2ExtraBands df2_extra_bands_;
    // Wave-2U, all empty without a permuted shortlist. Row i of df2_short_head_ is row df2_base_tok_ids_[i] of head_, in the same tiles.
    uint8_t* df2_short_head_ = nullptr;       // both belong to devs_[0]
    uint32_t* df2_base_tok_ids_ = nullptr;
    std::vector<uint8_t> tok_in_base_;        // [vocab]
    std::vector<uint16_t> band_base_mask_;    // [vocab / 16], bit r: token band * 16 + r is in the base
    // The committed tokens, for find_ngram_graft(). history_ belongs to the prompt lookup, which never runs beside an assistant.
    static constexpr size_t kDraftHist = 8192;
    std::vector<int32_t> draft_hist_;         // the last kDraftHist of them count, and up to as many again wait for the next trim

    void record_df2_token(int32_t tok, bool pinned = false) {
        if (!df2_extra_bands_.enabled() || tok < 0 || tok >= cfg_.vocab_size) return;   // the last: a picture
        const size_t band = size_t(tok) / 16;
        if (df2_short_head_ ? tok_in_base_[size_t(tok)] != 0 : band < size_t(df2_base_bands_)) return;
        df2_extra_bands_.touch(band, df2_short_head_ ? band_base_mask_[band] : uint16_t(0), pinned);
    }
    void record_df2_tokens(const int32_t* toks, size_t count) {
        for (size_t i = 0; i < count; ++i) record_df2_token(toks[i]);
    }
    void reset_df2_bands() {
        df2_extra_bands_.reset();
        for (int32_t tok = 200000; tok < 200032; ++tok)   // all special tokens, end of turn among them
            record_df2_token(tok, true);
    }
    // Without init() nothing is recorded: every band is scored, or none.
    void init_df2_bands() {
        const int bands = cfg_.vocab_size / 16;
        df2_base_bands_ = df2_shortlist_ > 0 && df2_shortlist_ < cfg_.vocab_size ? df2_shortlist_ / 64 * 4 : bands;
        if (df2_base_bands_ < bands) df2_extra_bands_.init(bands, df2_extra_lru_);
        reset_df2_bands();
    }

    // Frees what a card allocated since `mark`, unless committed.
    struct DevRollback {
        DeviceContext& dev;
        size_t mark, used;
        bool committed = false;
        void release() {
            if (committed || dev.allocs.size() == mark) return;
            dev.q.wait();
            while (dev.allocs.size() > mark) {
                sycl::free(dev.allocs.back(), dev.ctx);
                dev.allocs.pop_back();
            }
            dev.total_vram_bytes = used;
        }
        ~DevRollback() {
            if (committed || dev.allocs.size() == mark) return;
            try {
                release();
            } catch (...) {
                dev.dma_completion_unknown = true;
            }
        }
    };
    // The shadow of head_ for df2_shadow_mode_, in at most `budget` bytes with 64 MiB to spare. False: nothing is left allocated, and `why`.
    bool init_df2_shadow(size_t budget, std::string& why) {
        auto& d = devs_[0];
        const auto src = df2_shadow_src();
        if (!src || !muse::kq::shadow_shape_ok(df2_shadow_mode_, head_.N, head_.K)) return why = "no shadow for the shape of this head", false;
        const size_t bytes = muse::kq::shadow_bytes(df2_shadow_mode_, head_.N, head_.K), spare = size_t(64) << 20;
        if (budget < bytes + spare)
            return why = "needs " + std::to_string((bytes + spare) >> 20) + " MiB, " + std::to_string(budget >> 20) + " MiB left. " +
                         (host_embed_ ? "Reduce --ctx" : "B70_MUSE_HOST_EMBED=1 or a smaller --ctx makes room"), false;
        DevRollback rollback{d, d.allocs.size(), d.total_vram_bytes};
        try {
            uint8_t* const buf = d.alloc_dev_aligned<uint8_t>(256, bytes);
            const bool ok = muse::shadow::build_shadow(d.q, *src, df2_shadow_mode_, head_.ptr, head_.N, head_.K, buf);
            d.q.wait_and_throw();
            if (!ok) {
                rollback.release();
                return why = "the build refused this head", false;
            }
            df2_shadow_buf_ = buf;
            rollback.committed = true;
            return true;
        } catch (const sycl::exception& e) {
            if (e.code() != sycl::errc::memory_allocation) throw;
            why = e.what();
        } catch (const std::bad_alloc& e) {
            why = e.what();
        } catch (const std::runtime_error& e) {   // alloc_dev(): no room, and nothing was submitted
            why = e.what();
        }
        rollback.release();
        return false;
    }

    // The ranking for df2_shortlist_, or "": `why` says what is missing.
    static std::string find_df2_freq_file(std::string& why) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const char* const s = std::getenv("B70_MUSE_DF2_HEAD_FREQ_FILE");
        const std::string wanted = s ? s : "";
        std::string lower = wanted;
        for (char& c : lower) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (lower == "none") return why = "B70_MUSE_DF2_HEAD_FREQ_FILE=none", "";
        if (!wanted.empty()) {
            if (fs::is_regular_file(wanted, ec)) return wanted;
            return why = "cannot read " + wanted, "";
        }
        std::vector<fs::path> at;
        if (const std::string exe_s = b70::executable_path(); !exe_s.empty()) {
            const fs::path exe(exe_s);
            if (exe.has_parent_path()) {
                at.push_back(exe.parent_path() / "../share/muse-vocab-freq.txt");
                at.push_back(exe.parent_path() / "../../arcane/share/muse-vocab-freq.txt");
            }
        }
        at.push_back("arcane/share/muse-vocab-freq.txt");
        for (const auto& p : at)
            if (fs::is_regular_file(p, ec)) return p.lexically_normal().string();
        return why = "no muse-vocab-freq.txt", "";
    }
    // Copies the most frequent rows of the head. False: `why` says why not, nothing was allocated and the shortlist stays the first rows.
    // budget: device bytes no later allocation counts on. auto_rows: the most rows of kAutoRows that fit.
    bool init_df2_short_head(bool auto_rows, size_t budget, std::string& why) {
        static constexpr int kAutoRows[] = {49152, 30720};
        const std::string path = find_df2_freq_file(why);
        if (path.empty()) return false;
        if ((head_.type != GGML_Q5_K && head_.type != GGML_Q6_K) || head_.N != cfg_.vocab_size || head_.K != cfg_.n_embd)
            return why = "the head is not a whole Q5_K / Q6_K matrix", false;
        if (!auto_rows) return copy_df2_short_head(path, df2_shortlist_ / 64 * 64, budget, why);
        std::string refused;
        for (const int rows : kAutoRows) {
            bool file_err = false;
            if (copy_df2_short_head(path, rows, budget, why, &file_err)) {
                std::fprintf(stderr, "[Muse] df2_head_topk shortlist: auto took %d rows%s%s\n", rows, refused.empty() ? "" : ", not ", refused.c_str());
                return true;
            }
            refused += (refused.empty() ? "" : "; ") + std::to_string(rows) + ": " + why;
            if (file_err) break;
        }
        why = refused;
        return false;
    }
    // The same for one number of rows, a multiple of 64.
    bool copy_df2_short_head(const std::string& path, int rows, size_t budget, std::string& why, bool* file_err = nullptr) {
        muse::kq::Df2BaseTokens base;
        try {
            std::ifstream in(path);
            if (!in) {
                if (file_err) *file_err = true;
                return why = "cannot open " + path, false;
            }
            if (!muse::kq::read_df2_base_tokens(in, cfg_.vocab_size, rows, base)) {
                if (file_err) *file_err = true;
                return why = "no token ids in " + path, false;
            }
        } catch (const std::bad_alloc&) {
            return why = "host out of memory parsing " + path, false;
        }
        auto& d = devs_[0];
        const size_t bytes = muse::kq::weight_bytes(head_.type, rows, head_.K), id_bytes = base.ids.size() * sizeof(uint32_t);
        if (bytes + id_bytes > budget)
            return why = "needs " + std::to_string((bytes + id_bytes) >> 20) + " MiB, " + std::to_string(budget >> 20) + " MiB left", false;
        const size_t mark = d.allocs.size(), used = d.total_vram_bytes;
        DevRollback rollback{d, mark, used};
        uint32_t* ids = nullptr;
        uint8_t* w = nullptr;
        try {
            try {
                d.allocs.reserve(d.allocs.size() + 2);
                ids = d.alloc_dev<uint32_t>(base.ids.size());
                w = d.alloc_dev<uint8_t>(bytes);
            } catch (const std::runtime_error& e) {
                // alloc_dev() throws std::runtime_error for reserve-limit or null allocations before submitting work.
                rollback.release();
                return why = e.what(), false;
            } catch (const std::bad_alloc&) {
                rollback.release();
                return why = "host out of memory reserving device tracking", false;
            }
            auto ids_src = std::make_shared<std::vector<uint32_t>>(std::move(base.ids));
            muse::HostSourceCopyGuard ids_guard(ids_src, [&d] { d.q.wait(); }, &d.dma_completion_unknown,
                                                &muse::DmaQuarantine::global(), d.quarantine_ctx_id);
            d.q.memcpy(ids, ids_src->data(), id_bytes);
            ids_guard.mark_submitted();
            const bool ok = muse::kq::gather_rows(d.q, head_.type, head_.ptr, head_.N, head_.K, ids, rows, w);
            d.q.wait_and_throw();   // before ids_src goes
            ids_guard.mark_completed();
            if (!ok) {
                rollback.release();
                return why = "rows refused", false;
            }
            tok_in_base_ = std::move(base.in_base);
            band_base_mask_ = std::move(base.band_mask);
            df2_short_head_ = w;
            df2_base_tok_ids_ = ids;
            rollback.committed = true;
        } catch (const sycl::exception& e) {
            if (e.code() != sycl::errc::memory_allocation) throw;
            rollback.release();
            return why = e.what(), false;
        } catch (const std::bad_alloc& e) {
            rollback.release();
            return why = e.what(), false;
        }
        df2_shortlist_ = rows;
        std::fprintf(stderr, "[Muse] df2_head_topk shortlist: permuted by %s, base_rows=%d (%d from the file, %d padded), +%zu bytes (%.1f MiB) VRAM\n",
                     path.c_str(), rows, base.from_file, rows - base.from_file, bytes + id_bytes, double(bytes + id_bytes) / double(1u << 20));
        return true;
    }
    // Tokens that are in the K/V now: prompt chunks, restored prompts and accepted drafts.
    void record_draft_context(const int32_t* toks, size_t count) {
        if (!assistant_) return;
        record_df2_tokens(toks, count);
        if (pl_bypass_env_)   // every token, whatever graft_on() says: the entries stand for positions
            for (size_t i = 0; i < count; ++i)
                pl_bypass_.record(muse::hc_plan::sanitize_lookup_token(toks[i]));
        if (!graft_on()) return;
        if (count > kDraftHist) toks += count - kDraftHist, count = kDraftHist;
        draft_hist_.reserve(2 * kDraftHist + 1);   // and the anchor in find_graft()
        if (draft_hist_.size() + count > 2 * kDraftHist)
            draft_hist_.erase(draft_hist_.begin(), draft_hist_.end() - std::ptrdiff_t(kDraftHist - count));
        for (size_t i = 0; i < count; ++i)
            draft_hist_.push_back(muse::hc_plan::sanitize_lookup_token(toks[i]));
    }
    void reset_draft_context() {
        reset_df2_bands();
        draft_hist_.clear();
        if (pl_bypass_env_) pl_bypass_.reset();
    }
    // A draft for the step at pos_ from beyond the drafter's window, into out[0 .. ]. 0: the drafter's turn.
    int find_bypass(int32_t anchor, int max_k, int32_t* out) {
        if (pl_bypass_.base_pos_ + int(pl_bypass_.hist_.size()) != pos_)
            throw std::logic_error("Muse: the prompt lookup history is not at the K/V position");
        muse::df2::WindowBypassHit hit;
        if (!pl_bypass_.probe(pos_, anchor, max_k, cfg_.vocab_size, hit)) return 0;
        // probe() also reports a match that a special token or a picture follows at once. Without a draft that is no bypass step, and
        // the next match has to be as long as a first one.
        if (hit.count < 1) {
            pl_bypass_.observe_accept(0);
            return 0;
        }
        std::copy_n(hit.tokens, hit.count, out);
        return hit.count;
    }
    int find_graft(int32_t anchor, int max_len, int32_t* out) {
        if (!graft_on() || draft_hist_.empty()) return 0;
        // The anchor is not committed yet. With it in place the search cannot mistake an equal token before it for the anchor.
        draft_hist_.push_back(anchor);
        const size_t len = std::min(draft_hist_.size(), kDraftHist + 1);
        const int n = muse::df2::find_ngram_graft(draft_hist_.data() + (draft_hist_.size() - len), len, anchor, max_len, out);
        draft_hist_.pop_back();
        return n;
    }

    void apply_ddtree_policy() {
        ddtree_active_ = muse::df2::ddtree_enabled(int(quality_.mode), ddtree_env_.c_str());
        if (ll_adapt_env_ && has_kq_or_q8p_target_ && quality_.mode == QualityMode::Lossless && spec_k_ != 0 &&
            !spec_explicit_ && adapt_env_.empty() && (ddtree_env_.empty() || ddtree_env_ == "auto"))
            ddtree_active_ = true;
        ddtree_nodes_cfg_ = ddtree_nodes_override_ ? ddtree_nodes_override_
                                                  : (spec_explicit_ ? std::max(spec_k_, depth_hi_) : std::max(7, depth_hi_));
    }
#endif
    bool spec_stats_ = false;
    struct SpecStats {
        int steps = 0, guessed = 0, kept = 0;
        int tree_steps = 0, tree_branch_hits = 0, wide_clipped_steps = 0;
        int bypass_steps = 0, bypass_guessed = 0, bypass_kept = 0;   // also in the three totals above
        int stepk_sw = 0, stepk_gears[3] = {};                       // steps that StepKCalib saw, at depth 3, 7, 15
        int through[muse::df2::max_rows] = {};
    } stats_;
    std::vector<int32_t> history_;
    HostPrefixCache hc_cache_;
    // B70_MUSE_RAM_INTEGRITY=0: snapshots are restored unchecked. B70_RAM_INTEGRITY_STRICT=1: a damaged one is an error, not a miss.
    const bool hc_ram_integrity_ = env_flag("B70_MUSE_RAM_INTEGRITY", true);
    const bool hc_ram_strict_ = env_flag("B70_RAM_INTEGRITY_STRICT", false);
    ram_integrity::HostKvChecksumSidecar hc_sidecar_;   // digests of the snapshots in hc_cache_
    uint32_t vision_epoch_ = 1;   // decode_wire_req bits [2..31]; 0 is reserved for text-only keys
    bool hc_oversize_warned_ = false;
    const bool hc_pinned_stage_env_ = env_flag("B70_MUSE_HC_PINNED_STAGE", false);
    uint8_t* hc_stage_[2] = {nullptr, nullptr};   // lazy 2x32 MiB malloc_host on rank 0; never in DeviceContext::allocs
    bool hc_stage_init_tried_ = false;
    bool hc_serve_mode_ = false, hc_logged_ = false, hc_warned_ = false, hc_hist_ok_ = true;
    const bool hc_stats_ = env_flag("B70_HOST_CACHE_STATS", false);
    std::vector<int32_t> hc_hist_;
    PrefillCacheStats hc_last_{};
    size_t hc_last_prompt_snapshot_len_ = 0;   // saved or restored prompt entry that finish_request() must not evict. 0: none
#ifndef B70_XE_LPG
    // Wave-P1B, several slots only, one element per slot. The snapshots are those of one slot, so WR can load one into any other.
    PrefixLcpTracker prefix_lcp_;                      // prompts seen by WR. Survives reset(), as hc_cache_ does
    std::vector<std::vector<int32_t>> slot_hc_hist_;   // the tokens behind the K/V of the slot, whoever wrote them (WC, W, WR, F)
    std::vector<uint8_t> slot_hc_hist_ok_;             // 0: unknown until the slot restarts
    std::vector<int> slot_lcp_target_;                 // save a checkpoint when the slot holds as many tokens. 0: none
    std::vector<size_t> slot_lcp_saved_;               // length of the entry this prompt restored or saved
    std::vector<uint8_t> slot_lcp_armed_;              // a WR, and no chunk since
    std::vector<int> slot_restore_floor_;              // first ring row that the last WR loaded. 0: the slot has every row it wrote
    // Serve `WS`. The histories hold the tokens of the slot while its sampling is active, and are empty otherwise.
    std::vector<sampler::SamplingParams> slot_sampling_;
    std::vector<std::vector<int32_t>> slot_sampling_history_;
#endif

    bool hc_active() const noexcept { return hc_cache_.enabled(); }
    // Whether the CLI can reach the calls of muse_wide_cache_api.hpp (WR, WS). The pack ABI has no hook for them.
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
    static constexpr bool kWideSlotApi = true;
#else
    static constexpr bool kWideSlotApi = false;
#endif
    // parse_host_cache_env() turns the cache off for several slots, which most graphs cannot restore. These can.
    int hc_env_slots() const noexcept { return (kWideSlotApi && slots_ > 1 && tp_ == 1 && !assistant_) ? 1 : slots_; }
    void init_host_cache() {
        const HostCacheEnvConfig ec = parse_host_cache_env(hc_env_slots(), hc_serve_mode_);
        if (!hc_warned_) {
            if (ec.invalid_flag)
                std::fprintf(stderr, "[Muse] unknown B70_HOST_CACHE=%s; using auto\n", ec.raw_flag.c_str());
            if (ec.invalid_mb_flag)
                std::fprintf(stderr, "[Muse] invalid B70_HOST_CACHE_MB=%s; using default 1024 MiB\n", ec.raw_mb_flag.c_str());
            if (ec.invalid_min_flag)
                std::fprintf(stderr, "[Muse] invalid B70_HOST_CACHE_MIN=%s; using default 16 tokens\n", ec.raw_min_flag.c_str());
            hc_warned_ = ec.invalid_flag || ec.invalid_mb_flag || ec.invalid_min_flag;
        }
        hc_cache_.configure(ec.enabled, ec.max_bytes, ec.min_tokens);
        if (!hc_cache_.enabled()) {
            hc_last_prompt_snapshot_len_ = 0;
            hc_hist_.clear();
            hc_sidecar_.clear();
        }
        if (hc_cache_.enabled() && !hc_logged_) {
            hc_logged_ = true;
            std::fprintf(stderr, "[Muse] Host prefix cache enabled (budget=%zu MiB, min_tokens=%zu, pageable ring)\n",
                         hc_cache_.max_bytes() >> 20, hc_cache_.min_tokens());
            std::fprintf(stderr, "[Muse] ram_integrity=%d strict=%d (checksums of the saved K/V)\n", int(hc_ram_integrity_),
                         int(hc_ram_integrity_ && hc_ram_strict_));
        }
    }
    bool insert_hc_snapshot(HostCacheEntry&& entry, size_t protect = 0) {
        return hc_ram_integrity_ ? ram_integrity::insert_with_digests(hc_sidecar_, hc_cache_, std::move(entry), protect)
                                 : hc_cache_.insert(std::move(entry), protect);
    }
    // Every hit passes here before its first byte goes to a card. Null: a miss, or a snapshot that changed in memory and is now gone.
    const HostCacheEntry* checked_hc_hit(const HostCacheEntry* hit) {
        if (!hit || !hc_ram_integrity_) return hit;
        return ram_integrity::hit_is_intact(hc_sidecar_, hc_cache_, *hit, "muse", hc_ram_strict_) ? hit : nullptr;
    }
    // The mode in the key also covers the int8 and XMX attention kernels: the target never runs them in Lossless, and the rest follows from
    // the mode and from B70_MUSE_INT8_*, B70_MUSE_FA2_128 and B70_MUSE_GQA16_XMX, which are fixed for the life of the graph and of this cache
    // in its memory. So is B70_MUSE_DF2_FAST_DRAFT, which changes the drafter's K/V only. B70_MUSE_FA2_128_EXACT changes no bit.
    HostCacheKey hc_key(uint32_t vision_epoch = 0) const noexcept {
        HostCacheKey k{};
        k.quality_mode = int(quality_.mode);
        k.q8_kv = quality_.q8_kv;
        k.moe_top_k = tp_;
        k.has_df2 = (assistant_ != nullptr);
        k.xebit4_int8 = vnni_repack_;
#ifndef B70_XE_LPG
        k.esimd_hc_up = uniform_prefill_ && prefill_xmx_enabled(muse::kPrefill);
        k.bf16_wire = (vnni_planes() == 1) || (gather_ && tp_bf16_active() && gather_->gpu_mailbox_available());
        k.decode_wire_req = muse::hc_plan::key_bits(gather_ && tp_megatron_active(), false);
#endif
        k.decode_wire_req |= muse::hc_plan::key_bits(false, hybrid_kv_);
        k.decode_wire_req = muse::hc_plan::with_vision_epoch(k.decode_wire_req, vision_epoch);
        return muse::fp4kv::fp4_hc_key_fields(k, global_fp4_.has_value());
    }

    // B70_PROF=1: GPU time by section on card 0, printed to stderr after every request. Otherwise every scope below is a
    // test of one null pointer. Diagnostics only: the queue keeps its events and some sections add barriers.
    ProfAccum prof_prefill_{"muse_prefill"}, prof_decode_{"muse_decode"};
    ProfAccum* prof_ = nullptr;   // of the running step
    void prof_report() {
        for (ProfAccum* a : {&prof_prefill_, &prof_decode_}) {
            if (!a->on) continue;
            a->report(stderr);
            a->reset_all();
        }
    }
    // One prompt chunk or one decode step.
    struct ProfStep {
        MuseGlimmerGraph& g;
        ProfAccum* acc = nullptr;
        int tokens = 0;
        double t0 = 0.0;
        ProfStep(MuseGlimmerGraph& graph, ProfAccum& a, int n) : g(graph), tokens(n) {
            if (!a.on || g.prof_) return;
            acc = g.prof_ = &a;
            t0 = now_s();
        }
        ~ProfStep() {
            if (!acc) return;
            g.prof_ = nullptr;
            try {
                g.devs_[0].q.wait();
                acc->collect((now_s() - t0) * 1e3, tokens);
            } catch (...) {
                acc->pending.clear();
            }
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };
    // Consecutive sections of a step. Kernels report themselves through prof_emit; span() is for launchers that do not and
    // takes the time between two barriers.
    struct ProfScope {
        sycl::queue& q;
        ProfAccum* const acc;
        std::optional<ScopedProfSink> sink;
        std::optional<sycl::event> first;
        const char* label = nullptr;
        ProfScope(sycl::queue& queue, ProfAccum* a) : q(queue), acc(a) {}
        void next(const char* name, size_t bytes = 0) {
            if (!acc) return;
            end();
            sink.emplace(acc, name, double(bytes));
        }
        void span(const char* name) {
            if (!acc) return;
            end();
            label = name;
            first = q.ext_oneapi_submit_barrier();
        }
        void end() {
            if (!acc) return;
            sink.reset();
            if (!first) return;
            acc->add_sync_pair(label, *first, q.ext_oneapi_submit_barrier(), 0.0, /*count_in_busy=*/true);
            first.reset();
        }
        ~ProfScope() {
            try { end(); } catch (...) {}
        }
        ProfScope(const ProfScope&) = delete;
        ProfScope& operator=(const ProfScope&) = delete;
    };
    template<class Fn>
    static void visit_layer_kv(const Layer& w, muse::fp4kv::KvFmt fmt, const muse::fp4kv::GlobalFp4& global_fp4, int pos, int kv_dim, int cap, Fn&& fn) {
        const bool swa = w.plan.window > 0;
        const muse::hc_plan::RingSlicePlan sp = swa
            ? muse::hc_plan::plan_swa_slice(pos, w.plan.window, cap)
            : muse::hc_plan::RingSlicePlan{0, pos, 0, pos, 0};
        if (sp.rows <= 0) return;
        const size_t q8_row = size_t(kv_dim);
        const size_t sc_row = size_t(kv_dim / 32) * sizeof(sycl::half);
        const size_t f16_row = size_t(kv_dim) * sizeof(sycl::half);
        auto emit_plane = [&](void* base, size_t row_bytes) {
            uint8_t* p = static_cast<uint8_t*>(base);
            fn(p + size_t(sp.s0) * row_bytes, swa ? p + size_t(cap + sp.s0) * row_bytes : nullptr,
               size_t(sp.first) * row_bytes);
            if (sp.second > 0)
                fn(p, swa ? p + size_t(cap) * row_bytes : nullptr, size_t(sp.second) * row_bytes);
        };
        if (fmt == muse::fp4kv::KvFmt::Fp4) {
            const size_t codes = muse::fp4kv::fp4_code_bytes(kv_dim), scales = muse::fp4kv::fp4_scale_bytes(kv_dim, *global_fp4);
            emit_plane(w.k_fp4, codes);
            emit_plane(w.k_fp4_sc, scales);
            emit_plane(w.v_fp4, codes);
            emit_plane(w.v_fp4_sc, scales);
        } else if (fmt == muse::fp4kv::KvFmt::Q8) {
            emit_plane(w.k_q8, q8_row);
            emit_plane(w.k_sc, sc_row);
            emit_plane(w.v_q8, q8_row);
            emit_plane(w.v_sc, sc_row);
        } else {
            emit_plane(w.keys, f16_row);
            emit_plane(w.values, f16_row);
        }
    }
    // Lazily allocate 2x32 MiB pinned host USM on rank 0's queue/context. Never registered in DeviceContext::allocs
    // (0 B VRAM and no double free: device.hpp owns only its own device pointers). Non-copyable/non-movable graph owns them.
    bool ensure_hc_stage() {
        if (!hc_pinned_stage_env_ || devs_.empty()) return false;
        if (hc_stage_[0] && hc_stage_[1]) return true;
        if (hc_stage_init_tried_) return false;
        hc_stage_init_tried_ = true;
        const sycl::context ctx = devs_[0].q.get_context();
        uint8_t* a = nullptr;
        uint8_t* b = nullptr;
        try {
            a = sycl::malloc_host<uint8_t>(muse::hc_plan::kHcStageBytes, devs_[0].q);
            if (a) b = sycl::malloc_host<uint8_t>(muse::hc_plan::kHcStageBytes, devs_[0].q);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Muse] HC pinned staging unavailable (%s); using direct q.memcpy\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "[Muse] HC pinned staging unavailable (host allocation exception); using direct q.memcpy\n");
        }
        if (!a || !b) {
            for (uint8_t* p : {a, b}) {
                if (p) { try { sycl::free(p, ctx); } catch (...) {} }
            }
            return false;
        }
        hc_stage_[0] = a;
        hc_stage_[1] = b;
        return true;
    }

    struct HcIoPiece {
        uint8_t* dev = nullptr;
        uint8_t* dev_twin = nullptr;   // restore-only mirror destination; save never reads/writes it
        size_t host_off = 0;
        size_t bytes = 0;
    };

    void collect_hc_io_pieces(int r, int pos, bool restore, std::vector<HcIoPiece>& bulk,
                              std::vector<HcIoPiece>& swa, size_t expected_target_bytes) {
        bulk.clear();
        swa.clear();
        bulk.reserve(ranks_[size_t(r)].layers.size() * 2);
        swa.reserve(ranks_[size_t(r)].layers.size() * 4);
        size_t off = 0;
        const int kv_dim = ranks_[size_t(r)].layout.heads.kv_dim_loc;
        for (const Layer& w : ranks_[size_t(r)].layers) {
            const bool is_swa = w.plan.window > 0;
            visit_layer_kv(w, layer_kv_fmt(w.plan), global_fp4_, pos, kv_dim, ring_.cap,
                [&](uint8_t* primary, uint8_t* twin, size_t bytes) {
                    if (bytes == 0) return;
                    if (off > expected_target_bytes || bytes > expected_target_bytes - off)
                        throw std::logic_error(restore ? "Muse HC: restore target size drift"
                                                      : "Muse HC: snapshot target size drift");
                    HcIoPiece piece{primary, restore ? twin : nullptr, off, bytes};
                    (is_swa ? swa : bulk).push_back(piece);
                    off += bytes;
                });
        }
        if (off != expected_target_bytes)
            throw std::logic_error(restore ? "Muse HC: restore target size drift"
                                          : "Muse HC: snapshot target size drift");
    }

    // DeviceContext queues are in-order: the last submitted slice's event for a slot completes every
    // slice of that chunk. Zero heap allocation here, so direct fallback never follows a partial DMA fault.
    template <bool Restore, class HostPtr>
    void run_hc_staged_plan(sycl::queue& q, const std::vector<HcIoPiece>& pieces,
                            const muse::hc_plan::HcStagePlan& plan, HostPtr host_blob, size_t host_capacity) {
        using namespace muse::hc_plan;
        const size_t nc = plan.chunks.size();
        if (!nc) return;
        if (!host_blob || !hc_stage_[0] || !hc_stage_[1])
            throw std::logic_error("Muse HC: null staging buffer");
        sycl::event ev[2];
        bool pending[2] = {false, false};
        size_t next_drain = 0;
        auto submit_dma = [&](size_t ci, int s) {
            const HcStageChunk& ch = plan.chunks[ci];
            for (size_t j = 0; j < ch.slice_count; ++j) {
                const HcStageSlice& sl = plan.slices[ch.first_slice + j];
                if (sl.piece >= pieces.size() || !pieces[sl.piece].dev ||
                    sl.piece_off > pieces[sl.piece].bytes || sl.bytes > pieces[sl.piece].bytes - sl.piece_off ||
                    sl.stage_off > kHcStageBytes || sl.bytes > kHcStageBytes - sl.stage_off)
                    throw std::logic_error("Muse HC: staging DMA slice bounds exceeded");
                uint8_t* const st = hc_stage_[s] + sl.stage_off;
                uint8_t* const dp = pieces[sl.piece].dev + sl.piece_off;
                if constexpr (Restore) {
                    ev[s] = q.memcpy(dp, st, sl.bytes);
                    if (pieces[sl.piece].dev_twin)
                        ev[s] = q.memcpy(pieces[sl.piece].dev_twin + sl.piece_off, st, sl.bytes);
                } else {
                    ev[s] = q.memcpy(st, dp, sl.bytes);
                }
            }
        };
        if constexpr (Restore) {
            // Overwrite of slot s waits only its own prior DMA; CPU gather into slot s overlaps slot s^1's H2D DMA.
            for (size_t ci = 0; ci < nc; ++ci) {
                const int s = int(ci & 1u);
                if (pending[s]) { ev[s].wait_and_throw(); pending[s] = false; }
                stage_chunk_from_host(plan, ci, hc_stage_[s], kHcStageBytes, pieces, host_blob, host_capacity);
                submit_dma(ci, s);
                pending[s] = true;
            }
            for (int s = 0; s < 2; ++s)
                if (pending[s]) { ev[s].wait_and_throw(); pending[s] = false; }
        } else {
            // DMA chunk ci into slot s overlaps CPU scatter of chunk ci-1 from slot s^1; per-slot event wait (no queue-wide stall).
            for (size_t ci = 0; ci < nc; ++ci) {
                const int s = int(ci & 1u);
                if (pending[s]) { ev[s].wait_and_throw(); pending[s] = false; }
                submit_dma(ci, s);
                pending[s] = true;
                while (next_drain < ci) {
                    const int ps = int(next_drain & 1u);
                    if (pending[ps]) { ev[ps].wait_and_throw(); pending[ps] = false; }
                    stage_chunk_to_host(plan, next_drain, hc_stage_[ps], kHcStageBytes, pieces, host_blob, host_capacity);
                    ++next_drain;
                }
            }
            while (next_drain < nc) {
                const int ps = int(next_drain & 1u);
                if (pending[ps]) { ev[ps].wait_and_throw(); pending[ps] = false; }
                stage_chunk_to_host(plan, next_drain, hc_stage_[ps], kHcStageBytes, pieces, host_blob, host_capacity);
                ++next_drain;
            }
        }
    }

    // The target's K/V rows of positions [0, pos) on rank r to `dst`, and from `src` with the ring's twins: `target_bytes` of
    // rank_snapshot_bytes(). In a SlotView they are those of its slot.
    void download_hc_target(int r, int pos, uint8_t* dst, size_t target_bytes) {
        auto& q = devs_[size_t(r)].q;
        const bool use_stage = hc_pinned_stage_env_ && ensure_hc_stage();
        if (use_stage && r == 0 && q.is_in_order() && !devs_[size_t(r)].discard_events) {
            try {
                std::vector<HcIoPiece> bulk, swa;
                collect_hc_io_pieces(r, pos, false, bulk, swa, target_bytes);
                const auto bulk_plan = muse::hc_plan::make_bulk_stage_plan(bulk);
                const auto swa_plan = muse::hc_plan::make_packed_stage_plan(swa);
                if (!muse::hc_plan::validate_stage_plan(bulk, bulk_plan) ||
                    !muse::hc_plan::validate_stage_plan(swa, swa_plan))
                    throw std::logic_error("Muse HC: invalid save staging plan");
                with_host_cache_copy_batch(q, [&] {
                    run_hc_staged_plan<false>(q, bulk, bulk_plan, dst, target_bytes);
                    run_hc_staged_plan<false>(q, swa, swa_plan, dst, target_bytes);
                });
                return;
            } catch (const std::bad_alloc&) {
                // Clean recopy of the full target region into this rank's private blob below.
            }
        }
        // B70_MUSE_HC_PINNED_STAGE=0 (or unavailable staging) rollback: exact original direct q.memcpy path.
        size_t off = 0;
        with_host_cache_copy_batch(q, [&] {
            const int kv_dim = ranks_[size_t(r)].layout.heads.kv_dim_loc;
            for (const Layer& w : ranks_[size_t(r)].layers) {
                visit_layer_kv(w, layer_kv_fmt(w.plan), global_fp4_, pos, kv_dim, ring_.cap,
                    [&](uint8_t* primary, uint8_t*, size_t bytes) {
                        q.memcpy(dst + off, primary, bytes);
                        off += bytes;
                    });
            }
        });
        if (off != target_bytes)
            throw std::logic_error("Muse HC: snapshot target size drift");
    }
    void upload_hc_target(int r, int pos, const uint8_t* src, size_t target_bytes) {
        auto& q = devs_[size_t(r)].q;
        const int kv_dim = ranks_[size_t(r)].layout.heads.kv_dim_loc;
        // Poison writes only non-live stale rows; safe after all live rows of the layer (and twins) are restored.
        const auto poison = [&](const Layer& w) {
            if (ring_.poison == gemma4_ring::PoisonOld::Off || w.plan.window <= 0) return;
            const bool lq8 = layer_q8_kv(w.plan);
            void* k_buf = lq8 ? static_cast<void*>(w.k_q8) : static_cast<void*>(w.keys);
            void* v_buf = lq8 ? static_cast<void*>(w.v_q8) : static_cast<void*>(w.values);
            gemma4_ring::launch_poison(q, ring_.poison, lq8, k_buf, v_buf,
                                       w.k_sc, w.v_sc, pos - 1, 1, w.plan.window, ring_.cap, kv_dim);
        };
        const bool use_stage = hc_pinned_stage_env_ && ensure_hc_stage();
        if (use_stage && r == 0 && q.is_in_order() && !devs_[size_t(r)].discard_events) {
            try {
                std::vector<HcIoPiece> bulk, swa;
                collect_hc_io_pieces(r, pos, true, bulk, swa, target_bytes);
                const auto bulk_plan = muse::hc_plan::make_bulk_stage_plan(bulk);
                const auto swa_plan = muse::hc_plan::make_packed_stage_plan(swa);
                if (!muse::hc_plan::validate_stage_plan(bulk, bulk_plan) ||
                    !muse::hc_plan::validate_stage_plan(swa, swa_plan))
                    throw std::logic_error("Muse HC: invalid restore staging plan");
                with_host_cache_copy_batch(q, [&] {
                    run_hc_staged_plan<true>(q, bulk, bulk_plan, src, target_bytes);
                    run_hc_staged_plan<true>(q, swa, swa_plan, src, target_bytes);
                    for (const Layer& w : ranks_[size_t(r)].layers) poison(w);
                });
                return;
            } catch (const std::bad_alloc&) {
            }
        }
        // B70_MUSE_HC_PINNED_STAGE=0 (or unavailable staging) rollback: exact original direct q.memcpy path.
        size_t off = 0;
        with_host_cache_copy_batch(q, [&] {
            for (const Layer& w : ranks_[size_t(r)].layers) {
                visit_layer_kv(w, layer_kv_fmt(w.plan), global_fp4_, pos, kv_dim, ring_.cap,
                    [&](uint8_t* primary, uint8_t* twin, size_t bytes) {
                        q.memcpy(primary, src + off, bytes);
                        if (twin) q.memcpy(twin, src + off, bytes);
                        off += bytes;
                    });
                poison(w);
            }
        });
        if (off != target_bytes)
            throw std::logic_error("Muse HC: restore target size drift");
    }

    // protected_prefix_len > 0 names a saved prefix of this sequence that eviction for this save must not remove.
    bool save_host_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        if (!supports_host_prefill() || !hc_hist_ok_ || pos_ <= 0 || pos_ > ctx_ ||
            size_t(pos_) < hc_cache_.min_tokens() || hc_hist_.size() != size_t(pos_))
            return false;
        if (assistant_ && assistant_->committed() != pos_) return false;
        const bool image_bearing = muse::hc_plan::first_picture_token(hc_hist_) < hc_hist_.size();
        const HostCacheKey key = hc_key(image_bearing ? vision_epoch_ : 0);
        std::vector<size_t> rank_target_bytes(size_t(tp_), 0);
        std::vector<size_t> rank_total_bytes(size_t(tp_), 0);
        size_t df2_bytes = 0, total = 0;
        HostCacheEntry entry;
        try {
            if (assistant_) df2_bytes = assistant_->host_cache_bytes(pos_);
            for (int r = 0; r < tp_; ++r) {
                const size_t tb = muse::hc_plan::rank_snapshot_bytes(cfg_, ranks_[size_t(r)].layout, pos_, quality_.q8_kv, false, 0, hybrid_kv_, global_fp4_);
                const size_t rb = tb + (r == 0 ? df2_bytes : 0);
                if (rb < tb || rb > std::numeric_limits<size_t>::max() - total) return false;
                rank_target_bytes[size_t(r)] = tb;
                rank_total_bytes[size_t(r)] = rb;
                total += rb;
            }
            const size_t budget = hc_cache_.max_bytes();
            bool oversize = (total > budget);
            size_t peak_bytes = total;
            for (int r = 0; r < tp_; ++r) {
                const size_t tb = rank_target_bytes[size_t(r)], rb = rank_total_bytes[size_t(r)];
                if (tb > budget || rb > budget) oversize = true;
                peak_bytes = std::max(peak_bytes, rb);
            }
            if (oversize && !hc_oversize_warned_) {
                hc_oversize_warned_ = true;
                size_t suggest_mb = 1024;
                while (suggest_mb < (size_t(1) << 20) && (suggest_mb << 20) < peak_bytes) suggest_mb <<= 1;
                std::fprintf(stderr,
                             "[Muse] Host prefix cache oversize skip: rank0_total=%.1f MiB (target=%.1f MiB + df2=%.1f MiB), "
                             "total=%.3f GiB exceeds B70_HOST_CACHE_MB=%zu; set B70_HOST_CACHE_MB>=%zu to cache it\n",
                             double(rank_total_bytes[0]) / double(1u << 20),
                             double(rank_target_bytes[0]) / double(1u << 20),
                             double(df2_bytes) / double(1u << 20),
                             double(total) / double(size_t(1) << 30),
                             budget >> 20, suggest_mb);
            }
            const size_t ov_before = hc_cache_.skips_oversize();
            const size_t pr_before = hc_cache_.skips_protected();
            if (!hc_cache_.prepare_slot(key, hc_hist_.data(), hc_hist_.size(), total, next_tok, protected_prefix_len)) {
                if (already_present && total > 0 &&
                    hc_cache_.skips_oversize() == ov_before && hc_cache_.skips_protected() == pr_before)
                    *already_present = true;
                return false;
            }
            entry.key = key;
            entry.tokens = hc_hist_;
            entry.next_tok = next_tok;
            entry.df2_valid_from = assistant_ ? assistant_->valid_from() : 0;
            entry.rank_blobs.resize(size_t(tp_));
            for (int r = 0; r < tp_; ++r) {
                entry.rank_blobs[size_t(r)].resize(rank_total_bytes[size_t(r)]);
                if (entry.rank_blobs[size_t(r)].count != rank_total_bytes[size_t(r)] ||
                    (rank_total_bytes[size_t(r)] && !entry.rank_blobs[size_t(r)].data()))
                    throw std::bad_alloc();
            }
        } catch (const std::bad_alloc&) {
            return false;
        }
        for (int r = 0; r < tp_; ++r) {
            uint8_t* dst = entry.rank_blobs[size_t(r)].data();
            if (entry.rank_blobs[size_t(r)].count != rank_total_bytes[size_t(r)] || !dst)
                throw std::logic_error("Muse HC: snapshot rank blob bounds mismatch");
            download_hc_target(r, pos_, dst, rank_target_bytes[size_t(r)]);
            if (r == 0 && assistant_) {
                const size_t wrote = assistant_->save_host_cache(pos_, dst + rank_target_bytes[0]);
                if (wrote != df2_bytes)
                    throw std::logic_error("Muse HC: snapshot DFlash-2 size drift");
            }
        }
        try {
            return insert_hc_snapshot(std::move(entry), protected_prefix_len);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    void restore_host_snapshot(const HostCacheEntry& entry) {
        const int pos = int(entry.tokens.size());
        if (pos <= 0 || pos > ctx_ || entry.rank_blobs.size() != size_t(tp_))
            throw std::runtime_error("Muse HC: invalid snapshot length or rank count");
        const int df2_rows = assistant_
            ? muse::hc_plan::plan_df2_slice(pos, entry.df2_valid_from, muse::df2::window, muse::df2::ring).rows
            : 0;
        const size_t df2_bytes = assistant_ ? muse::hc_plan::df2_snapshot_bytes(df2_rows) : 0;
        std::vector<size_t> rank_target_bytes(size_t(tp_), 0);
        for (int r = 0; r < tp_; ++r) {
            const size_t tb = muse::hc_plan::rank_snapshot_bytes(cfg_, ranks_[size_t(r)].layout, pos, quality_.q8_kv, false, 0, hybrid_kv_, global_fp4_);
            const size_t expected = tb + (r == 0 ? df2_bytes : 0);
            if (entry.rank_blobs[size_t(r)].count != expected ||
                (expected && !entry.rank_blobs[size_t(r)].data()))
                throw std::runtime_error("Muse HC: snapshot layout mismatch");
            rank_target_bytes[size_t(r)] = tb;
        }
        prefill_.reset();
        if (gather_) gather_->reset(devs_);
        last_split_head_ = false;
#ifndef B70_XE_LPG
        last_fused_head_ = false;
#endif
        last_scores_ = 0;
        for (int r = 0; r < tp_; ++r)
            upload_hc_target(r, pos, entry.rank_blobs[size_t(r)].data(), rank_target_bytes[size_t(r)]);
        if (assistant_) {
            assistant_->restore_host_cache(pos, entry.df2_valid_from,
                                           entry.rank_blobs[0].data() + rank_target_bytes[0], df2_bytes);
        }
        pos_ = pos;
        ring_.hw = pos;
        ring_.last_lo = gemma4_ring::live_lo(pos - 1, ring_.window);
        hc_hist_ = entry.tokens;
        hc_hist_ok_ = true;
        lookup_.clear();
        history_.clear();
        if (lookup_k_) {
            history_.reserve(entry.tokens.size());
            for (int32_t t : entry.tokens)
                history_.push_back(muse::hc_plan::sanitize_lookup_token(t));
        }
#ifndef B70_XE_LPG
        reset_draft_context();
        record_draft_context(entry.tokens.data(), entry.tokens.size());   // these never go through commit()
#endif
    }

    static constexpr int32_t kPictureId0 = muse::hc_plan::kPictureTokenId0;
    struct Picture {
        std::vector<float> rows;
        std::array<uint8_t, 32> content{}, projector{};
        int32_t first_id = 0;
        int count = 0, w = 0, h = 0;
        uint32_t key = 0;
        uint64_t used = 0;
    };
    struct PictureSpan { int row, count; const float* data; };
    std::unordered_map<uint32_t, Picture> pictures_;
    std::map<int32_t, uint32_t> picture_ranges_;
    int64_t next_picture_id_ = kPictureId0;
    uint64_t picture_clock_ = 0;
    size_t picture_bytes_ = 0;

    Picture* find_picture(int32_t id) noexcept {
        if (id < kPictureId0 || id >= (1 << 30)) return nullptr;
        auto range = picture_ranges_.upper_bound(id);
        if (range == picture_ranges_.begin()) return nullptr;
        --range;
        auto pic = pictures_.find(range->second);
        if (pic == pictures_.end() || id - pic->second.first_id >= pic->second.count ||
            !vision_ || pic->second.projector != vision_->projector_identity()) return nullptr;
        return &pic->second;
    }
    const Picture* find_picture(int32_t id) const noexcept {
        return const_cast<MuseGlimmerGraph*>(this)->find_picture(id);
    }
    void erase_picture(std::unordered_map<uint32_t, Picture>::iterator it) {
        picture_ranges_.erase(it->second.first_id);
        picture_bytes_ -= it->second.rows.size() * sizeof(float);
        pictures_.erase(it);
    }
    void trim_picture_cache() {
        const size_t cap = size_t(std::max(0, env_int("B70_MUSE_PICTURE_CACHE_MB", 512))) << 20;
        while (picture_bytes_ > cap) {
            auto victim = pictures_.begin();
            for (auto it = pictures_.begin(); it != pictures_.end(); ++it)
                if (it->second.used < victim->second.used) victim = it;
            erase_picture(victim);
        }
    }

#ifndef B70_XE_LPG
    // The drafter's prompt kernels depend on its own weights: a mixed target (UD-Q5_K_XL) does not turn them off.
    // B70_MUSE_UNIFORM_PREFILL=0 / B70_XMX_PREFILL=0 disable both paths; B70_MUSE_DFLASH_CONST_SM=0 disables only this
    // independent drafter eligibility (uniform targets retain uniform_prefill_). Lossless reads it with B70_MUSE_DF2_FAST_DRAFT only.
    bool draft_uniform_prefill() const {
        return uniform_prefill_ || (uniform_prefill_on_ && assistant_->own_uniform_prefill());
    }
#endif
    void sync_assistant_quality() {
        if (!assistant_) return;
#ifndef B70_XE_LPG
        assistant_->set_quality(quality_.mode, quality_.xmx, quality_.bf16x2_dpas, draft_uniform_prefill(), int8_, df2_fast_draft_);
#else
        assistant_->set_quality(quality_.mode, quality_.xmx, quality_.bf16x2_dpas, uniform_prefill_);
#endif
    }

    void apply_spec_policy() {
        // Constructor validation reserves zero for target-only graphs. In
        // auto mode the resolver ignores the previous mode's start depth.
        const char* stepk_log = "";
#ifndef B70_XE_LPG
        // Without the int8 kernels (kq_int8_on() / Q4_K int8) 16 rows are not that cheap, and the resolver's choice stands.
        const bool q4k_int8_path = bal_m16_q4k_ && quality_.bf16x2_dpas;
        const auto resolved = muse::resolve_graph_spec_policy(
            quality_.mode, spec_k_, spec_explicit_,
            adapt_env_.c_str(), bal_spec_env_.c_str(), speed_spec_env_.c_str(), ddtree_env_.c_str(),
            quality_.bf16x2_dpas, quality_.xmx,
            bal_m16_env_, has_kq_or_q8p_target_, bal_m16_q4k_, kq_int8_on() || q4k_int8_path,
            stepk_calib_env_, ll_adapt_env_,
            ddtree_nodes_explicit_, ddtree_nodes_override_, /*is_xe_lpg=*/false);
        auto policy = resolved.policy;
        stepk_policy_ = resolved.stepk_policy;
        if (resolved.bal_m16 && !bal_m16_logged_) {
            if (has_kq_or_q8p_target_)
                std::fprintf(stderr, "[Muse] draft depth 15 (kq/q8p M=16 Balanced parity; B70_MUSE_BAL_M16=0 restores 6,3,15)\n");
            else
                std::fprintf(stderr, "[Muse] draft depth 15 (bal_m16_q4k uniform Q4_K int8 M=16 Balanced parity; B70_MUSE_BAL_M16=0 restores 6,3,15)\n");
            bal_m16_logged_ = true;
        }
        if (stepk_policy_)
            stepk_log = " by measured cost (B70_MUSE_STEPK_CALIB)";
#else
        auto policy = muse::resolve_graph_spec_policy(
            quality_.mode, spec_k_, spec_explicit_,
            adapt_env_.c_str(), bal_spec_env_.c_str(), speed_spec_env_.c_str(), "",
            quality_.bf16x2_dpas, quality_.xmx,
            false, false, false, false, false, false, false, 0, /*is_xe_lpg=*/true).policy;
#endif
        if (policy.adaptive && (!adaptive_draft_ || spec_k_ != policy.start ||
                                depth_lo_ != policy.lo || depth_hi_ != policy.hi))
            std::fprintf(stderr, "[Muse] draft depth %d, adapting within %d..%d%s\n", policy.start, policy.lo, policy.hi,
                         stepk_log);
        if (spec_k_ != policy.start || depth_lo_ != policy.lo || depth_hi_ != policy.hi ||
            adaptive_draft_ != policy.adaptive)
            hot_streak_ = cold_streak_ = 0;
        spec_k_ = depth_ = policy.start;
        depth_lo_ = policy.lo;
        depth_hi_ = policy.hi;
        adaptive_draft_ = policy.adaptive;
#ifndef B70_XE_LPG
        apply_ddtree_policy();
#endif
    }

    // Rows of the largest verification step, for the buffers that hold one: 16 without B70_MUSE_WIDE_TREE.
    int verify_rows() const noexcept {
#ifndef B70_XE_LPG
        return std::max<int>(muse::df2::max_rows, wide_rows_);
#else
        return muse::df2::max_rows;
#endif
    }

    // Return spare VRAM after all target, assistant and lazy scratch reservations.
    size_t preflight(const GGUFFile& file, int r, size_t assistant_bytes) {
        auto& d = devs_[r];
        const auto& c = cfg_;
        const auto& shard = ranks_[r].layout;
        const auto& h = shard.heads;
        const size_t activations = size_t(muse::kPrefill) * (2 * c.n_embd + 3 * h.q_dim_loc +
                                                            2 * h.kv_dim_loc + 2 * shard.ff_local);
        const size_t head = r == 0 ? size_t(verify_rows()) * (c.vocab_size + 2 * kGemma4ArgmaxParts + 1) : 0;
        const size_t tp = gather_ ? size_t(muse::kPrefill) * c.n_ff +
                                    2 * TpColumnPlan::phase_floats(size_t(muse::kPrefill) * max_gather_shard()) : 0;
        // Lazy per-device workspaces also count against the same limit.
        // Split-K attention is capped. XMX uses two BF16 input planes and a
        // float sum per 32 columns. The assistant's FC reads all five taps.
        const size_t widest = assistant_bytes ? std::max(c.n_ff, muse::df2::features) : c.n_ff;
        const size_t splitk_cap_floats = slots_ == muse::kMaxWideSlots ? muse::kWideScratchFloats : detail::kGqaSplitkRowCapFloats;
        const size_t workspace = splitk_cap_floats + muse::kPrefill * (widest + widest / 32);
#ifndef B70_XE_LPG
        const size_t desc_bytes = slots_ == 1 ? c.n_layers * sizeof(muse::MuseLayerKvDesc) : 0;
        const size_t bf16x2_max_k = size_t(bf16x2_max_k_);
        static_assert(q4k_muse_bf16x2::kMaxPartialsFloats >= q4k_muse_vnni::kMaxPartialsFloats);
        const size_t packed_rows = vnni_repack_ ? 2 * muse::kPrefillBf16 : 0;
        const size_t bf16x2_bytes = (quality_.xmx && (quality_.bf16x2_dpas || vnni_repack_))
            ? ((2 * size_t(verify_rows()) + packed_rows) * bf16x2_max_k * sizeof(sycl::ext::oneapi::bfloat16) +
               size_t(muse::kPrefillBf16) * (bf16x2_max_k / 256) * sizeof(float) +
               (vnni_repack_ ? q4k_muse_vnni::kMaxPartialsFloats2M * sizeof(float)
                             : q4k_muse_bf16x2::kMaxPartialsFloats * sizeof(float)))
            : 0;
#else
        const size_t bf16x2_bytes = 0, desc_bytes = 0;
#endif
        const size_t slice = !head_split_ ? 0
            : (r > 0 ? muse::projection_bytes(c.n_embd, c.vocab_size / tp_, vnni_repack_,
                                              file.require("output.weight").type) +
                           size_t(c.n_embd) * sizeof(float) : 0) +
                  size_t(muse::df2::max_rows) * (c.vocab_size / tp_ + 2 * kGemma4ArgmaxParts) * sizeof(float);
        const size_t need = slice + muse::shard_bytes(file, shard, tp_, r, vnni_repack_, host_embed_) +
                            (host_embed_ ? muse::host_embed_bytes(host_embed_row_) : 0) +
                            muse::slots_kv_bytes(c, shard, ctx_, slots_, quality_.q8_kv, hybrid_kv_, global_fp4_) +
                            (activations + head + tp + workspace + muse::kPrefill + 1) * sizeof(float) + assistant_bytes +
                            desc_bytes + bf16x2_bytes + (r == 0 ? vision_reserve_ : 0);
        if (!d.q.is_in_order() || !d.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("Muse requires in-order queues and free VRAM reporting "
                                     "(set ZES_ENABLE_SYSMAN=1 before SYCL initialization)");
        const size_t free = d.effective_free_mem();
        const size_t reserve = d.total_mem() - d.vram_limit();
        const size_t unallocated = d.vram_limit() - std::min(d.total_vram_bytes, d.vram_limit());
        const size_t available = std::min(unallocated, free > reserve ? free - reserve : size_t{0});
        if (need > available)
            throw std::runtime_error("Muse: need " + std::to_string(need >> 20) + " MiB on rank " +
                                     std::to_string(r) + ", available " + std::to_string(available >> 20) +
                                     " MiB after reserve. Reduce --ctx" + (slots_ > 1 ? " or --slots." : "."));
        return available - need;
    }

#ifndef B70_XE_LPG
    // Permutes the raw Q5_K and Q6_K matrices of this card into tiles, each in its own memory. The one temporary buffer is gone
    // again before the activations are allocated, and their share of preflight() is larger.
    void repack_kq(int r) {
        auto& d = devs_[r];
        std::vector<MuseWeight*> todo;
        size_t band = 0, most = 0;
        const auto eligible_kq = [&](const MuseWeight& w) {
            return w.ptr && !(uintptr_t(w.ptr) & 63u) && !w.vnni_packed && !w.kq_xmx &&
                   !w.iq_permuted && !w.k23_permuted && !w.q4k_raw_permuted &&
                   (w.type == GGML_Q5_K || w.type == GGML_Q6_K) && muse::kq::eligible(w.type, w.N, w.K) &&
                   (w.type != GGML_Q5_K || w.N >= 4096);
        };
        const auto add = [&](MuseWeight& w) {
            // From 8 to 32 rows launch_gemm splits K for Q5_K N < 4096, in another order than the tiles. Only shards are that narrow.
            if (!eligible_kq(w)) return;
            todo.push_back(&w);
            band = std::max(band, muse::kq::weight_bytes(w.type, 16, w.K));
            most = std::max(most, muse::kq::weight_bytes(w.type, w.N, w.K));
        };
        if (r == 0) {
            if (!head_split_ || eligible_kq(head_slices_[0].w)) add(head_);
        } else if (head_split_) add(head_slices_[size_t(r)].w);
        for (Layer& w : ranks_[r].layers)
            for (MuseWeight* m : {&w.wq, &w.wk, &w.wv, &w.gate, &w.wo, &w.ff_gate, &w.up, &w.down}) add(*m);
        if (todo.empty()) return;

        const size_t bytes = std::max(band, std::min(most, size_t(64) << 20));
        const auto release = [&d](uint8_t* p) {
            if (!p) return;
            try { d.q.wait(); } catch (...) {}
            try { sycl::free(p, d.ctx); } catch (...) {}
        };
        const std::unique_ptr<uint8_t, decltype(release)> tmp(sycl::malloc_device<uint8_t>(bytes, d.q), release);
        if (!tmp) {
            std::fprintf(stderr, "[Muse] WARN: no room to repack Q5_K / Q6_K on rank %d, they stay raw\n", r);
            return;
        }
        for (MuseWeight* w : todo) {
            if (!muse::kq::repack(d.q, w->type, w->ptr, w->N, w->K, tmp.get(), bytes))
                throw std::logic_error("Muse: Q5_K / Q6_K repack refused");
            w->kq_xmx = true;
            ++(w->type == GGML_Q5_K ? kq_q5k_ : kq_q6k_);
        }
        d.q.wait_and_throw();
        if (r == 0 && head_split_) head_slices_[0].w.kq_xmx = head_.kq_xmx;   // the first rows of the same memory
    }
#endif

    // Before preflight(), which counts on the answer.
    void plan_host_embed(const GGUFFile& file) {
        host_embed_ = false;
        host_embed_row_ = 0;
        if (!env_flag("B70_MUSE_HOST_EMBED", false)) return;
        const auto& t = file.require("token_embd.weight");
        host_embed_row_ = ggml_row_bytes(t.type, cfg_.n_embd);   // validate_weights() has checked type and shape
        host_embed_ = muse::host_embed_ok(true, tp_, t.type, cfg_.n_embd, host_embed_row_);
        if (!host_embed_) {
            host_embed_row_ = 0;
            std::fprintf(stderr, "[Muse] warning: B70_MUSE_HOST_EMBED=1 needs one card; ignoring\n");
        }
    }
    void load_host_embed(const GGUFFile& file, DeviceContext& d, Rank& a) {
        const auto& t = file.require("token_embd.weight");
        const size_t row = host_embed_row_, bytes = row * size_t(cfg_.vocab_size), chunk = size_t(2048) * row;
        if (!muse::host_embed_ok(true, tp_, t.type, cfg_.n_embd, row) || t.nbytes != bytes || t.ne[0] != size_t(cfg_.n_embd) || t.ne[1] != size_t(cfg_.vocab_size))
            throw std::logic_error("Muse: unexpected shape of token_embd");
        auto* mf = t.file_ptr ? t.file_ptr : &file.file;
        host_embed_data_.clear();
        host_embed_data_.reserve(bytes);
        for (size_t at = 0; at < bytes; at += chunk) {
            const size_t n = std::min(chunk, bytes - at);
            host_embed_data_.insert(host_embed_data_.end(), t.host_ptr + at, t.host_ptr + at + n);
            mf->release_pages(t.host_ptr + at, n);
        }
        host_embed_tmp_.resize(size_t(muse::kPrefill) * row);
        host_embed_stage_ = d.alloc_dev<uint8_t>(host_embed_tmp_.size());
        host_embed_ids_ = d.alloc_dev<int32_t>(muse::kPrefill);
        std::vector<int32_t> ids(muse::kPrefill);
        for (int i = 0; i < muse::kPrefill; ++i) ids[size_t(i)] = i;
        d.q.memcpy(host_embed_ids_, ids.data(), ids.size() * sizeof(int32_t)).wait_and_throw();
        a.embedding = DevWeight{};   // no pointer: every reader has to go through lookup_host_embed()
        a.embedding.type = t.type;
        std::fprintf(stderr, "[Muse] token_embd: %s host_ram (-%.2f GiB VRAM)\n", ggml_type_name(t.type), double(bytes) / double(1u << 30));
    }
    // launch_embed_lookup on the full table, for M tokens on the host.
    void lookup_host_embed(sycl::queue& q, const int32_t* ids, float* x, int M) {
        const int E = cfg_.n_embd;
        for (int r0 = 0; r0 < M; r0 += muse::kPrefill) {
            const int step = std::min<int>(muse::kPrefill, M - r0);
            muse::gather_embed_rows(host_embed_data_.data(), host_embed_row_, cfg_.vocab_size, ids + r0, step, host_embed_tmp_.data());
            q.memcpy(host_embed_stage_, host_embed_tmp_.data(), size_t(step) * host_embed_row_).wait_and_throw();
            float* const out = x + size_t(r0) * E;
            launch_embed_lookup(q, ranks_[0].embedding.type, host_embed_stage_, host_embed_ids_, out, step, E, 1.0f, InlineTokens8{});
            for (int i = 0; i < step; ++i)   // +0.0f in every type, as launch_embed_lookup gives for a token below 0
                if (ids[r0 + i] < 0 || ids[r0 + i] >= cfg_.vocab_size) q.memset(out + size_t(i) * E, 0, size_t(E) * sizeof(float));
        }
    }

    bool load_rank(const GGUFFile& file, int r, std::vector<uint8_t>& stage, [[maybe_unused]] size_t& spare,
                   [[maybe_unused]] muse::FastLoader* loader = nullptr,
                   [[maybe_unused]] double* q8p_s = nullptr, [[maybe_unused]] double* repack_s = nullptr) {
        auto& d = devs_[r];
        auto& a = ranks_[r];
        const auto& h = a.layout.heads;
        const auto rows = h.rows(r, false);
        const int out = cfg_.n_embd / tp_;
        uint32_t* invalid = nullptr;
        if (env_flag("B70_MUSE_UNIFORM_Q4K", true)) {
            invalid = d.alloc_dev<uint32_t>(1);
            d.q.memset(invalid, 0, sizeof(*invalid));
        }
        bool all_q4k = true;
        bool has_q4k_raw_permuted = false;
        size_t q4k_matrices = 0;
        // allow_vnni is false for the embedding alone, which only launch_embed_lookup reads. Its blocks say nothing about the
        // projections, so with target_const_sm_ they do not clear uniform_q4k_: in a constant s/m file they are raw with a scale code over 1.
        auto matrix = [&](const std::string& name, int start, int count, [[maybe_unused]] bool allow_vnni = true,
                          bool release = true) {
            const bool check = invalid && (allow_vnni || !target_const_sm_);
            const auto& t = file.require(name + ".weight");
            if (allow_vnni) {
                if (t.type == GGML_Q4_K) ++q4k_matrices;
                else all_q4k = false;
            }
            if (start < 0 || count < 1 || size_t(start) + count > t.ne[1])
                throw std::logic_error("Muse: invalid matrix shard for " + t.name);
            auto* mf = t.file_ptr ? t.file_ptr : &file.file;
            [[maybe_unused]] bool q4k_pack_checked_null = false;
#ifndef B70_XE_LPG
            if (allow_vnni && vnni_repack_ && t.type == GGML_Q4_K && count % 16 == 0 &&
                t.ne[0] >= 256 && t.ne[0] % 256 == 0) {
                const size_t raw_row = ggml_row_bytes(GGML_Q4_K, t.ne[0]);
                const uint8_t* src = t.host_ptr + size_t(start) * raw_row;
                using Tile = q4k_muse_vnni::PackedUniformQ4KTile16x256;
                const size_t bytes = q4k_muse_vnni::packed_bytes(count, int(t.ne[0]));
                // Check every header before committing VRAM. Each aligned chunk
                // then packs independent 16-row tiles into one reusable buffer.
                if (const muse::Q4kPack pack = muse::target_q4k_pack(src, count, int(t.ne[0]), target_const_sm_)) {
                    const bool const_sm = pack == muse::df2::pack_const_sm_q4k_rows_to_vnni;
                    MuseWeight w;
                    w.type = GGML_Q4_K; w.N = count; w.K = int(t.ne[0]);
                    // Logical bytes per row for accounting. Addressing uses complete 16-row tiles.
                    w.row_bytes = bytes / size_t(count);
                    w.expert_bytes = w.nbytes = bytes; w.vnni_packed = true;
                    w.ptr = d.alloc_dev<uint8_t>(bytes);
                    if (loader && loader->active()) {
                        loader->upload_q4k_vnni(w.ptr, src, count, w.K, raw_row, bytes / size_t(count),
                                                pack, mf, release);
                        ++vnni_matrices_;
                        const_sm_matrices_ += const_sm;
                        return w;
                    }
                    const int chunk = std::min(2048, count); // Both bounds and the tail are whole tiles.
                    auto tiles = std::make_unique_for_overwrite<Tile[]>(size_t(chunk) * w.row_bytes / sizeof(Tile));
                    auto* packed = reinterpret_cast<uint8_t*>(tiles.get());
                    for (int row = 0; row < count; row += chunk) {
                        const int nr = std::min(chunk, count - row);
                        const auto* raw = src + size_t(row) * raw_row;
                        if (!pack(raw, nr, w.K, packed))
                            throw std::runtime_error("Muse: Q4_K changed after uniformity scan for " + t.name);
                        d.q.memcpy(w.ptr + size_t(row) * w.row_bytes, packed,
                                   size_t(nr) * w.row_bytes).wait_and_throw();
                        if (release) mf->release_pages(raw, size_t(nr) * raw_row);
                    }
                    ++vnni_matrices_;
                    const_sm_matrices_ += const_sm;
                    return w;
                }
                if (target_const_sm_) q4k_pack_checked_null = true;
                // Non-uniform blocks require the raw matrix. Preserve the
                // assistant, KV and lazy scratch reservations on fallback.
                const size_t extra = raw_row * size_t(count) - bytes;
                if (extra > spare)
                    throw std::runtime_error("Muse: raw Q4_K fallback exceeds VRAM budget for " + t.name);
                spare -= extra;
            }
#endif
#ifndef B70_XE_LPG
            {
                MuseWeight w;
                const bool head_split_ok = !head_split_ || name != "output" || (cfg_.vocab_size / tp_) % 16 == 0;
                const bool need_iq_lut = !a.iq_luts.base;
                if (muse::iq_permute_eligible(allow_vnni, iq_fast_on_, w.vnni_packed, w.kq_xmx,
                                              muse::iqfast::valid_shape(t.type, count, int(t.ne[0])),
                                              head_split_ok, loader && loader->active()) &&
                    (!need_iq_lut || muse::iqfast::MuseIquantLuts::kBytes <= spare) &&
                    muse::iqfast::init_luts(d.q, a.iq_luts)) {
                    if (need_iq_lut) spare -= muse::iqfast::MuseIquantLuts::kBytes;
                    // Bijection: identical byte count and VRAM footprint to raw. Never permutes host mmap in place.
                    const size_t row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                    w.type = t.type; w.K = int(t.ne[0]); w.N = count; w.n_experts = 1;
                    w.row_bytes = row_bytes;
                    w.expert_bytes = w.nbytes = row_bytes * size_t(count);
                    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                    w.iq_permuted = true;
                    const uint8_t* src_rows = t.host_ptr + size_t(start) * row_bytes;
                    loader->upload_iq_permuted(w.ptr, src_rows, t.type, count, w.K, mf, release);
                    ++iq_permuted_matrices_;
                    return w;
                }
            }
            {
                MuseWeight w;
                const bool head_split_ok = !head_split_ || name != "output" || (cfg_.vocab_size / tp_) % 16 == 0;
                const bool already_packed = w.vnni_packed || w.kq_xmx || w.iq_permuted;
                const bool row_alias_or_skip = !allow_vnni || !head_split_ok || !(loader && loader->active());
                if (muse::k23_permute_eligible(k23_fast_on_, false /* is_xe_lpg guarded by #ifndef */,
                                              muse::k23fast::valid_shape(t.type, count, int(t.ne[0])),
                                              already_packed, row_alias_or_skip)) {
                    // Bijection: identical byte count and VRAM footprint to raw, 0 B LUT VRAM.
                    const size_t row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                    w.type = t.type; w.K = int(t.ne[0]); w.N = count; w.n_experts = 1;
                    w.row_bytes = row_bytes;
                    w.expert_bytes = w.nbytes = row_bytes * size_t(count);
                    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                    w.k23_permuted = true;
                    const uint8_t* src_rows = t.host_ptr + size_t(start) * row_bytes;
                    loader->upload_k23_permuted(w.ptr, src_rows, t.type, count, w.K, mf, release);
                    ++k23_permuted_matrices_;
                    if (t.type == GGML_Q2_K) ++q2k_permuted_matrices_;
                    return w;
                }
            }
            {
                MuseWeight w;
                const bool head_split_ok = !head_split_ || name != "output" || (cfg_.vocab_size / tp_) % 16 == 0;
                const bool already_packed = w.vnni_packed || w.kq_xmx || w.iq_permuted || w.k23_permuted;
                const bool q4k_raw_shape_ok = muse::q4kraw::valid_shape(t.type, count, int(t.ne[0]));
                const bool pre_skip = !q4k_raw_fast_on_ || !allow_vnni || !head_split_ok ||
                                      !(loader && loader->active()) || !q4k_raw_shape_ok ||
                                      (t.type == GGML_Q5_K && kq_xmx_on_);
                const size_t row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                const uint8_t* src_rows = t.host_ptr + size_t(start) * row_bytes;
                // Strictly a fallback AFTER target_q4k_pack(..., const_sm=true) == nullptr: never touch uniform or
                // constant-scale Q4_K (even when vnni_repack_ or B70_MUSE_TARGET_CONST_SM is off by env).
                // Reuse q4k_pack_checked_null only when target_const_sm_ was true at the scan above.
                const bool packable_q4k = !pre_skip && t.type == GGML_Q4_K && !q4k_pack_checked_null &&
                    muse::target_q4k_pack(src_rows, count, int(t.ne[0]), true /* always veto uniform & const_sm */) != nullptr;
                const bool row_alias_or_skip = pre_skip || packable_q4k;
                if (muse::q4k_raw_permute_eligible(q4k_raw_fast_on_, false /* is_xe_lpg guarded by #ifndef */,
                                                  q4k_raw_shape_ok,
                                                  already_packed, row_alias_or_skip)) {
                    // Bijection: identical byte count and VRAM footprint to raw, 0 B LUT VRAM. Never permutes host mmap.
                    w.type = t.type; w.K = int(t.ne[0]); w.N = count; w.n_experts = 1;
                    w.row_bytes = row_bytes;
                    w.expert_bytes = w.nbytes = row_bytes * size_t(count);
                    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                    w.q4k_raw_permuted = true;
                    loader->upload_q4k_raw_permuted(w.ptr, src_rows, t.type, count, w.K, mf, release);
                    // Permuted Q4_K is not in the raw uniform layout: uniform_q4k_ / fused_q4k must stay off,
                    // while target_all_q4k_ stays reflective of file tensor types.
                    if (t.type == GGML_Q4_K) has_q4k_raw_permuted = true;
                    ++q4k_raw_permuted_matrices_;
                    return w;
                }
            }
#endif
            MuseWeight w;
#ifndef B70_XE_LPG
            if (loader && loader->active()) {
                const size_t row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                w.type = t.type; w.K = int(t.ne[0]); w.N = count; w.n_experts = 1;
                w.row_bytes = row_bytes;
                w.expert_bytes = row_bytes * size_t(count);
                w.nbytes = w.expert_bytes;
                w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                const uint8_t* src_rows = t.host_ptr + size_t(start) * row_bytes;
                loader->upload_raw(w.ptr, src_rows, w.nbytes, mf, release);
                if (check && w.type == GGML_Q4_K) q4k_uniform::check(d.q, w, invalid);
                return w;
            }
#endif
#if defined(_WIN32) && defined(B70_XE_LPG)
            static const bool use_read_at = env_flag("B70_XE_LPG_MUSE_READ_AT", true);
            if (use_read_at && xe_lpg_muse::upload_rows(d, t, mf, start, count, stage, w)) {
                if (check && w.type == GGML_Q4_K) q4k_uniform::check(d.q, w, invalid);
                return w;
            }
#endif
            static_cast<DevWeight&>(w) = d.upload_weight_row_slice(t, start, count, stage, release ? mf : nullptr);
            if (check && w.type == GGML_Q4_K) q4k_uniform::check(d.q, w, invalid);
            return w;
        };
#ifndef B70_XE_LPG
        auto matrix_kslice = [&](const std::string& name, int k_off, int k_slice, bool release_all) {
            const auto& t = file.require(name + ".weight");
            auto* mf = t.file_ptr ? t.file_ptr : &file.file;
            const int count = cfg_.n_embd;
            if (t.type != GGML_Q4_K || int(t.ne[1]) != count ||
                !q4k_muse_vnni::uniform_kslice(t.host_ptr, count, k_off, k_slice, int(t.ne[0])))
                return MuseWeight{};
            using Tile = q4k_muse_vnni::PackedUniformQ4KTile16x256;
            const size_t raw_row = ggml_row_bytes(GGML_Q4_K, t.ne[0]);
            const size_t bytes = q4k_muse_vnni::packed_bytes(count, k_slice);
            MuseWeight w;
            w.type = GGML_Q4_K; w.N = count; w.K = k_slice;
            w.row_bytes = bytes / size_t(count);
            w.expert_bytes = w.nbytes = bytes; w.vnni_packed = true;
            w.ptr = d.alloc_dev<uint8_t>(bytes);
            const int chunk = std::min(2048, count);
            auto tiles = std::make_unique_for_overwrite<Tile[]>(size_t(chunk) * w.row_bytes / sizeof(Tile));
            auto* packed = reinterpret_cast<uint8_t*>(tiles.get());
            for (int row = 0; row < count; row += chunk) {
                const int nr = std::min(chunk, count - row);
                const auto* raw = t.host_ptr + size_t(row) * raw_row;
                if (!q4k_muse_vnni::pack_uniform_q4k_kslice_to_vnni(raw, nr, k_off, k_slice, int(t.ne[0]), packed))
                    throw std::runtime_error("Muse: Q4_K changed after kslice uniformity scan for " + t.name);
                d.q.memcpy(w.ptr + size_t(row) * w.row_bytes, packed,
                           size_t(nr) * w.row_bytes).wait_and_throw();
            }
            if (release_all) mf->release_pages(t.host_ptr, size_t(count) * raw_row);
            ++vnni_matrices_;
            return w;
        };
#endif
        // The projections of a layer but gate / up of the FFN: Q8_0 becomes planar on its way to the card. Never the embedding.
        auto projection = [&](const std::string& name, int start, int count, bool release = true) {
#ifndef B70_XE_LPG
            const auto& t = file.require(name + ".weight");
            if (q8p_xmx_on_ && start >= 0 && count > 0 && size_t(start) + size_t(count) <= t.ne[1] && t.ne[0] <= size_t(muse::kq::kMaxK) &&
                muse::q8p::eligible(t.type, count, int(t.ne[0]))) {
                MuseWeight w;
                w.type = GGML_Q8_0_P; w.N = count; w.K = int(t.ne[0]);
                w.row_bytes = muse::q8p::weight_bytes(1, w.K);   // for accounting: the scales are behind all codes
                w.expert_bytes = w.nbytes = muse::q8p::weight_bytes(count, w.K);
                w.kq_xmx = true;
                w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                auto* mf = t.file_ptr ? t.file_ptr : &file.file;
                const double tq0 = b70::now_s();
                const uint8_t* qraw = t.host_ptr + size_t(start) * w.row_bytes;
                if (loader && loader->active()) {
                    loader->upload_q8p(w.ptr, qraw, w.N, w.K, mf, release);
                } else {
                    muse::q8p::upload(d.q, qraw, w.ptr, w.N, w.K, stage,
                                      [&](const uint8_t* raw, size_t bytes) { if (release) mf->release_pages(raw, bytes); });
                }
                if (q8p_s) *q8p_s += b70::now_s() - tq0;
                ++q8p_matrices_;
                all_q4k = false;
                return w;
            }
#endif
            return matrix(name, start, count, true, release);
        };
        auto norm = [&](const std::string& name) { return d.upload_f32(file.require(name + ".weight")); };
        if (host_embed_) load_host_embed(file, d, a);
        else a.embedding = matrix("token_embd", 0, cfg_.vocab_size, false);
        if (r == 0) {
            head_ = matrix("output", 0, cfg_.vocab_size);
            output_norm_ = norm("output_norm");
        }
        if (head_split_) {
            auto& hs = head_slices_[size_t(r)];
            const int count = cfg_.vocab_size / tp_;
            hs.start = r * count;
            if (r == 0) {
                hs.w = head_;
                hs.w.N = count;
                hs.w.expert_bytes = hs.w.nbytes = hs.w.row_bytes * size_t(count);
                hs.norm = output_norm_;
            } else {
                hs.w = matrix("output", hs.start, count);
                hs.norm = norm("output_norm");
            }
            hs.logits = d.alloc_dev<float>(size_t(muse::df2::max_rows) * count);
            hs.part_vals = d.alloc_dev<float>(muse::df2::max_rows * kGemma4ArgmaxParts);
            hs.part_ids = d.alloc_dev<int32_t>(muse::df2::max_rows * kGemma4ArgmaxParts);
            hs.pinned_vals = muse::alloc_pinned_readback<uint32_t>(d, hs.host_vals.size());
            hs.pinned_ids = muse::alloc_pinned_readback<int32_t>(d, hs.host_ids.size());
        }
        a.layers.resize(cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            Layer& w = a.layers[l];
            w.plan = muse::layer_plan(cfg_, l, ctx_);
            w.attn_norm = norm(p + "attn_norm");
            w.q_norm = norm(p + "attn_q_norm");
            w.k_norm = norm(p + "attn_k_norm");
            w.post_attn_norm = norm(p + "post_attention_norm");
            w.ffn_norm = norm(p + "ffn_norm");
            w.post_ffw_norm = norm(p + "post_ffw_norm");
            w.wq = projection(p + "attn_q", rows.q, h.q_dim_loc);
            w.wk = projection(p + "attn_k", rows.k, h.kv_dim_loc);
            w.wv = projection(p + "attn_v", rows.v, h.kv_dim_loc);
            w.gate = projection(p + "attn_gate", rows.q, h.q_dim_loc);
            w.wo = projection(p + "attn_output", r * out, out, !tp_megatron_);
            w.ff_gate = matrix(p + "ffn_gate", a.layout.ff_start, a.layout.ff_local);
            w.up = matrix(p + "ffn_up", a.layout.ff_start, a.layout.ff_local);
            w.down = projection(p + "ffn_down", r * out, out, !tp_megatron_);
#ifndef B70_XE_LPG
            if (tp_megatron_) {
                w.wo_kshard = matrix_kslice(p + "attn_output", q_columns_->offset[r], h.q_dim_loc, r == tp_ - 1);
                w.down_kshard = matrix_kslice(p + "ffn_down", a.layout.ff_start, a.layout.ff_local, r == tp_ - 1);
            }
#endif
            size_t elems = size_t(w.plan.kv_rows) * h.kv_dim_loc;
            if (layer_fp4_kv(w.plan)) {
                size_t codes = elems / 2, scales = size_t(w.plan.kv_rows) * muse::fp4kv::fp4_scale_bytes(h.kv_dim_loc, *global_fp4_);
                if (slots_ > 1) {
                    const muse::fp4kv::Fp4SlotLayout slices{slots_, w.plan.kv_rows, h.kv_dim_loc, *global_fp4_};
                    if (!slices.valid()) throw std::overflow_error("Muse: invalid or oversized FP4 K/V layout for slots");
                    codes = size_t(slots_) * slices.slot_code_bytes();
                    scales = size_t(slots_) * slices.slot_scale_bytes();
                    w.slot_kv = slices.slot_code_bytes() * 2;
                    w.slot_sc = slices.slot_scale_bytes();
                }
                w.k_fp4 = d.alloc_dev<uint8_t>(codes);
                w.v_fp4 = d.alloc_dev<uint8_t>(codes);
                w.k_fp4_sc = d.alloc_dev<uint8_t>(scales);
                w.v_fp4_sc = d.alloc_dev<uint8_t>(scales);
                continue;
            }
            if (slots_ > 1) {
                const auto slices = muse::slot_kv_layout(w.plan, slots_, h.kv_dim_loc, layer_q8_kv(w.plan));
                if (!slices.valid()) throw std::overflow_error("Muse: invalid or oversized K/V layout for slots");
                elems = slices.total_kv_elems();
                w.slot_kv = slices.slot_kv_elems();
                w.slot_sc = slices.slot_sc_elems();
            }
            if (layer_q8_kv(w.plan)) {
                w.k_q8 = d.alloc_dev<int8_t>(elems);
                w.v_q8 = d.alloc_dev<int8_t>(elems);
                w.k_sc = d.alloc_dev<sycl::half>(elems / 32);
                w.v_sc = d.alloc_dev<sycl::half>(elems / 32);
            } else {
                w.keys = d.alloc_dev<sycl::half>(elems);
                w.values = d.alloc_dev<sycl::half>(elems);
            }
        }
#ifndef B70_XE_LPG
        std::vector<muse::MuseLayerKvDesc> descs;
        descs.reserve(a.layers.size());
        std::vector<muse::fp4kv::MuseLayerFp4KvDesc> fp4_descs;
        for (const Layer& w : a.layers) {
            if (layer_fp4_kv(w.plan)) {
                if (w.plan.window || !muse::fp4kv::fp4_cache_ok({w.k_fp4, w.k_fp4_sc, w.v_fp4, w.v_fp4_sc}) || w.keys || w.k_q8)
                    throw std::logic_error("Muse: K/V buffers of the wrong format");
                fp4_descs.push_back({w.k_fp4, w.k_fp4_sc, w.v_fp4, w.v_fp4_sc});
                continue;
            }
            descs.push_back({w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc, w.plan.window});
            if (!muse::kv_desc_ok(descs.back(), layer_q8_kv(w.plan))) throw std::logic_error("Muse: K/V buffers of the wrong format");
        }
        if (slots_ == 1) {   // for compact_path(), so for trees of a drafter
            a.kv_descs_ = int(descs.size()), a.fp4_descs_ = int(fp4_descs.size());
            if (!descs.empty()) {
                a.d_kv_descs_ = d.alloc_dev<muse::MuseLayerKvDesc>(descs.size());
                d.q.memcpy(a.d_kv_descs_, descs.data(), descs.size() * sizeof(muse::MuseLayerKvDesc)).wait_and_throw();
            }
            if (!fp4_descs.empty()) {
                static_assert(sizeof(muse::fp4kv::MuseLayerFp4KvDesc) <= sizeof(muse::MuseLayerKvDesc));   // preflight() counts one of these per layer
                a.d_fp4_descs_ = d.alloc_dev<muse::fp4kv::MuseLayerFp4KvDesc>(fp4_descs.size());
                d.q.memcpy(a.d_fp4_descs_, fp4_descs.data(), fp4_descs.size() * sizeof(muse::fp4kv::MuseLayerFp4KvDesc)).wait_and_throw();
            }
        }
#endif
        uint32_t bad = 1;
        if (invalid) d.q.memcpy(&bad, invalid, sizeof(bad)).wait_and_throw();
#ifndef B70_XE_LPG
        if (kq_xmx_on_) {
            const double tr0 = b70::now_s();
            repack_kq(r);
            if (repack_s) *repack_s += b70::now_s() - tr0;
        }
#endif
        auto scratch = [&](int width) { return d.alloc_dev<float>(size_t(muse::kPrefill) * width); };
        a.x = scratch(cfg_.n_embd);
        a.norm = scratch(cfg_.n_embd);
        a.q = scratch(h.q_dim_loc);
        a.k = scratch(h.kv_dim_loc);
        a.v = scratch(h.kv_dim_loc);
        a.gate = scratch(h.q_dim_loc);
        a.attn = scratch(h.q_dim_loc);
        a.gqa_splitk_ws.reserve(d.q, slots_ == muse::kMaxWideSlots ? muse::kWideScratchFloats : detail::kGqaSplitkRowCapFloats);
        a.ff_gate = scratch(a.layout.ff_local);
        a.up = scratch(a.layout.ff_local);
        a.full = gather_ ? scratch(cfg_.n_ff) : nullptr;
        a.tokens = d.alloc_dev<int32_t>(muse::kPrefill);
        if (r == 0) {
            const int scored = verify_rows();
            logits_ = d.alloc_dev<float>(size_t(scored) * cfg_.vocab_size);
            part_vals_ = d.alloc_dev<float>(scored * kGemma4ArgmaxParts);
            part_ids_ = d.alloc_dev<int32_t>(scored * kGemma4ArgmaxParts);
            picks_ = d.alloc_dev<int32_t>(scored);
            picks_pinned_ = muse::alloc_pinned_readback<int32_t>(d, scored);
        }
        d.q.wait_and_throw();
        all_q4k = all_q4k && q4k_matrices > 0;
        target_all_q4k_ &= all_q4k;
        return all_q4k && !has_q4k_raw_permuted && bad == 0;
    }

public:
    MuseGlimmerGraph(const GGUFFile& file, const std::vector<int>& cards, int ctx, bool q8, int slots,
                     const GGUFFile* draft = nullptr, int spec_k = 0, bool spec_explicit = true,
                     const std::string& vision_path = "")
        : cfg_(file.cfg), ctx_(std::min(ctx > 0 ? ctx : 8192, cfg_.max_ctx_train)), tp_(int(cards.size())),
          slots_(slots), quality_(q8), ring_{true, cfg_.swa_window, gemma4_ring::ring_cap(cfg_.swa_window)}, spec_k_(spec_k),
          spec_explicit_(spec_explicit), assistant_requested_(draft != nullptr) {
        if (!vision_path.empty()) vision_reserve_ = muse::vision::estimate_vram_bytes(vision_path);
        if (tp_ != 1 && tp_ != 2 && tp_ != 4)
            throw std::invalid_argument("Muse: one, two or four cards required");
#ifndef B70_XE_LPG
        constexpr int most_slots = muse::kMaxWideSlots;
        static_assert(most_slots <= muse::df2::max_rows);   // a step scores a row per slot, on the buffers of a verification step
#else
        constexpr int most_slots = 1;
#endif
        if (slots_ < 1 || slots_ > most_slots)
            throw std::invalid_argument("Muse: 1.." + std::to_string(most_slots) + " slots supported");
        if (slots_ > 1 && (tp_ != 1 || draft || !vision_path.empty()))
            throw std::invalid_argument("Muse: several slots need one card, no drafter and no vision");
        if (draft ? (spec_k < 1 || spec_k >= muse::df2::max_rows) : spec_k != 0)
            throw std::invalid_argument("Muse: --spec 1..15 requires the DFlash-2 companion");
        if (draft) {
            if (const char* adapt = std::getenv("B70_MUSE_DEPTH_ADAPT")) adapt_env_ = adapt;
            if (const char* bal = std::getenv("B70_MUSE_BAL_SPEC")) bal_spec_env_ = bal;
            if (const char* spd = std::getenv("B70_MUSE_SPEED_SPEC")) speed_spec_env_ = spd;
            // Fail at startup even if only a later mode switch would use it.
            muse::df2::parse_bal_spec(bal_spec_env_.c_str());
            muse::df2::parse_speed_spec(speed_spec_env_.c_str());
        }
#ifndef B70_XE_LPG
        if (const char* tree = std::getenv("B70_MUSE_DDTREE")) {
            ddtree_env_ = tree;
            for (char& ch : ddtree_env_) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        }
        pl_bypass_.enter_len = muse::df2::parse_pl_bypass_threshold(std::getenv("B70_MUSE_PL_BYPASS_ENTER"), pl_bypass_.kDefaultEnter, 3, 32);
        pl_bypass_.stay_len = std::min(pl_bypass_.enter_len,
                                       muse::df2::parse_pl_bypass_threshold(std::getenv("B70_MUSE_PL_BYPASS_STAY"), pl_bypass_.kDefaultStay, 1, 16));
        if (draft && pl_bypass_env_)
            std::fprintf(stderr, "[Muse] prompt lookup beyond the DFlash-2 window (B70_MUSE_PL_BYPASS): enter=%d stay=%d\n",
                         pl_bypass_.enter_len, pl_bypass_.stay_len);
        for (const auto& [tname, t] : file.tensors)
            has_kq_or_q8p_target_ |= tname != "token_embd.weight" &&
                                     (((t.type == GGML_Q5_K || t.type == GGML_Q6_K) && kq_xmx_on_ && kq_min_m_ <= 16) ||
                                      (t.type == GGML_Q8_0 && q8p_xmx_on_ && q8p_min_m_ <= 16));
#endif
        apply_spec_policy();
        muse::validate_weights(file);
        const size_t draft_weights = draft ? muse::df2::validate(*draft) : 0;
        const size_t full_draft = draft ? draft_weights + muse::df2::extra_bytes(muse::kPrefill) : 0;
        ring_.poison = gemma4_ring::parse_poison_old(std::getenv("B70_GEMMA4_SWA_RING_POISON_OLD"));
        if (slots_ > 1) {
            slot_pos_.assign(size_t(slots_), 0);
            slot_ring_.assign(size_t(slots_), ring_);
#ifndef B70_XE_LPG
            const size_t n = size_t(slots_);
            slot_hc_hist_.resize(n);
            slot_hc_hist_ok_.assign(n, 1);
            slot_lcp_target_.assign(n, 0);
            slot_lcp_saved_.assign(n, 0);
            slot_lcp_armed_.assign(n, 0);
            slot_restore_floor_.assign(n, 0);
            slot_sampling_.resize(n);
            slot_sampling_history_.resize(n);
#endif
        }
        if (!draft)
            set_runtime_option("prompt_lookup", slots_ > 1 ? 0 : std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1));
        b70::set_env_if_unset("ZES_ENABLE_SYSMAN", "1");
        const auto gpus = enumerate_intel_gpus();
        std::array<int, 4> qs{}, ffs{}, outs{};
        devs_.reserve(tp_);
        ranks_.resize(tp_);
#ifndef B70_XE_LPG
        // Constructor unwind guard: ~MuseGlimmerGraph() does not run if construction throws.
        struct IqLutsUnwindGuard {
            std::vector<DeviceContext>& devs;
            std::vector<Rank>& ranks;
            bool armed = true;
            ~IqLutsUnwindGuard() {
                if (!armed) return;
                const size_t n = std::min(devs.size(), ranks.size());
                for (size_t r = 0; r < n; ++r)
                    try { muse::iqfast::free_luts(devs[r].q, ranks[r].iq_luts); } catch (...) {}
            }
        } iq_luts_guard{devs_, ranks_};
#endif
        for (int r = 0; r < tp_; ++r) {
            const int card = cards[r];
            if (card < 0 || size_t(card) >= gpus.size() || std::count(cards.begin(), cards.end(), card) != 1)
                throw std::invalid_argument("Muse: invalid or duplicate card");
            const auto shard = ranks_[r].layout = muse::layout(cfg_, tp_, r);
            qs[r] = shard.heads.q_dim_loc;
            ffs[r] = shard.ff_local;
            outs[r] = cfg_.n_embd / tp_;
            devs_.emplace_back(gpus[card], card);
        }
        apply_vram_caps_from_env(devs_);   // B70_VRAM_CAP_MIB, by rank order. Before any sizing or allocation.
        if (tp_ > 1) {
            gather_ = std::make_unique<TpRowGather>();
            head_split_ = env_flag("B70_MUSE_HEAD_SPLIT", true) && cfg_.vocab_size % tp_ == 0;
            q_columns_.emplace(tp_, qs);
            ff_columns_.emplace(tp_, ffs);
            out_columns_.emplace(tp_, outs);
        }
        // B70_MUSE_DRAFT_SPLIT=0 keeps the whole DFlash-2 assistant on card 0.
        const bool draft_split = draft && gather_ && head_split_ && env_flag("B70_MUSE_DRAFT_SPLIT", true);
#ifndef B70_XE_LPG
        bf16x2_max_k_ = draft ? std::max({cfg_.n_embd, cfg_.n_ff, muse::df2::features})
                              : std::max(cfg_.n_embd, cfg_.n_ff);
#endif
#ifndef B70_XE_LPG
        wide_rows_ = wide_env_ && wide_eligible() ? wide_env_ : 0;
#endif
        plan_host_embed(file);
        std::array<size_t, 4> spare{};
        size_t rank0_extra = 0;
        for (int r = 0; r < tp_; ++r) {
            const size_t extra = draft_split
                ? muse::df2::weight_bytes(*draft, draft_weights, tp_, r) + muse::df2::extra_bytes(muse::kPrefill, tp_, r)
                : (r == 0 ? full_draft : 0);
            spare[r] = preflight(file, r, extra);
            if (r == 0) rank0_extra = extra;
        }
        tp_megatron_ = (tp_ > 1 && vnni_repack_ && tp_megatron_req_);
        for (int r = 0; r < tp_; ++r) {
            const size_t mr = megatron_rank_bytes(r, file);
            if (mr == 0 || spare[r] < mr) tp_megatron_ = false;
        }
        if (tp_megatron_) {
            for (int r = 0; r < tp_; ++r) spare[r] -= megatron_rank_bytes(r, file);
        }
        const double t_load0 = b70::now_s();
        double q8p_s = 0.0, repack_s = 0.0, target_wall_s = 0.0, draft_s = 0.0, total_s = 0.0;
        bool fast_load_active = false;
        std::array<muse::FastLoader*, 4> fast_arr{nullptr, nullptr, nullptr, nullptr};
        {
            std::vector<uint8_t> stage(16u << 20);
#ifndef B70_XE_LPG
            std::array<std::unique_ptr<muse::FastLoader>, 4> fast_loaders;
            for (int r = 0; r < tp_; ++r) {
                auto fl = std::make_unique<muse::FastLoader>(devs_[r].q, muse::parse_fast_load_env(true),
                                                             &devs_[r].dma_completion_unknown,
                                                             devs_[r].quarantine_ctx_id);
                if (fl->active()) {
                    fast_arr[size_t(r)] = fl.get();
                    fast_load_active = true;
                    fast_loaders[size_t(r)] = std::move(fl);
                }
            }
#endif
            const double t_target0 = b70::now_s();
            uniform_q4k_ = target_all_q4k_ = true;
            for (int r = 0; r < tp_; ++r)
                uniform_q4k_ &= load_rank(file, r, stage, spare[r], fast_arr[size_t(r)], &q8p_s, &repack_s);
            target_wall_s = b70::now_s() - t_target0;
        if (tp_megatron_) {
            bool all_ok = true;
            for (int r = 0; r < tp_; ++r)
                for (const Layer& w : ranks_[r].layers)
                    if (!w.wo_kshard.vnni_packed || !w.down_kshard.vnni_packed) all_ok = false;
            if (!all_ok) {
                auto free_kshard = [&](int r, MuseWeight& w) {
                    if (!w.ptr) return;
                    auto& d = devs_[r];
                    auto it = std::find(d.allocs.begin(), d.allocs.end(), static_cast<void*>(w.ptr));
                    if (it != d.allocs.end()) d.allocs.erase(it);
                    if (d.total_vram_bytes >= w.nbytes) d.total_vram_bytes -= w.nbytes;
                    sycl::free(w.ptr, d.ctx);
                    w = MuseWeight{};
                };
                for (int r = 0; r < tp_; ++r) {
                    devs_[r].q.wait_and_throw();
                    for (Layer& w : ranks_[r].layers) {
                        free_kshard(r, w.wo_kshard);
                        free_kshard(r, w.down_kshard);
                    }
                }
                tp_megatron_ = false;
            }
        }
        if (tp_ > 1)
            std::fprintf(stderr, "[Muse] TP Megatron wo/down: %s\n",
                         tp_megatron_ ? "enabled (2 allreduces/layer in Balanced/Speed)" : "disabled");
        const size_t rank0_budget = rank0_extra + spare[0];
#ifndef B70_XE_LPG
        uniform_prefill_ = uniform_q4k_ && uniform_prefill_on_;
        {
            const bool packed_m16 = ((kq_q5k_ + kq_q6k_) > 0 && kq_xmx_on_ && kq_min_m_ <= 16) ||
                                    (q8p_matrices_ > 0 && q8p_xmx_on_ && q8p_min_m_ <= 16);
            const bool q4k_m16 = muse::bal_m16_q4k_eligible(uniform_q4k_, vnni_matrices_, int8_.on, int8_.min_m,
                                                           muse::muse_verify_chunk_width());
            if (muse::bal_m16_reapply_needed(packed_m16, has_kq_or_q8p_target_, q4k_m16, bal_m16_q4k_)) {
                has_kq_or_q8p_target_ = packed_m16;
                bal_m16_q4k_ = q4k_m16;
                apply_spec_policy();
            }
            // has_kq_or_q8p_target_ is exact only after repack_kq(); re-evaluate wide_rows_ against it, never above what
            // load_rank() already allocated logits_ (and preflight() budgeted) for via verify_rows().
            const int allocated_wide_rows = wide_rows_;
            wide_rows_ = wide_env_ && wide_eligible() ? wide_env_ : 0;
            if (wide_rows_ > allocated_wide_rows) wide_rows_ = 0;
        }
#endif
        {
            // Every matrix by its type in the file. The F32 vectors (norms) do not count.
            std::map<std::string, size_t> counts;
            for (const auto& [tname, t] : file.tensors) {
                if (t.type == GGML_F32 && t.ne[1] <= 1) continue;
                ++counts[ggml_type_name(t.type)];
            }
            const bool mixed = counts.size() > 1;
            const std::string kind = mixed ? "mixed"
                                           : (counts.size() == 1 && counts.begin()->first != "Q4_K"
                                                  ? counts.begin()->first
                                                  : (uniform_q4k_ ? "uniform Q4_K" : "generic Q4_K"));
            std::string list;
            for (const auto& [type, count] : counts) list += " " + type + "=" + std::to_string(count);
            std::fprintf(stderr, "[Muse] Target weights:%s (%s)\n", list.c_str(), kind.c_str());
        }
#if defined(_WIN32) && defined(B70_XE_LPG)
        if (uniform_q4k_ && env_flag("B70_XE_LPG_MUSE_TILES", true))
            std::fprintf(stderr, "[Muse] Q4_K prefill: verified Xe-LPG tiles for 16..256 rows, generic fallback\n");
        else
#endif
        std::fprintf(stderr, "[Muse] Q4_K prefill: %s\n", uniform_prefill_ ? "uniform (verified)" : "generic");
        std::fprintf(stderr, "[Muse] Q4_K decode: %s, VNNI packed matrices: %zu, const s/m: %zu\n",
                     uniform_q4k_ ? "uniform (verified)" : "generic", vnni_matrices_, const_sm_matrices_);
#ifndef B70_XE_LPG
        if (int8_.on && uniform_q4k_ && vnni_matrices_ && quality_.xmx && quality_.bf16x2_dpas)
            std::fprintf(stderr, "[Muse] int8 DPAS: balanced %s, speed %s, lossless off; verify from M=%d, prefill %s\n",
                         muse::i8fast::mode_name(int8_.mode(QualityMode::Balanced)),
                         muse::i8fast::mode_name(int8_.mode(QualityMode::Speed)), int8_.min_m, uniform_prefill_ ? "on" : "off");
        else
            std::fprintf(stderr, "[Muse] int8 DPAS: off\n");
        if (kq_q5k_ + kq_q6k_) {
            const std::string from = kq_int8_on() ? "min_M=" + std::to_string(kq_min_m_) : "off";
            std::fprintf(stderr, "[Muse] KQ XMX tiles: %zu (Q5_K=%zu Q6_K=%zu), int8 %s, fuse_gu_down=%d p32_all=%d m32_split=%d (int8 only; lossless exact)\n",
                         kq_q5k_ + kq_q6k_, kq_q5k_, kq_q6k_, from.c_str(), int(kq_fuse_gu_down_), int(kq_p32_all_), int(muse::kq::m32_split_env()));
        }
        if (q8p_matrices_) {
            const std::string from = kq_int8_on() ? "min_M=" + std::to_string(q8p_min_m_) : "off";
            std::fprintf(stderr, "[Muse] Q8_0_P XMX: %zu matrices (skipping token_embd), int8 %s, prefill_512=%d (lossless 256)\n",
                         q8p_matrices_, from.c_str(), int(kq_prefill_on()));
        }
        size_t iq_lut_bytes = 0;
#ifndef B70_XE_LPG
        for (size_t r = 0; r < ranks_.size(); ++r)
            if (ranks_[r].iq_luts.base) iq_lut_bytes += muse::iqfast::MuseIquantLuts::kBytes;
#endif
        const char* iq_xmx_note = (!quality_.xmx && iq_dpas_on_) ? " [effective=off: B70_MUSE_XMX=0]" : "";
        if (iq_permuted_matrices_)
            std::fprintf(stderr, "[Muse] IQ permuted: iq_permuted=%zu, luts_bytes=%zu%s, dpas_cfg=%s%s (lossless exact)\n",
                         iq_permuted_matrices_, iq_lut_bytes, tp_ > 1 ? " (total across ranks)" : "",
                         iq_dpas_on_ ? "on" : "off", iq_xmx_note);
        else
            std::fprintf(stderr, "[Muse] IQ permuted: iq_permuted=0, luts_bytes=0, dpas_cfg=%s%s\n",
                         iq_dpas_on_ ? "on" : "off", iq_xmx_note);
        const char* k23_xmx_note = (!quality_.xmx && k23_dpas_on_) ? " [effective=off: B70_MUSE_XMX=0]" : "";
        std::fprintf(stderr, "[Muse] K23 permuted: k23_permuted=%zu, dpas_cfg=%s%s%s\n",
                     k23_permuted_matrices_, k23_dpas_on_ ? "on" : "off", k23_xmx_note,
                     k23_permuted_matrices_ ? " (lossless exact)" : "");
        log_iq_strip();   // the engine sets the mode after this: set_quality_mode() logs it again if `active` changes
        std::fprintf(stderr, "[Muse] IQ strip gemm: gemm_v2=%d\n", int(iq_strip_gemm_v2_));
        const char* q4k_raw_xmx_note = (!quality_.xmx && q4k_raw_dpas_on_) ? " [effective=off: B70_MUSE_XMX=0]" : "";
        std::fprintf(stderr, "[Muse] Q4K_raw permuted: q4k_raw_permuted=%zu, dpas_cfg=%s%s%s\n",
                     q4k_raw_permuted_matrices_, q4k_raw_dpas_on_ ? "on" : "off", q4k_raw_xmx_note,
                     q4k_raw_permuted_matrices_ ? " (exact FP32 vs GemvMRKernel/B70_XMX_PREFILL=0)" : "");
        const int eff_narrow_wk = effective_q8p_narrow_wk();
        if (eff_narrow_wk != q8p_narrow_wk_)
            std::fprintf(stderr, "[Muse] Q8P narrow: narrow_wk=%d (configured=%d, gated to 0 on tp=%d), q4k_raw_fast=%d, q4k_raw_dpas=%d\n",
                         eff_narrow_wk, q8p_narrow_wk_, tp_, int(q4k_raw_fast_on_), int(q4k_raw_dpas_on_));
        else
            std::fprintf(stderr, "[Muse] Q8P narrow: narrow_wk=%d, q4k_raw_fast=%d, q4k_raw_dpas=%d\n",
                         eff_narrow_wk, int(q4k_raw_fast_on_), int(q4k_raw_dpas_on_));
        std::fprintf(stderr, "[Muse] IQ m16: iq_m16_fast=%d (M=2..%d, Balanced/Speed only, Lossless excluded)\n", int(iq_m16_fast_), muse::iqm16::kMaxRows);
        std::fprintf(stderr, "[Muse] IQ m16 v2: iq_m16_v2=%d\n", int(iq_m16_v2_));
        if (kq_q5k_ + kq_q6k_ + q8p_matrices_)
            std::fprintf(stderr, "[Muse] exact prefill (0-ULP): SLM team %s (M>=32, 65 wide), qkv/gate BF16 split reuse %s (M>=8)%s\n",
                         exact_team_prefill_ ? "on" : "off", exact_reuse_p_ ? "on" : "off",
                         xmx_prefill_ ? "" : " (both unused: B70_XMX_PREFILL=0)");
        const std::string kv = actual_kv_layout();
        // Which layers run a kernel: those with FP16 K/V, those with Q8_0, or both.
        const bool has_f16 = hybrid_kv_ || !quality_.q8_kv, has_q8 = quality_.q8_kv && !global_fp4_;
        const auto on_kv = [&](bool f16, bool q8) {
            f16 = f16 && has_f16, q8 = q8 && has_q8;
            return !f16 && !q8 ? "off" : f16 && q8 ? "on (f16+q8)" : !hybrid_kv_ ? (q8 ? "on (q8)" : "on (f16)") : q8 ? "global (q8)" : "swa (f16)";
        };
        const bool xmx = quality_.xmx && tp_ == 1;
        std::fprintf(stderr, "[Muse] attention: K/V %s, FA2-128 prompt %s (lossless off), GQA16 decode %s, XMX %s (lossless off), Q8 K/V s8 DPAS %s\n",
                     kv.c_str(), on_kv(fa2_128_, fa2_128_q8_), gqa16_decode_ ? "on" : "off", on_kv(xmx && gqa16_xmx_, xmx && gqa16_xmx_q8_),
                     q8_kv_s8_on() && has_q8 && (fa2_128_q8_ || (xmx && gqa16_xmx_q8_)) ? "on" : "off");
        std::fprintf(stderr, "[Muse] gqa16_m1_fast=%s (B70_MUSE_GQA16_M1_FAST=%d; one-row steps on Q8_0 or FP4 K/V)\n",
                     gqa16_m1_fast_active() ? "on" : "off", gqa16_m1_fast_ ? 1 : 0);
        std::fprintf(stderr, "[Muse] fp4_global_fmt=%s%s\n", global_fp4_ ? muse::fp4kv::fp4_fmt_name(*global_fp4_) : "off",
                     global_fp4_ ? " (B70_MUSE_GLOBAL_KV_FP4=1: compressed K/V in the global layers, lossy; host prefix cache keeps them as FP4)" : "");
        std::fprintf(stderr, "[Muse] FP4 prefill slab: fp4_pf_slab=%d\n", int(fp4_pf_slab_));
        std::fprintf(stderr, "[Muse] FA2-128 exact prompt (0-ULP, FP16 K/V, M>=32): %s\n",
                     !fa2_128_exact_ ? "off" : quality_.q8_kv ? (hybrid_kv_ && !fa2_128_ ? "on (swa)" : "on (swa fallback)") : fa2_128_ ? "on (lossless; fallback if fast declines)" : "on (every mode)");
        if (wide_rows_) {   // every matrix on the int8 kernels, or none of it
            bool all_vnni = uniform_q4k_ && head_.vnni_packed;
            for (const Layer& w : ranks_[0].layers)
                all_vnni = all_vnni && qkv_vnni(w) && w.wo.vnni_packed && w.ff_gate.vnni_packed && w.up.vnni_packed && w.down.vnni_packed;
            // Or on those of muse::kq and muse::q8p. K and V may be raw Q5_K, too narrow for tiles: launch_gemm takes up to 32 rows.
            // Q8_0_P fused gate/up is refused by kq_int8(), so require non-Q8_0_P gate/up. Gate each min_M on whether that format is used.
            const auto kq_or_raw = [](const MuseWeight& w) { return w.kq_xmx || (w.type == GGML_Q5_K && !w.vnni_packed); };
            bool uses_kq = head_.kq_xmx && head_.type != GGML_Q8_0_P;
            bool uses_q8p = head_.kq_xmx && head_.type == GGML_Q8_0_P;
            bool all_kq = kq_int8_on() && head_.kq_xmx;
            for (const Layer& w : ranks_[0].layers) {
                for (const MuseWeight* m : {&w.wq, &w.wk, &w.wv, &w.gate, &w.wo, &w.ff_gate, &w.up, &w.down}) {
                    if (m->kq_xmx) {
                        if (m->type == GGML_Q8_0_P) uses_q8p = true;
                        else uses_kq = true;
                    }
                }
                all_kq = all_kq && w.wq.kq_xmx && w.gate.kq_xmx && w.wo.kq_xmx && w.ff_gate.kq_xmx && w.up.kq_xmx && w.down.kq_xmx &&
                         w.ff_gate.type != GGML_Q8_0_P && w.up.type != GGML_Q8_0_P && kq_or_raw(w.wk) && kq_or_raw(w.wv);
            }
            all_kq = all_kq && (!uses_kq || kq_min_m_ <= 17) && (!uses_q8p || q8p_min_m_ <= 17);
            if (!all_vnni && !all_kq) wide_rows_ = 0;
        }
        if (wide_env_)
            std::fprintf(stderr, "[Muse] wide tree: %s (wide_sampled=%s, wide_q8_kv=%s, lossless off)\n",
                         wide_rows_ ? (std::to_string(wide_rows_) + " rows").c_str() : "off, not available with these settings",
                         wide_sampled_on_ ? "on" : "off", wide_q8_kv_on_ ? "on" : "off");
#endif
        if (!vision_path.empty()) {
            vision_ = std::make_unique<muse::vision::MuseVisionEncoder>(devs_[0], vision_path);
            if (vision_->device_bytes() != vision_reserve_)
                throw std::logic_error("Muse: vision preflight reservation mismatch");
        }
        std::fprintf(stderr, "[Muse] df2_gumbel=%s (B70_MUSE_DF2_GUMBEL=%d, pool=%d, tree_temp=%.3f, has_draft=%d; proposal-only, inactive at temp=0/rep/bans)\n",
                     df2_gumbel_enabled_ ? "on" : "off", df2_gumbel_enabled_ ? 1 : 0, df2_gumbel_pool_, double(df2_gumbel_temp_), int(draft != nullptr));
        const double t_draft0 = b70::now_s();
        if (draft) {
            // The assistant reuses each card's projection scratch. Its longest
            // injection has kPrefill rows. Self-attention uses at most max_rows.
            const bool split = draft_split && uniform_q4k_;
            std::vector<muse::df2::Shard> shards;
            for (int r = 0; r < (split ? tp_ : 1); ++r) {
                auto& a = ranks_[r];
                const auto& h = a.layout.heads;
                if (h.q_dim_loc < muse::df2::kv_dim ||
                    h.q_dim_loc * muse::kPrefill < muse::df2::max_rows * muse::df2::q_dim ||
                    h.kv_dim_loc * muse::kPrefill < muse::df2::max_rows * muse::df2::kv_dim ||
                    a.layout.ff_local * muse::kPrefill < muse::df2::max_rows * muse::df2::ff)
                    throw std::logic_error("Muse: insufficient workspace for DFlash-2 on rank " + std::to_string(r));
                const auto& hs = head_slices_[size_t(r)];
                shards.push_back({muse::df2::Scratch{a.x, a.norm, a.q, a.k, a.v, a.gate, a.attn, a.ff_gate, a.up,
                                                     r == 0 ? logits_ : nullptr, size_t(muse::kPrefill) * h.q_dim_loc},
                                  a.full, a.embedding, hs.w, hs.start, hs.logits, hs.w.vnni_packed});
            }
            if (split) {
                // Uniformity is checked on the actual uploaded weights. Only
                // the assistant appends allocations between here and finish_load.
                std::array<size_t, 4> mark{}, bytes{};
                for (int r = 0; r < tp_; ++r) {
                    mark[r] = devs_[r].allocs.size();
                    bytes[r] = devs_[r].total_vram_bytes;
                }
                try {
                    assistant_ = std::make_unique<muse::df2::Assistant>(devs_, *draft, stage, shards, *gather_,
                                                                        muse::kPrefill, vnni_repack_, &fast_arr);
                } catch (const muse::df2::NonUniformSplit&) {
                    for (int r = 0; r < tp_; ++r) {
                        auto& d = devs_[r];
                        d.q.wait_and_throw();
                        while (d.allocs.size() > mark[r]) {
                            sycl::free(d.allocs.back(), d.ctx);
                            d.allocs.pop_back();
                        }
                        d.total_vram_bytes = bytes[r];
                    }
                }
            }
            if (!assistant_) {
                if (draft_split) {
                    if (full_draft > rank0_budget)
                        throw std::runtime_error("Muse: generic DFlash-2 fallback needs " +
                            std::to_string(full_draft >> 20) + " MiB on rank 0, available " +
                            std::to_string(rank0_budget >> 20) + " MiB after target and reserve. Reduce --ctx.");
                    std::fprintf(stderr, "[Muse] WARN: %s Q4_K weights failed split eligibility, "
                                         "using generic DFlash-2 on rank 0\n", split ? "draft" : "target");
                }
                assistant_ = std::make_unique<muse::df2::Assistant>(
                    devs_[0], *draft, stage, shards[0].scratch, ranks_[0].embedding, head_, head_.vnni_packed,
                    env_flag("B70_MUSE_UNIFORM_Q4K", true) && !draft_split, muse::kPrefill, vnni_repack_, fast_arr[0],
                    head_.iq_permuted || head_.k23_permuted || head_.q4k_raw_permuted);
            }
            if (host_embed_)
                assistant_->set_host_embed([this](sycl::queue& q, const int32_t* ids, float* x, int rows) { lookup_host_embed(q, ids, x, rows); });
#ifndef B70_XE_LPG
            // Borrow the target's lazy per-rank allocation already in preflight.
            assistant_->set_bf16x2_provider(bf16x2_max_k_,
                [this](int r, int k) -> Bf16x2Scratch& { return bf16x2_scratch(devs_[r].q, k); });
            // The drafter reads the target's head. Its own launch_gemm cannot, once the head is in tiles or permuted.
            if (muse::assistant_head_hook_needed(head_.kq_xmx, head_.iq_permuted, assistant_->split(), head_.k23_permuted, head_.q4k_raw_permuted))
                assistant_->set_kq_head([this](const float* src, float* dst, int rows) {
                    if (head_.kq_xmx && df2_fast_draft_ && df2_head_fast_ll_ && quality_.mode == QualityMode::Lossless && kq_int8_on() &&
                        rows >= (head_.type == GGML_Q8_0_P ? q8p_min_m_ : kq_min_m_) && head_.K <= bf16x2_max_k_) {
                        auto& a = ranks_[0];
                        auto& queue = devs_[0].q;
                        auto& s = bf16x2_scratch(queue, head_.K);
                        const bool p32 = kq_use_p32(rows);
                        const auto prev_tag = a.kq_tag;
                        const auto prev_use = s.use.int8;
                        a.kq_tag.set(s.use, nullptr, 0, 0);   // non-reusable sentinel before any partial submission
                        muse::kq::Mats m{.type = head_.type};
                        m.add(head_.ptr, dst, head_.N);
                        const size_t cap = muse::i8fast::prefill_packed_bytes(bf16x2_max_k_);
                        const bool ok = head_.type == GGML_Q8_0_P
                                            ? muse::q8p::try_int8(queue, m, src, s.prefill_packed, cap, head_.K, rows, false, 0, p32)
                                            : muse::kq::try_int8(queue, m, src, s.prefill_packed, cap, head_.K, rows, false, false, 0, p32);
                        if (ok) {
                            a.kq_tag.set(s.use, src, rows, head_.K, p32);
                            a.kq_tag.x = nullptr;
                            return;
                        }
                        a.kq_tag = prev_tag;
                        s.use.int8 = prev_use;
                    }
                    project(devs_[0].q, head_, src, dst, rows);
                });
            if (df2_shadow_mode_ != muse::kq::Shadow::off) {
                std::string why = "it needs a Q5_K, IQ4_XS or uniform Q4_K head of the target in tiles on one card, the int8 kernels, B70_MUSE_KQ_MIN_M <= 15, and B70_MUSE_KQ_P32_ALL=0";
                const auto src = df2_shadow_src();
                const bool fits = src && !assistant_->split() && kq_int8_on() && !kq_p32_all_ && kq_min_m_ <= 15 &&
                                  head_.K == cfg_.n_embd && head_.N == cfg_.vocab_size && cfg_.n_embd <= bf16x2_max_k_;
                const char* const kind = df2_shadow_mode_ == muse::kq::Shadow::q2 ? "2-bit" : "1-bit";
                // What preflight() left after the assistant that was loaded.
                if (fits && init_df2_shadow(rank0_budget - std::min(rank0_budget, full_draft), why)) {
                    assistant_->set_kq_head_topk([this](const float* norm, float* logits, size_t logits_cap, sampler::Cand* cand, uint32_t* counts, int rows, int out_k, bool is_pool) {
                        return kq_head_topk(norm, logits, logits_cap, cand, counts, rows, out_k, is_pool);
                    });
                    std::fprintf(stderr, "[Muse] DFlash-2 shadow head: %s of %s, %d bands per row, at most %d, +%.1f MiB VRAM%s\n", kind, muse::shadow::src_name(*src), df2_shadow_bm_, df2_shadow_cap_,
                                 double(muse::kq::shadow_bytes(df2_shadow_mode_, head_.N, head_.K)) / double(1u << 20),
                                 df2_head_topk_env_ ? ". B70_MUSE_DF2_HEAD_TOPK=1 is ignored" : "");
                } else {
                    std::fprintf(stderr, "[Muse] WARN: B70_MUSE_DF2_SHADOW_HEAD (%s) is off: %s\n", kind, why.c_str());
                }
            }
            const bool head_topk_env = df2_head_topk_env_ && !df2_shadow_buf_ && kq_int8_on() && kq_min_m_ <= 15 &&
                                       head_.kq_xmx && head_.type != GGML_Q8_0_P && !assistant_->split();
            if (head_topk_env) df2_shortlist_ = muse::df2::parse_df2_shortlist(std::getenv("B70_MUSE_DF2_HEAD_SHORTLIST"));
            // SHORTLIST=0 routes full-vocab through the faster kq_head_ + df2_topk baseline.
            const bool head_topk = head_topk_env && df2_shortlist_ > 0;
            if (head_topk) {
                if (df2_shortlist_ < cfg_.vocab_size) {
                    std::string rows = std::getenv("B70_MUSE_DF2_HEAD_SHORTLIST") ? std::getenv("B70_MUSE_DF2_HEAD_SHORTLIST") : "", why;
                    for (char& c : rows) c = char(std::tolower(static_cast<unsigned char>(c)));
                    // What preflight() left after the assistant that was loaded.
                    if (!init_df2_short_head(rows.empty() || rows == "auto", rank0_budget - std::min(rank0_budget, full_draft), why))
                        std::fprintf(stderr, "[Muse] df2_head_topk shortlist: contiguous prefix, base_rows=%d, +0 bytes VRAM (%s)\n",
                                     df2_shortlist_ / 64 * 64, why.c_str());
                }
                init_df2_bands();
                assistant_->set_kq_head_topk([this](const float* norm, float* logits, size_t logits_cap, sampler::Cand* cand, uint32_t* counts, int rows, int out_k, bool is_pool) {
                    return kq_head_topk(norm, logits, logits_cap, cand, counts, rows, out_k, is_pool);
                });
            }
            if (head_.kq_xmx)
                std::fprintf(stderr, "[Muse] DFlash-2 df2_head_topk: %s, shortlist %s, tree fill %s, graft %s\n", head_topk ? "on" : "off",
                             !head_topk ? "unused" : df2_base_bands_ * 16 < cfg_.vocab_size ? std::to_string(df2_base_bands_ * 16).c_str() : "full",
                             wide_tree_active() && ddtree_fill_env_ && !ddtree_cut_explicit_ ? "on" : "off", graft_on() ? "on" : "off");
            if (wide_rows_ && head_.kq_xmx)
                std::fprintf(stderr, "[Muse] DFlash-2 wide_adapt: %s, ratio %.3f (when wide tree active)\n",
                             wide_adapt_on_ ? "auto/on" : "off", wide_adapt_ratio_);
#endif
            sync_assistant_quality();
#ifndef B70_XE_LPG
            const bool df2_fast_active = df2_fast_draft_ && (int8_.on && assistant_->uniform_tiles() && quality_.xmx && quality_.bf16x2_dpas);
            if (!uniform_q4k_)   // the target's lines above do not speak for the drafter
                std::fprintf(stderr, "[Muse] DFlash-2 int8 DPAS: %s, prefill %s (lossless %s)\n",
                             int8_.on && assistant_->uniform_tiles() && quality_.xmx && quality_.bf16x2_dpas ? "on" : "off",
                             draft_uniform_prefill() ? "uniform" : "generic", df2_fast_active ? "too" : "off");
            std::fprintf(stderr, "[Muse] DFlash-2 fast draft in lossless: %s (kq_head=%s)\n",
                         !df2_fast_draft_ ? "off" : df2_fast_active ? "on (balanced drafter kernels, exact target)" : "on (limited by active drafter flags, exact target)",
                         df2_head_fast_ll_ ? "fast" : "exact");
            if (df2_full_forward_)
                std::fprintf(stderr, "[Muse] DFlash-2 full-forward geometry: on (B70_MUSE_DFLASH_FULL_FORWARD=1, block=%d rows)\n",
                             muse::df2::max_rows);
#endif
            for (auto& d : devs_) d.q.wait_and_throw();
        }
            draft_s = draft ? (b70::now_s() - t_draft0) : 0.0;
#ifndef B70_XE_LPG
            for (int r = 0; r < tp_; ++r) if (fast_loaders[size_t(r)]) fast_loaders[size_t(r)]->drain();
#endif
            for (auto& d : devs_) d.q.wait_and_throw();
            total_s = b70::now_s() - t_load0;
        }   // FastLoader scope ends here: DMA drained, pinned buffers freed, pool threads joined.
        const double target_raw_s = std::max(0.0, target_wall_s - q8p_s - repack_s);
        std::fprintf(stderr, "[Muse] load phases: target_raw=%.3fs target_q8p=%.3fs repack_kq=%.3fs draft=%.3fs total=%.3fs (fast_load=%s)\n",
                     target_raw_s, q8p_s, repack_s, draft_s, total_s, fast_load_active ? "on" : "off");
        if (gather_) gather_->init(devs_, muse::kPrefill, max_gather_shard(), cfg_.n_ff);
        init_host_cache();
#ifndef B70_XE_LPG
        if (slots_ > 1)
            // wide_cache: as under --serve, which set_serve_mode() has yet to announce.
            std::fprintf(stderr, "[Muse] slots: %d of %d tokens, K/V %.2f GiB. Prompt lookup is off; wide_cache=%d wide_sampling=%d wide_fast_paths=%d\n",
                         slots_, ctx_, double(muse::slots_kv_bytes(cfg_, ranks_[0].layout, ctx_, slots_, quality_.q8_kv, hybrid_kv_, global_fp4_)) /
                                           double(size_t(1) << 30),
                         int(supports_wide_batch() && parse_host_cache_env(hc_env_slots(), true).enabled), int(supports_wide_sampling()),
                         int(wide_fast_paths_));
        iq_luts_guard.armed = false;
#endif
    }

    ~MuseGlimmerGraph() override {
        try { prof_report(); } catch (...) {}
        try { report_df2_gumbel_stats(); } catch (...) {}
#ifndef B70_XE_LPG
        report_iq_strip();
        const size_t iq_n = std::min(devs_.size(), ranks_.size());
        for (size_t r = 0; r < iq_n; ++r) {
            try { muse::iqfast::free_luts(devs_[r].q, ranks_[r].iq_luts); } catch (...) {}
        }
#endif
        // Drain and free lazy pinned HC staging before devs_ (and their contexts) are torn down.
        if (hc_stage_[0] || hc_stage_[1]) {
            try { if (!devs_.empty()) devs_[0].q.wait(); } catch (...) {}
            for (uint8_t*& buf : hc_stage_) {
                if (!buf) continue;
                try {
                    if (!devs_.empty()) sycl::free(buf, devs_[0].q.get_context());
                } catch (...) {}
                buf = nullptr;
            }
        }
    }

    void set_serve_mode(bool serve) override {
        hc_serve_mode_ = serve;
        init_host_cache();
    }
    // F and KP keep one sequence, with hc_hist_ and next tokens. Several slots share the cache through WR instead.
    bool supports_host_prefill() const override { return slots_ == 1 && hc_active(); }
    PrefillCacheStats last_prefill_stats() const override { return hc_last_; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        hc_last_ = {};
        set_last_prefill_cancelled(false);
        if (n == 0) return -1;
        const bool fresh = (pos_ == 0);
        if (fresh) hc_last_prompt_snapshot_len_ = 0;
        const size_t prev_prompt_len = hc_last_prompt_snapshot_len_;
        // Committed on a normal return only: after a cancel or an exception there is no prompt entry to protect.
        struct PromptProtectGuard {
            size_t& len;
            size_t commit_len = 0;
            bool committed = false;
            ~PromptProtectGuard() { len = committed ? commit_len : 0; }
        } prompt_guard{hc_last_prompt_snapshot_len_};
        if (!tokens) throw std::invalid_argument("Muse: null prompt tokens");
        check_append(n);
        for (size_t i = 0; i < n; ++i) {
            if (!is_picture(tokens[i]) && (tokens[i] < 0 || tokens[i] >= cfg_.vocab_size))
                throw std::invalid_argument("Muse: token outside vocabulary");
        }
        prefill_.prepare(pos_, int(n));
        const bool sampling = logits_selection_active();
        const size_t lookup_n = sampling ? (n - 1) : n;
        size_t restored = 0;
        int32_t next_tok = -1;
        if (supports_host_prefill() && pos_ == 0 && lookup_n > 0) {
            const size_t first_img = muse::hc_plan::first_picture_token(tokens, n);
            const HostCacheEntry* hit = nullptr;
            if (first_img < lookup_n) {
                hit = hc_cache_.find_longest_prefix(
                    hc_key(vision_epoch_), tokens, lookup_n, /*touch=*/true, /*allow_exact_without_next=*/sampling);
                if (hit && !muse::hc_plan::hc_image_hit_usable(hit->tokens.size(), first_img)) hit = nullptr;
            }
            if (!hit) {
                const auto fb = muse::hc_plan::plan_hc_text_fallback(lookup_n, first_img, n, sampling,
                                                                    /*have_image_hit=*/false);
                if (fb.use_text) {
                    hit = hc_cache_.find_longest_prefix(hc_key(0), tokens, fb.text_n, /*touch=*/true,
                                                       /*allow_exact_without_next=*/fb.allow_exact_without_next);
                }
            }
            const double t0 = now_s();
            hit = checked_hc_hit(hit);
            if (hit) {
                try {
                    restore_host_snapshot(*hit);
                } catch (...) {
                    hc_hist_ok_ = false;
                    try { reset(); } catch (...) {}
                    throw;
                }
                hc_last_.restore_ms = (now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                prefill_.prepare(pos_, int(n - restored));
                if (restored == n) {
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        prefill_.reset();
                        hc_last_.restored = restored;
                        hc_last_.evaluated = 0;
                        return -1;
                    }
                    next_tok = hit->next_tok;
                }
            }
        }
        prompt_guard.commit_len = fresh ? restored : prev_prompt_len;
        if (restored < n) {
            const int eff_chunk = std::clamp(max_chunk, 1, prefill_rows());
            size_t off = restored;
            bool cancelled = false;
            while (off < n && !(cancelled = cancel_requested())) {
                const int chunk = int(std::min<size_t>(size_t(eff_chunk), n - off));
                const bool is_last = (off + size_t(chunk) == n);
                next_tok = forward_chunk(tokens + off, chunk, is_last);
                off += size_t(chunk);
            }
            if (cancelled || cancel_requested()) {   // the second poll: an X during the last chunk
                // Rows [0, pos_) stay live; no snapshot, so the reply is not delayed.
                set_last_prefill_cancelled(true);
                prefill_.reset();   // the prompt ends here, not at the target prepare() set
                hc_last_.restored = restored;
                hc_last_.evaluated = off - restored;
                return -1;
            }
            if (supports_host_prefill()) {
                const double t0 = now_s();
                // No protection here: the longer prompt of the next turn may replace the one of this turn.
                bool already_present = false;
                const bool saved = save_host_snapshot(sampling ? -1 : next_tok, /*protected_prefix_len=*/0, &already_present);
                if (saved) hc_last_.keep_ms = (now_s() - t0) * 1e3;
                if (saved || already_present) prompt_guard.commit_len = size_t(pos_);
            }
        }
        hc_last_.restored = restored;
        hc_last_.evaluated = n - restored;
        prompt_guard.committed = !cancel_requested();
        return next_tok;
    }

    int current_pos() const override { return pos_; }
    int slot_ctx_limit() const override { return ctx_; }
    int max_prefill_chunk() const override { return prefill_rows(); }
    size_t total_vram_bytes() const override {
        size_t bytes = 0;
        for (const auto& d : devs_) bytes += d.total_vram_bytes;
        return bytes;
    }
    bool supports_sampling() const override { return slots_ == 1; }
    bool supports_mtp() const override { return assistant_ != nullptr; }
    bool supports_vision() const override { return vision_ != nullptr; }
    bool is_picture(int32_t id) const noexcept override { return find_picture(id) != nullptr; }
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        if (!vision_) throw NoVisionError();
        if (key < 0 || key >= (1 << 30) - 1)
            throw std::invalid_argument("Muse picture key must be 0..1073741822");
        const auto geo = muse::vision::plan_geometry(w, h, vision_->max_picture_rows());
        const size_t bytes = size_t(geo.rows) * cfg_.n_embd * sizeof(float);
        const size_t cap = size_t(std::max(0, env_int("B70_MUSE_PICTURE_CACHE_MB", 512))) << 20;
        if (bytes > cap) throw std::invalid_argument("Muse picture exceeds B70_MUSE_PICTURE_CACHE_MB");
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec)
            throw std::invalid_argument("Muse picture path is not a regular file");
        const auto rgb = muse::vision::read_rgb(path, geo.rgb_bytes);
        const int32_t wh[2] = {w, h};
        muse::vision::Sha256 sha;
        sha.update(wh, sizeof(wh));
        sha.update(rgb.data(), rgb.size());
        const auto content = sha.digest();
        const auto projector = vision_->projector_identity();
        auto format = [&](const Picture& pic, bool cached) {
            char text[160];
            std::snprintf(text, sizeof(text), "@@IMG %d %d %d %.3f%s", key, pic.count, pic.first_id,
                          cached ? 0.0 : vision_->last_seconds(), cached ? " cached" : "");
            return std::string(text);
        };
        const uint32_t ukey = uint32_t(key);
        const auto old = pictures_.find(ukey);
        if (old != pictures_.end()) {
            Picture& held = old->second;
            if (held.w != w || held.h != h || held.content != content)
                throw std::invalid_argument("image-id-collision: key " + std::to_string(key) + " holds another picture");
            if (held.projector == projector) {
                held.used = ++picture_clock_;
                reply = format(held, true);
                return;
            }
            std::vector<float> rows;
            if (vision_->encode(rgb.data(), rgb.size(), w, h, rows) != held.count ||
                rows.size() != size_t(held.count) * cfg_.n_embd)
                throw std::runtime_error("Muse vision: inconsistent replacement row count");
            auto message = format(held, false);
            for (auto& d : devs_) d.q.wait_and_throw();
            held.rows.swap(rows);
            held.projector = projector;
            held.used = ++picture_clock_;
            // Bump epoch (skips 0 on wrap) instead of clearing HC: text-only prefixes survive, stale
            // image-bearing entries stay unreachable under the new epoch. Keep live history only if it
            // has no old-projector picture embeddings already baked into its KV.
            const uint32_t next_ep = muse::hc_plan::next_vision_epoch(vision_epoch_);
            if (next_ep <= vision_epoch_) {   // wrap-only clear prevents aliasing old epoch-1 entries
                hc_cache_.clear();
                hc_sidecar_.clear();
                hc_last_prompt_snapshot_len_ = 0;
            }
            vision_epoch_ = next_ep;
            if (muse::hc_plan::first_picture_token(hc_hist_) < hc_hist_.size()) {
                hc_hist_.clear();
                hc_hist_ok_ = false;
                hc_last_prompt_snapshot_len_ = 0;
            }
            reply = std::move(message);
            return;
        }
        if (next_picture_id_ + geo.rows > (int64_t(1) << 30))
            throw std::runtime_error("Muse picture ID space exhausted");
        Picture pic;
        pic.key = ukey; pic.w = w; pic.h = h; pic.count = geo.rows;
        pic.first_id = int32_t(next_picture_id_); pic.content = content; pic.projector = projector;
        pic.used = ++picture_clock_;
        if (vision_->encode(rgb.data(), rgb.size(), w, h, pic.rows) != pic.count || pic.rows.size() * 4 != bytes)
            throw std::runtime_error("Muse vision: inconsistent encoded row count");
        auto message = format(pic, false);
        // No pageable source can be evicted while any rank still has a copy queued.
        for (auto& d : devs_) d.q.wait_and_throw();
        auto [it, inserted] = pictures_.emplace(ukey, std::move(pic));
        if (!inserted) throw std::logic_error("Muse picture insertion race");
        try {
            picture_ranges_.emplace(it->second.first_id, ukey);
        } catch (...) {
            pictures_.erase(it);
            throw;
        }
        next_picture_id_ += geo.rows;
        picture_bytes_ += bytes;
        trim_picture_cache();
        reply = std::move(message);
    }
    bool mtp_is_adaptive() const override { return assistant_ != nullptr && (adaptive_draft_ || depth_lo_ != depth_hi_); }
    void set_fixed_spec_depth(int k) {
        if (k < 1 || k >= muse::df2::max_rows) throw std::invalid_argument("Muse: fixed draft depth must be 1..15");
        spec_explicit_ = true;
        adapt_env_.clear();
        spec_k_ = depth_ = depth_lo_ = depth_hi_ = k;
        hot_streak_ = cold_streak_ = 0;
        adaptive_draft_ = false;
#ifndef B70_XE_LPG
        stepk_policy_ = false;
        apply_ddtree_policy();
#endif
    }
    bool last_forward_used_split_head() const { return last_split_head_; }
    void copy_last_logits(float* dst, int scores) {
        if (!dst || scores < 1 || scores != last_scores_)
            throw std::invalid_argument("Muse: expected the last forward's scored rows");
#ifndef B70_XE_LPG
        if (last_fused_head_)
            throw std::logic_error("Muse: logits unavailable when B70_MUSE_KQ_HEAD_ARGMAX=1; set B70_MUSE_KQ_HEAD_ARGMAX=0");
#endif
        const size_t vocab = cfg_.vocab_size;
        if (!last_split_head_) {
            devs_[0].q.memcpy(dst, logits_, scores * vocab * sizeof(float)).wait_and_throw();
            return;
        }
        for (int r = 0; r < tp_; ++r) {
            const auto& hs = head_slices_[r];
            auto& q = devs_[r].q;
            for (int m = 0; m < scores; ++m) {
                q.memcpy(dst + m * vocab + hs.start, hs.logits + size_t(m) * hs.w.N, hs.w.N * sizeof(float));
                q.wait_and_throw();
            }
        }
    }
    bool supports_prompt_lookup() const override { return !assistant_ && slots_ == 1; }
    int mtp_draft_count() const override { return assistant_ ? spec_k_ : lookup_k_; }
    const char* spec_kind() const override { return assistant_ ? "dflash2" : (lookup_k_ ? "lookup" : "none"); }
    void set_spec_stats(bool on) override { spec_stats_ = on; }
    void finish_request() override { finish_request_impl(/*allow_save=*/!last_req_cancelled_); }
    void finish_request_impl(bool allow_save) {
        double finish_keep_ms = 0.0;
        const size_t prot_len =
            (allow_save && supports_host_prefill() && hc_hist_ok_ && pos_ > 0) ? hc_last_prompt_snapshot_len_ : 0;
        if (allow_save && supports_host_prefill() && hc_hist_ok_ && pos_ > 0) {
            const double t0 = now_s();
            try {
                if (save_host_snapshot(/*next_tok=*/-1, prot_len)) finish_keep_ms = (now_s() - t0) * 1e3;
            } catch (...) {
                hc_hist_ok_ = false;
                hc_last_prompt_snapshot_len_ = 0;
                throw;
            }
        }
        if (hc_stats_ && hc_active()) {
            std::fprintf(stderr,
                         "[Muse-HC] req_done: pos=%d restored=%zu eval=%zu restore_ms=%.2f keep_ms=%.2f "
                         "finish_keep_ms=%.2f entries=%zu used_bytes=%zu max_bytes=%zu hits=%zu misses=%zu "
                         "evictions=%zu skips_oversize=%zu skips_protected=%zu prot_len=%zu\n",
                         pos_, hc_last_.restored, hc_last_.evaluated, hc_last_.restore_ms, hc_last_.keep_ms,
                         finish_keep_ms, hc_cache_.entry_count(), hc_cache_.used_bytes(), hc_cache_.max_bytes(),
                         hc_cache_.hits(), hc_cache_.misses(), hc_cache_.evictions(), hc_cache_.skips_oversize(),
                         hc_cache_.skips_protected(), prot_len);
        }
        prefill_.reset();
        if (spec_stats_ && assistant_ && stats_.steps) {
            const int pmax = (depth_hi_ > 7 || stats_.through[8] > 0) ? 15 : 7;
            std::fprintf(stderr, "[Muse] DFlash-2 steps=%d guessed=%d kept=%d prefix=%d",
                         stats_.steps, stats_.guessed, stats_.kept, stats_.through[1]);
            for (int k = 2; k <= pmax; ++k) std::fprintf(stderr, ",%d", stats_.through[k]);
            if (stats_.tree_steps)
                std::fprintf(stderr, " tree_steps=%d tree_branch_hits=%d wide_clipped_steps=%d",
                             stats_.tree_steps, stats_.tree_branch_hits, stats_.wide_clipped_steps);
#ifndef B70_XE_LPG
            if (pl_bypass_env_)
                std::fprintf(stderr, " bypass=%d/%d/%d", stats_.bypass_steps, stats_.bypass_guessed, stats_.bypass_kept);
            if (stepk_calib_active())
                std::fprintf(stderr, " stepk_sw=%d stepk_gears=%d,%d,%d stepk_ms=%.2f,%.2f,%.2f", stats_.stepk_sw,
                             stats_.stepk_gears[0], stats_.stepk_gears[1], stats_.stepk_gears[2],
                             double(stepk_calib_.cost_ms[3]), double(stepk_calib_.cost_ms[7]), double(stepk_calib_.cost_ms[15]));
#endif
            std::fputc('\n', stderr);
        }
#ifndef B70_XE_LPG
        report_iq_strip();
        pl_bypass_.in_bypass_ = false;   // the next request has to find a passage of its own
#endif
        report_df2_gumbel_stats();
        prof_report();
        stats_ = {};
    }

    bool set_quality_mode(int mode, int, float) override {
        if (pos_ != 0 || std::any_of(slot_pos_.begin(), slot_pos_.end(), [](int p) { return p != 0; }) || !quality_.set(mode))
            return false;
        const int old_spec = spec_k_, old_lo = depth_lo_, old_hi = depth_hi_, old_depth = depth_;
        const int old_hot = hot_streak_, old_cold = cold_streak_;
        const bool old_adapt = adaptive_draft_;
        apply_spec_policy();
        if (spec_k_ == old_spec && depth_lo_ == old_lo && depth_hi_ == old_hi && adaptive_draft_ == old_adapt) {
            depth_ = old_depth;
            hot_streak_ = old_hot;
            cold_streak_ = old_cold;
        }
#ifndef B70_XE_LPG
        stepk_calib_.reset_all();   // the steps of another mode have other costs
        if (iq_strip_active() != iq_strip_logged_active_) log_iq_strip();
#endif
        sync_assistant_quality();
        hc_last_prompt_snapshot_len_ = 0;
        return true;
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if (assistant_ || key != "prompt_lookup" || pos_ != 0 || val < 0 || val >= kVerifyChunkMax || (slots_ > 1 && val))
            return false;
        lookup_.configure(val, 3, ctx_);
        lookup_k_ = val;
        return true;
    }
    void reset() override {
#ifndef B70_XE_LPG
        invalidate_iq_strip_act();
#endif
        std::exception_ptr first_err;
        for (auto& d : devs_) {
            try { d.q.wait_and_throw(); }
            catch (...) { if (!first_err) first_err = std::current_exception(); }
        }
        // Never snapshot KV from reset(): finish_request() already keeps clean request tails,
        // and error-path resets must never cache torn state or mask first_err.
        finish_request_impl(/*allow_save=*/false);
        if (gather_) gather_->reset(devs_);
        if (assistant_) assistant_->reset();
        if (!adaptive_draft_) depth_ = depth_lo_ = depth_hi_ = spec_k_;
        else depth_ = spec_k_;
        hot_streak_ = cold_streak_ = 0;
        last_split_head_ = false;
#ifndef B70_XE_LPG
        last_fused_head_ = false;
#endif
        last_scores_ = 0;
        pos_ = ring_.hw = ring_.last_lo = 0;
        for (int& p : slot_pos_) p = 0;
        for (auto& ring : slot_ring_) ring.hw = ring.last_lo = 0;
        history_.clear();
#ifndef B70_XE_LPG
        reset_draft_context();
        stepk_calib_.reset_session();
#endif
        hc_hist_.clear();
        hc_hist_ok_ = true;
        hc_last_ = {};
        hc_last_prompt_snapshot_len_ = 0;
#ifndef B70_XE_LPG
        if (slots_ > 1)
            for (int s = 0; s < slots_; ++s) {
                rewind_slot(s, 0);
                clear_slot_lcp(s);
                slot_sampling_[size_t(s)] = {};
            }
#endif
        lookup_.clear();
        sampling_history.clear();
        if (first_err) std::rethrow_exception(first_err);
    }
    void prepare_kv_append(size_t rows, int = 0) override {
        check_append(rows);
        prefill_.prepare(pos_, int(rows));
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        try {
            const ProfStep step(*this, M > 1 ? prof_prefill_ : prof_decode_, M);
            int32_t next = -1;
            const bool skip = assistant_ && prefill_.skip(pos_, M, compute_logits);
            forward(tokens, M, compute_logits ? 1 : 0, &next, skip);
            commit(tokens, M, skip);
            return next;
        } catch (...) {
            hc_hist_ok_ = false;
            throw;
        }
    }

#ifndef B70_XE_LPG
    bool supports_wide_batch() const override { return tp_ == 1 && slots_ > 1 && !assistant_; }
    int max_wide_slots() const override { return slots_; }
    bool supports_wide_mask() const override { return supports_wide_batch(); }
    bool supports_slot_prefill() const noexcept override { return tp_ == 1 && slots_ > 1 && !assistant_; }

    // Wave-P1B, serve `WR`: load the longest saved prefix of a prompt into a slot. The prompt goes on at out_restored, with prefill_slot_chunk().
    // A chunk that ends at out_lcp_target (0: none) without logits saves what the slot then holds, for the prompts that share it.
    bool supports_wide_prefix_cache() const noexcept { return supports_wide_batch() && hc_active(); }
    bool restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint, int& out_restored, int& out_lcp_target) {
        if (!supports_wide_prefix_cache()) return false;
        check_slot_call();
        check_slot(slot);
        if (!tokens || n < 2 || n > ctx_ || lcp_hint < 0)
            throw std::invalid_argument("Muse wide prefix: 2..ctx tokens and a hint >= 0 required");
        check_vocab(tokens, n);
        int restored = 0;
        // Never the whole prompt: WC needs a row to score.
        if (const HostCacheEntry* hit = checked_hc_hit(hc_cache_.find_longest_prefix(hc_key(0), tokens, size_t(n - 1), /*touch=*/true,
                                                                                     /*allow_exact_without_next=*/true))) {
            restore_slot_snapshot(slot, *hit);
            restored = int(hit->tokens.size());
        }
        const bool lcp_on = host_cache_lcp_enabled();
        const size_t minimum = hc_cache_.min_tokens();
        const size_t planned = prefix_lcp_.plan_checkpoint(tokens, size_t(n), size_t(restored), minimum, lcp_on);
        const int target = muse::wide_cache::lcp_target(planned, size_t(restored), n, minimum, lcp_hint, ctx_, lcp_on);
        slot_lcp_target_[size_t(slot)] = target;
        slot_lcp_saved_[size_t(slot)] = size_t(restored);
        slot_lcp_armed_[size_t(slot)] = 1;
        out_restored = restored;
        out_lcp_target = target;
        // Last, and optional: without memory for it, only later prompts miss a checkpoint.
        if (lcp_on) {
            try { prefix_lcp_.record(tokens, size_t(n)); }
            catch (const std::bad_alloc&) {}
        }
        return true;
    }

    // Wave-P1B, serve `WS`: sampling of one slot, in WC and W, until the next call or reset(). The tokens are those of a graph with one slot
    // under set_sampling(). supports_sampling() stays false: that one is for the whole graph, and the calls of the slots refuse it.
    bool supports_wide_sampling() const noexcept { return kWideSlotApi && supports_wide_batch(); }
    bool slot_sampling_active(int slot) const noexcept {
        return slot >= 0 && size_t(slot) < slot_sampling_.size() && sampling_needed(slot_sampling_[size_t(slot)]);
    }
    // If it throws, the slot keeps its parameters and its history.
    void set_slot_sampling(int slot, const sampler::SamplingParams& p) {
        if (!supports_wide_sampling()) throw std::runtime_error("Muse: no slots, start with --slots 2..16 on one card");
        check_slot(slot);
        if (const std::string why = sampler::validate_sampling_params(p); !why.empty()) throw std::invalid_argument(why);
        const size_t s = size_t(slot);
        sampler::SamplingParams own = p;
        own.banned_tokens = nullptr;   // not owned, as in set_sampling()
        own.n_banned = 0;
        // The slot may hold tokens already, as after a WR. A chunk or step at position 0 drops those of an earlier request.
        std::vector<int32_t> seen;
        if (const size_t held = size_t(slot_pos_[s]); held && sampling_needed(own)) {
            if (slot_hc_hist_ok_[s] && slot_hc_hist_[s].size() == held) {
                seen = slot_hc_hist_[s];
            } else if (slot_sampling_active(slot) && slot_sampling_history_[s].size() == held) {
                slot_sampling_[s] = own;   // append_slot_history() ran out of memory, but this history is complete
                return;
            } else {
                throw std::runtime_error("Muse: slot history unavailable for mid-slot sampling");
            }
        }
        slot_sampling_[s] = own;
        slot_sampling_history_[s].swap(seen);
    }
    void reset_slot_sampling(int slot) { set_slot_sampling(slot, {}); }

    void forward_wide_batch(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out) override {
        forward_wide_batch_masked(tokens, slots, pos_arr, B, nullptr, out);
    }
    // One token for each of B slots. The head runs for every row or for none: its cost is reading its weights, and a step whose
    // rows are all scored keeps the paths of a verification step. -1 for rows that need no logits.
    void forward_wide_batch_masked(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B,
                                   const uint8_t* needs_logits, int32_t* out) override {
        check_slot_call();
        const char* why = nullptr;
        if (!muse::validate_wide_batch(slots_, ctx_, slot_pos_.data(), tokens, slots, pos_arr, B, &why))
            throw std::invalid_argument(std::string("Muse wide step: ") + why);
        if (!out) throw std::invalid_argument("Muse wide step: null output");
        check_vocab(tokens, B);

        // Everything that can refuse the step comes before the first change.
        std::array<gemma4_ring::Config, muse::kMaxWideSlots> rings{};
        std::array<int, muse::kMaxWideSlots> ring_pos{};
        for (int b = 0; b < B; ++b) {
            check_restore_floor(slots[b], pos_arr[b]);
            rings[size_t(b)] = slot_ring_[size_t(slots[b])];
            ring_pos[size_t(b)] = gemma4_ring::translate(rings[size_t(b)], pos_arr[b], 1);
        }
        SlotStep step;
        const auto& layout = ranks_[0].layout.heads;
        for (const bool swa : {false, true}) {
            const auto it = std::find_if(ranks_[0].layers.begin(), ranks_[0].layers.end(),
                                         [&](const Layer& w) { return (w.plan.window > 0) == swa; });
            if (it == ranks_[0].layers.end()) continue;
            if (!muse::build_wide_slot_table(swa ? step.swa : step.full, slots, pos_arr, swa ? ring_pos.data() : pos_arr, B,
                                             layout.h_local, it->plan.window, it->slot_kv / size_t(layout.kv_dim_loc),
                                             detail::gqa_splitk_enabled(), &why))
                throw std::invalid_argument(std::string("Muse wide step: ") + why);
        }

        const bool any_needed = !needs_logits || std::any_of(needs_logits, needs_logits + B, [](uint8_t need) { return need != 0; });
        // Stage all outputs locally before writing out (protects against out aliasing slots/pos_arr/tokens).
        std::array<int32_t, muse::kMaxWideSlots> staged_out{};
        staged_out.fill(-1);
        std::array<uint8_t, muse::kMaxWideSlots> staged_need{};
        for (int b = 0; b < B; ++b) staged_need[size_t(b)] = (!needs_logits || needs_logits[b]) ? 1u : 0u;
        // Every slot has one row at most. Once all have room for its token, nothing after forward() can throw.
        for (int b = 0; b < B; ++b) reserve_slot_histories(slots[b], 1);
        // If the step fails, the slots still hold the tokens before their rows.
        for (int b = 0; b < B; ++b) {
            slot_ring_[size_t(slots[b])] = rings[size_t(b)];
            slot_pos_[size_t(slots[b])] = pos_arr[b];
            rewind_slot(slots[b], pos_arr[b]);
            if (pos_arr[b] == 0) clear_slot_lcp(slots[b]);
            if (staged_need[size_t(b)] && slot_sampling_active(slots[b])) step.sampled |= 1u << b;
        }
        sync_slot0();
        const ProfStep prof(*this, prof_decode_, B);
        std::array<int32_t, muse::kMaxWideSlots> next{};
        try {
            forward(tokens, B, any_needed ? B : 0, next.data(), false, nullptr, &step);
        } catch (...) {
            last_scores_ = 0;
            throw;
        }
        for (int b = 0; b < B; ++b) {
            slot_pos_[size_t(slots[b])] = pos_arr[b] + 1;
            append_slot_history(slots[b], tokens + b, 1);
            append_slot_sampling_history(slots[b], tokens + b, 1);
            if (any_needed && staged_need[size_t(b)]) staged_out[size_t(b)] = next[size_t(b)];
        }
        sync_slot0();
        std::copy_n(staged_out.data(), B, out);
    }
    // A prompt chunk of one slot, on the kernels and with the bits of forward_chunk(). M: up to max_prefill_chunk().
    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        check_slot_call();
        check_slot(slot);
        const size_t s = size_t(slot);
        if (!tokens || M < 1 || M > prefill_rows())
            throw std::invalid_argument("Muse slot prefill: chunks of 1.." + std::to_string(prefill_rows()) + " tokens");
        if (pos0 < 0 || pos0 > slot_pos_[s] || M > ctx_ - pos0)
            throw std::invalid_argument("Muse slot prefill: position outside the slot or the context");
        check_vocab(tokens, M);
        check_restore_floor(slot, pos0);
        {   // As above: refuse before the first change. forward() translates again.
            auto ring = slot_ring_[s];
            (void)gemma4_ring::translate(ring, pos0, M);
        }
        if (pos0 == 0 && muse::wide_cache::clear_lcp_on_pos0(slot_lcp_armed_[s] != 0, slot_lcp_saved_[s])) clear_slot_lcp(slot);
        slot_lcp_armed_[s] = 0;
        rewind_slot(slot, pos0);
        int32_t next = -1;
        {
            const ProfStep prof(*this, M > 1 ? prof_prefill_ : prof_decode_, M);
            const SlotView view(*this, slot, pos0);
            SlotSamplingScope sampling(*this, slot, tokens, M);
            try {
                forward(tokens, M, compute_logits ? 1 : 0, &next);
            } catch (...) {
                last_scores_ = 0;
                throw;
            }
            sampling.keep();
            slot_pos_[s] = pos0 + M;   // before ~SlotView(), which copies that of slot 0 to pos_
        }
        append_slot_history(slot, tokens, M);
        // The snapshots take a SlotView of their own, and two of them would shift the pointers twice: only from here on.
        if (const int target = slot_lcp_target_[s]; target > 0 && slot_pos_[s] >= target) {
            if (slot_pos_[s] == target && !compute_logits && save_slot_snapshot(slot, -1, 0)) slot_lcp_saved_[s] = size_t(target);
            slot_lcp_target_[s] = 0;
        }
        if (compute_logits) {
            if (hc_active()) {
                // Not slot_lcp_saved_: that entry may be gone since, or a peer may have saved a longer one. If it is still there, this
                // finds it or a longer one.
                const size_t protect = muse::wide_cache::shared_prefix(hc_cache_, hc_key(0), slot_hc_hist_[s]);
                save_slot_snapshot(slot, slot_sampling_active(slot) ? -1 : next, protect);
            }
            clear_slot_lcp(slot);
        }
        return next;
    }
#endif

    // Both sources propose only. Score the anchor and every proposal in one
    // target pass. Any rejected tail is overwritten by subsequent target writes.
    void decode_step_mtp(int32_t cur, int max_new, std::vector<int32_t>& out, int* drafted, int* accepted,
                         const std::vector<int32_t>* stops) override {
        try {
        prefill_.reset();
        out.clear();
        if (drafted) *drafted = 0;
        if (accepted) *accepted = 0;
        if (max_new <= 0) return;
        ProfStep step(*this, prof_decode_, 0);
        int32_t inputs[muse::df2::max_rows] = {cur}, predictions[muse::df2::kVerifyTreeMaxRows];
        const int want = assistant_ ? depth_ : mtp_draft_count();
        const int cap = std::min({want, max_new - 1, ctx_ - pos_ - 1});
        int n = 0, keep = 0, n_draft = 0, max_possible = 0;
#ifndef B70_XE_LPG
        if (assistant_) record_df2_token(cur);   // commit() sees it only after this draft
        bool used_tree = false;
        const bool timed = stepk_calib_active();   // propose() and forward() end in a wait for their results: the clock needs no other
        double t_draft = 0.0, t_verify = 0.0, t_end = 0.0;
        const int byp_max = muse::bypass_proposal_bound(
            pl_bypass_env_, assistant_ != nullptr, depth_, max_new, ctx_, pos_,
            ddtree_active_, ddtree_nodes_explicit_, ddtree_nodes_cfg_);
        if (byp_max > 0) {
            static_assert(1 + muse::df2::proposals <= muse::df2::max_rows);   // inputs, and predictions is longer
            // Respect explicit BAL_SPEC / SPEED_SPEC / adaptive / --spec depth and DDTree node ceilings.
            n = find_bypass(cur, byp_max, inputs + 1);
        }
        const bool used_bypass = n > 0;
        if (used_bypass) {
            // The rows go through capture() and commit() as after any draft, so the drafter's history has no hole when it is asked again.
            // n_draft stays 0: neither depth policy learns from this step.
            forward(inputs, n + 1, n + 1, predictions);
            keep = muse::accepted_prefix(inputs, predictions, n, stops);
            out.assign(predictions, predictions + keep + 1);
            pl_bypass_.observe_accept(keep);
            if (spec_stats_) {
                ++stats_.bypass_steps;
                stats_.bypass_guessed += n;
                stats_.bypass_kept += keep;
            }
        } else if (assistant_ && ddtree_active_ && cap > 0) {
            used_tree = true;
            if (timed) t_draft = now_s();
            const int node_cap = wide_tree_active() ? wide_rows_ - 1 : (!ddtree_nodes_explicit_ && !spec_explicit_ && adaptive_draft_)
                ? std::max(7, depth_) : ddtree_nodes_cfg_;
            const int tree_nodes = std::min({node_cap, max_new - 1, ctx_ - pos_ - 1});
            n_draft = std::min(depth_, tree_nodes);
            int32_t graft[muse::df2::proposals];
            const int graft_len = find_graft(cur, n_draft, graft);
            muse::df2::DdTreePlan plan;
            {
                struct ProfFlush {
                    muse::df2::Assistant* a;
                    ~ProfFlush() {
                        try { a->flush_prof(); } catch (...) {}
                    }
                } flush{assistant_.get()};
                ProfScope prof(devs_[0].q, prof_);
                prof.span("df2_draft");
                assistant_->set_prof(prof_);
                bool wide_clipped = false;
                const auto tree_geom = muse::df2::plan_dflash_forward_geometry(
                    df2_full_forward_, n_draft, max_new, ctx_ - pos_);
                assistant_->propose_tree(pos_, cur, n_draft, tree_nodes, ddtree_temp_, ddtree_cut(), plan,
                                         graft_len ? graft : nullptr, graft_len,
                                         wide_adapt_active() ? wide_adapt_ratio_ : 0.f, &wide_clipped,
                                         df2_gumbel_params(), tree_geom.forward_rows);
                if (spec_stats_) stats_.wide_clipped_steps += wide_clipped;
            }
            n = plan.n - 1;
            for (int i = 0; i < plan.n; ++i)
                max_possible = std::max(max_possible, int(plan.depth[i]));
            if (timed) t_verify = now_s();
            forward(plan.tokens, plan.n, plan.n, predictions, false, plan.is_tree ? &plan : nullptr);
            if (timed) t_end = now_s();
            // A path has at most max_rows rows, but their numbers go up to plan.n - 1.
            int path_rows[muse::df2::kVerifyTreeMaxRows];
            int32_t emitted[muse::df2::kVerifyTreeMaxRows];
            keep = muse::df2::accept_ddtree(plan, predictions, stops, emitted, path_rows);
            const bool on_spine = muse::df2::is_identity_prefix(path_rows, keep + 1);
            if (plan.is_tree && !on_spine) compact_path(path_rows, keep + 1);
            if (spec_stats_) {
                ++stats_.tree_steps;
                stats_.tree_branch_hits += !on_spine;
            }
            // The final target pick is the next anchor. Its KV is not computed yet.
            std::copy_n(emitted, keep, inputs + 1);
            out.assign(emitted, emitted + keep + 1);
        } else
#endif
        {
            if (cap > 0 && assistant_) {
                struct ProfFlush {
                    muse::df2::Assistant* a;
                    ~ProfFlush() {
                        try { a->flush_prof(); } catch (...) {}
                    }
                } flush{assistant_.get()};
                ProfScope prof(devs_[0].q, prof_);
                prof.span("df2_draft");
                assistant_->set_prof(prof_);
#ifndef B70_XE_LPG
                if (timed) t_draft = now_s();
#endif
                const auto chain_geom = muse::df2::plan_dflash_forward_geometry(
                    df2_full_forward_, cap, max_new, ctx_ - pos_);
                assistant_->propose(pos_, cur, chain_geom.verify_cap, inputs + 1, df2_gumbel_params(),
                                    chain_geom.forward_rows);
                n = n_draft = max_possible = chain_geom.verify_cap;
            } else if (cap > 0) {
                n = lookup_.propose(history_.data(), pos_, cur, cap, inputs + 1);
                if (!muse::vision::valid_lookup_proposal(inputs + 1, n, cfg_.vocab_size)) n = 0;
            }
#ifndef B70_XE_LPG
            if (timed) t_verify = now_s();
#endif
            forward(inputs, n + 1, n + 1, predictions);
#ifndef B70_XE_LPG
            if (timed) t_end = now_s();
#endif
            keep = muse::accepted_prefix(inputs, predictions, n, stops);
            out.assign(predictions, predictions + keep + 1);
        }
        commit(inputs, keep + 1);
        step.tokens = int(out.size());
        // Adapt by proposed depth. Stats count actual target-verified nodes.
#ifndef B70_XE_LPG
        if (timed && !used_bypass && n_draft == depth_) {
            const int max_nodes = !used_tree ? muse::df2::proposals
                                : wide_tree_active() ? wide_rows_ - 1
                                : ddtree_nodes_explicit_ ? ddtree_nodes_cfg_ : muse::df2::proposals;
            const int hi = std::min(depth_hi_, max_nodes), lo = std::min(depth_lo_, hi);
            stepk_calib_.cur_k = depth_;   // reset_session() and reset_all() leave 7, whatever the policy starts with
            const int next = stepk_calib_.observe_and_pick(n_draft, keep, (t_verify - t_draft) * 1e3, (t_end - t_verify) * 1e3, lo, hi);
            if (spec_stats_) {
                ++stats_.stepk_gears[muse::df2::StepKCalib::gear_index(n_draft)];
                stats_.stepk_sw += next != depth_;
            }
            depth_ = std::clamp(next, lo, hi);
        }
        if (!timed && adaptive_draft_ && assistant_ && n_draft == depth_) {
#else
        if (adaptive_draft_ && assistant_ && n_draft == depth_) {
#endif
#ifndef B70_XE_LPG
            const bool two_gear = used_tree && !ddtree_nodes_explicit_ && !spec_explicit_ &&
                                  depth_lo_ == 3 && depth_hi_ == 15;
#else
            const bool two_gear = false;
#endif
            muse::df2::update_adaptive_depth(depth_, hot_streak_, cold_streak_,
                                             depth_lo_, depth_hi_, keep, max_possible, two_gear);
        }
        if (spec_stats_ && assistant_) {
            ++stats_.steps;
            stats_.guessed += n;
            stats_.kept += keep;
            for (int j = 1; j <= keep; ++j) ++stats_.through[j];
        }
        if (drafted) *drafted = n;
        if (accepted) *accepted = keep;
        } catch (...) {
            hc_hist_ok_ = false;
            throw;
        }
    }

private:
#ifndef B70_XE_LPG
    // The rows of a wide step, for the layers with full attention and for those with the ring.
    struct SlotStep {
        muse::WideSlotTable full{}, swa{};
        uint32_t sampled = 0;   // bit per row: its token is wanted, and the sampling of its slot is active
    };
    void sync_slot0() noexcept {
        pos_ = slot_pos_[0];
        ring_ = slot_ring_[0];
    }
    void check_slot_call() const {
        if (!supports_wide_batch()) throw std::runtime_error("Muse: no slots, start with --slots 2..16 on one card");
        if (logits_selection_active()) throw std::invalid_argument("Muse: several slots take sampling per slot only (WS), and no structured output");
    }
    void check_slot(int slot) const {
        if (slot < 0 || slot >= slots_) throw std::out_of_range("Muse: slot out of range");
    }
    // Refuses a step back to ring rows that the last WR did not load. The ring's own guard only knows the rows overwritten since.
    void check_restore_floor(int slot, int pos) const {
        const size_t s = size_t(slot);
        if (pos < slot_pos_[s] && !muse::wide_cache::restore_floor_ok(pos, slot_restore_floor_[s], ring_.window))
            throw std::runtime_error("Muse: rewind of slot " + std::to_string(slot) + " to position " + std::to_string(pos) +
                                     " needs window rows before " + std::to_string(slot_restore_floor_[s]) + ", which its snapshot did not have");
    }
    // Room for n more tokens. Throws only for the sampling history: without the other, append_slot_history() gives up the snapshots.
    void reserve_slot_histories(int slot, int n) {
        const size_t s = size_t(slot);
        if (slot_sampling_active(slot)) muse::wide_cache::reserve_append(slot_sampling_history_[s], size_t(n));
        if (!slot_hc_hist_ok_[s]) return;
        try { muse::wide_cache::reserve_append(slot_hc_hist_[s], size_t(n)); }
        catch (const std::bad_alloc&) {}
    }
    // The slot is about to continue at `pos`, or to restart at 0. Its sampling stays.
    void rewind_slot(int slot, int pos) noexcept {
        const size_t s = size_t(slot), n = size_t(pos);
        if (slot_hc_hist_[s].size() > n) slot_hc_hist_[s].resize(n);
        if (slot_sampling_history_[s].size() > n) slot_sampling_history_[s].resize(n);
        if (!n) {
            slot_hc_hist_ok_[s] = 1;
            slot_restore_floor_[s] = 0;
        }
    }
    void clear_slot_lcp(int slot) noexcept {
        const size_t s = size_t(slot);
        slot_lcp_target_[s] = 0;
        slot_lcp_saved_[s] = 0;
        slot_lcp_armed_[s] = 0;
    }
    // Tokens that are in the K/V of the slot now. Without memory for them the slot only loses its snapshots.
    void append_slot_history(int slot, const int32_t* tokens, int n) noexcept {
        auto& hist = slot_hc_hist_[size_t(slot)];
        if (!slot_hc_hist_ok_[size_t(slot)]) return;
        try { hist.insert(hist.end(), tokens, tokens + n); }
        catch (...) { hist.clear(); slot_hc_hist_ok_[size_t(slot)] = 0; }
    }
    void append_slot_sampling_history(int slot, const int32_t* tokens, int n) {
        auto& hist = slot_sampling_history_[size_t(slot)];
        if (slot_sampling_active(slot)) hist.insert(hist.end(), tokens, tokens + n);
    }
    // sampling_row_history() of a slot.
    std::vector<int32_t> slot_row_history(int slot, const int32_t* anc = nullptr, size_t n_anc = 0) const {
        const auto& p = slot_sampling_[size_t(slot)];
        const auto& hist = slot_sampling_history_[size_t(slot)];
        std::vector<int32_t> h;
        if (!p.has_rep()) return h;
        const size_t keep = p.repetition_last_n < 0 ? hist.size() : std::min(hist.size(), size_t(p.repetition_last_n));
        h.assign(hist.end() - std::ptrdiff_t(keep), hist.end());
        if (anc && n_anc) h.insert(h.end(), anc, anc + n_anc);
        return h;
    }
    void check_vocab(const int32_t* tokens, int n) const {
        if (std::any_of(tokens, tokens + n, [&](int32_t t) { return t < 0 || t >= cfg_.vocab_size; }))
            throw std::invalid_argument("Muse: token outside vocabulary");
    }
    // Points the graph at the K/V, the position and the ring of one slot, and back at those of slot 0 whatever happens. Until the
    // caller says otherwise the slot holds the pos0 tokens before the chunk, also if the chunk fails halfway.
    class SlotView {
    public:
        SlotView(MuseGlimmerGraph& graph, int slot, int pos0) noexcept : g_(graph), slot_(size_t(slot)) {
            g_.slot_pos_[slot_] = pos0;
            shift(std::ptrdiff_t(slot));
            g_.pos_ = pos0;
            g_.ring_ = g_.slot_ring_[slot_];
        }
        ~SlotView() {
            shift(-std::ptrdiff_t(slot_));
            g_.slot_ring_[slot_] = g_.ring_;
            g_.sync_slot0();
            g_.invalidate_iq_strip_act();   // forward() does it too, on entry
        }
        SlotView(const SlotView&) = delete;
        SlotView& operator=(const SlotView&) = delete;

    private:
        void shift(std::ptrdiff_t by) noexcept {
            for (Layer& w : g_.ranks_[0].layers) {
                const std::ptrdiff_t kv = by * std::ptrdiff_t(w.slot_kv), sc = by * std::ptrdiff_t(w.slot_sc);
                for (sycl::half** p : {&w.keys, &w.values}) if (*p) *p += kv;
                for (int8_t** p : {&w.k_q8, &w.v_q8}) if (*p) *p += kv;
                for (sycl::half** p : {&w.k_sc, &w.v_sc}) if (*p) *p += sc;
                for (uint8_t** p : {&w.k_fp4, &w.v_fp4}) if (*p) *p += kv / 2;
                for (uint8_t** p : {&w.k_fp4_sc, &w.v_fp4_sc}) if (*p) *p += sc;
            }
        }
        MuseGlimmerGraph& g_;
        size_t slot_;
    };
    // forward() of one slot samples as set_sampling() would have it: that state and the slot's change places. As UniversalEngine::prefill(),
    // it records the tokens of the chunk before their last row is sampled. They go again unless keep() says that the chunk is done.
    class SlotSamplingScope {
    public:
        SlotSamplingScope(MuseGlimmerGraph& graph, int slot, const int32_t* tokens, int M)
            : g_(graph), slot_(size_t(slot)), before_(graph.slot_sampling_history_[size_t(slot)].size()) {
            g_.append_slot_sampling_history(slot, tokens, M);   // may throw, with nothing changed
            swap();
        }
        ~SlotSamplingScope() {
            swap();
            if (!kept_) g_.slot_sampling_history_[slot_].resize(before_);
        }
        void keep() noexcept { kept_ = true; }
        SlotSamplingScope(const SlotSamplingScope&) = delete;
        SlotSamplingScope& operator=(const SlotSamplingScope&) = delete;

    private:
        void swap() noexcept {
            std::swap(g_.sampling_, g_.slot_sampling_[slot_]);
            g_.sampling_history.swap(g_.slot_sampling_history_[slot_]);
        }
        MuseGlimmerGraph& g_;
        size_t slot_, before_;
        bool kept_ = false;
    };

    // The K/V of a snapshot into a slot, whatever it held. If that fails, the slot is empty.
    void restore_slot_snapshot(int slot, const HostCacheEntry& hit) {
        const size_t s = size_t(slot);
        const int pos = int(hit.tokens.size());
        if (pos <= 0 || pos > ctx_ || hit.rank_blobs.size() != 1)
            throw std::runtime_error("Muse HC: invalid slot snapshot length or rank count");
        const size_t bytes = muse::hc_plan::rank_snapshot_bytes(cfg_, ranks_[0].layout, pos, quality_.q8_kv, false, 0, hybrid_kv_, global_fp4_);
        if (hit.rank_blobs[0].count != bytes || !hit.rank_blobs[0].data())
            throw std::runtime_error("Muse HC: slot snapshot layout mismatch");
        last_split_head_ = last_fused_head_ = false;
        last_scores_ = 0;
        const SlotView view(*this, slot, 0);
        try {
            slot_hc_hist_[s] = hit.tokens;
            if (slot_sampling_active(slot)) slot_sampling_history_[s] = hit.tokens;
            upload_hc_target(0, pos, hit.rank_blobs[0].data(), bytes);
        } catch (...) {
            ring_.hw = ring_.last_lo = 0;
            rewind_slot(slot, 0);
            slot_hc_hist_ok_[s] = 0;
            clear_slot_lcp(slot);
            throw;
        }
        // ~SlotView() copies ring_ to slot_ring_[slot], and the position of slot 0 to pos_: both have to be right before it runs.
        ring_.hw = pos;
        ring_.last_lo = gemma4_ring::live_lo(pos - 1, ring_.window);
        slot_pos_[s] = pos;
        slot_hc_hist_ok_[s] = 1;
        slot_restore_floor_[s] = ring_.last_lo;   // max(0, pos - window), the first row of plan_swa_slice()
    }
    // Saves what the slot holds. protect: length of a saved prefix of it that must not make room for it. False: not saved, nothing lost.
    bool save_slot_snapshot(int slot, int32_t next_tok, size_t protect) {
        const size_t s = size_t(slot);
        const int pos = slot_pos_[s];
        const auto& ids = slot_hc_hist_[s];
        if (!supports_wide_prefix_cache() || !slot_hc_hist_ok_[s] || pos <= 0 || pos > ctx_ ||
            size_t(pos) < hc_cache_.min_tokens() || ids.size() != size_t(pos))
            return false;
        const size_t bytes = muse::hc_plan::rank_snapshot_bytes(cfg_, ranks_[0].layout, pos, quality_.q8_kv, false, 0, hybrid_kv_, global_fp4_);
        HostCacheEntry entry;
        entry.key = hc_key(0);   // no pictures with several slots
        if (const size_t budget = hc_cache_.max_bytes(); bytes > budget && !hc_oversize_warned_) {   // as in save_host_snapshot()
            hc_oversize_warned_ = true;
            size_t suggest_mb = 1024;
            while (suggest_mb < (size_t(1) << 20) && (suggest_mb << 20) < bytes) suggest_mb <<= 1;
            std::fprintf(stderr,
                         "[Muse] Host prefix cache oversize skip: slot %d, %d tokens, %.1f MiB exceeds B70_HOST_CACHE_MB=%zu; "
                         "set B70_HOST_CACHE_MB>=%zu to cache it\n",
                         slot, pos, double(bytes) / double(1u << 20), budget >> 20, suggest_mb);
        }
        if (!hc_cache_.prepare_slot(entry.key, ids.data(), ids.size(), bytes, next_tok, protect)) return false;
        try {
            entry.tokens = ids;
            entry.next_tok = next_tok;
            entry.rank_blobs.resize(1);
            entry.rank_blobs[0].resize(bytes);
            if (entry.rank_blobs[0].count != bytes || !entry.rank_blobs[0].data()) throw std::bad_alloc();
        } catch (const std::bad_alloc&) {
            return false;
        }
        {
            const SlotView view(*this, slot, pos);
            download_hc_target(0, pos, entry.rank_blobs[0].data(), bytes);
        }
        try {
            return insert_hc_snapshot(std::move(entry), protect);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    void compact_path(const int* path_rows, int count) {
        const int ring_pos = pos_ - gemma4_ring::ring_shift(pos_, ring_.window, ring_.cap);
        // Each in-order queue consumes the compacted rows before its next
        // commit or target forward, even with the assistant on rank zero only.
        for (int r = 0; r < tp_; ++r) {
            const auto& a = ranks_[r];
            auto compact = [&]<bool Q8>() {
                muse::launch_compact_muse_kv_path<Q8>(devs_[r].q, a.d_kv_descs_, cfg_.n_layers,
                    a.layout.heads.kv_local, pos_, ring_pos, ring_.cap, path_rows, count);
            };
            if (global_fp4_) {   // the FP16 layers, then the FP4 ones
                if (a.kv_descs_)
                    muse::launch_compact_muse_kv_path<false>(devs_[r].q, a.d_kv_descs_, a.kv_descs_, a.layout.heads.kv_local, pos_, ring_pos,
                                                             ring_.cap, path_rows, count);
                if (a.fp4_descs_)
                    muse::fp4kv::launch_compact_muse_kv_path_fp4(devs_[r].q, *global_fp4_, a.d_fp4_descs_, a.fp4_descs_, a.layout.heads.kv_local,
                                                                 pos_, path_rows, count);
            } else if (hybrid_kv_)
                muse::launch_compact_muse_kv_path_hybrid(devs_[r].q, a.d_kv_descs_, cfg_.n_layers,
                    a.layout.heads.kv_local, pos_, ring_pos, ring_.cap, path_rows, count);
            else if (quality_.q8_kv) compact.template operator()<true>();
            else compact.template operator()<false>();
            if (!r || assistant_->split()) assistant_->compact_tapped(r, path_rows, count);
        }
    }
#endif

    void check_append(size_t rows) const {
        if (rows > size_t(ctx_ - pos_)) throw std::invalid_argument("Muse: context limit exceeded");
    }

    void commit(const int32_t* tokens, int n, bool skip = false) {
        if (assistant_) {
            if (skip) assistant_->skip_to(pos_ + n);
            else {
                ProfScope prof(devs_[0].q, prof_);
                prof.span("df2_commit");
                assistant_->commit(pos_, n);
                prof.end();
                if (!assistant_->async_commit()) devs_[0].q.wait_and_throw();
            }
        }
        if (lookup_k_) {
            history_.reserve(history_.size() + n);
            for (int i = 0; i < n; ++i)
                history_.push_back(muse::hc_plan::sanitize_lookup_token(tokens[i]));
        }
#ifndef B70_XE_LPG
        record_draft_context(tokens, size_t(n));
#endif
        if (supports_host_prefill() && hc_hist_ok_) {
            try { hc_hist_.insert(hc_hist_.end(), tokens, tokens + n); }
            catch (...) { hc_hist_.clear(); hc_hist_ok_ = false; }
        }
        pos_ += n;
        prefill_.advance(pos_);
        if (slots_ > 1) {   // the calls without a slot run on slot 0
            slot_pos_[0] = pos_;
            slot_ring_[0] = ring_;
#ifndef B70_XE_LPG
            append_slot_history(0, tokens, n);
            append_slot_sampling_history(0, tokens, n);
#endif
        }
    }

#ifndef B70_XE_LPG
    bool use_dpas_verify(int M) const {
        return quality_.bf16x2_dpas && quality_.use_dpas_verify(M, uniform_q4k_, verify_rows());
    }
    // The BF16 kernels take no more. Wider steps that the int8 kernels refuse go to the SIMT ones, eight rows at a time.
    bool use_bf16_verify(int M) const { return M <= muse::df2::max_rows && use_dpas_verify(M); }

    // Quality can change after load. Allocate on the first eligible launch,
    // then reuse in queue order. DeviceContext owns all scratch allocations.
    Bf16x2Scratch& bf16x2_scratch(sycl::queue& queue, int k) {
        const int max_k = bf16x2_max_k_; // TP gathers full K; includes DFlash-2 five-tap FC when loaded
        if (k > max_k) throw std::logic_error("Muse BF16x2: scratch capacity exceeded");
        for (int r = 0; r < tp_; ++r) {
            auto& d = devs_[r];
            if (&d.q != &queue) continue;
            auto& s = ranks_[r].bf16x2;
            if (!s.packed) s.packed = d.alloc_dev<q4k_muse_bf16x2::bf16>(2 * size_t(verify_rows()) * max_k);
            if (vnni_repack_ && !s.prefill_packed)
                s.prefill_packed = d.alloc_dev<q4k_muse_bf16x2::bf16>(2 * size_t(muse::kPrefillBf16) * max_k);
            if (!s.sums) s.sums = d.alloc_dev<float>(size_t(muse::kPrefillBf16) * (max_k / 256));
            if (!s.partials) s.partials = vnni_repack_ ? d.alloc_dev<float>(q4k_muse_vnni::kMaxPartialsFloats2M)
                                                       : d.alloc_dev<float>(q4k_muse_bf16x2::kMaxPartialsFloats);
            return s;
        }
        throw std::logic_error("Muse BF16x2: unknown rank queue");
    }

    bool prefill_xmx_enabled(int M) const {
        if (!quality_.xmx || !xmx_prefill_) return false;
        if (quality_.mode != QualityMode::Lossless) return uniform_prefill_ && M >= 9;
        return M > 32; // Match raw Q4_K Lossless M>32 2-plane XMX prefill; M<=32 stays FP32 SIMT.
    }

    // The longest prompt chunk of the current mode. int8_rows() above 16 rows, for every matrix of the graph, or the int8 kernels
    // on Q5_K / Q6_K tiles; the matrices beside those run on launch_gemm, which takes any number of rows.
    int prefill_rows() const {
        const bool int8 = int8_.enabled(quality_.mode) && quality_.bf16x2_dpas && uniform_q4k_ && vnni_matrices_ &&
                          prefill_xmx_enabled(muse::kPrefill);
        return int8 || (kq_prefill_on() && quality_.mode != QualityMode::Lossless) ? muse::kPrefill : muse::kPrefillBf16;
    }
    bool kq_prefill_on() const {
        return kq_prefill_512_ && xmx_prefill_ && kq_int8_on() && vnni_matrices_ == 0 &&
               ((kq_q5k_ + kq_q6k_ > 0 && kq_min_m_ <= muse::kPrefill) ||
                (q8p_matrices_ > 0 && q8p_min_m_ <= muse::kPrefill));
    }

    int vnni_planes() const {
        return quality_.mode == QualityMode::Speed ||
               (quality_.mode != QualityMode::Lossless && one_plane_dpas_) ? 1 : 2;
    }

    // Where the BF16 kernels verify or read the prompt, but from B70_MUSE_INT8_MIN_M rows on. Never in Lossless.
    bool int8_rows(int M) const {
        if (!int8_.enabled(quality_.mode) || !quality_.bf16x2_dpas) return false;
        return verify_mode_on() ? M >= int8_.min_m && use_dpas_verify(M) : uniform_prefill_ && prefill_xmx_enabled(M);
    }

    void invalidate_int8(sycl::queue& queue) {
        for (int r = 0; r < tp_; ++r)
            if (&devs_[r].q == &queue) { ranks_[r].bf16x2.use.int8 = {}; return; }
    }
    // launch submits i8fast kernels on this card's prefill_packed. False: nothing was submitted, take the BF16 / SIMT path.
    // On refusal or !int8_rows(M), leave s.use.int8 intact so reuse_bf16() sees any prior int8 launch and forces a fresh pack.
    template<class Launch>
    bool int8_launch(sycl::queue& queue, const float* src, int K, int M, bool same_input, Launch launch) {
        if (!int8_rows(M)) return false;
        // prefill_packed holds two BF16 planes of kPrefillBf16 rows, and the rounded rows of a whole int8 chunk.
        static_assert(muse::i8fast::prefill_packed_bytes(256) == size_t(2) * muse::kPrefillBf16 * 256 * sizeof(q4k_muse_bf16x2::bf16));
        static_assert(muse::kPrefill <= muse::i8fast::kMaxRows &&
                      muse::i8fast::scratch_bytes(muse::kPrefill, 256) <= muse::i8fast::prefill_packed_bytes(256));
        auto& s = bf16x2_scratch(queue, K);
        const muse::i8fast::Mode mode = int8_.mode(quality_.mode);
        return s.use.run_int8({src, M, K, mode}, same_input, [&](bool same) {
            return launch(s.prefill_packed, muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), mode, same);
        });
    }
#endif

#ifdef B70_XE_LPG
    static constexpr int prefill_rows() { return muse::kPrefillBf16; }
#endif

#ifndef B70_XE_LPG
    // Q5_K / Q6_K tiles and Q8_0_P. 8-bit activations need prefill_packed, which only exists with vnni_repack_. Always asks for
    // the real M: dispatch_m() is 1 while verifying.
    bool kq_int8_on() const { return quality_.xmx && quality_.bf16x2_dpas && vnni_repack_ && int8_.on; }
    bool kq_use_int8(uint32_t type, int M) const {
        return quality_.mode != QualityMode::Lossless && kq_int8_on() && M >= (type == GGML_Q8_0_P ? q8p_min_m_ : kq_min_m_);
    }

    // same: x has not changed since the last kq_int8() call, which read it too. As in ScratchUse, that is the caller's word: the
    // tag knows the address of x, and a.norm holds other values several times per layer. False: nothing was submitted.
    // records: a kernel left the rounded rows in the scratch and x is stale, so anything but `same` is an error.
    // p32_room: that of kq_p32_room(), for a gate / up that leaves rounded rows.
    bool kq_int8(sycl::queue& queue, const muse::kq::Mats& m, const float* x, int K, int M, bool gate_up, bool same, bool records = false,
                 size_t p32_room = 0) {
        if (!kq_use_int8(m.type, M) || K > bf16x2_max_k_) return false;
        auto& s = bf16x2_scratch(queue, K);
        const bool p32 = kq_use_p32(M);
        for (Rank& a : ranks_) {
            if (&a.bf16x2 != &s) continue;
            same = same && a.kq_tag.holds(s.use, x, M, K, p32);
            need_records(records, same);
            a.kq_tag.x = nullptr;   // after a refusal nothing may be reused
            const size_t cap = muse::i8fast::prefill_packed_bytes(bf16x2_max_k_);
            const int eff_narrow_wk = effective_q8p_narrow_wk();
            if (m.type == GGML_Q8_0_P ? gate_up || !muse::q8p::try_int8(queue, m, x, s.prefill_packed, cap, K, M, same, 0, p32, eff_narrow_wk)
                                      : !muse::kq::try_int8(queue, m, x, s.prefill_packed, cap, K, M, gate_up, same, p32_room, p32))
                return false;
            if (m.type == GGML_Q8_0_P && !gate_up && !p32 && muse::q8p::narrow_wk_shape(m.width(), K, M, eff_narrow_wk))
                q8p_narrow_dispatches_.fetch_add(1, std::memory_order_relaxed);
            a.kq_tag.set(s.use, x, M, K, p32);
            return true;
        }
        return false;
    }
    // The bits of launch_gemm on the raw rows, which takes its XMX kernels under the condition of long_rows.
    bool exact_long_rows(int M) const { return !verify_mode_on() && xmx_prefill_ && M >= 8; }
    // tag, need_sx: see muse::exact_team::ExactOptions. Only kq_qkv_gate() has several launches on one x.
    void kq_exact(sycl::queue& queue, const muse::kq::Mats& m, const float* x, int K, int M,
                  muse::exact_team::ExactPTag* tag = nullptr, bool need_sx = false) {
        const bool long_rows = exact_long_rows(M);
        const muse::exact_team::ExactOptions options{.team = exact_team_prefill_, .tag = tag, .need_sx = need_sx};
        if (!(m.type == GGML_Q8_0_P ? muse::q8p::try_exact(queue, m, x, K, M, long_rows, 0, options)
                                    : muse::kq::try_exact(queue, m, x, K, M, long_rows, 0, options)))
            throw std::logic_error("Muse: Q5_K / Q6_K / Q8_0_P launch refused");
    }
    // True: the rounded rows of x are in the scratch, and the next launch on x may pass same = true.
    bool kq_project(sycl::queue& queue, const muse::kq::Mats& m, const float* x, int K, int M, bool same, bool records = false,
                    muse::exact_team::ExactPTag* tag = nullptr, bool need_sx = false) {
        if (kq_int8(queue, m, x, K, M, false, same, records)) return true;   // not a user of xmx_scratch_pool()
        need_records(records, false);
        kq_exact(queue, m, x, K, M, tag, need_sx);
        return false;
    }
    static constexpr uint32_t kKqTypes[] = {GGML_Q8_0_P, GGML_Q5_K, GGML_Q6_K};
    // Those of Q, K, V and the attention gate that muse::kq or muse::q8p runs in one launch for this type. done: a bit for each.
    muse::kq::Mats kq_qkv_mats(int r, const Layer& w, uint32_t type, unsigned& done) const {
        const auto& a = ranks_[r];
        const MuseWeight* const in[4] = {&w.wq, &w.wk, &w.wv, &w.gate};
        float* const out[4] = {a.q, a.k, a.v, a.gate};
        muse::kq::Mats m{.type = type};
        for (int i = 0; i < 4; ++i) {
            if (!in[i]->kq_xmx || in[i]->type != type) continue;
            m.add(in[i]->ptr, out[i], in[i]->N);
            done |= 1u << i;
        }
        return m;
    }
    // All four in one launch, where three have one type and the fourth another that goes with it. False: nothing was submitted, and
    // the scratch holds what it did.
    bool kq_qkv_mixed(int r, const Layer& w, int M, bool records) {
        if (!kq_mixed_qkv_ || M < 2 || M > muse::q8p::mixed_rows() || kq_use_p32(M) || !int8_.enabled(quality_.mode) ||
            cfg_.n_embd > bf16x2_max_k_) return false;
        unsigned done = 0;
        muse::kq::Mats ma, mb;   // the three, and the one
        for (const uint32_t type : kKqTypes) {
            const muse::kq::Mats m = kq_qkv_mats(r, w, type, done);
            if (!m.count) continue;
            if (!kq_use_int8(type, M)) return false;
            if (m.count == 3 && !ma.count) ma = m;
            else if (m.count == 1 && !mb.count) mb = m;
            else return false;
        }
        if (done != 15u || !muse::q8p::mixed_ks(ma.type, mb.type)) return false;
        auto& queue = devs_[r].q;
        auto& a = ranks_[r];
        auto& s = bf16x2_scratch(queue, cfg_.n_embd);
        const bool same = records && a.kq_tag.holds(s.use, a.norm, M, cfg_.n_embd, false);
        need_records(records, same);
        const muse::kq::ScratchTag held = a.kq_tag;
        const auto held_use = s.use.int8;
        a.kq_tag.set(s.use, nullptr, 0, 0);   // non-reusable sentinel before launch_quant() can overwrite prefill_packed
        if (!muse::q8p::try_mixed_int8(queue, ma, mb, a.norm, s.prefill_packed, muse::i8fast::prefill_packed_bytes(bf16x2_max_k_),
                                       cfg_.n_embd, M, same)) {
            a.kq_tag = held;
            s.use.int8 = held_use;
            return false;
        }
        a.kq_tag.set(s.use, a.norm, M, cfg_.n_embd, false);
        return true;
    }
    // One launch per type unless kq_qkv_mixed() takes them all, and one rounding of a.norm for all, which none of these launches
    // writes. Returns a bit for each matrix that is done. records: the rounded rows are there already, and a.norm is stale.
    // The exact launches of a prompt chunk share one BF16 split of a.norm in the same way, and raw Q5_K (K and V) joins them here.
    unsigned kq_qkv_gate(int r, const Layer& w, int M, bool records) {
        if (kq_qkv_mixed(r, w, M, records)) return 15u;
        auto& a = ranks_[r];
        const MuseWeight* const in[4] = {&w.wq, &w.wk, &w.wv, &w.gate};
        const muse::exact_team::ExactPScope scope(a.exact_p_tag);
        auto* const tag = exact_reuse_p_ && exact_long_rows(M) ? &a.exact_p_tag : nullptr;
        // The first split leaves the row sums that Q5_K needs, whoever comes first.
        const bool need_sx = std::any_of(std::begin(in), std::end(in), [](const MuseWeight* m) { return m->type == GGML_Q5_K; });
        unsigned done = 0;
        bool rounded = records;
        for (const uint32_t type : kKqTypes) {
            const muse::kq::Mats m = kq_qkv_mats(r, w, type, done);
            if (m.count) rounded = kq_project(devs_[r].q, m, a.norm, cfg_.n_embd, M, rounded, records, tag, need_sx);
        }
        if (tag && !records) {   // what project() would give to launch_gemm, on the same split
            float* const out[4] = {a.q, a.k, a.v, a.gate};
            for (int i = 0; i < 4; ++i) {
                const MuseWeight& m = *in[i];
                if (done >> i & 1u || m.kq_xmx || m.vnni_packed || m.q4k_raw_permuted || m.type != GGML_Q5_K) continue;
                if (muse::kq::try_gemm_on_planes(devs_[r].q, m.type, m.ptr, a.norm, out[i], m.N, m.K, M, {.tag = tag, .need_sx = need_sx}))
                    done |= 1u << i;
            }
        }
        return done;
    }
    // SiLU(gate) * up in one launch.
    bool kq_gate_up(int r, const Layer& w) const {
        return fused_env() && w.ff_gate.kq_xmx && w.up.kq_xmx && w.ff_gate.type == w.up.type && w.ff_gate.N == w.up.N &&
               w.ff_gate.N == ranks_[r].layout.ff_local;
    }
    muse::kq::Mats kq_gate_up_mats(int r, const Layer& w, float* ff_gate) const {
        muse::kq::Mats m{.type = w.ff_gate.type};
        m.add(w.ff_gate.ptr, ff_gate, w.ff_gate.N);
        m.add(w.up.ptr, ranks_[r].up, w.up.N);
        return m;
    }

    muse::kq::Mats kq_down_mats(int r, const Layer& w) const {
        muse::kq::Mats m{.type = w.down.type};
        m.add(w.down.ptr, ranks_[r].norm, w.down.N);
        return m;
    }
    // The bytes of a.ff_gate, if gate / up may leave rounded rows there because kq_down_p32() will take them. 0: FP32 rows, as ever.
    size_t kq_p32_room(int r, const Layer& w, const float* ff_gate, int M) {
        auto& a = ranks_[r];
        const int E = cfg_.n_embd, F = a.layout.ff_local;
        if (!kq_fuse_gu_down_ || gather_ || ff_gate != a.ff_gate || !devs_[r].q.is_in_order() || !kq_gate_up(r, w) ||
            w.ff_gate.N != F || w.up.N != F || !w.down.kq_xmx || w.down.K != F || w.down.N != E || E > bf16x2_max_k_ ||
            !kq_use_int8(w.ff_gate.type, M) || !kq_use_int8(w.down.type, M)) return 0;
        const size_t room = size_t(muse::kPrefill) * F * sizeof(float);
        const muse::kq::Mats d = kq_down_mats(r, w);
        if (!(d.type == GGML_Q8_0_P ? muse::q8p::int8_p32_ok(d, ff_gate, room, F, M) : muse::kq::int8_p32_ok(d, ff_gate, room, F, M))) return 0;
        return muse::kq::gate_up_p32_ok(kq_gate_up_mats(r, w, a.ff_gate), a.norm, bf16x2_scratch(devs_[r].q, E).prefill_packed,
                                        muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), E, M, false, room, kq_use_p32(M)) ? room : 0;
    }
    // `down` on the rows that such a gate / up left. No FP32 rows exist, so there is no other path. It overwrites a.norm, whose
    // rounded rows are still in the scratch: they must not be taken for the new values.
    void kq_down_p32(int r, const Layer& w, int M, size_t room) {
        auto& a = ranks_[r];
        const muse::kq::Mats d = kq_down_mats(r, w);
        if (!(d.type == GGML_Q8_0_P ? muse::q8p::try_int8_p32(devs_[r].q, d, a.ff_gate, room, w.down.K, M)
                                    : muse::kq::try_int8_p32(devs_[r].q, d, a.ff_gate, room, w.down.K, M)))
            throw std::logic_error("Muse: the rounded rows of gate / up were refused");
        a.kq_tag.x = nullptr;
    }

    // Whether kq_int8() would run m on rounded rows of x that are in the scratch already. Only then may the kernel before it leave
    // them there and nothing in x, because no other path could read them.
    bool kq_ready(int r, const muse::kq::Mats& m, const float* x, int K, int M, bool gate_up) {
        if (!fused_env() || !m.count || !kq_use_int8(m.type, M) || K > bf16x2_max_k_ || !devs_[r].q.is_in_order()) return false;
        const auto& s = bf16x2_scratch(devs_[r].q, K);
        const size_t cap = muse::i8fast::prefill_packed_bytes(bf16x2_max_k_);
        if (m.type != GGML_Q8_0_P) return muse::kq::int8_ok(m, x, s.prefill_packed, cap, K, M, gate_up, true, kq_use_p32(M));
        return !gate_up && muse::q8p::int8_ok(m, x, s.prefill_packed, cap, K, M, true, kq_use_p32(M));
    }
    // All four: a matrix that stayed raw reads a.norm itself.
    bool kq_qkv_ready(int r, const Layer& w, int M) {
        unsigned done = 0;
        for (const uint32_t type : kKqTypes) {
            const muse::kq::Mats m = kq_qkv_mats(r, w, type, done);
            if (m.count && !kq_ready(r, m, ranks_[r].norm, cfg_.n_embd, M, false)) return false;
        }
        return done == 15u;
    }
    bool kq_gate_up_ready(int r, const Layer& w, float* ff_gate, int M) {
        return kq_gate_up(r, w) && kq_ready(r, kq_gate_up_mats(r, w, ff_gate), ranks_[r].norm, cfg_.n_embd, M, true);
    }
    bool kq_wo_ready(int r, const Layer& w, const float* attn, int M) {
        if (gather_ || !w.wo.kq_xmx || w.wo.K != ranks_[r].layout.heads.q_dim_loc) return false;
        muse::kq::Mats m{.type = w.wo.type};
        m.add(w.wo.ptr, ranks_[r].norm, w.wo.N);
        return kq_ready(r, m, attn, w.wo.K, M, false);
    }
    // Whether the last layer may leave the rows of the head as rounded rows: every row is scored, and an int8 launch will read them.
    bool kq_head_ready(int r, int M, int scores, bool split) {
        if (quality_.mode == QualityMode::Lossless || !kq_fuse_head_norm_ || !kq_post_norm_quant_ || !fused_small() || tp_ != 1 || r != 0 || split || scores != M || M < 2 ||
            M > muse::kq::kSplitRows || !head_.kq_xmx || kq_use_p32(M)) return false;
        muse::kq::Mats m{.type = head_.type};
        m.add(head_.ptr, logits_, head_.N);
        return kq_ready(r, m, ranks_[r].norm, cfg_.n_embd, M, false);
    }
    // The picks of the head without its logits. False: nothing was submitted. records: as in kq_int8().
    bool kq_head_argmax(sycl::queue& queue, int scores, bool records) {
        if (!kq_head_argmax_ || quality_.mode == QualityMode::Lossless || tp_ != 1 || scores < 2 || scores > muse::kq::kSplitRows ||
            kq_use_p32(scores) || !head_.kq_xmx || head_.type == GGML_Q8_0_P || !kq_use_int8(head_.type, scores) ||
            cfg_.n_embd > bf16x2_max_k_) return false;
        auto& a = ranks_[0];
        auto& s = bf16x2_scratch(queue, head_.K);
        const bool same = records && a.kq_tag.holds(s.use, a.norm, scores, head_.K);
        need_records(records, same);
        muse::kq::Mats m{.type = head_.type};
        m.add(head_.ptr, logits_, head_.N);
        if (!muse::kq::try_head_argmax(queue, m, a.norm, s.prefill_packed, muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), head_.K,
                                       scores, same, cfg_.final_logit_softcap, cfg_.logit_scale, picks_)) return false;
        a.kq_tag.set(s.use, a.norm, scores, head_.K);
        return true;
    }
    // The drafter's candidates from the target's head, out_k per row: 16, or with a shadow up to 64. is_pool: they are the pool of a sampled
    // draft, whatever out_k is, and count as such. False: nothing was submitted.
    bool kq_head_topk(const float* norm, float* logits, size_t logits_cap, sampler::Cand* cand, uint32_t* counts, int rows, int out_k, bool is_pool) {
        if (!kq_int8_on() || (quality_.mode == QualityMode::Lossless && !(df2_fast_draft_ && df2_head_fast_ll_)) ||
            rows < 2 || rows < kq_min_m_ || kq_use_p32(rows) || (!df2_shadow_buf_ && (!df2_base_bands_ || out_k != muse::kq::kDf2HeadTopK)) ||
            head_.K != cfg_.n_embd || head_.N != cfg_.vocab_size || cfg_.n_embd > bf16x2_max_k_) return false;
        auto& a = ranks_[0];
        auto& queue = devs_[0].q;
        auto& s = bf16x2_scratch(queue, cfg_.n_embd);
        const auto with_shadow = [&] {
            const auto src = df2_shadow_src();
            if (!src) return false;
            muse::kq::Df2ShadowArgs args;
            args.src = *src;
            args.out_k = out_k;
            args.mode = df2_shadow_mode_;
            args.shadow = df2_shadow_buf_;
            args.w = head_.ptr;
            args.x = norm;
            args.act_scratch = s.prefill_packed;
            args.act_cap = muse::i8fast::prefill_packed_bytes(bf16x2_max_k_);
            args.logits_buf = logits;
            args.logits_cap = logits_cap;
            args.cand_out = cand;
            args.counts_out = counts;
            args.vocab = cfg_.vocab_size;
            args.K = cfg_.n_embd;
            args.M = rows;
            args.keep = df2_shadow_bm_;
            args.cap = df2_shadow_cap_;
            return muse::shadow::try_head_topk(queue, args);
        };
        const auto with_bands = [&] {
            muse::kq::Df2HeadTopKArgs args;
            args.type = head_.type;
            args.w = head_.ptr;
            args.x = norm;
            args.act_scratch = s.prefill_packed;
            args.act_cap = muse::i8fast::prefill_packed_bytes(bf16x2_max_k_);
            args.logits_buf = logits;
            args.logits_cap = logits_cap;
            args.cand_out = cand;
            args.counts_out = counts;
            args.vocab = cfg_.vocab_size;
            args.K = cfg_.n_embd;
            args.M = rows;
            args.base_bands = df2_base_bands_;
            const auto extra = df2_extra_bands_.snapshot();
            args.extra_bands_host = extra.bands;
            args.num_extra = extra.count;
            if (df2_short_head_) {
                args.base_w = df2_short_head_;
                args.base_tok_ids = df2_base_tok_ids_;
                args.extra_skip_host = extra.skip;
            }
            return muse::kq::try_df2_head_topk(queue, args);
        };
        const auto prev_tag = a.kq_tag;
        const auto prev_use = s.use.int8;
        a.kq_tag.set(s.use, nullptr, 0, 0);   // non-reusable sentinel before launch_quant() can overwrite prefill_packed
        if (!(df2_shadow_buf_ ? with_shadow() : with_bands())) {
            a.kq_tag = prev_tag;
            s.use.int8 = prev_use;
            return false;
        }
        // prefill_packed holds rounded rows now. An empty use.int8 would say that the last BF16 planes are still there, so set the mark,
        // and forget x: a.norm soon holds other values, and nobody reads these rows again.
        a.kq_tag.set(s.use, norm, rows, cfg_.n_embd);
        a.kq_tag.x = nullptr;
        if (df2_shadow_buf_) ++df2_shadow_dispatches_, df2_shadow_pool_dispatches_ += is_pool ? 1 : 0;
        return true;
    }
    // A kernel has just written the rounded rows of x, in the layout of kq_use_p32(M), but not x. The mark in s.use also keeps the BF16 and i8fast kernels off them.
    void kq_records(int r, const float* x, int K, int M) {
        ranks_[r].kq_tag.set(bf16x2_scratch(devs_[r].q, K).use, x, M, K, kq_use_p32(M));
    }

    // The two int8 launches of a layer that read a.norm. `ready` asks whether the launch would be accepted with the rounded
    // rows of a.norm already in the scratch; only then may a kernel leave them there instead of a.norm.
    static bool qkv_vnni(const Layer& w) {
        return w.wq.vnni_packed && w.wk.vnni_packed && w.wv.vnni_packed && w.gate.vnni_packed;
    }
    bool gate_up_int8(const Layer& w, int r) const {
        const int F = ranks_[r].layout.ff_local;
        return fused_env() && w.ff_gate.vnni_packed && w.up.vnni_packed && w.ff_gate.N == F && w.up.N == F;
    }
    // ok(scratch, bytes, mode): the check of the launcher that will read the rows of K values.
    template<class Ok>
    bool int8_ready(int r, int K, int M, Ok ok) {
        if (!fused_env() || !int8_rows(M) || K > bf16x2_max_k_) return false;
        const auto& s = bf16x2_scratch(devs_[r].q, K);
        return ok(s.prefill_packed, muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), int8_.mode(quality_.mode));
    }
    bool qkv_ready(int r, const Layer& w, int M) {
        auto& a = ranks_[r];
        return qkv_vnni(w) && int8_ready(r, cfg_.n_embd, M, [&](const void* act, size_t cap, muse::i8fast::Mode mode) {
            return muse::i8fast::project4_ok({w.wq.ptr, w.wk.ptr, w.wv.ptr, w.gate.ptr}, a.norm, act, cap, {a.q, a.k, a.v, a.gate},
                                             {w.wq.N, w.wk.N, w.wv.N, w.gate.N}, cfg_.n_embd, M, mode, true, 0);
        });
    }
    bool gate_up_ready(int r, const Layer& w, const float* ff_gate, int M) {
        return gate_up_int8(w, r) && int8_ready(r, cfg_.n_embd, M, [&](const void* act, size_t cap, muse::i8fast::Mode mode) {
            return muse::i8fast::gate_up_ok(w.ff_gate.ptr, w.up.ptr, ranks_[r].norm, act, cap, ff_gate, w.ff_gate.N,
                                            cfg_.n_embd, M, mode, true, int8_.split_ks(w.ff_gate.N, cfg_.n_embd, true, M));
        });
    }
    // The launch behind such a kernel. Its float input is stale, so there is no other path to fall back to.
    static void need_records(bool have, bool same) {
        if (have && !same) throw std::logic_error("Muse: the rounded rows of the last kernel were lost");
    }
#endif

    // a.x += rms(a.norm) * post_norm, then the RMSNorm of a.x. True: the norm is only in the int8 scratch, as the rounded rows
    // that the next launch reads, and a.norm is stale. That needs `ready`, the answer of qkv_ready or gate_up_ready, or `ready_kq`,
    // that of kq_qkv_ready or kq_gate_up_ready. No layer gives both: a matrix is never vnni_packed and kq_xmx.
    bool post_add_norm(int r, const float* post_norm, const float* weight, int M, [[maybe_unused]] bool ready, [[maybe_unused]] bool ready_kq) {
        auto& queue = devs_[r].q;
        auto& a = ranks_[r];
        const int E = cfg_.n_embd;
#ifndef B70_XE_LPG
        const muse::normfast::PostNorm args{a.x, a.norm, post_norm, muse::kPostNormEps, weight, M, E, cfg_.rms_eps};
        if (ready) {
            auto& s = bf16x2_scratch(queue, E);
            const muse::i8fast::Mode mode = int8_.mode(quality_.mode);
            if (muse::normfast::try_post_norm_quant(queue, args, s.prefill_packed,
                                                    muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), mode)) {
                s.use.int8 = {a.norm, M, E, mode};
                return true;
            }
        }
        if (ready_kq && muse::normfast::try_post_norm_kq_quant(queue, args, bf16x2_scratch(queue, E).prefill_packed,
                                                               muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), kq_use_p32(M))) {
            kq_records(r, a.norm, E, M);
            return true;
        }
        if (post_norm_fast_ && muse::normfast::try_post_norm(queue, args, a.norm)) return false;
#endif
        prof_emit(muse::launch_post_add_rmsnorm(queue, a.x, a.norm, post_norm, muse::kPostNormEps, weight, a.norm, M, E,
                                                cfg_.rms_eps));
        return false;
    }

#ifndef B70_XE_LPG
    // project() on 8-bit activations for prompt chunks. false: nothing was launched. The buffers it borrows are told by what is projected, and
    // each is written again before the next read:
    //   Q, K, V, gate   attn, until the attention writes it, and up, until the feed-forward block
    //   ff_gate, up     attn, which `wo` has read, and gate, which the attention gate has read
    //   wo, down        up: the SwiGLU of the last layer or of this one has read it
    // Everything else, such as the heads, stays on DpasKernel.
    // The first two groups share x: with v2 the first of a group that comes here rounds a.norm, and iq_strip_act_ tells the others. One that needs
    // the other arithmetic, p32 or p256, does not match it and rounds a.norm again. With chain_all all have the same.
    bool iq_strip_project(sycl::queue& queue, const MuseWeight& w, const float* src, float* dst, int M) {
        if (tp_ != 1) return false;   // never touch graph-wide iq_strip_act_ from parallel TP workers
        muse::iqstrip::ActKey kept = std::exchange(iq_strip_act_, {});   // nothing is kept unless this ends in a launch of a group
        if (!iq_strip_q8p_ || M < iq_strip_min_m_ || verify_mode_on() || !slots_fast_paths() || gather_ ||
            quality_.mode == QualityMode::Lossless || &queue != &devs_[0].q) return false;
        const auto& a = ranks_[0];
        const size_t heads = size_t(muse::kPrefill) * a.layout.heads.q_dim_loc * sizeof(float);   // attn and gate, 8 MiB each
        const size_t ff = size_t(muse::kPrefill) * a.layout.ff_local * sizeof(float);             // up, 39 MiB
        muse::iqstrip::Request r{.type = w.type, .w = w.ptr, .x = src, .y = dst, .M = M, .N = w.N, .K = w.K, .strip = {}, .act = {},
                                 .min_m = iq_strip_min_m_, .use_p32 = iq_strip_p32_, .chain_all = iq_strip_chain_all_, .gemm_v2 = iq_strip_gemm_v2_};
        if (src == a.norm && (dst == a.q || dst == a.k || dst == a.v || dst == a.gate)) r.strip = {a.attn, heads}, r.act = {a.up, ff};
        else if (src == a.norm && (dst == a.ff_gate || dst == a.up)) r.strip = {a.attn, heads}, r.act = {a.gate, heads};
        else if ((src == a.attn || src == a.ff_gate) && dst == a.norm) r.strip = {a.up, ff};
        else return false;
        const bool shared = iq_strip_v2_ && r.act.p;
        if (shared) {
            r.same_input = true;
            r.kept = &kept;
            r.sums = q2k_permuted_matrices_ > 0;   // so that a Q2_K matrix of a group finds the x that the others have rounded. p32 ignores it
        }
        if (!muse::iqstrip::try_launch(queue, a.iq_luts, r)) return false;
        iq_m16_act_ = {};   // the strip or its x may lie where the packed x was
        if (shared) iq_strip_act_ = kept;
        ++iq_strip_dispatches_;
        return true;
    }

    // project() for 2 to 16 rows, verification too. false: nothing was launched. It borrows less than 1 MiB of what iq_strip_project() does:
    //   Q, K, V, gate   up.   ff_gate, up   gate.   wo, down   up
    bool iq_m16_project(sycl::queue& queue, const MuseWeight& w, const float* src, float* dst, int M) {
        if (tp_ != 1) return false;   // never touch graph-wide iq_m16_act_ from parallel TP workers
        muse::iqm16::PackKey kept = std::exchange(iq_m16_act_, {});   // nothing is kept unless this ends in a launch of a group
        if (!iq_m16_fast_ || M < 2 || M > muse::iqm16::kMaxRows || !slots_fast_paths() || gather_ || quality_.mode == QualityMode::Lossless ||
            &queue != &devs_[0].q) return false;
        const auto& a = ranks_[0];
        const size_t heads = size_t(muse::kPrefill) * a.layout.heads.q_dim_loc * sizeof(float);
        const size_t ff = size_t(muse::kPrefill) * a.layout.ff_local * sizeof(float);
        muse::iqm16::Request r{.type = w.type, .w = w.ptr, .x = src, .y = dst, .M = M, .N = w.N, .K = w.K};
        const bool qkv = src == a.norm && (dst == a.q || dst == a.k || dst == a.v || dst == a.gate);
        const bool gate_up = src == a.norm && (dst == a.ff_gate || dst == a.up);
        if (gate_up) r.room = a.gate, r.room_bytes = heads;
        else if (qkv || ((src == a.attn || src == a.ff_gate) && dst == a.norm)) r.room = a.up, r.room_bytes = ff;
        else return false;
        r.both = qkv && iq_m16_both_;
        if (!qkv && !gate_up) kept = {};
        if (!muse::iqm16::try_launch(queue, a.iq_luts, r, kept, &iq_m16_v2_seen_)) return false;
        if (qkv || gate_up) iq_m16_act_ = kept;
        ++iq_m16_dispatches_;
        return true;
    }
#endif

    void project(sycl::queue& queue, const MuseWeight& w, const float* src, float* dst, int M,
                 [[maybe_unused]] bool same_input = false) {
#ifndef B70_XE_LPG
        if (!w.iq_permuted && !w.k23_permuted) invalidate_iq_strip_act();   // those get there in iq_strip_project(), but for Lossless, which has none
        if (w.vnni_packed) {
            if (int8_launch(queue, src, w.K, M, same_input, [&](void* act, size_t cap, muse::i8fast::Mode mode, bool same) {
                    return muse::i8fast::try_project(queue, w.ptr, src, act, cap, dst, w.N, w.K, M, mode, same,
                                                             int8_.split_ks(w.N, w.K, false, M), int8_.team);
                })) return;
            if (use_bf16_verify(M) && q4k_muse_vnni::vnni_verify(M, w.N, vnni_min_m_)) {
                auto& scratch = bf16x2_scratch(queue, w.K);
                const bool same = scratch.use.reuse_bf16(same_input);
                const int ks = q4k_muse_vnni::select_project_ks(M, w.N, w.K);
                return q4k_muse_vnni::dpas_project(queue, w.ptr, src, scratch.packed, scratch.sums,
                    scratch.partials, dst, w.N, w.K, M, vnni_planes(), ks, same,
                    q4k_muse_vnni::vnni_streaming_for(w.N, w.K));
            }
            // Tiles are uniform whatever the other matrices are: without this, those of a mixed file read Balanced / Speed prompts in SIMT.
            const bool tiles_xmx = target_const_sm_ && quality_.mode != QualityMode::Lossless && quality_.xmx && uniform_prefill_on_ && M >= 9;
            if ((prefill_xmx_enabled(M) || tiles_xmx) && !verify_mode_on()) {
                auto& scratch = bf16x2_scratch(queue, w.K);
                const bool reuse = scratch.use.reuse_bf16(same_input && uniform_prefill_);
                return muse::bf16_prefill_pieces(M, reuse, [&](int m0, int m, bool same) {
                    q4k_muse_vnni::dpas_prefill(queue, w.ptr, src + size_t(m0) * w.K, dst + size_t(m0) * w.N, w.N, w.K, m,
                                                scratch.prefill_packed, scratch.sums, vnni_planes(), same);
                });
            }
            invalidate_int8(queue);
            return muse::vnni_simt_chunks(queue, w, src, dst, M);
        }
        if (w.kq_xmx) {
            muse::kq::Mats m{.type = w.type};
            m.add(w.ptr, dst, w.N);
            kq_project(queue, m, src, w.K, M, same_input);
            return;
        }
        if (w.iq_permuted) {
            size_t iq_rank = ranks_.size();
            for (size_t r = 0; r < devs_.size(); ++r)
                if (&devs_[r].q == &queue) { iq_rank = r; break; }
            if (iq_rank >= ranks_.size())
                throw std::logic_error("Muse: iq_permuted project on an unknown queue");
            bool ok = false;
            if (muse::iq_use_dpas(quality_.mode == QualityMode::Lossless, iq_dpas_on_, quality_.xmx)) {
                ok = iq_strip_project(queue, w, src, dst, M) || iq_m16_project(queue, w, src, dst, M) ||
                     muse::iqfast::launch_fast_dpas(queue, ranks_[iq_rank].iq_luts, w.type, w.ptr, src, dst, M, w.N, w.K);
            } else if (w.type == GGML_IQ4_XS && !::b70::verify_mode_on() && M > 1 && (M % 8) == 1) {
                // Raw launch_gemm splits off the trailing single row of an M%8==1 prompt chunk through GEMV arithmetic
                // (GemvIq4xsMrKernel or launch_gemv_m1_slm_r2 regardless of B70_IQ4XS_DEC_FAST).
                ok = muse::iqfast::launch_exact_fp32(queue, ranks_[iq_rank].iq_luts, w.type, w.ptr, src, dst, M - 1, w.N, w.K, false) &&
                     muse::iqfast::launch_exact_fp32(queue, ranks_[iq_rank].iq_luts, w.type, w.ptr,
                                                      src + size_t(M - 1) * size_t(w.K), dst + size_t(M - 1) * size_t(w.N),
                                                      1, w.N, w.K, true);
            } else {
                ok = muse::iqfast::launch_exact_fp32(queue, ranks_[iq_rank].iq_luts, w.type, w.ptr, src, dst, M, w.N, w.K,
                                                     (M == 1 || ::b70::verify_mode_on()));
            }
            if (!ok)
                throw std::logic_error("Muse: iq_permuted GEMM launch failed for " + std::string(ggml_type_name(w.type)));
            return;
        }
        if (w.k23_permuted) {
            bool known_queue = false;
            for (size_t r = 0; r < devs_.size(); ++r)
                if (&devs_[r].q == &queue) { known_queue = true; break; }
            if (!known_queue)
                throw std::logic_error("Muse: k23_permuted project on an unknown queue");
            const bool ok = muse::k23_use_dpas(k23_dpas_on_, quality_.mode == QualityMode::Lossless, quality_.xmx)
                ? iq_strip_project(queue, w, src, dst, M) || iq_m16_project(queue, w, src, dst, M) || muse::k23fast::launch_fast_dpas(queue, w.type, w.ptr, src, dst, M, w.N, w.K)
                : muse::k23fast::launch_exact_fp32(queue, w.type, w.ptr, src, dst, M, w.N, w.K);
            if (!ok)
                throw std::logic_error("Muse: k23_permuted GEMM launch failed for " + std::string(ggml_type_name(w.type)));
            return;
        }
        if (w.q4k_raw_permuted) {
            bool known_queue = false;
            for (size_t r = 0; r < devs_.size(); ++r)
                if (&devs_[r].q == &queue) { known_queue = true; break; }
            if (!known_queue)
                throw std::logic_error("Muse: q4k_raw_permuted project on an unknown queue");
            const bool ok = muse::q4k_raw_use_dpas(q4k_raw_dpas_on_, quality_.mode == QualityMode::Lossless, quality_.xmx)
                ? muse::q4kraw::launch_fast_dpas(queue, w.type, w.ptr, src, dst, M, w.N, w.K, false, q4k_dpas_mt16_)
                : muse::q4kraw::launch_exact_fp32(queue, w.type, w.ptr, src, dst, M, w.N, w.K);
            if (!ok)
                throw std::logic_error("Muse: q4k_raw_permuted GEMM launch failed for " + std::string(ggml_type_name(w.type)));
            return;
        }
        if (w.type == GGML_Q4_K && use_dpas_verify(M) && M <= 8 && q4k_muse_bf16x2::use_project(M, w.N, w.K)) {
            auto& s = bf16x2_scratch(queue, w.K);
            return q4k_muse_bf16x2::project(queue, w.ptr, src, s.packed, s.sums, dst, w.N, w.K, M, s.partials);
        }
#endif
        if (w.type == GGML_Q4_K && uniform_q4k_ && verify_mode_on() && M <= verify_rows() &&
            muse::muse_verify_chunk_cap(M, verify_rows()) == M) {
            for (int m0 = 0; m0 < M; ) {
                const int step = std::min(8, M - m0);
                q4k_uniform::project(queue, w, src + size_t(m0) * w.K, dst + size_t(m0) * w.N, step, ::b70::prof_emit);
                m0 += step;
            }
            return;
        }
#ifndef B70_XE_LPG
        if (w.type == GGML_Q4_K && uniform_prefill_ && !verify_mode_on() && M > 32)
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 8, false, true>(
                queue, w.ptr, src, dst, w.N, w.K, M, nullptr, false, same_input, kernel_plan::gemv_runtime_plan());
#endif
#ifndef B70_XE_LPG
        if (w.type == GGML_Q2_0) {
            if (!try_launch_iquant_gemm(queue, nullptr, GGML_Q2_0, w.ptr, src, dst, w.N, w.K, M))
                throw std::runtime_error("Muse: Q2_0 GEMM launch failed");
            return;
        }
#endif
#if defined(_WIN32) && defined(B70_XE_LPG)
        if (xe_lpg_muse::try_iquant(queue, w, src, dst, M)) return;
        static const bool use_tiles = env_flag("B70_XE_LPG_MUSE_TILES", true);
        if (use_tiles && M >= 16 && !verify_mode_on() &&
            xe_lpg_muse::try_prefill<2>(queue, w, src, dst, M, uniform_q4k_, ::b70::prof_emit)) return;
#endif
        // Lossless keeps IQ3_S / IQ4_XS off the kernels that round the activations to one 16-bit plane (from 64 rows). No other type reads this.
        launch_gemm(queue, w.type, w.ptr, src, dst, w.N, w.K, M, nullptr, false, false, false,
                    quality_.mode == QualityMode::Lossless ? std::optional<bool>(false) : std::nullopt,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

    // The fused small kernels repeat each replaced kernel's arithmetic and
    // reduction order, so outputs and caches stay bitwise identical. They are
    // skipped under the test-only ring poison. B70_MUSE_FUSED=0 restores the
    // separate launches.
    static bool fused_env() {
        static const bool on = env_flag("B70_MUSE_FUSED", true);
        return on;
    }
    bool fused_small() const { return fused_env() && ring_.poison == gemma4_ring::PoisonOld::Off; }
    // Shared-launch Q4_K verification. Each fusion has its own DPAS crossover.
    bool fused_q4k(int M) const {
        return fused_env() && uniform_q4k_ && verify_mode_on() && M <= verify_rows() &&
               muse::muse_verify_chunk_cap(M, verify_rows()) == M;
    }

#ifndef B70_XE_LPG
    // Test only: launch_poison() in the slice of every row.
    void poison_slots(sycl::queue& queue, const Layer& w, bool lq8, const muse::WideSlotTable& t, int M, int kv_dim) {
        for (int m = 0; m < M; ++m) {
            const size_t kv = size_t(t.slot[m]) * w.slot_kv, sc = size_t(t.slot[m]) * w.slot_sc;
            void* const k = lq8 ? static_cast<void*>(w.k_q8 + kv) : w.keys + kv;
            void* const v = lq8 ? static_cast<void*>(w.v_q8 + kv) : w.values + kv;
            gemma4_ring::launch_poison(queue, ring_.poison, lq8, k, v, lq8 ? w.k_sc + sc : nullptr, lq8 ? w.v_sc + sc : nullptr,
                                       t.pos[m], 1, ring_.window, ring_.cap, kv_dim);
        }
    }
#endif

    // normed: the previous layer already wrote this layer's attention norm.
    // records: it wrote it as rounded rows into the int8 scratch, not to a.norm. That is the result of the previous call. They are
    // i8fast records if this layer is vnni_packed, and those of muse::kq if it is kq_xmx.
    // next: the following layer, whose attention norm this layer may write.
    // head_next: the last layer, and kq_head_ready(): it may do the same for the head. True then: a.norm is in the scratch only.
    // meta: a tree of up to 16 rows. wide: one of more. Both null: linear rows.
    // multi: every row is the next token of another slot. ring_pos and pos_ say nothing then.
    [[nodiscard]] bool layer(int r, const Layer& w, int M, int ring_pos, bool normed, [[maybe_unused]] bool records, const Layer* next,
               [[maybe_unused]] const muse::TreeDeviceMeta* meta, [[maybe_unused]] const muse::TreeWideMeta* wide,
               [[maybe_unused]] bool head_next = false, [[maybe_unused]] const muse::WideSlotTable* multi = nullptr) {
        auto& queue = devs_[r].q;
        auto& a = ranks_[r];
        const auto& h = a.layout.heads;
        // In TP gather mode, write local gated features directly into an exported
        // phase. In Megatron mode, keep them in a.attn and export wo's partial sum.
        const bool megatron_tp = gather_ && tp_megatron_active();
        float* attn = (gather_ && !megatron_tp) ? gather_->partial(r) : a.attn;
        const int E = cfg_.n_embd, D = cfg_.head_dim;
        const bool fused = fused_small();
        ProfScope prof(queue, r == 0 ? prof_ : nullptr);
        prof.next("attn_norm");
        if (!normed) launch_rmsnorm(queue, a.x, w.attn_norm, a.norm, M, E, cfg_.rms_eps);
        // These four projections have identical M, K, source and tiling. On
        // the uniform prefill path they reuse one in-order activation split.
        const bool same_layout = w.wq.vnni_packed == w.wk.vnni_packed &&
            w.wq.vnni_packed == w.wv.vnni_packed && w.wq.vnni_packed == w.gate.vnni_packed &&
            w.wq.kq_xmx == w.wk.kq_xmx && w.wq.kq_xmx == w.wv.kq_xmx &&
            w.wq.kq_xmx == w.gate.kq_xmx &&
            w.wq.iq_permuted == w.wk.iq_permuted && w.wq.iq_permuted == w.wv.iq_permuted &&
            w.wq.iq_permuted == w.gate.iq_permuted &&
            w.wq.k23_permuted == w.wk.k23_permuted && w.wq.k23_permuted == w.wv.k23_permuted &&
            w.wq.k23_permuted == w.gate.k23_permuted &&
            w.wq.q4k_raw_permuted == w.wk.q4k_raw_permuted && w.wq.q4k_raw_permuted == w.wv.q4k_raw_permuted &&
            w.wq.q4k_raw_permuted == w.gate.q4k_raw_permuted;
#ifndef B70_XE_LPG
        const bool all_vnni = same_layout && w.wq.vnni_packed;
        const bool kq_norm = records && w.wq.kq_xmx;
        const bool prefill4 = all_vnni && !verify_mode_on() && uniform_prefill_ && prefill_xmx_enabled(M) && fused_env();
#else
        constexpr bool prefill4 = false, kq_norm = false;
#endif
        prof.next("qkv_gate", w.wq.nbytes + w.wk.nbytes + w.wv.nbytes + w.gate.nbytes);
#ifndef B70_XE_LPG
        const bool int8_qkv = all_vnni && fused_env() &&
            int8_launch(queue, a.norm, E, M, records, [&](void* act, size_t cap, muse::i8fast::Mode mode, bool same) {
                need_records(records, same);
                return muse::i8fast::try_project4(queue, {w.wq.ptr, w.wk.ptr, w.wv.ptr, w.gate.ptr}, a.norm, act, cap,
                    {a.q, a.k, a.v, a.gate}, {w.wq.N, w.wk.N, w.wv.N, w.gate.N}, E, M, mode, same, 0, int8_.team);
            });
        need_records(records && !kq_norm, int8_qkv);
#else
        constexpr bool int8_qkv = false;
#endif
        if (int8_qkv) {
            // Done: one int8 launch wrote all four.
        } else if (!kq_norm && (prefill4 || (fused_q4k(M) && same_layout))) {
            const DevWeight* in[4] = {&w.wq, &w.wk, &w.wv, &w.gate};
            float* const out[4] = {a.q, a.k, a.v, a.gate};
#ifndef B70_XE_LPG
            const uint8_t* weights[4] = {w.wq.ptr, w.wk.ptr, w.wv.ptr, w.gate.ptr};
            const int widths[4] = {w.wq.N, w.wk.N, w.wv.N, w.gate.N};
            const int total_n = q4k_muse_vnni::project4_width(widths);
            if (prefill4) {
                auto& scratch = bf16x2_scratch(queue, E);
                scratch.use.reuse_bf16(false);
                muse::bf16_prefill_pieces(M, false, [&](int m0, int m, bool) {
                    const size_t at = size_t(m0);
                    q4k_muse_vnni::dpas_prefill4(queue, weights, a.norm + at * E,
                        {out[0] + at * widths[0], out[1] + at * widths[1], out[2] + at * widths[2], out[3] + at * widths[3]},
                        widths, E, m, scratch.prefill_packed, scratch.sums, vnni_planes());
                });
            } else if (all_vnni && use_bf16_verify(M) && q4k_muse_vnni::vnni_verify(M, total_n, vnni_min_m_)) {
                const int ks = q4k_muse_vnni::select_project4_ks(M, widths, E);
                auto& scratch = bf16x2_scratch(queue, E);
                q4k_muse_vnni::dpas_project4(queue, weights, a.norm, scratch.packed, scratch.sums,
                    scratch.partials, out, widths, E, M, vnni_planes(), ks, false,
                    q4k_muse_vnni::vnni_streaming_for(total_n, E));
            } else if (w.wq.vnni_packed) {
                q4k_muse_vnni::simt_project4(queue, weights, a.norm, out, widths, E, M);
            } else if (use_dpas_verify(M) && M <= 8 && q4k_muse_bf16x2::use_project4(M, total_n, E)) {
                auto& s = bf16x2_scratch(queue, E);
                q4k_muse_bf16x2::project4(queue, weights, a.norm, s.packed, s.sums, out, widths, E, M, s.partials);
            } else
#endif
            {
                for (int m0 = 0; m0 < M; ) {
                    const int step = std::min(8, M - m0);
                    float* const out_m[4] = {out[0] + size_t(m0) * in[0]->N, out[1] + size_t(m0) * in[1]->N,
                                             out[2] + size_t(m0) * in[2]->N, out[3] + size_t(m0) * in[3]->N};
                    q4k_uniform::project4(queue, in, a.norm + size_t(m0) * E, out_m, step, ::b70::prof_emit);
                    m0 += step;
                }
            }
        } else {
#ifndef B70_XE_LPG
            const bool share_prefill_pack = !verify_mode_on() && uniform_prefill_ && prefill_xmx_enabled(M);
            const unsigned done = kq_qkv_gate(r, w, M, kq_norm);   // the others stay below, one by one
            need_records(kq_norm, done == 15u);
#else
            constexpr bool share_prefill_pack = false;
            constexpr unsigned done = 0;
#endif
#ifndef B70_XE_LPG
            invalidate_iq_strip_act();   // a.norm is new
            set_iq_m16_both(w);
#endif
            if (!(done & 1u)) project(queue, w.wq, a.norm, a.q, M);
            if (!(done & 2u)) project(queue, w.wk, a.norm, a.k, M, share_prefill_pack && !(done & 1u) && w.wq.vnni_packed == w.wk.vnni_packed && w.wq.kq_xmx == w.wk.kq_xmx && w.wq.iq_permuted == w.wk.iq_permuted && w.wq.k23_permuted == w.wk.k23_permuted && w.wq.q4k_raw_permuted == w.wk.q4k_raw_permuted);
            if (!(done & 4u)) project(queue, w.wv, a.norm, a.v, M, share_prefill_pack && !(done & 2u) && w.wk.vnni_packed == w.wv.vnni_packed && w.wk.kq_xmx == w.wv.kq_xmx && w.wk.iq_permuted == w.wv.iq_permuted && w.wk.k23_permuted == w.wv.k23_permuted && w.wk.q4k_raw_permuted == w.wv.q4k_raw_permuted);
            if (!(done & 8u)) project(queue, w.gate, a.norm, a.gate, M, share_prefill_pack && !(done & 4u) && w.wv.vnni_packed == w.gate.vnni_packed && w.wv.kq_xmx == w.gate.kq_xmx && w.wv.iq_permuted == w.gate.iq_permuted && w.wv.k23_permuted == w.gate.k23_permuted && w.wv.q4k_raw_permuted == w.gate.q4k_raw_permuted);
        }
#ifndef B70_XE_LPG
        invalidate_iq_strip_act();
#endif
        const int kv_pos = w.plan.window ? ring_pos : pos_;
        prof.next("qk_norm_rope_kv");
        // The fused kernel rotates whole 128-value heads, as Glimmer does.
        const bool lq8 = layer_q8_kv(w.plan);
#ifndef B70_XE_LPG
        const muse::WideKv slices{w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc};
        const bool lfp4 = layer_fp4_kv(w.plan);
        const muse::fp4kv::Fp4Cache fp4{w.k_fp4, w.k_fp4_sc, w.v_fp4, w.v_fp4_sc};
        if (lfp4) {   // a global layer: no RoPE, so a tree's rows are written like linear ones
            if (w.plan.uses_rope() || w.plan.window) throw std::logic_error("Muse: FP4 K/V in a sliding-window layer");
            prof_emit(multi ? muse::fp4kv::launch_qk_prep_wide_fp4(queue, *global_fp4_, a.q, a.k, a.v, w.q_norm, w.k_norm, fp4, *multi, h.h_local,
                                                                   h.kv_local, D, cfg_.rms_eps, false, cfg_.rope_theta_swa)
                            : muse::fp4kv::launch_qk_prep_fp4(queue, *global_fp4_, a.q, a.k, a.v, w.q_norm, w.k_norm, fp4, M, h.h_local,
                                                              h.kv_local, D, cfg_.rms_eps, false, pos_, cfg_.rope_theta_swa, kv_pos));
        } else if (multi) {
            const auto prep = [&]<bool Q8>() {
                prof_emit(muse::launch_qk_prep_wide<Q8>(queue, a.q, a.k, a.v, w.q_norm, w.k_norm, slices, *multi, h.h_local, h.kv_local, D,
                                                        cfg_.rms_eps, w.plan.uses_rope(), cfg_.rope_theta_swa, w.plan.window ? ring_.cap : 0));
            };
            if (lq8) prep.template operator()<true>();
            else prep.template operator()<false>();
            if (w.plan.window && ring_.poison != gemma4_ring::PoisonOld::Off) poison_slots(queue, w, lq8, *multi, M, h.kv_dim_loc);
        } else
#endif
        if (!lq8 && fused && (!w.plan.uses_rope() || cfg_.rope_dim_swa == D)) {
#ifndef B70_XE_LPG
            const auto prep = [&](const auto& depth) {
                prof_emit(muse::launch_qk_prep_tree(queue, a.q, a.k, a.v, w.q_norm, w.k_norm, w.keys, w.values,
                    M, h.h_local, h.kv_local, D, cfg_.rms_eps, w.plan.uses_rope(), pos_, cfg_.rope_theta_swa,
                    kv_pos, w.plan.window ? ring_.cap : 0, depth));
            };
            if (wide) prep(wide->depth);
            else if (meta) prep(*meta);
            else
#endif
                prof_emit(muse::launch_qk_prep(queue, a.q, a.k, a.v, w.q_norm, w.k_norm, w.keys, w.values, M, h.h_local,
                                           h.kv_local, D, cfg_.rms_eps, w.plan.uses_rope(), pos_,
                                           cfg_.rope_theta_swa, kv_pos, w.plan.window ? ring_.cap : 0));
        } else {
            launch_head_rmsnorm(queue, a.q, w.q_norm, M, h.h_local, D, cfg_.rms_eps);
            launch_head_rmsnorm(queue, a.k, w.k_norm, M, h.kv_local, D, cfg_.rms_eps);
            // RoPE always sees the logical position, never the physical ring offset.
            if (w.plan.uses_rope()) {
                auto rotate = [&](float* x, int heads) {
#ifndef B70_XE_LPG
                    if (wide) {
                        muse::launch_rope_tree(queue, x, M, heads, D, cfg_.rope_dim_swa, pos_, cfg_.rope_theta_swa, wide->depth);
                        return;
                    }
                    if (meta) {
                        muse::launch_rope_tree(queue, x, M, heads, D, cfg_.rope_dim_swa, pos_, cfg_.rope_theta_swa, *meta);
                        return;
                    }
#endif
                    launch_rope(queue, x, M, heads, D, cfg_.rope_dim_swa, pos_, cfg_.rope_theta_swa, false);
                };
                rotate(a.q, h.h_local);
                rotate(a.k, h.kv_local);
            }
            if (lq8)
                launch_kv_write_q8(queue, a.k, a.v, w.k_q8, w.k_sc, w.v_q8, w.v_sc, M, kv_pos, h.kv_local, D);
            else
                launch_kv_write_f16(queue, a.k, a.v, w.keys, w.values, M, kv_pos, h.kv_local, D);
            if (w.plan.window) {
                void* k = lq8 ? static_cast<void*>(w.k_q8) : w.keys;
                void* v = lq8 ? static_cast<void*>(w.v_q8) : w.values;
                gemma4_ring::launch_mirror(queue, lq8, k, v, w.k_sc, w.v_sc,
                                           kv_pos, M, ring_.cap, h.kv_dim_loc);
                if (ring_.poison != gemma4_ring::PoisonOld::Off)
                    gemma4_ring::launch_poison(queue, ring_.poison, lq8, k, v, w.k_sc, w.v_sc,
                                               pos_, M, ring_.window, ring_.cap, h.kv_dim_loc);
            }
        }
        // As in DenseGraph, pin every verify query to the serial reduction tree,
        // including at the split-K threshold. Prefill keeps the normal FA dispatch.
        // Split-K attention takes each row's split count and boundaries from
        // that row's history length alone. Verify rows that all see at least
        // 128 keys can therefore share one launch with the serial result.
        const int rows = muse::muse_verify_chunk_cap(M, 1);
        const float scale = 1.0f / std::sqrt(float(D));
#ifndef B70_XE_LPG
        // On one card only wo reads the gated values, and its int8 launch only as rounded rows, from the scratch. `ok` gets it.
        const auto wo_ready = [&](auto&& ok) {
            return attn_gate_quant_ && muse::i8fast::gate_quant_pays(M) && !gather_ && w.wo.vnni_packed && w.wo.K == h.q_dim_loc &&
                int8_ready(r, w.wo.K, M, [&](void* act, size_t cap, muse::i8fast::Mode mode) {
                    return muse::i8fast::project_ok(w.wo.ptr, attn, act, cap, a.norm, w.wo.N, w.wo.K, M, mode, true, 0) && ok(act, cap, mode);
                });
        };
        const auto records_of_attn = [&](muse::i8fast::Mode mode) { bf16x2_scratch(queue, w.wo.K).use.int8 = {attn, M, w.wo.K, mode}; };
        bool gated_records = false;   // the records are written, and attn is stale
        const bool kq_wo = kq_attn_gate_quant_ && kq_wo_ready(r, w, attn, M);   // the same for `wo` on muse::kq or muse::q8p
        // Where the split-K merge may write the gated records itself, and what to note when it did.
        const auto merge_target = [&] {
            muse::GqaGateQuant gq;
            if (merge_gate_quant_)
                (void)wo_ready([&](void* act, size_t cap, muse::i8fast::Mode mode) {
                    gq = {a.gate, act, cap, mode};
                    return true;
                });
            if (kq_wo && kq_merge_gate_quant_)
                gq = {a.gate, bf16x2_scratch(queue, w.wo.K).prefill_packed, muse::i8fast::prefill_packed_bytes(bf16x2_max_k_),
                      muse::i8fast::Mode::p256, true, kq_use_p32(M)};
            return gq;
        };
        const auto merged_records = [&](const muse::GqaGateQuant& gq) {
            if (gated_records && gq.kq_layout) kq_records(r, attn, w.wo.K, M);
            else if (gated_records) records_of_attn(gq.mode);
        };
        // FP4 K/V has these kernels and no other, so none of the switches of the FP16 and Q8_0 ones apply. One row: the head-tiled kernel.
        // Trees and verification up to 32 rows: the split-K one. Every other linear step: FA2.
        const auto attend_fp4 = [&] {
            const auto fmt = *global_fp4_;
            bool launched;
            if (meta || wide || (M == 1 ? !gqa16_m1_fast_ : verify_mode_on() && M <= muse::df2::kVerifyTreeMaxRows)) {
                const muse::GqaGateQuant gq = M > 1 ? merge_target() : muse::GqaGateQuant{};
                launched = wide || M > muse::df2::max_rows
                    ? !meta && muse::fp4kv::try_launch_muse_gqa16_fp4_verify_wide(queue, a.gqa_splitk_ws, a.q, fp4, fmt, attn, M, kv_pos, h.h_local, h.kv_local, D, scale,
                                                                         0, wide, gq, &gated_records)
                    : muse::fp4kv::try_launch_muse_gqa16_fp4_verify(queue, a.gqa_splitk_ws, a.q, fp4, fmt, attn, M, kv_pos, h.h_local, h.kv_local, D, scale, 0,
                                                                    meta, gq, &gated_records);
                if (launched) merged_records(gq);
            } else if (M == 1)
                launched = muse::fp4kv::try_launch_gqa16_m1_fp4_s8(queue, a.gqa_splitk_ws, a.q, fp4, fmt, attn, kv_pos, h.h_local, h.kv_local, D, scale);
            else {
                const muse::fp4kv::Fa2Fp4Args fa{a.q, fp4, attn, M, kv_pos, h.h_local, h.kv_local, 0, scale};
                // a.up: the x that the projections of a.norm kept there is given up above, and the feed-forward block writes it before it reads it.
                launched = fp4_pf_slab_ && tp_ == 1 && slots_fast_paths() && !verify_mode_on() && quality_.mode != QualityMode::Lossless &&
                    muse::fp4kv::try_launch_fa2_128_fp4_slab(queue, fa, fmt, D, a.up, size_t(muse::kPrefill) * a.layout.ff_local * sizeof(float));
                if (launched) ++fp4_pf_slab_dispatches_;
                else launched = muse::fp4kv::try_launch_fa2_128_fp4_s8(queue, fa, fmt, D);
            }
            if (!launched) throw std::logic_error("Muse: no attention on FP4 K/V for this step");
        };
#endif
        auto attend = [&]<bool Q8>() {
#ifndef B70_XE_LPG
            const bool lossless = quality_.mode == QualityMode::Lossless;
            {
                const int most = wide ? wide_rows_ : muse::df2::max_rows;
                if (quality_.xmx && (meta || wide || !verify_mode_on() || muse::muse_verify_chunk_cap(M) == M) &&
                    (Q8 ? (tp_ == 1 && (M >= 2 || kv_pos >= 4096) &&
                           muse::gqa16_xmx_q8_policy_enabled(gqa16_xmx_q8_, lossless, true, verify_mode_on(), M, most))
                        : muse::gqa16_xmx_policy_enabled(gqa16_xmx_, lossless, false, verify_mode_on(), M, most))) {
                    const muse::GqaGateQuant gq = merge_target();
                    bool launched;
                    if constexpr (Q8) {
                        const muse::GqaQ8Cache kv{w.k_q8, w.k_sc, w.v_q8, w.v_sc};
                        const bool use_s8 = q8_kv_s8_on();
                        launched = wide ? muse::try_launch_muse_gqa16_xmx_q8_wide(queue, a.gqa_splitk_ws, a.q, kv, attn, M, kv_pos, h.h_local, h.kv_local, D,
                                                                                  scale, w.plan.window, wide, gq, &gated_records, use_s8)
                                        : muse::try_launch_muse_gqa16_xmx_q8(queue, a.gqa_splitk_ws, a.q, kv, attn, M, kv_pos, h.h_local, h.kv_local, D,
                                                                             scale, w.plan.window, meta, gq, &gated_records, use_s8,
                                                                             gqa16_m1_fast_);
                    } else {
                        launched = wide ? muse::try_launch_muse_gqa16_xmx_wide(queue, a.gqa_splitk_ws, a.q, w.keys, w.values, attn, M, kv_pos, h.h_local, h.kv_local, D,
                                                                               scale, w.plan.window, wide, gq, &gated_records)
                                        : muse::try_launch_muse_gqa16_xmx(queue, a.gqa_splitk_ws, a.q, w.keys, w.values, attn, M, kv_pos, h.h_local, h.kv_local, D,
                                                                          scale, w.plan.window, meta, gq, &gated_records);
                    }
                    if (launched) {
                        merged_records(gq);
                        return;
                    }
                }
            }
            if (wide) throw std::logic_error("Muse: no attention for this wide tree");   // the paths below know 16 rows or no tree
            // Every row in one call, as the paths below do it: trees always, linear rows where B70_VERIFY_CHUNK allows it.
            if (M <= muse::df2::max_rows &&
                muse::gqa16_decode_policy_enabled(gqa16_decode_, meta != nullptr, fused, verify_mode_on(),
                                                  muse::muse_verify_chunk_cap(M) == M) &&
                muse::try_launch_muse_gqa16<Q8>(queue, a.gqa_splitk_ws, a.q, w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc, attn, M, kv_pos,
                                                h.h_local, h.kv_local, D, scale, w.plan.window, meta,
                                                lossless ? muse::Schedule::Serial : muse::Schedule::Wide))
                return;
            if (meta) {
                muse::launch_muse_gqa_tree<Q8>(queue, a.gqa_splitk_ws, a.q, w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc,
                    attn, M, kv_pos, h.h_local, h.kv_local, D, scale, w.plan.window, *meta);
                return;
            }
            if constexpr (Q8) {
                if (muse::fa2_128_q8_policy_enabled(fa2_128_q8_, lossless, true, verify_mode_on())) {
                    const muse::Fa2Q8Args fa{a.q, w.k_q8, w.v_q8, w.k_sc, w.v_sc, attn, M, kv_pos, h.h_local, h.kv_local, w.plan.window, scale};
                    if (q8_kv_s8_on() ? muse::try_launch_fa2_128_q8_s8(queue, fa, D) : muse::try_launch_fa2_128_q8(queue, fa, D)) return;
                }
            } else {
                if (muse::fa2_128_policy_enabled(fa2_128_, lossless, false, verify_mode_on()) &&
                    muse::try_launch_fa2_128(queue, {a.q, w.keys, w.values, attn, M, kv_pos, h.h_local, h.kv_local,
                                                     w.plan.window, scale}, D))
                    return;
                if (muse::fa2_128_exact_policy_enabled(fa2_128_exact_, false, verify_mode_on(), M, D) &&
                    muse::try_launch_fa2_128_exact(queue, a.q, w.keys, w.values, attn, M, kv_pos, h.h_local, h.kv_local, w.plan.window, scale))
                    return;
            }
#endif
            if (fused && rows < M && muse::muse_verify_chunk_width() > 1 && M <= muse::df2::max_rows &&
                kv_pos + 1 >= 128) {
                if (M <= kVerifyChunkMax) {
                    if (launch_gqa_splitk_if_applicable<Q8>(queue, a.q, w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc,
                                                            attn, M, kv_pos, h.h_local, h.kv_local, D, scale, w.plan.window,
                                                            a.gqa_splitk_ws.data(), a.gqa_splitk_ws.capacity_floats(),
                                                            detail::gqa_splitk_enabled(), ::b70::prof_emit))
                        return;
                } else {
                    const int step0 = 8;
                    if (launch_gqa_splitk_if_applicable<Q8>(queue, a.q, w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc,
                                                            attn, step0, kv_pos, h.h_local, h.kv_local, D, scale, w.plan.window,
                                                            a.gqa_splitk_ws.data(), a.gqa_splitk_ws.capacity_floats(),
                                                            detail::gqa_splitk_enabled(), ::b70::prof_emit)) {
                        const size_t off = size_t(step0) * h.q_dim_loc;
                        if (!launch_gqa_splitk_if_applicable<Q8>(queue, a.q + off, w.keys, w.values, w.k_q8, w.k_sc,
                                                                 w.v_q8, w.v_sc, attn + off, M - step0, kv_pos + step0,
                                                                 h.h_local, h.kv_local, D, scale, w.plan.window,
                                                                 a.gqa_splitk_ws.data(), a.gqa_splitk_ws.capacity_floats(),
                                                            detail::gqa_splitk_enabled(), ::b70::prof_emit))
                            throw std::logic_error("Muse: second linear split-K chunk unexpectedly declined");
                        return;
                    }
                }
            }
            for (int m = 0; m < M; m += rows) {
                const size_t off = size_t(m) * h.q_dim_loc;
                launch_gqa_attn_impl<Q8>(queue, a.q + off, w.keys, w.values, w.k_q8, w.k_sc, w.v_q8, w.v_sc,
                                         attn + off, rows, kv_pos + m, h.h_local, h.kv_local, D, scale,
                                         w.plan.window, nullptr, 0, &a.gqa_splitk_ws, ::b70::kernel_plan::ops_dispatch_plan<Q8>());
            }
        };
        prof.span("attention");
#ifndef B70_XE_LPG
        if (lfp4) {
            if (multi) muse::fp4kv::launch_muse_gqa16_wide_fp4(queue, a.gqa_splitk_ws, a.q, fp4, *global_fp4_, attn, *multi, h.h_local, h.kv_local, D, scale);
            else attend_fp4();
        } else if (multi) {
            if (lq8) muse::launch_muse_gqa16_wide<true>(queue, a.gqa_splitk_ws, a.q, slices, attn, *multi, h.h_local, h.kv_local, D, scale);
            else muse::launch_muse_gqa16_wide<false>(queue, a.gqa_splitk_ws, a.q, slices, attn, *multi, h.h_local, h.kv_local, D, scale);
        } else
#endif
        if (lq8) attend.template operator()<true>();
        else attend.template operator()<false>();
        prof.next("attn_gate");
#ifndef B70_XE_LPG
        if (!gated_records)
            gated_records = wo_ready([&](void* act, size_t cap, muse::i8fast::Mode mode) {
                if (!muse::i8fast::try_attn_gate_quant(queue, attn, a.gate, act, cap, M, w.wo.K, mode)) return false;
                records_of_attn(mode);   // attn keeps the ungated values
                return true;
            });
        if (!gated_records && kq_wo && muse::try_attn_gate_kq_quant(queue, attn, a.gate, bf16x2_scratch(queue, w.wo.K).prefill_packed,
                                                                    muse::i8fast::prefill_packed_bytes(bf16x2_max_k_), M, w.wo.K, kq_use_p32(M))) {
            kq_records(r, attn, w.wo.K, M);
            gated_records = true;
        }
        if (!gated_records)
#endif
            launch_mul_sigmoid_gate(queue, attn, a.gate, size_t(M) * h.q_dim_loc);
        prof.next("wo", megatron_tp ? w.wo_kshard.nbytes : w.wo.nbytes);
        if (megatron_tp) {
            const bool bf16_tp = tp_bf16_active();
            project(queue, w.wo_kshard, attn, gather_->partial(r), M);
            gather_->allreduce_sum(r, queue, a.norm, size_t(M) * E, bf16_tp);
        } else if (gather_) {
            const bool bf16_tp = tp_bf16_active();
            gather_->gather(r, queue, *q_columns_, a.full, M, bf16_tp);
            project(queue, w.wo, a.full, gather_->partial(r), M);
            gather_->gather(r, queue, *out_columns_, a.norm, M, bf16_tp);
#ifndef B70_XE_LPG
        } else if (gated_records && w.wo.kq_xmx) {
            muse::kq::Mats m{.type = w.wo.type};
            m.add(w.wo.ptr, a.norm, w.wo.N);
            (void)kq_project(queue, m, attn, w.wo.K, M, true, true);
        } else if (gated_records) {
            need_records(true, int8_launch(queue, attn, w.wo.K, M, true, [&](void* act, size_t cap, muse::i8fast::Mode mode, bool same) {
                need_records(true, same);
                return muse::i8fast::try_project(queue, w.wo.ptr, attn, act, cap, a.norm, w.wo.N, w.wo.K, M, mode, same, 0, int8_.team);
            }));
#endif
        } else {
            project(queue, w.wo, attn, a.norm, M);
        }
        float* ff_gate = (gather_ && !megatron_tp) ? gather_->partial(r) : a.ff_gate;
        prof.next("post_norm_add");
        [[maybe_unused]] bool ff_records = false;
        if (fused) {
#ifndef B70_XE_LPG
            const bool ready = post_norm_quant_ && muse::i8fast::full_tiles(M) && gate_up_ready(r, w, ff_gate, M);
            const bool ready_kq = kq_post_norm_quant_ && kq_gate_up_ready(r, w, ff_gate, M);
#else
            constexpr bool ready = false, ready_kq = false;
#endif
            ff_records = post_add_norm(r, w.post_attn_norm, w.ffn_norm, M, ready, ready_kq);
        } else {
            prof_emit(launch_gemma4_ple_post_norm_add_scale(queue, a.x, a.norm, w.post_attn_norm, nullptr,
                                                            M, E, muse::kPostNormEps));
            launch_rmsnorm(queue, a.x, w.ffn_norm, a.norm, M, E, cfg_.rms_eps);
        }
        const bool same_ff_layout = w.ff_gate.vnni_packed == w.up.vnni_packed && w.ff_gate.kq_xmx == w.up.kq_xmx && w.ff_gate.iq_permuted == w.up.iq_permuted && w.ff_gate.k23_permuted == w.up.k23_permuted && w.ff_gate.q4k_raw_permuted == w.up.q4k_raw_permuted;
        prof.next("gate_up", w.ff_gate.nbytes + w.up.nbytes);
#ifndef B70_XE_LPG
        // Balanced prompt chunks: SiLU(gate) * up goes straight to `down`, as records in the room of its FP32 values, which nothing
        // else reads. `down` overwrites a.norm, so clear `use.int8` afterward so the pre-`down` records are never reused for it.
        const bool direct_ff = p32_direct_ff_ && gate_up_int8(w, r) && !gather_ && w.down.vnni_packed && w.down.K == w.ff_gate.N &&
            int8_.mode(quality_.mode) == muse::i8fast::Mode::p32 && int8_.team == muse::i8fast::Team::balanced &&
            muse::i8fast::direct_shape_ok(M, w.ff_gate.N) &&
            int8_launch(queue, a.norm, E, M, ff_records, [&](void* act, size_t cap, muse::i8fast::Mode mode, bool same) {
                const muse::i8fast::DirectFf d{w.ff_gate.ptr, w.up.ptr, w.down.ptr, act, cap, a.ff_gate,
                                               size_t(muse::kPrefill) * w.ff_gate.N * sizeof(float), a.norm, w.ff_gate.N, E, w.down.N, M};
                if (!queue.is_in_order() || !muse::i8fast::direct_ff_ok(d)) return false;
                need_records(ff_records, same);
                return muse::i8fast::try_quant_act(queue, a.norm, act, cap, M, E, mode, same) && muse::i8fast::try_direct_ff(queue, d);
            });
        // Also for prompt chunks, where the BF16 path projects gate and up separately.
        const bool int8_ff = !direct_ff && gate_up_int8(w, r) &&
            int8_launch(queue, a.norm, E, M, ff_records, [&](void* act, size_t cap, muse::i8fast::Mode mode, bool same) {
                need_records(ff_records, same);
                return muse::i8fast::try_gate_up_swiglu(queue, w.ff_gate.ptr, w.up.ptr, a.norm, act, cap, ff_gate,
                                                        w.ff_gate.N, E, M, mode, same,
                                                        int8_.split_ks(w.ff_gate.N, E, true, M), int8_.gate_up_team());
            });
        const bool kq_ff = kq_gate_up(r, w), kq_ff_records = ff_records && kq_ff;
        need_records(ff_records && !kq_ff_records, direct_ff || int8_ff);
        if (direct_ff) bf16x2_scratch(queue, E).use.int8 = {};
        // Q5_K / Q6_K tiles of one type share a launch: SiLU(gate) * up with 8-bit activations, else gate and up for launch_swiglu.
        size_t ff_p32 = 0;   // not 0: ff_gate holds rounded rows, for kq_down_p32() alone
        if (kq_ff) {
            const muse::kq::Mats m = kq_gate_up_mats(r, w, ff_gate);
            ff_p32 = kq_p32_room(r, w, ff_gate, M);
            if (!kq_int8(queue, m, a.norm, E, M, true, kq_ff_records, kq_ff_records, ff_p32)) {
                ff_p32 = 0;
                need_records(kq_ff_records, false);
                kq_exact(queue, m, a.norm, E, M);
                launch_swiglu(queue, ff_gate, a.up, ff_gate, M, a.layout.ff_local);
            }
        }
#else
        constexpr bool direct_ff = false, int8_ff = false, kq_ff = false;
#endif
        if (direct_ff) {
            // Done: `down` is in a.norm. Its launch counts as gate_up in the profile.
        } else if (int8_ff || kq_ff) {
            // Done: SiLU(gate) * up is in ff_gate, with ff_p32 as rounded rows.
        } else if (fused_q4k(M) && same_ff_layout && w.ff_gate.N == a.layout.ff_local) {
#ifndef B70_XE_LPG
            const int total_n = w.ff_gate.N + w.up.N;
            if (w.ff_gate.vnni_packed && use_bf16_verify(M) && q4k_muse_vnni::vnni_verify(M, total_n, vnni_min_m_)) {
                auto& scratch = bf16x2_scratch(queue, E);
                const int ks = q4k_muse_vnni::select_gate_up_ks(M, w.ff_gate.N, E);
                q4k_muse_vnni::dpas_gate_up_swiglu(queue, w.ff_gate.ptr, w.up.ptr, a.norm, scratch.packed,
                    scratch.sums, scratch.partials, ff_gate, w.ff_gate.N, E, M, vnni_planes(), ks, false,
                    q4k_muse_vnni::vnni_streaming_for(total_n, E));
            } else if (w.ff_gate.vnni_packed) {
                q4k_muse_vnni::simt_gate_up_swiglu(queue, w.ff_gate.ptr, w.up.ptr, a.norm, ff_gate, w.ff_gate.N, E, M);
            } else if (use_dpas_verify(M) && M <= 8 && q4k_muse_bf16x2::use_gate_up(M, w.ff_gate.N, E)) {
                auto& s = bf16x2_scratch(queue, E);
                q4k_muse_bf16x2::gate_up_swiglu(queue, w.ff_gate.ptr, w.up.ptr, a.norm,
                                                s.packed, s.sums, ff_gate, w.ff_gate.N, E, M, s.partials);
            } else
#endif
            {
                for (int m0 = 0; m0 < M; ) {
                    const int step = std::min(8, M - m0);
                    q4k_uniform::gate_up_swiglu(queue, w.ff_gate, w.up, a.norm + size_t(m0) * E,
                                                ff_gate + size_t(m0) * w.ff_gate.N, step, ::b70::prof_emit);
                    m0 += step;
                }
            }
        } else {
#ifndef B70_XE_LPG
            invalidate_iq_strip_act();   // a.norm is new
#endif
            project(queue, w.ff_gate, a.norm, ff_gate, M);
            project(queue, w.up, a.norm, a.up, M, same_ff_layout);
#ifndef B70_XE_LPG
            invalidate_iq_strip_act();
#endif
            launch_swiglu(queue, ff_gate, a.up, ff_gate, M, a.layout.ff_local);
        }
        prof.next("down", megatron_tp ? w.down_kshard.nbytes : w.down.nbytes);
        if (direct_ff) {
            // Done.
#ifndef B70_XE_LPG
        } else if (ff_p32) {
            kq_down_p32(r, w, M, ff_p32);
#endif
        } else if (megatron_tp) {
            const bool bf16_tp = tp_bf16_active();
            project(queue, w.down_kshard, ff_gate, gather_->partial(r), M);
            gather_->allreduce_sum(r, queue, a.norm, size_t(M) * E, bf16_tp);
        } else if (gather_) {
            const bool bf16_tp = tp_bf16_active();
            gather_->gather(r, queue, *ff_columns_, a.full, M, bf16_tp);
            project(queue, w.down, a.full, gather_->partial(r), M);
            gather_->gather(r, queue, *out_columns_, a.norm, M, bf16_tp);
        } else {
            project(queue, w.down, ff_gate, a.norm, M);
        }
        prof.next("post_norm_add");
        if (fused && next) {
            // Between here and the next layer only df2_tap and the test probe run, and they read a.x.
#ifndef B70_XE_LPG
            const bool ready = post_norm_quant_ && muse::i8fast::full_tiles(M) && qkv_ready(r, *next, M);
            const bool ready_kq = kq_post_norm_quant_ && kq_qkv_ready(r, *next, M);
#else
            constexpr bool ready = false, ready_kq = false;
#endif
            return post_add_norm(r, w.post_ffw_norm, next->attn_norm, M, ready, ready_kq);
        }
#ifndef B70_XE_LPG
        if (head_next && !next) {
            const muse::normfast::PostNorm args{a.x, a.norm, w.post_ffw_norm, muse::kPostNormEps, output_norm_, M, E, cfg_.rms_eps};
            if (muse::normfast::post_norm_kq_quant_ok(args, bf16x2_scratch(queue, E).prefill_packed,
                                                      muse::i8fast::prefill_packed_bytes(bf16x2_max_k_)))
                return post_add_norm(r, w.post_ffw_norm, output_norm_, M, false, true);
        }
#endif
        prof_emit(launch_gemma4_ple_post_norm_add_scale(queue, a.x, a.norm, w.post_ffw_norm, nullptr,
                                                        M, E, muse::kPostNormEps));
        return false;
    }

#ifdef B70_XE_LPG
    struct SlotStep;
#endif
    // multi: one row for each of M slots, all scored or none. The caller has checked them, and keeps slot_pos_ and slot_ring_.
    void forward(const int32_t* tokens, int M, int scores, int32_t* out, bool skip = false,
                 const muse::df2::DdTreePlan* tree = nullptr, [[maybe_unused]] const SlotStep* multi = nullptr) {
#ifndef B70_XE_LPG
        const bool wide_tree = tree && tree->is_tree && tree->n > muse::df2::max_rows;
        const int most_scores = wide_tree ? wide_rows_ : muse::df2::max_rows;
#else
        constexpr bool wide_tree = false;
        constexpr int most_scores = muse::df2::max_rows;
#endif
        if (!tokens || M < 1 || M > prefill_rows() || scores < 0 || scores > most_scores || scores > M)
            throw std::invalid_argument("Muse: invalid token chunk");
        if (!multi) check_append(M); // preserve the engine's whole-append prefill target
        bool has_picture = false;
        for (int m = 0; m < M; ++m) {
            if (is_picture(tokens[m])) { has_picture = true; continue; }
            if (tokens[m] < 0 || tokens[m] >= cfg_.vocab_size)
                throw std::invalid_argument("Muse: token outside vocabulary");
        }
#ifndef B70_XE_LPG
        iq_strip_ran_ = true;
        invalidate_iq_strip_act();   // whatever an earlier pass that threw has left
#endif
        df2_gumbel_ran_ = true;
        std::vector<int32_t> text_ids;
        std::vector<PictureSpan> picture_spans;
        if (has_picture) {
            text_ids.assign(tokens, tokens + M);
            for (int m = 0; m < M; ++m) {
                Picture* pic = find_picture(tokens[m]);
                if (!pic) continue;
                const int offset = tokens[m] - pic->first_id;
                int count = 1;
                while (m + count < M && tokens[m + count] == tokens[m] + count &&
                       find_picture(tokens[m + count]) == pic) ++count;
                std::fill_n(text_ids.begin() + m, count, 0);
                picture_spans.push_back({m, count, pic->rows.data() + size_t(offset) * cfg_.n_embd});
                pic->used = ++picture_clock_;
                m += count - 1;
            }
        }

        const muse::TreeDeviceMeta* meta = nullptr;
        const muse::TreeWideMeta* wide = nullptr;
#ifndef B70_XE_LPG
        muse::TreeDeviceMeta device_meta{};
        muse::TreeWideMeta wide_meta{};
        if (tree && tree->is_tree) {
            if (tree->n != M || scores != M) throw std::logic_error("Muse: invalid tree verification width");
            if (wide_tree) {
                wide_meta = muse::tree_wide_meta(*tree);
                wide = &wide_meta;
            } else {
                device_meta = muse::tree_device_meta(*tree);
                meta = &device_meta;
            }
        }
#endif
        // Reserve all physical DFS rows, including siblings at the same
        // logical depth. translate checks the entire span against both halves.
        const int ring_pos = multi ? 0 : gemma4_ring::translate(ring_, pos_, M);
        const int E = cfg_.n_embd;
        // Both full and split heads use the same verification dispatch.
        // Neither do the rows of several slots ever go to the prompt kernels, scored or not.
        const bool verifying = M == 1 || scores > 1 || multi;
        VerifyScope verify(verifying);
        const bool split = gather_ && head_split_ && uniform_q4k_ && scores > 0 && !sampling_active() &&
                           verifying && muse::muse_verify_chunk_cap(scores) == scores;
#ifdef ARCANE_MUSE_TEST_PROBE
        observed_split_ = split;
#endif
        last_split_head_ = split;
        last_scores_ = scores;
        bool head_records = false;   // the rows of the head are in the int8 scratch only
#ifndef B70_XE_LPG
        last_fused_head_ = false;
#endif
        auto submit = [&](int r) {
            // VerifyScope is thread-local. Every rank must see the same mode.
            VerifyScope rank_verify(verifying);
            auto& a = ranks_[r];
            auto& queue = devs_[r].q;
            const bool small = (M <= muse::df2::max_rows || wide_tree) && !has_picture;
            ProfScope prof(queue, r == 0 ? prof_ : nullptr);
            prof.next("embed");
            if (host_embed_) {
                lookup_host_embed(queue, has_picture ? text_ids.data() : tokens, a.x, M);
            } else if (small) {
                for (int r0 = 0; r0 < M; r0 += 8) {
                    const int step = std::min(8, M - r0);
                    InlineTokens8 ids{};
                    std::copy_n(tokens + r0, step, ids.ids);
                    launch_embed_lookup(queue, a.embedding.type, a.embedding.ptr, nullptr,
                                        a.x + size_t(r0) * E, step, E, 1.0f, ids);
                }
            } else {
                queue.memcpy(a.tokens, has_picture ? text_ids.data() : tokens, size_t(M) * sizeof(*tokens)).wait_and_throw();
                launch_embed_lookup(queue, a.embedding.type, a.embedding.ptr, a.tokens, a.x, M, E, 1.0f, InlineTokens8{});
            }
            if (has_picture) {
                for (const auto& span : picture_spans)
                    queue.memcpy(a.x + size_t(span.row) * E, span.data, size_t(span.count) * E * sizeof(float));
                queue.wait_and_throw();
            }
            launch_rmsnorm(queue, a.x, nullptr, a.x, M, E, cfg_.rms_eps);
            prof.end();
#ifdef ARCANE_MUSE_TEST_PROBE
            if (r == 0 && observe_) observe_(queue, a.x, pos_, M, 0);
#endif
            bool records = false;   // a.norm of the next layer is in the int8 scratch only
#ifndef B70_XE_LPG
            const bool head_next = kq_head_ready(r, M, scores, split);
#else
            constexpr bool head_next = false;
#endif
            for (int il = 0; il < cfg_.n_layers; ++il) {
                if (!skip && assistant_ && (r == 0 || assistant_->split())) {
                    prof.next("df2_tap");
                    assistant_->capture(r, il, M);
                    prof.end();
                }
                const bool chain = fused_small();
                const muse::WideSlotTable* rows = nullptr;
#ifndef B70_XE_LPG
                if (multi) rows = a.layers[il].plan.window ? &multi->swa : &multi->full;
#endif
                records = layer(r, a.layers[il], M, ring_pos, chain && il > 0, records,
                      chain && il + 1 < cfg_.n_layers ? &a.layers[il + 1] : nullptr, meta, wide, head_next && il + 1 == cfg_.n_layers, rows);
#ifdef ARCANE_MUSE_TEST_PROBE
                if (r == 0 && observe_) observe_(queue, a.x, pos_, M, il + 1);
#endif
            }
            if (r == 0) head_records = records;
            if (split) {
                prof.span("head");
                auto& hs = head_slices_[size_t(r)];
                launch_rmsnorm(queue, a.x + size_t(M - scores) * E, hs.norm, a.norm, scores, E, cfg_.rms_eps);
                project(queue, hs.w, a.norm, hs.logits, scores);
                launch_gemma4_softcap_argmax_parts(queue, hs.logits, scores, hs.w.N, cfg_.final_logit_softcap,
                                                   hs.part_vals, hs.part_ids, cfg_.logit_scale);
                prof.end();
                const size_t parts = size_t(scores) * kGemma4ArgmaxParts;
                const size_t values_bytes = parts * sizeof(float), ids_bytes = parts * sizeof(int32_t);
                if (hs.pinned_vals) {
                    b70::enqueue_pinned_host_store_words(queue, hs.part_vals, hs.pinned_vals, values_bytes);
                    b70::enqueue_pinned_host_store_words(queue, hs.part_ids, hs.pinned_ids, ids_bytes);
                    queue.wait_and_throw();
                    std::memcpy(hs.host_vals.data(), hs.pinned_vals, values_bytes);
                    std::memcpy(hs.host_ids.data(), hs.pinned_ids, ids_bytes);
                } else {
                    queue.memcpy(hs.host_vals.data(), hs.part_vals, values_bytes).wait_and_throw();
                    queue.memcpy(hs.host_ids.data(), hs.part_ids, ids_bytes).wait_and_throw();
                }
            }
        };
        if (gather_) gather_->run(devs_, submit);
        else submit(0);
        auto& queue = devs_[0].q;
        if (!scores) {
            if (!gather_) queue.wait_and_throw();
            return;
        }
        if (split) {
            for (int m = 0; m < scores; ++m) {
                float best_v = 0.0f;
                int32_t best_i = -1;
                for (int r = 0; r < tp_; ++r) {
                    const auto& hs = head_slices_[size_t(r)];
                    for (int p = 0; p < kGemma4ArgmaxParts; ++p) {
                        const size_t at = size_t(m) * kGemma4ArgmaxParts + size_t(p);
                        const float v = hs.host_vals[at];
                        const int32_t i = hs.host_ids[at] + hs.start;
                        if (best_i < 0 || v > best_v || (v == best_v && i < best_i)) {
                            best_v = v;
                            best_i = i;
                        }
                    }
                }
                out[m] = best_i;
            }
            return;
        }
        auto& a = ranks_[0];
        ProfScope prof(queue, prof_);
        prof.next("head_norm");
        if (!head_records) launch_rmsnorm(queue, a.x + size_t(M - scores) * E, output_norm_, a.norm, scores, E, cfg_.rms_eps);
        prof.next("head", head_.nbytes);
        const auto read_picks = [&] {
            const size_t bytes = size_t(scores) * sizeof(*out);
            if (picks_pinned_) b70::read_via_pinned_host(queue, picks_, picks_pinned_, out, bytes);
            else queue.memcpy(out, picks_, bytes).wait_and_throw();
        };
#ifndef B70_XE_LPG
        bool head_rounded = head_records;   // whether the scratch has these rows: then the head need not round them
        const bool any_slot_sampled = multi && multi->sampled;
        if (!sampling_active() && !any_slot_sampled && !split && kq_head_argmax(queue, scores, head_records)) {
            last_fused_head_ = true;
            prof.end();
            read_picks();
            if (std::find(out, out + scores, muse::kq::kHeadUnresolved) == out + scores) return;
            // Two logits too near for the kernel to tell which one the softcap leaves in front: take them all, on the same rows.
            last_fused_head_ = false;
            head_rounded = true;
            prof.next("head", head_.nbytes);
        }
        if (head_rounded) {
            muse::kq::Mats m{.type = head_.type};
            m.add(head_.ptr, logits_, head_.N);
            kq_project(queue, m, a.norm, head_.K, scores, true, true);
        } else
#endif
            project(queue, head_, a.norm, logits_, scores);
        prof.span("pick");
        const int V = cfg_.vocab_size;
        const size_t up_bytes = size_t(muse::kPrefill) * a.layout.ff_local * sizeof(float);
#ifndef B70_XE_LPG
        if (any_slot_sampled) {
            // Every row under the parameters of its slot. The greedy ones read their logits raw, and sample_rows() writes the softcap into the
            // row it takes alone, so no row meets it twice. Each row has its own element of picks_ (and its own parts).
            const auto sampled = [&](int m) { return (multi->sampled >> m & 1u) != 0; };
            bool any_greedy = false;
            for (int m = 0; m < scores; ++m) {
                if (sampled(m)) continue;
                any_greedy = true;
                launch_gemma4_softcap_argmax(queue, logits_ + size_t(m) * V, 1, V, cfg_.final_logit_softcap,
                                             part_vals_ + size_t(m) * kGemma4ArgmaxParts, part_ids_ + size_t(m) * kGemma4ArgmaxParts,
                                             picks_ + m, nullptr, cfg_.logit_scale);
            }
            prof.span("sample");
            std::array<uint32_t, muse::kMaxWideSlots> got{};
            for (int m = 0; m < scores; ++m) {
                if (!sampled(m)) continue;
                const int slot = multi->full.slot[m];
                const uint64_t at = uint64_t(std::max(multi->full.pos[m], 0));
                // decode_step() records the token it feeds before it samples the next one. Here that waits for the step to succeed, so the
                // row takes its token along. With B70_MUSE_FAST_SAMPLE=0 this is MuseSampleLogits and sample_rows_1rank() on the row.
                muse::fsample::sample_rows(queue, logits_ + size_t(m) * V, 1, V, {cfg_.final_logit_softcap, cfg_.logit_scale},
                                           slot_sampling_[size_t(slot)], &at, {slot_row_history(slot, tokens + m, 1)}, &got[size_t(m)],
                                           {a.up, up_bytes, picks_ + m, picks_pinned_ ? picks_pinned_ + m : nullptr}, &sampler_scratch_);
            }
            prof.end();
            if (any_greedy) read_picks();
            for (int m = 0; m < scores; ++m)
                if (sampled(m)) out[m] = got[size_t(m)] == sampler::kNoToken ? 0 : static_cast<int32_t>(got[size_t(m)]);
            return;
        }
#endif
        if (!sampling_active()) {
            launch_gemma4_softcap_argmax(queue, logits_, scores, V, cfg_.final_logit_softcap,
                                          part_vals_, part_ids_, picks_, nullptr, cfg_.logit_scale);
            prof.end();
            read_picks();
            return;
        }
        // Wave-2V: softcap and pick in one host wait. a.up is dead from the last feed-forward block to the next pass.
        const bool fast_sample = !json_active() && muse::fsample::enabled();
        if (!fast_sample) {
            const int count = scores * V;
            prof_emit(queue.parallel_for(sycl::nd_range<1>(((count + 255) / 256) * 256, 256),
                                          MuseSampleLogits{logits_, count, cfg_.final_logit_softcap, cfg_.logit_scale}));
        }
        prof.span("sample");
        const auto sample_fast = [&](const uint64_t* at, const std::vector<std::vector<int32_t>>& hist, uint32_t* got) {
            muse::fsample::sample_rows(queue, logits_, scores, V, {cfg_.final_logit_softcap, cfg_.logit_scale}, sampling_, at, hist, got,
                                       {a.up, up_bytes, picks_, picks_pinned_}, &sampler_scratch_);
        };
        if (scores == 1) {
            if (fast_sample) {
                const uint64_t at = uint64_t(std::max(pos_ + M - 1, 0));
                uint32_t got = 0;
                sample_fast(&at, {sampling_row_history()}, &got);
                *out = got == sampler::kNoToken ? 0 : static_cast<int32_t>(got);
            } else {
                *out = sample_last_row_1rank(queue, logits_, V, pos_ + M);
            }
            prof.end();
            return;
        }
        // The engine has already appended the anchor. Only the proposed
        // ancestors of each row belong in that row's repetition penalty.
        uint64_t positions[muse::df2::kVerifyTreeMaxRows];
        uint32_t picks[muse::df2::kVerifyTreeMaxRows];
        std::vector<std::vector<int32_t>> histories(scores);
        for (int m = 0; m < scores; ++m) {
            if (tree && tree->is_tree) {
                int32_t anc_tokens[muse::df2::max_rows];
                const int depth = tree->depth[m];
                if (depth < 0 || depth >= muse::df2::max_rows) throw std::logic_error("Muse: invalid tree depth for sampling");
                for (int d = 1; d <= depth; ++d)
                    anc_tokens[d - 1] = tree->tokens[tree->anc_row[m][d]];
                positions[m] = uint64_t(pos_ + depth);
                histories[m] = sampling_row_history(anc_tokens, depth);
            } else {
                positions[m] = pos_ + m;
                histories[m] = sampling_row_history(tokens + 1, m);
            }
        }
        if (fast_sample) sample_fast(positions, histories, picks);
        else sampler::sample_rows_1rank(queue, logits_, scores, V, sampling_, positions, histories, picks, &sampler_scratch_, ::b70::sampler_plan());
        for (int m = 0; m < scores; ++m)
            out[m] = picks[m] == sampler::kNoToken ? 0 : static_cast<int32_t>(picks[m]);
        prof.end();
    }
};

} // namespace b70
#endif
