#pragma once
// Muse Glimmer 1.5 30B, native Q4_K target. The GGUF already folds the norm
// offsets and QK scale into its F32 weights. See the Dec 18 integration design.
#include "gguf.hpp"
#include "dense_tp_layout.hpp"
#include "dispatch_m.hpp"
#include "prompt_lookup.hpp"
#include "xe2_q4k_uniform.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "model_sampling.hpp"
#include "muse_glimmer_dflash.hpp"
#include <memory>
#include "device.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "gemma4_ple_ops.hpp"
#endif
#include "gemma4_swa_kv_ring.hpp"
#include "gemma4_softcap_argmax.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::muse {

inline constexpr float kPostNormEps = 1e-8f;
inline constexpr int kPrefill = 256;

struct Layout {
    DenseTpLayout heads;
    int ff_start, ff_local;
};

// The down projection's K slices must end on Q4_K superblocks. At TP4 the
// 78 blocks split 20/20/19/19, while each KV head is read by two ranks.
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
        if (t.type != (n ? GGML_Q4_K : GGML_F32) || t.n_dims != (n ? 2u : 1u) ||
            t.ne[0] != uint64_t(k) || (n && t.ne[1] != uint64_t(n)))
            throw std::invalid_argument("Muse: unexpected type or shape for " + t.name);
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

inline size_t kv_bytes(const ModelConfig& cfg, const Layout& shard, int ctx) {
    size_t rows = 0;
    for (int l = 0; l < cfg.n_layers; ++l) rows += layer_plan(cfg, l, ctx).kv_rows;
    return rows * shard.heads.kv_dim_loc * 2 * sizeof(uint16_t);
}

inline int accepted_prefix(const int32_t* inputs, const int32_t* predictions, int drafts,
                           const std::vector<int32_t>* stops) {
    int n = 0;
    while (n < drafts && predictions[n] == inputs[n + 1]) {
        if (stops && std::find(stops->begin(), stops->end(), predictions[n]) != stops->end()) break;
        ++n;
    }
    return n;
}

} // namespace b70::muse

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

// Sampling needs every transformed logit. Greedy folds the same FP32
// expression directly into the Gemma softcap/argmax reduction.
struct MuseSampleLogits {
    float* logits;
    int count;
    float cap, pre_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = gemma4_softcap_value(logits[i], cap, pre_scale);
    }
};

class MuseGlimmerGraph final : public ModelGraph {
#ifdef ARCANE_MUSE_TEST_PROBE
    friend struct MuseGlimmerProbe;
    // Standalone diagnostic TU only. Snapshot after embedding and each residual block.
    void (*observe_)(sycl::queue&, const float*, int, int, int) = nullptr;
#endif
    struct Layer {
        muse::LayerPlan plan;
        DevWeight wq, wk, wv, gate, wo, ff_gate, up, down;
        float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm;
        sycl::half *keys, *values;
    };

    ModelConfig cfg_;
    int ctx_, pos_ = 0;
    muse::Layout layout_;
    gemma4_ring::Config ring_;
    DeviceContext dev_;
    DevWeight embedding_, head_;
    float* output_norm_;
    std::vector<Layer> layers_;
    float *x_, *norm_, *q_, *k_, *v_, *gate_, *attn_, *ff_gate_, *up_, *logits_, *part_vals_;
    int32_t *token_ids_, *part_ids_, *picks_;
    RuntimePromptLookup lookup_;
    int lookup_k_ = 0;
    bool uniform_q4k_ = false;
    std::unique_ptr<muse::df2::Assistant> assistant_;
    int spec_k_ = 0;
    bool spec_stats_ = false;
    struct SpecStats {
        int steps = 0, guessed = 0, kept = 0;
        int through[kVerifyChunkMax] = {};
    } stats_;
    std::vector<int32_t> history_;

    static DeviceContext open(const GGUFFile& file, const std::vector<int>& cards, int ctx,
                              bool q8, int slots, const muse::Layout& layout, const GGUFFile* draft, int spec_k) {
        if (cards.size() != 1 || slots != 1 || q8)
            throw std::invalid_argument("Muse: one card, one slot and FP16 KV required");
        if (draft ? (spec_k < 1 || spec_k >= kVerifyChunkMax) : spec_k != 0)
            throw std::invalid_argument("Muse: --spec 1..7 requires the DFlash-2 companion");
        const size_t weights = muse::validate_weights(file) +
            (draft ? muse::df2::validate(*draft) + muse::df2::extra_bytes(muse::kPrefill) : 0);
#if defined(__linux__)
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
#endif
        const auto gpus = enumerate_intel_gpus();
        const int card = cards.front();
        if (card < 0 || size_t(card) >= gpus.size()) throw std::invalid_argument("Muse: invalid card");
        DeviceContext d(gpus[card], card);
        const auto& c = file.cfg;
        const auto& h = layout.heads;
        const size_t activations = size_t(muse::kPrefill) * (2 * c.n_embd + 3 * h.q_dim_loc +
                                                           2 * h.kv_dim_loc + 2 * layout.ff_local);
        const size_t head = size_t(kVerifyChunkMax) * (c.vocab_size + 2 * kGemma4ArgmaxParts + 1);
        const size_t need = weights + muse::kv_bytes(c, layout, ctx) +
                            (activations + head + muse::kPrefill) * sizeof(float);
        if (!d.q.is_in_order() || !d.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("Muse requires in-order queues and free VRAM reporting "
                                     "(set ZES_ENABLE_SYSMAN=1 before SYCL initialization)");
        const size_t free = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t reserve = d.total_mem() - d.vram_limit();
        const size_t available = std::min(d.vram_limit(), free > reserve ? free - reserve : size_t{0});
        if (need > available)
            throw std::runtime_error("Muse: need " + std::to_string(need >> 20) + " MiB on card " +
                                     std::to_string(card) + ", available " + std::to_string(available >> 20) +
                                     " MiB after reserve. Reduce --ctx.");
        return d;
    }

public:
    MuseGlimmerGraph(const GGUFFile& file, const std::vector<int>& cards, int ctx, bool q8, int slots,
                     const GGUFFile* draft = nullptr, int spec_k = 0)
        : cfg_(file.cfg), ctx_(std::min(ctx > 0 ? ctx : 8192, cfg_.max_ctx_train)),
          layout_(muse::layout(cfg_, static_cast<int>(cards.size()), 0)),
          ring_{true, cfg_.swa_window, gemma4_ring::ring_cap(cfg_.swa_window)},
          dev_(open(file, cards, ctx_, q8, slots, layout_, draft, spec_k)), spec_k_(spec_k) {
        ring_.poison = gemma4_ring::parse_poison_old(std::getenv("B70_GEMMA4_SWA_RING_POISON_OLD"));
        if (!draft)
            set_runtime_option("prompt_lookup", std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1));
        std::vector<uint8_t> stage(16u << 20);
        uint32_t* invalid = nullptr;
        if (env_flag("B70_MUSE_UNIFORM_Q4K", true)) {
            invalid = dev_.alloc_dev<uint32_t>(1);
            dev_.q.memset(invalid, 0, sizeof(*invalid));
        }
        auto matrix = [&](const std::string& name) {
            const auto& t = file.require(name + ".weight");
            DevWeight w = dev_.upload_weight(t, stage, t.file_ptr ? t.file_ptr : &file.file);
            if (invalid) q4k_uniform::check(dev_.q, w, invalid);
            return w;
        };
        auto norm = [&](const std::string& name) { return dev_.upload_f32(file.require(name + ".weight")); };
        // Leave Q4_K in its original GGUF layout throughout, including the lookup table.
        embedding_ = matrix("token_embd");
        head_ = matrix("output");
        output_norm_ = norm("output_norm");
        const auto& h = layout_.heads;
        layers_.resize(cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            Layer& w = layers_[l];
            w.plan = muse::layer_plan(cfg_, l, ctx_);
            w.attn_norm = norm(p + "attn_norm");
            w.q_norm = norm(p + "attn_q_norm");
            w.k_norm = norm(p + "attn_k_norm");
            w.post_attn_norm = norm(p + "post_attention_norm");
            w.ffn_norm = norm(p + "ffn_norm");
            w.post_ffw_norm = norm(p + "post_ffw_norm");
            w.wq = matrix(p + "attn_q");
            w.wk = matrix(p + "attn_k");
            w.wv = matrix(p + "attn_v");
            w.gate = matrix(p + "attn_gate");
            w.wo = matrix(p + "attn_output");
            w.ff_gate = matrix(p + "ffn_gate");
            w.up = matrix(p + "ffn_up");
            w.down = matrix(p + "ffn_down");
            const size_t elems = size_t(w.plan.kv_rows) * h.kv_dim_loc;
            w.keys = dev_.alloc_dev<sycl::half>(elems);
            w.values = dev_.alloc_dev<sycl::half>(elems);
        }
        if (invalid) {
            uint32_t bad = 1;
            dev_.q.memcpy(&bad, invalid, sizeof(bad)).wait_and_throw();
            uniform_q4k_ = bad == 0;
        }
        std::fprintf(stderr, "[Muse] Q4_K decode: %s\n", uniform_q4k_ ? "uniform (verified)" : "generic");
        auto scratch = [&](int width) { return dev_.alloc_dev<float>(size_t(muse::kPrefill) * width); };
        x_ = scratch(cfg_.n_embd);
        norm_ = scratch(cfg_.n_embd);
        q_ = scratch(h.q_dim_loc);
        k_ = scratch(h.kv_dim_loc);
        v_ = scratch(h.kv_dim_loc);
        gate_ = scratch(h.q_dim_loc);
        attn_ = scratch(h.q_dim_loc);
        ff_gate_ = scratch(layout_.ff_local);
        up_ = scratch(layout_.ff_local);
        token_ids_ = dev_.alloc_dev<int32_t>(muse::kPrefill);
        logits_ = dev_.alloc_dev<float>(size_t(kVerifyChunkMax) * cfg_.vocab_size);
        part_vals_ = dev_.alloc_dev<float>(kVerifyChunkMax * kGemma4ArgmaxParts);
        part_ids_ = dev_.alloc_dev<int32_t>(kVerifyChunkMax * kGemma4ArgmaxParts);
        picks_ = dev_.alloc_dev<int32_t>(kVerifyChunkMax);
        if (draft) {
            muse::df2::Scratch scratch{x_, norm_, q_, k_, v_, gate_, attn_, ff_gate_, up_, logits_};
            assistant_ = std::make_unique<muse::df2::Assistant>(
                dev_, *draft, stage, scratch, embedding_, head_, uniform_q4k_, muse::kPrefill);
        }
        dev_.q.wait_and_throw();
    }

    int current_pos() const override { return pos_; }
    int slot_ctx_limit() const override { return ctx_; }
    int max_prefill_chunk() const override { return muse::kPrefill; }
    size_t total_vram_bytes() const override { return dev_.total_vram_bytes; }
    bool supports_sampling() const override { return true; }
    bool supports_mtp() const override { return assistant_ != nullptr; }
    bool supports_prompt_lookup() const override { return !assistant_; }
    int mtp_draft_count() const override { return assistant_ ? spec_k_ : lookup_k_; }
    const char* spec_kind() const override { return assistant_ ? "dflash2" : (lookup_k_ ? "lookup" : "none"); }
    void set_spec_stats(bool on) override { spec_stats_ = on; }
    void finish_request() override {
        if (spec_stats_ && assistant_ && stats_.steps)
            std::fprintf(stderr, "[Muse] DFlash-2 steps=%d guessed=%d kept=%d prefix=%d,%d,%d,%d,%d,%d,%d\n",
                         stats_.steps, stats_.guessed, stats_.kept, stats_.through[1], stats_.through[2],
                         stats_.through[3], stats_.through[4], stats_.through[5], stats_.through[6], stats_.through[7]);
        stats_ = {};
    }

    bool set_runtime_option(const std::string& key, int val) override {
        if (assistant_ || key != "prompt_lookup" || pos_ != 0 || val < 0 || val >= kVerifyChunkMax) return false;
        lookup_.configure(val, 3, ctx_);
        lookup_k_ = val;
        return true;
    }
    void reset() override {
        finish_request();
        if (assistant_) assistant_->reset();
        pos_ = ring_.hw = ring_.last_lo = 0;
        history_.clear();
        lookup_.clear();
        sampling_history.clear();
    }
    void prepare_kv_append(size_t rows, int = 0) override {
        if (rows > size_t(ctx_ - pos_)) throw std::invalid_argument("Muse: context limit exceeded");
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        int32_t next = -1;
        forward(tokens, M, compute_logits ? 1 : 0, &next);
        commit(tokens, M);
        return next;
    }

    // Both sources propose only. Score the anchor and every proposal in one
    // target pass. Any rejected tail is overwritten by subsequent target writes.
    void decode_step_mtp(int32_t cur, int max_new, std::vector<int32_t>& out, int* drafted, int* accepted,
                         const std::vector<int32_t>* stops) override {
        out.clear();
        if (drafted) *drafted = 0;
        if (accepted) *accepted = 0;
        if (max_new <= 0) return;
        int32_t inputs[kVerifyChunkMax] = {cur}, predictions[kVerifyChunkMax];
        const int cap = std::min({mtp_draft_count(), max_new - 1, ctx_ - pos_ - 1});
        int n = 0;
        if (cap > 0 && assistant_) {
            assistant_->propose(pos_, cur, cap, inputs + 1);
            n = cap;
        } else if (cap > 0) {
            n = lookup_.propose(history_.data(), pos_, cur, cap, inputs + 1);
        }
        forward(inputs, n + 1, n + 1, predictions);
        const int keep = muse::accepted_prefix(inputs, predictions, n, stops);
        out.assign(predictions, predictions + keep + 1);
        commit(inputs, keep + 1);
        if (spec_stats_ && assistant_) {
            ++stats_.steps;
            stats_.guessed += n;
            stats_.kept += keep;
            for (int j = 1; j <= keep; ++j) ++stats_.through[j];
        }
        if (drafted) *drafted = n;
        if (accepted) *accepted = keep;
    }

private:
    void commit(const int32_t* tokens, int n) {
        if (assistant_) {
            assistant_->commit(pos_, n);
            dev_.q.wait_and_throw();
        }
        if (lookup_k_) history_.insert(history_.end(), tokens, tokens + n);
        pos_ += n;
    }

    void project(const DevWeight& w, const float* src, float* dst, int M) {
        if (uniform_q4k_ && verify_mode_on() && M <= 8 && verify_chunk_cap(M) == M)
            return q4k_uniform::project(dev_.q, w, src, dst, M);
        launch_gemm(dev_.q, w.type, w.ptr, src, dst, w.N, w.K, M);
    }

    void layer(const Layer& w, int M, int ring_pos) {
        auto& queue = dev_.q;
        const auto& h = layout_.heads;
        const int E = cfg_.n_embd, D = cfg_.head_dim;
        launch_rmsnorm(queue, x_, w.attn_norm, norm_, M, E, cfg_.rms_eps);
        project(w.wq, norm_, q_, M);
        project(w.wk, norm_, k_, M);
        project(w.wv, norm_, v_, M);
        project(w.gate, norm_, gate_, M);
        launch_head_rmsnorm(queue, q_, w.q_norm, M, h.h_local, D, cfg_.rms_eps);
        launch_head_rmsnorm(queue, k_, w.k_norm, M, h.kv_local, D, cfg_.rms_eps);
        // RoPE always sees the logical position, never the physical ring offset.
        if (w.plan.uses_rope()) {
            launch_rope(queue, q_, M, h.h_local, D, cfg_.rope_dim_swa, pos_, cfg_.rope_theta_swa, false);
            launch_rope(queue, k_, M, h.kv_local, D, cfg_.rope_dim_swa, pos_, cfg_.rope_theta_swa, false);
        }
        const int kv_pos = w.plan.window ? ring_pos : pos_;
        launch_kv_write_f16(queue, k_, v_, w.keys, w.values, M, kv_pos, h.kv_local, D);
        if (w.plan.window) {
            gemma4_ring::launch_mirror(queue, false, w.keys, w.values, nullptr, nullptr,
                                       kv_pos, M, ring_.cap, h.kv_dim_loc);
            if (ring_.poison != gemma4_ring::PoisonOld::Off)
                gemma4_ring::launch_poison(queue, ring_.poison, false, w.keys, w.values, nullptr, nullptr,
                                           pos_, M, ring_.window, ring_.cap, h.kv_dim_loc);
        }
        // As in DenseGraph, pin every verify query to the serial reduction tree,
        // including at the split-K threshold. Prefill keeps the normal FA dispatch.
        const int rows = verify_chunk_cap(M, 1);
        for (int m = 0; m < M; m += rows) {
            const size_t off = size_t(m) * h.q_dim_loc;
            launch_gqa_attn_impl<false>(queue, q_ + off, w.keys, w.values, nullptr, nullptr, nullptr, nullptr,
                                        attn_ + off, rows, kv_pos + m, h.h_local, h.kv_local, D,
                                        1.0f / std::sqrt(float(D)), w.plan.window);
        }
        launch_mul_sigmoid_gate(queue, attn_, gate_, size_t(M) * h.q_dim_loc);
        project(w.wo, attn_, norm_, M);
        prof_emit(launch_gemma4_ple_post_norm_add_scale(queue, x_, norm_, w.post_attn_norm, nullptr,
                                                        M, E, muse::kPostNormEps));
        launch_rmsnorm(queue, x_, w.ffn_norm, norm_, M, E, cfg_.rms_eps);
        project(w.ff_gate, norm_, ff_gate_, M);
        project(w.up, norm_, up_, M);
        launch_swiglu(queue, ff_gate_, up_, ff_gate_, M, layout_.ff_local);
        project(w.down, ff_gate_, norm_, M);
        prof_emit(launch_gemma4_ple_post_norm_add_scale(queue, x_, norm_, w.post_ffw_norm, nullptr,
                                                        M, E, muse::kPostNormEps));
    }

    void forward(const int32_t* tokens, int M, int scores, int32_t* out) {
        if (!tokens || M < 1 || M > muse::kPrefill || scores > kVerifyChunkMax || scores > M)
            throw std::invalid_argument("Muse: invalid token chunk");
        prepare_kv_append(M);
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= cfg_.vocab_size)
                throw std::invalid_argument("Muse: token outside vocabulary");

        // As in DenseGraph, regular prefill scores only its last row. A speculative
        // verification scores all rows under M=1 dispatch, through the head.
        VerifyScope verify(M == 1 || scores > 1);
        auto& queue = dev_.q;
        const int ring_pos = gemma4_ring::translate(ring_, pos_, M);
        InlineTokens8 ids{};
        const bool small = M <= 8;
        if (small) std::copy_n(tokens, M, ids.ids);
        // The caller owns the prompt. Finish the small upload before a later submission can throw.
        else queue.memcpy(token_ids_, tokens, size_t(M) * sizeof(*tokens)).wait_and_throw();
        const int E = cfg_.n_embd;
        launch_embed_lookup(queue, embedding_.type, embedding_.ptr, small ? nullptr : token_ids_, x_, M, E, 1.0f, ids);
        launch_rmsnorm(queue, x_, nullptr, x_, M, E, cfg_.rms_eps);
#ifdef ARCANE_MUSE_TEST_PROBE
        if (observe_) observe_(queue, x_, pos_, M, 0);
#endif
        for (const Layer& w : layers_) {
            if (assistant_) assistant_->capture(int(&w - layers_.data()), M);
            layer(w, M, ring_pos);
#ifdef ARCANE_MUSE_TEST_PROBE
            if (observe_) observe_(queue, x_, pos_, M, int(&w - layers_.data()) + 1);
#endif
        }
        if (!scores) {
            queue.wait_and_throw();
            return;
        }
        launch_rmsnorm(queue, x_ + size_t(M - scores) * E, output_norm_, norm_, scores, E, cfg_.rms_eps);
        project(head_, norm_, logits_, scores);
        const int V = cfg_.vocab_size;
        if (!sampling_active()) {
            launch_gemma4_softcap_argmax(queue, logits_, scores, V, cfg_.final_logit_softcap,
                                          part_vals_, part_ids_, picks_, nullptr, cfg_.logit_scale);
            queue.memcpy(out, picks_, size_t(scores) * sizeof(*out)).wait_and_throw();
            return;
        }
        const int count = scores * V;
        prof_emit(queue.parallel_for(sycl::nd_range<1>(((count + 255) / 256) * 256, 256),
                                      MuseSampleLogits{logits_, count, cfg_.final_logit_softcap, cfg_.logit_scale}));
        if (scores == 1) {
            *out = sample_last_row_1rank(queue, logits_, V, pos_ + M);
            return;
        }
        // The engine has already appended the anchor. Only the proposed
        // ancestors of each row belong in that row's repetition penalty.
        uint64_t positions[kVerifyChunkMax];
        uint32_t picks[kVerifyChunkMax];
        std::vector<std::vector<int32_t>> histories(scores);
        for (int m = 0; m < scores; ++m) {
            positions[m] = pos_ + m;
            histories[m] = sampling_row_history(tokens + 1, m);
        }
        sampler::sample_rows_1rank(queue, logits_, scores, V, sampling_, positions, histories, picks, &sampler_scratch_);
        for (int m = 0; m < scores; ++m)
            out[m] = picks[m] == sampler::kNoToken ? 0 : static_cast<int32_t>(picks[m]);
    }
};

} // namespace b70
#endif
