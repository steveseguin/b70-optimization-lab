#pragma once
// Muse Glimmer's optional DFlash-2 companion. The proposal pass never owns
// token selection for the target, its logits, or its sampler state.
#include "muse_glimmer_dflash_host.hpp"
#include "device.hpp"
#include "dispatch_m.hpp"
#include "xe2_df2_attn.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "xe2_q4k_uniform.hpp"
#include "xe2_sampler.hpp"

namespace b70::muse::df2 {

static_assert(max_rows == kVerifyChunkMax);
inline constexpr int ratio = heads / kv_heads, proposals = max_rows - 1;
inline constexpr size_t partials = size_t(heads) * max_rows * chunks;

// The target hands these buffers to the drafter on the same in-order queue,
// only between target forwards. No extra copy of the output table or logits.
struct Scratch {
    float *x, *norm, *q, *k, *v, *gate, *attn, *ff_gate, *up, *logits;
};

inline size_t extra_bytes(int prefill) {
    const size_t kv = size_t(2) * layers * ring * kv_dim * sizeof(sycl::half);
    const size_t tmp = (size_t(prefill) * features + max_rows * (embd + dynamic) +
                        partials * (head_dim + 2)) * sizeof(float);
    const size_t picks = proposals * (topk * sizeof(sampler::Cand) + sizeof(uint32_t) + sizeof(int32_t));
    constexpr int tiles = (vocab + sampler::kTopKTile - 1) / sampler::kTopKTile;
    return kv + tmp + picks + sizeof(uint32_t) + 2 * tiles * proposals * topk * sizeof(uint64_t);
}

struct Capture {
    const float* src;
    float* dst;
    int slot;
    void operator()(sycl::id<1> i) const {
        const int idx = static_cast<int>(i[0]);
        dst[(idx / embd) * features + slot * embd + idx % embd] = src[idx];
    }
};

// Both sides use the coefficients computed on input to the sublayer.
// History is local to this block. The first row has no predecessor.
template<bool Residual>
struct Conv {
    const float *src, *base, *dyn;
    float* dst;
    void operator()(sycl::id<1> i) const {
        const int idx = static_cast<int>(i[0]);
        const int row = idx / embd, c = idx % embd;
        constexpr int side = Residual ? conv_taps : 0;
        const int b = side * embd + c, d = row * dynamic + side * groups + c / group_size;
        float value = (base[b] + dyn[d]) * src[idx];
        if (row) value += (base[b + embd] + dyn[d + groups]) * src[idx - embd];
        if constexpr (Residual) value += dst[idx];
        dst[idx] = value;
    }
};

// One subgroup per successor, all following the same chain of predecessor
// tokens. A tie keeps the earlier slot in the original unary top-k list.
// Invalid inputs set a sentinel that the host checks before verification.
struct Select {
    const sampler::Cand* candidates;
    const uint32_t* counts;
    const uint16_t *pred, *succ;
    const float* gates;
    int32_t* out;
    int anchor, n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int slot = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        int prev = anchor;
        for (int s = 0; s < n; ++s) {
            const bool full = counts[s] == topk;
            const auto c = full ? candidates[s * topk + slot] : sampler::Cand{0.f, 0};
            const bool valid = full && c.id < vocab && prev >= 0 && prev < vocab;
            float dot = 0.f;
            if (valid) {
                for (int d = lane; d < rank; d += 16) {
                    const float a = bf16_bits_to_f32(pred[prev * rank + d]);
                    const float b = bf16_bits_to_f32(succ[c.id * rank + d]);
                    dot += (gates[s * rank + d] * a) * b;
                }
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            // Key zero sorts before every finite score. Never discard a malformed slot.
            const uint64_t key = valid && sampler::live_logit(score) ? sampler::order_key(score, slot) : 0;
            const uint64_t best = sycl::reduce_over_group(it.get_group(), key, sycl::minimum<uint64_t>());
            prev = best ? int(candidates[s * topk + uint32_t(best)].id) : -1;
            if (it.get_local_linear_id() == 0) out[s] = prev;
        }
    }
};

inline void select(sycl::queue& q, const float* logits, sampler::Cand* cand, uint32_t* counts,
                   const uint16_t* pred, const uint16_t* succ, const float* gates, int32_t* picks, int anchor, int n) {
    if (anchor < 0 || anchor >= vocab || n < 1 || n > proposals)
        throw std::invalid_argument("Muse DFlash-2: invalid anchor or draft length");
    prof_emit(sampler::launch_local_topk(q, logits, n, vocab, 0, topk, cand, counts));
    prof_emit(q.parallel_for(sycl::nd_range<1>(topk * 16, topk * 16),
                             Select{cand, counts, pred, succ, gates, picks, anchor, n}));
}

class Assistant {
#ifdef ARCANE_MUSE_TEST_PROBE
    friend struct Probe;
#endif
    struct Sublayer {
        const float *norm, *base;
        DevWeight proj;
    };
    struct Layer {
        Sublayer attn, ffn;
        const float *q_norm, *k_norm;
        DevWeight wq, wk, wv, wo, gate, up, down;
        sycl::half *keys, *values;
    };
    sycl::queue& queue_;
    Scratch s_;
    std::array<Layer, layers> blocks_;
    DevWeight embed_, head_, fc_, selector_;
    const uint16_t *pred_, *succ_;
    const float *encoder_norm_, *out_norm_;
    float *tapped_, *conv_, *dyn_, *pO_, *pM_, *pL_;
    sampler::Cand* cand_;
    uint32_t* counts_;
    int32_t* picks_;
    bool uniform_ = false;
    const int prefill_;
    int committed_ = 0;

    void mm(const DevWeight& w, const float* src, float* dst, int n) {
        if (uniform_ && n <= max_rows && w.type == GGML_Q4_K)
            return q4k_uniform::project(queue_, w, src, dst, n);
        launch_gemm(queue_, w.type, w.ptr, src, dst, w.N, w.K, n);
    }
    void before(const Sublayer& w, int n) {
        launch_rmsnorm(queue_, s_.x, w.norm, s_.norm, n, embd, eps);
        mm(w.proj, s_.norm, dyn_, n);
        prof_emit(queue_.parallel_for(sycl::range<1>(n * embd), Conv<false>{s_.norm, w.base, dyn_, conv_}));
    }
    void after(const Sublayer& w, int n) {
        prof_emit(queue_.parallel_for(sycl::range<1>(n * embd), Conv<true>{s_.norm, w.base, dyn_, s_.x}));
    }
    void normalize(float* dst, const float* weight, int n, int h, int pos) {
        launch_head_rmsnorm(queue_, dst, weight, n, h, head_dim, eps);
        // The assistant uses split-half RoPE, independently of the target's adjacent pairs.
        launch_rope(queue_, dst, n, h, head_dim, head_dim, pos, theta, true);
    }
    void layer(const Layer& w, int pos, int n) {
        before(w.attn, n);
        mm(w.wq, conv_, s_.q, n);
        mm(w.wk, conv_, s_.k, n);
        mm(w.wv, conv_, s_.v, n);
        normalize(s_.q, w.q_norm, n, heads, pos);
        normalize(s_.k, w.k_norm, n, kv_heads, pos);
        df2_attn::Geom g{};
        g.q = s_.q; g.q_ld = q_dim;
        g.kb = s_.k; g.vb = s_.v; g.kv_ld = kv_dim;
        g.K = w.keys; g.V = w.values; g.kd = kv_dim; g.km = ring - 1;
        g.P0 = pos; g.win = window; g.lo = std::max(0, pos - window + 1);
        g.nctx = pos - g.lo; g.nk = g.nctx + n;
        g.nr = max_rows * ratio; g.nch_ld = chunks; g.scale = 1.f / std::sqrt(float(head_dim));
        g.pO = pO_; g.pM = pM_; g.pL = pL_;
        g.out = s_.attn; g.out_ld = q_dim;
        sycl::event span, combine;
        const int stages = df2_attn::launch<ratio, false>(queue_, g, df2_attn::plan_for(g.nk, chunks),
                                                          kv_heads, n * ratio, &span, &combine);
        prof_emit(span);
        if (stages > 1) prof_emit(combine);
        mm(w.wo, s_.attn, s_.norm, n);
        after(w.attn, n);

        before(w.ffn, n);
        mm(w.gate, conv_, s_.ff_gate, n);
        mm(w.up, conv_, s_.up, n);
        launch_swiglu(queue_, s_.ff_gate, s_.up, s_.ff_gate, n, ff);
        mm(w.down, s_.ff_gate, s_.norm, n);
        after(w.ffn, n);
    }

public:
    Assistant(DeviceContext& dev, const GGUFFile& model, std::vector<uint8_t>& stage, Scratch scratch,
              DevWeight embed, DevWeight head, bool uniform_target, int prefill)
        : queue_(dev.q), s_(scratch), embed_(embed), head_(head), prefill_(prefill) {
        validate(model);
        if (!queue_.is_in_order() || prefill < max_rows * kv_dim / 256 || prefill > ring)
            throw std::invalid_argument("Muse DFlash-2: insufficient target scratch or unordered queue");
        uint32_t* invalid = nullptr;
        if (uniform_target) {
            invalid = dev.alloc_dev<uint32_t>(1);
            queue_.memset(invalid, 0, sizeof(*invalid));
        }
        auto matrix = [&](const std::string& name) {
            const auto& t = model.require(name + ".weight");
            auto weight = dev.upload_weight(t, stage, t.file_ptr ? t.file_ptr : &model.file);
            if (invalid && t.type == GGML_Q4_K) q4k_uniform::check(queue_, weight, invalid);
            return weight;
        };
        auto norm = [&](const std::string& name) { return dev.upload_f32(model.require(name + ".weight")); };
        auto sublayer = [&](const std::string& p) {
            return Sublayer{norm(p + "_norm"), dev.upload_f32(model.require(p + "_conv_base")),
                            matrix(p + "_conv_proj")};
        };
        fc_ = matrix("fc");
        encoder_norm_ = norm("enc.output_norm");
        out_norm_ = norm("output_norm");
        selector_ = matrix("selector_hidden");
        pred_ = reinterpret_cast<const uint16_t*>(matrix("selector_predecessor").ptr);
        succ_ = reinterpret_cast<const uint16_t*>(matrix("selector_successor").ptr);
        for (int i = 0; i < layers; ++i) {
            Layer& w = blocks_[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            w.attn = sublayer(p + "attn");
            w.ffn = sublayer(p + "ffn");
            w.q_norm = norm(p + "attn_q_norm");
            w.k_norm = norm(p + "attn_k_norm");
            w.wq = matrix(p + "attn_q"); w.wk = matrix(p + "attn_k");
            w.wv = matrix(p + "attn_v"); w.wo = matrix(p + "attn_output");
            w.gate = matrix(p + "ffn_gate"); w.up = matrix(p + "ffn_up"); w.down = matrix(p + "ffn_down");
            w.keys = dev.alloc_dev<sycl::half>(ring * kv_dim);
            w.values = dev.alloc_dev<sycl::half>(ring * kv_dim);
        }
        tapped_ = dev.alloc_dev<float>(size_t(prefill) * features);
        conv_ = dev.alloc_dev<float>(max_rows * embd);
        dyn_ = dev.alloc_dev<float>(max_rows * dynamic);
        pO_ = dev.alloc_dev<float>(partials * head_dim);
        pM_ = dev.alloc_dev<float>(partials);
        pL_ = dev.alloc_dev<float>(partials);
        cand_ = dev.alloc_dev<sampler::Cand>(proposals * topk);
        counts_ = dev.alloc_dev<uint32_t>(proposals);
        picks_ = dev.alloc_dev<int32_t>(proposals);
        if (invalid) {
            uint32_t bad = 1;
            queue_.memcpy(&bad, invalid, sizeof(bad)).wait_and_throw();
            uniform_ = bad == 0;
        }
        std::fprintf(stderr, "[Muse] DFlash-2: %d blocks, window=%d, Q4_K=%s\n", layers, window,
                     uniform_ ? "uniform (verified)" : "generic");
    }

    void reset() { committed_ = 0; }

    void capture(int il, int n) {
        if (n < 1 || n > prefill_) throw std::invalid_argument("Muse DFlash-2: invalid target row count");
        for (int i = 0; i < int(taps.size()); ++i) {
            if (il != taps[i]) continue;
            prof_emit(queue_.parallel_for(sycl::range<1>(n * embd), Capture{s_.x, tapped_, i}));
            break;
        }
    }

    // Only target-committed input rows enter this private history. Scratch
    // from speculative rows is discarded, including all self-attention K/V.
    void commit(int pos, int n) {
        if (pos != committed_ || n < 1 || n > prefill_)
            throw std::logic_error("Muse DFlash-2: out-of-order history");
        DrafterScope scope;
        mm(fc_, tapped_, s_.x, n);
        launch_rmsnorm(queue_, s_.x, encoder_norm_, s_.norm, n, embd, eps);
        const int slot = pos & (ring - 1), first = std::min(n, ring - slot);
        for (const Layer& w : blocks_) {
            // q and gate each have at least [prefill, kv_dim] space.
            mm(w.wk, s_.norm, s_.q, n);
            mm(w.wv, s_.norm, s_.gate, n);
            normalize(s_.q, w.k_norm, n, kv_heads, pos);
            launch_kv_write_f16(queue_, s_.q, s_.gate, w.keys, w.values, first, slot, kv_heads, head_dim);
            if (first < n)
                launch_kv_write_f16(queue_, s_.q + first * kv_dim, s_.gate + first * kv_dim,
                                    w.keys, w.values, n - first, 0, kv_heads, head_dim);
        }
        committed_ += n;
    }

    void propose(int pos, int32_t anchor, int n, int32_t* out) {
        if (pos != committed_ || n < 1 || n > proposals || anchor < 0 || anchor >= vocab)
            throw std::invalid_argument("Muse DFlash-2: invalid draft request");
        DrafterScope scope;
        InlineTokens8 ids{};
        ids.ids[0] = anchor;
        std::fill_n(ids.ids + 1, n, mask);
        launch_embed_lookup(queue_, embed_.type, embed_.ptr, nullptr, s_.x, n + 1, embd, 1.f, ids);
        for (const Layer& w : blocks_) layer(w, pos, n + 1);
        launch_rmsnorm(queue_, s_.x + embd, out_norm_, s_.norm, n, embd, eps);
        mm(head_, s_.norm, s_.logits, n);
        mm(selector_, s_.norm, s_.gate, n);
        select(queue_, s_.logits, cand_, counts_, pred_, succ_, s_.gate, picks_, anchor, n);
        queue_.memcpy(out, picks_, n * sizeof(*out)).wait_and_throw();
        for (int i = 0; i < n; ++i)
            if (out[i] < 0 || out[i] >= vocab) throw std::runtime_error("Muse DFlash-2: invalid candidate");
    }
};

} // namespace b70::muse::df2
