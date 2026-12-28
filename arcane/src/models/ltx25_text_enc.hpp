#pragma once
// models/ltx25_text_enc.hpp — LTX 2.5 text encoder: Gemma-4 12B trunk, all 49 hidden states, dual aggregate projection.
//
// Verified against comfy/text_encoders/{gemma4,lt,llama}.py and comfy/{sd1_clip,rmsnorm}.py at the revision named in
// ltx25_types.hpp:
//   tokens     BOS + text, no EOS; left-padded with 0 to at least 1024. Positions are 0..seq_len-1 over the PADDED
//              sequence, so the real tokens sit at seq_len-N..seq_len-1. Pads are masked out as keys.
//   embedding  BF16 row widened to FP32, times sqrt(hidden) in FP32 (not a BF16-rounded scale).
//   RMSNorm    x * rsqrt(mean(x^2) + 1e-6) * w. The weight is w, not 1 + w.
//   layer      x = x + post_attn_norm(attn(input_norm(x)))
//              x = x + post_ff_norm(mlp(pre_ff_norm(x)))
//              x = x * layer_scalar
//   attention  q_norm / k_norm per head, unweighted RMSNorm on V, RoPE on Q and K only, score scale 1.0, causal.
//              Sliding layers: 16 Q / 8 KV heads of 256, theta 1e4. A window mask applies only past 1024 tokens.
//              Global layers (5, 11, ..., 47): 16 Q / 1 KV head of 512, theta 1e6, 64 of 256 pairs rotate, and V is the
//              raw K projection, taken before k_norm and RoPE.
//   RoPE       split halves: pair i is (x[i], x[i + HD/2]).
//   MLP        down(gelu_tanh(gate(x)) * up(x))
//   states     the embedding output, the outputs of layers 0..46, and final_norm(output of layer 47): 49 in total. The
//              un-normed output of layer 47 is not one of them, and no other state passes through the final norm.
//   projection only the N real rows. Each (token, layer) vector is divided by its own RMS (eps 1e-6, over the hidden
//              axis), flattened with the layer index fastest (d * 49 + l), scaled by sqrt(out_dim / hidden), projected.
//              The 8 * (x - mean) / (max - min) norm belongs to checkpoints with ONE aggregate projection, not to LTX 2.5.
//   precision  FP32 activations over BF16 weights in the trunk. The projection is BF16: the states are cast to BF16 and
//              every step rounds to BF16. ProjectionMath::Bf16 reproduces that; Fp32 is more precise but not the reference.

#include "ltx25_loader.hpp"

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint binding
// ---------------------------------------------------------------------------------------------------------------------
struct GemmaLayerTensors {
    const StTensor* q = nullptr;
    const StTensor* k = nullptr;
    const StTensor* v = nullptr;        // null on global layers
    const StTensor* o = nullptr;
    const StTensor* gate = nullptr;
    const StTensor* up = nullptr;
    const StTensor* down = nullptr;
    const StTensor* q_norm = nullptr;
    const StTensor* k_norm = nullptr;
    const StTensor* input_norm = nullptr;
    const StTensor* post_attn_norm = nullptr;
    const StTensor* pre_ff_norm = nullptr;
    const StTensor* post_ff_norm = nullptr;
    const StTensor* layer_scalar = nullptr;
};

struct Ltx25TextBinding {
    std::string prefix;
    const StTensor* embed = nullptr;
    const StTensor* final_norm = nullptr;
    std::vector<GemmaLayerTensors> layers;
    const StTensor* video_weight = nullptr;
    const StTensor* video_bias = nullptr;
    const StTensor* audio_weight = nullptr;
    const StTensor* audio_bias = nullptr;
    std::vector<std::string> skipped;       // vision, audio and tokenizer tensors the text path never reads
    std::vector<std::string> unexpected;    // anything else; a caller loading an unknown checkpoint should look
};

// Checks the name, shape and dtype of every tensor the encoder reads. The checkpoint stores "model.layers.N....";
// "gemma3_12b.transformer." is the module path the same tensors have inside ComfyUI, accepted for exported state dicts.
inline Ltx25TextBinding bind_ltx25_text_encoder(const SingleSafetensorsFile& file, const Ltx25GemmaConfig& cfg) {
    cfg.validate();
    Ltx25TextBinding b;
    int layouts = 0;
    for (const char* prefix : {"", "gemma3_12b.transformer."})
        if (file.find(std::string(prefix) + "model.layers.0.self_attn.q_norm.weight")) {
            b.prefix = prefix;
            ++layouts;
        }
    if (layouts != 1) throw std::runtime_error(file.path() + ": expected exactly one Gemma-4 text stack");

    std::vector<const StTensor*> used;
    const auto get = [&](const std::string& name, std::vector<int64_t> shape) {
        const StTensor& t = file.require(name);
        if (t.shape != shape) {
            std::string have, want;
            for (const int64_t d : t.shape) have += " " + std::to_string(d);
            for (const int64_t d : shape) want += " " + std::to_string(d);
            throw std::runtime_error(name + ": shape is" + have + ", expected" + want);
        }
        if (t.dtype != StDtype::BF16 && t.dtype != StDtype::F32)
            throw std::runtime_error(name + ": dtype " + dtype_name(t.dtype) + " is not BF16 or F32");
        used.push_back(&t);
        return &t;
    };

    const std::string model = b.prefix + "model.";
    const int64_t d = cfg.hidden_size;
    b.embed = get(model + "embed_tokens.weight", {cfg.vocab_size, d});
    b.final_norm = get(model + "norm.weight", {d});
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = model + "layers." + std::to_string(l) + ".";
        const int64_t hd = cfg.head_dim(l), qd = cfg.q_dim(l), kvd = cfg.kv_dim(l);
        GemmaLayerTensors t;
        t.q = get(p + "self_attn.q_proj.weight", {qd, d});
        t.k = get(p + "self_attn.k_proj.weight", {kvd, d});
        if (!cfg.is_global(l)) t.v = get(p + "self_attn.v_proj.weight", {kvd, d});
        else if (file.find(p + "self_attn.v_proj.weight"))
            throw std::runtime_error(p + "self_attn.v_proj.weight: global layers must share K and V");
        t.o = get(p + "self_attn.o_proj.weight", {d, qd});
        t.q_norm = get(p + "self_attn.q_norm.weight", {hd});
        t.k_norm = get(p + "self_attn.k_norm.weight", {hd});
        t.gate = get(p + "mlp.gate_proj.weight", {cfg.ff_size, d});
        t.up = get(p + "mlp.up_proj.weight", {cfg.ff_size, d});
        t.down = get(p + "mlp.down_proj.weight", {d, cfg.ff_size});
        t.input_norm = get(p + "input_layernorm.weight", {d});
        t.post_attn_norm = get(p + "post_attention_layernorm.weight", {d});
        t.pre_ff_norm = get(p + "pre_feedforward_layernorm.weight", {d});
        t.post_ff_norm = get(p + "post_feedforward_layernorm.weight", {d});
        t.layer_scalar = get(p + "layer_scalar", {1});
        b.layers.push_back(t);
    }
    const std::string proj = "text_embedding_projection.";
    b.video_weight = get(proj + "video_aggregate_embed.weight", {cfg.video_dim, cfg.proj_in_dim()});
    b.video_bias = get(proj + "video_aggregate_embed.bias", {cfg.video_dim});
    b.audio_weight = get(proj + "audio_aggregate_embed.weight", {cfg.audio_dim, cfg.proj_in_dim()});
    b.audio_bias = get(proj + "audio_aggregate_embed.bias", {cfg.audio_dim});

    std::sort(used.begin(), used.end());
    for (const StTensor& t : file.tensors()) {
        if (std::binary_search(used.begin(), used.end(), &t)) continue;
        std::string_view n = t.name;
        if (n.starts_with(b.prefix)) n.remove_prefix(b.prefix.size());
        const bool skip = n.starts_with("vision_model.") || n.starts_with("multi_modal_projector.") ||
                          n.starts_with("audio_projector.") || n == "tokenizer_json";
        (skip ? b.skipped : b.unexpected).push_back(t.name);
    }
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// Token layout
// ---------------------------------------------------------------------------------------------------------------------
enum class TextWindow {
    FullLeftPadded,     // all seq_len rows, as the reference
    Suffix,             // only the last `rows` rows, at the positions they have in the padded sequence
};

struct TokenLayout {
    int n_real = 0;
    int seq_len = 0;                // padded length; fixes the positions
    int rows = 0;                   // rows actually computed
    int first_position = 0;         // position of row 0
    int first_real_row = 0;         // rows before this are pads
    std::vector<int32_t> tokens;    // [rows]
};

// `tokens` is BOS + text without padding. suffix_rows = 0 computes exactly the real rows.
inline TokenLayout make_token_layout(const Ltx25GemmaConfig& cfg, std::span<const int32_t> tokens, TextWindow window,
                                     int suffix_rows = 0) {
    if (tokens.empty() || tokens.size() > static_cast<size_t>(1 << 20))
        throw std::invalid_argument("LTX 2.5 text: empty or oversized prompt");
    if (tokens[0] != cfg.bos_token) throw std::invalid_argument("LTX 2.5 text: the first token must be BOS");
    for (const int32_t t : tokens) {
        if (t < 0 || t >= cfg.vocab_size) throw std::invalid_argument("LTX 2.5 text: token id out of range");
        // The reference masks out everything from an interior pad on, so such a prompt is a caller bug.
        if (t == cfg.pad_token) throw std::invalid_argument("LTX 2.5 text: pad token inside the prompt");
    }
    TokenLayout s;
    s.n_real = static_cast<int>(tokens.size());
    s.seq_len = std::max(s.n_real, cfg.min_seq_len);
    if (window == TextWindow::FullLeftPadded) {
        if (suffix_rows != 0) throw std::invalid_argument("LTX 2.5 text: suffix_rows needs the suffix window");
        s.rows = s.seq_len;
    } else {
        s.rows = suffix_rows == 0 ? s.n_real : suffix_rows;
        if (s.rows < s.n_real || s.rows > s.seq_len)
            throw std::invalid_argument("LTX 2.5 text: the suffix window must hold the prompt and fit the sequence");
    }
    s.first_position = s.seq_len - s.rows;
    s.first_real_row = s.rows - s.n_real;
    s.tokens.assign(static_cast<size_t>(s.rows), cfg.pad_token);
    std::copy(tokens.begin(), tokens.end(), s.tokens.begin() + s.first_real_row);
    return s;
}

// (cos, sin) of position * inv_freq for the rotating pairs: [rows][rope_pairs(layer)][2].
inline std::vector<float> make_rope_table(const Ltx25GemmaConfig& cfg, int layer, int first_position, int rows) {
    const int pairs = cfg.rope_pairs(layer);
    const float hd = static_cast<float>(cfg.head_dim(layer)), theta = cfg.rope_theta(layer);
    std::vector<float> table;
    table.reserve(static_cast<size_t>(rows) * static_cast<size_t>(pairs) * 2);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < pairs; ++i) {
            const float inv_freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / hd);
            const float angle = static_cast<float>(first_position + r) * inv_freq;
            table.push_back(std::cos(angle));
            table.push_back(std::sin(angle));
        }
    return table;
}

enum class ProjectionMath { Bf16, Fp32 };

inline float projection_scale(int out_dim, int hidden) {
    return static_cast<float>(std::sqrt(static_cast<double>(out_dim) / static_cast<double>(hidden)));
}

struct Ltx25TextOutput {
    TokenLayout layout;
    std::vector<float> video;       // [n_real][video_dim]
    std::vector<float> audio;       // [n_real][audio_dim]
    std::vector<float> states;      // [n_layers + 1][n_real][hidden], before normalisation; only when requested
};

// ---------------------------------------------------------------------------------------------------------------------
// Card memory. The GPU encoder sizes its allocations with these same helpers.
// ---------------------------------------------------------------------------------------------------------------------
// Weights are packed as BF16 parts, each starting on a 64-byte boundary.
inline uint64_t aligned_bf16_elems(uint64_t elems) { return detail::checked_add(elems, 31) / 32 * 32; }

// Floats per row of each scratch buffer.
struct Ltx25ScratchWidths {
    uint64_t hidden = 0;            // x, norm
    uint64_t q = 0;                 // query
    uint64_t kv = 0;                // key, value
    uint64_t wide = 0;              // gate, up; gate also holds the attention output
    uint64_t rope_swa = 0;
    uint64_t rope_global = 0;
};

inline Ltx25ScratchWidths ltx25_scratch_widths(const Ltx25GemmaConfig& cfg) {
    Ltx25ScratchWidths w;
    w.hidden = detail::to_u64(cfg.hidden_size);
    for (int l = 0; l < cfg.n_layers; ++l) {
        w.q = std::max(w.q, detail::to_u64(cfg.q_dim(l)));
        w.kv = std::max(w.kv, detail::to_u64(cfg.kv_dim(l)));
    }
    w.wide = std::max(detail::to_u64(cfg.ff_size), w.q);
    w.rope_swa = detail::to_u64(cfg.head_dim_swa);
    w.rope_global = detail::to_u64(cfg.head_dim_global);
    return w;
}

struct Ltx25TextCardBytes {
    uint64_t weights = 0;           // layers, plus final norm and both projections on the primary card
    uint64_t scratch = 0;           // resident buffers
    uint64_t encode = 0;            // what one encode allocates at max_rows
    uint64_t total() const { return detail::checked_sum(weights, scratch, encode); }
};

// Every allocation of a card that runs layers [first, end), rounded up to 64 bytes. Throws std::overflow_error on overflow.
inline Ltx25TextCardBytes ltx25_text_card_bytes(const Ltx25GemmaConfig& cfg, int first, int end, bool primary, int max_rows) {
    using namespace detail;
    cfg.validate();
    if (first < 0 || end <= first || end > cfg.n_layers || max_rows < 1)
        throw std::invalid_argument("LTX 2.5 text: invalid layer range or max_rows");
    Ltx25TextCardBytes b;
    const uint64_t D = to_u64(cfg.hidden_size), F = to_u64(cfg.ff_size), rows = to_u64(max_rows);
    const uint64_t V = to_u64(cfg.video_dim), A = to_u64(cfg.audio_dim), S = to_u64(cfg.n_states());

    const auto weight = [&](uint64_t count, uint64_t elems) {
        b.weights = checked_add(b.weights, checked_mul(count, checked_mul(2, aligned_bf16_elems(elems))));
    };
    for (int l = first; l < end; ++l) {
        weight(2, checked_mul(to_u64(cfg.q_dim(l)), D));                            // q, o
        weight(cfg.is_global(l) ? 1 : 2, checked_mul(to_u64(cfg.kv_dim(l)), D));    // k, v
        weight(3, checked_mul(F, D));                                               // gate, up, down
        weight(2, to_u64(cfg.head_dim(l)));                                         // q_norm, k_norm
        weight(4, D);                                                               // the layer norms
    }
    if (primary) {
        weight(1, D);                                                               // final norm
        weight(1, checked_mul(V, checked_mul(D, S)));
        weight(1, V);
        weight(1, checked_mul(A, checked_mul(D, S)));
        weight(1, A);
    }

    const auto floats = [&](uint64_t& total, uint64_t count, uint64_t width) {
        const uint64_t bytes = checked_add(checked_mul(checked_mul(rows, width), sizeof(float)), 63) / 64 * 64;
        total = checked_add(total, checked_mul(count, bytes));
    };
    const Ltx25ScratchWidths w = ltx25_scratch_widths(cfg);
    floats(b.scratch, 2, w.hidden);
    floats(b.scratch, 1, w.q);
    floats(b.scratch, 2, w.kv);
    floats(b.scratch, 2, w.wide);
    floats(b.scratch, 1, w.rope_swa);
    floats(b.scratch, 1, w.rope_global);
    if (primary) {
        floats(b.encode, 2, checked_mul(D, S));                                     // states, projection input
        floats(b.encode, 1, checked_add(V, A));                                     // projection output
    } else {
        floats(b.encode, 1, checked_mul(D, to_u64(end - first)));                   // this card's states
    }
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference for small configs. Plain loops; every row is computed independently of the others.
// ---------------------------------------------------------------------------------------------------------------------
struct GemmaCpuWeights {
    struct Layer {
        std::vector<float> q, k, v, o, gate, up, down, q_norm, k_norm, input_norm, post_attn_norm, pre_ff_norm, post_ff_norm;
        float scalar = 1.0f;
    };
    std::vector<float> embed, final_norm, video_weight, video_bias, audio_weight, audio_bias;
    std::vector<Layer> layers;
};

inline GemmaCpuWeights load_gemma_cpu_weights(const SingleSafetensorsFile& file, const Ltx25TextBinding& b) {
    const auto read = [&](const StTensor* t) {
        std::vector<float> v(t ? static_cast<size_t>(t->elems) : 0);
        if (t) file.read_f32(*t, 0, v);
        return v;
    };
    GemmaCpuWeights w;
    w.embed = read(b.embed);
    w.final_norm = read(b.final_norm);
    w.video_weight = read(b.video_weight);
    w.video_bias = read(b.video_bias);
    w.audio_weight = read(b.audio_weight);
    w.audio_bias = read(b.audio_bias);
    for (const GemmaLayerTensors& t : b.layers)
        w.layers.push_back({read(t.q), read(t.k), read(t.v), read(t.o), read(t.gate), read(t.up), read(t.down),
                            read(t.q_norm), read(t.k_norm), read(t.input_norm), read(t.post_attn_norm),
                            read(t.pre_ff_norm), read(t.post_ff_norm), read(t.layer_scalar)[0]});
    return w;
}

namespace cpu {

using Vec = std::vector<float>;

// y[rows][n] = x[rows][k] * w[n][k]^T
inline Vec matmul(const Vec& x, const Vec& w, size_t k) {
    const size_t rows = x.size() / k, n = w.size() / k;
    Vec y(rows * n);
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < n; ++o) {
            float s = 0.0f;
            for (size_t i = 0; i < k; ++i) s += x[r * k + i] * w[o * k + i];
            y[r * n + o] = s;
        }
    return y;
}

// RMSNorm over consecutive vectors of `dim`; w is null for the unweighted norm.
inline Vec rms_norm(const Vec& x, size_t dim, const Vec* w, float eps) {
    Vec y(x.size());
    for (size_t base = 0; base < x.size(); base += dim) {
        float s = 0.0f;
        for (size_t i = 0; i < dim; ++i) s += x[base + i] * x[base + i];
        const float inv = 1.0f / std::sqrt(s * (1.0f / static_cast<float>(dim)) + eps);
        for (size_t i = 0; i < dim; ++i) y[base + i] = x[base + i] * inv * (w ? (*w)[i] : 1.0f);
    }
    return y;
}

inline void rope(Vec& x, const Vec& table, size_t heads, size_t hd) {
    const size_t rows = x.size() / (heads * hd), pairs = table.size() / rows / 2;
    for (size_t r = 0; r < rows; ++r)
        for (size_t h = 0; h < heads; ++h)
            for (size_t i = 0; i < pairs; ++i) {
                float& a = x[(r * heads + h) * hd + i];
                float& b = x[(r * heads + h) * hd + i + hd / 2];
                const float c = table[2 * (r * pairs + i)], s = table[2 * (r * pairs + i) + 1];
                const float ra = c * a - s * b, rb = s * a + c * b;
                a = ra;
                b = rb;
            }
}

// Causal attention. Keys before first_real_row are pads; sliding_window = 0 means unlimited. Pad queries have no valid
// key and get zeros: their value is never read, by the reference either.
inline Vec attention(const Vec& q, const Vec& k, const Vec& v, size_t heads, size_t kv_heads, size_t hd,
                     size_t first_real_row, size_t sliding_window) {
    const size_t rows = q.size() / (heads * hd), group = heads / kv_heads;
    Vec out(q.size(), 0.0f);
    std::vector<float> p(rows);
    for (size_t r = first_real_row; r < rows; ++r)
        for (size_t h = 0; h < heads; ++h) {
            const size_t lo = sliding_window && r + 1 > sliding_window ? std::max(first_real_row, r + 1 - sliding_window)
                                                                       : first_real_row;
            const float* qh = &q[(r * heads + h) * hd];
            const auto kv = [&](const Vec& t, size_t j) { return &t[(j * kv_heads + h / group) * hd]; };
            float top = -std::numeric_limits<float>::infinity();
            for (size_t j = lo; j <= r; ++j) {
                p[j] = 0.0f;
                for (size_t i = 0; i < hd; ++i) p[j] += qh[i] * kv(k, j)[i];
                top = std::max(top, p[j]);
            }
            float z = 0.0f;
            for (size_t j = lo; j <= r; ++j) z += p[j] = std::exp(p[j] - top);
            for (size_t j = lo; j <= r; ++j)
                for (size_t i = 0; i < hd; ++i) out[(r * heads + h) * hd + i] += p[j] / z * kv(v, j)[i];
        }
    return out;
}

inline float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

// states is [n_states][n][hidden]; returns [n][out_dim].
inline Vec project_states(const Vec& states, size_t n_states, size_t hidden, const Vec& weight, const Vec& bias, float eps,
                          ProjectionMath math) {
    const size_t n = states.size() / (n_states * hidden), out_dim = bias.size(), in_dim = n_states * hidden;
    const bool bf16 = math == ProjectionMath::Bf16;
    const auto rnd = [&](float v) { return bf16 ? round_bf16(v) : v; };
    const float scale = projection_scale(static_cast<int>(out_dim), static_cast<int>(hidden));
    Vec x(n * in_dim), y;
    for (size_t l = 0; l < n_states; ++l)
        for (size_t r = 0; r < n; ++r) {
            const float* h = &states[(l * n + r) * hidden];
            float s = 0.0f;
            for (size_t d = 0; d < hidden; ++d) s += rnd(rnd(h[d]) * rnd(h[d]));
            const float inv = rnd(1.0f / std::sqrt(rnd(rnd(s * (1.0f / static_cast<float>(hidden))) + eps)));
            for (size_t d = 0; d < hidden; ++d) x[r * in_dim + d * n_states + l] = rnd(rnd(rnd(h[d]) * inv) * scale);
        }
    y = matmul(x, weight, in_dim);
    for (size_t i = 0; i < y.size(); ++i) y[i] = rnd(y[i] + bias[i % out_dim]);
    return y;
}

} // namespace cpu

// The reference indexes the weights by the config's dimensions, and callers can fill GemmaCpuWeights themselves.
inline void check_gemma_cpu_weights(const Ltx25GemmaConfig& cfg, const GemmaCpuWeights& w) {
    using detail::to_u64;
    const auto need = [](const cpu::Vec& v, uint64_t rows, uint64_t cols, const std::string& what) {
        const uint64_t want = detail::checked_mul(rows, cols);
        if (v.size() != want)
            throw std::invalid_argument("LTX 2.5 CPU reference: " + what + " has " + std::to_string(v.size()) +
                                        " elements, the config needs " + std::to_string(want));
    };
    const uint64_t D = to_u64(cfg.hidden_size), F = to_u64(cfg.ff_size), P = to_u64(cfg.proj_in_dim());
    const uint64_t V = to_u64(cfg.video_dim), A = to_u64(cfg.audio_dim);
    if (w.layers.size() != to_u64(cfg.n_layers))
        throw std::invalid_argument("LTX 2.5 CPU reference: " + std::to_string(w.layers.size()) +
                                    " weight layers, the config needs " + std::to_string(cfg.n_layers));
    need(w.embed, to_u64(cfg.vocab_size), D, "embed");
    need(w.final_norm, 1, D, "final_norm");
    need(w.video_weight, V, P, "video_weight");
    need(w.video_bias, 1, V, "video_bias");
    need(w.audio_weight, A, P, "audio_weight");
    need(w.audio_bias, 1, A, "audio_bias");
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& L = w.layers[static_cast<size_t>(l)];
        const std::string p = "layer " + std::to_string(l) + " ";
        const uint64_t qd = to_u64(cfg.q_dim(l)), kvd = to_u64(cfg.kv_dim(l)), hd = to_u64(cfg.head_dim(l));
        need(L.q, qd, D, p + "q");
        need(L.k, kvd, D, p + "k");
        need(L.v, cfg.is_global(l) ? 0 : kvd, D, p + "v");
        need(L.o, D, qd, p + "o");
        need(L.gate, F, D, p + "gate");
        need(L.up, F, D, p + "up");
        need(L.down, D, F, p + "down");
        need(L.q_norm, 1, hd, p + "q_norm");
        need(L.k_norm, 1, hd, p + "k_norm");
        need(L.input_norm, 1, D, p + "input_norm");
        need(L.post_attn_norm, 1, D, p + "post_attn_norm");
        need(L.pre_ff_norm, 1, D, p + "pre_ff_norm");
        need(L.post_ff_norm, 1, D, p + "post_ff_norm");
    }
}

inline Ltx25TextOutput run_gemma4_ltx_cpu_ref(const Ltx25GemmaConfig& cfg, const GemmaCpuWeights& w,
                                              std::span<const int32_t> tokens, TextWindow window, int suffix_rows = 0,
                                              ProjectionMath math = ProjectionMath::Bf16) {
    cfg.validate();
    check_gemma_cpu_weights(cfg, w);
    Ltx25TextOutput out;
    out.layout = make_token_layout(cfg, tokens, window, suffix_rows);
    const TokenLayout& s = out.layout;
    const size_t D = static_cast<size_t>(cfg.hidden_size), first_real = static_cast<size_t>(s.first_real_row);

    cpu::Vec x;
    for (const int32_t t : s.tokens)
        for (size_t d = 0; d < D; ++d) x.push_back(w.embed[static_cast<size_t>(t) * D + d] * cfg.embed_scale());
    const auto keep = [&](const cpu::Vec& v) {
        out.states.insert(out.states.end(), v.begin() + static_cast<std::ptrdiff_t>(first_real * D), v.end());
    };
    const auto add = [&](const cpu::Vec& v) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += v[i];
    };

    for (int l = 0; l < cfg.n_layers; ++l) {
        keep(x);
        const auto& L = w.layers[static_cast<size_t>(l)];
        const size_t H = static_cast<size_t>(cfg.n_heads), KH = static_cast<size_t>(cfg.kv_heads(l));
        const size_t HD = static_cast<size_t>(cfg.head_dim(l));
        const cpu::Vec table = make_rope_table(cfg, l, s.first_position, s.rows);

        cpu::Vec h = cpu::rms_norm(x, D, &L.input_norm, cfg.rms_eps);
        cpu::Vec q = cpu::rms_norm(cpu::matmul(h, L.q, D), HD, &L.q_norm, cfg.rms_eps);
        const cpu::Vec raw_k = cpu::matmul(h, L.k, D);
        cpu::Vec k = cpu::rms_norm(raw_k, HD, &L.k_norm, cfg.rms_eps);
        const cpu::Vec v = cpu::rms_norm(cfg.is_global(l) ? raw_k : cpu::matmul(h, L.v, D), HD, nullptr, cfg.rms_eps);
        cpu::rope(q, table, H, HD);
        cpu::rope(k, table, KH, HD);
        const size_t window_len = cfg.is_global(l) ? 0 : static_cast<size_t>(cfg.sliding_window);
        h = cpu::matmul(cpu::attention(q, k, v, H, KH, HD, first_real, window_len), L.o, H * HD);
        add(cpu::rms_norm(h, D, &L.post_attn_norm, cfg.rms_eps));

        h = cpu::rms_norm(x, D, &L.pre_ff_norm, cfg.rms_eps);
        cpu::Vec act = cpu::matmul(h, L.gate, D);
        const cpu::Vec up = cpu::matmul(h, L.up, D);
        for (size_t i = 0; i < act.size(); ++i) act[i] = cpu::gelu_tanh(act[i]) * up[i];
        h = cpu::matmul(act, L.down, static_cast<size_t>(cfg.ff_size));
        add(cpu::rms_norm(h, D, &L.post_ff_norm, cfg.rms_eps));
        for (float& e : x) e *= L.scalar;
    }
    keep(cpu::rms_norm(x, D, &w.final_norm, cfg.rms_eps));

    const size_t S = static_cast<size_t>(cfg.n_states());
    out.video = cpu::project_states(out.states, S, D, w.video_weight, w.video_bias, cfg.proj_eps, math);
    out.audio = cpu::project_states(out.states, S, D, w.audio_weight, w.audio_bias, cfg.proj_eps, math);
    return out;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels: SIMD16 SPMD, 128 GRF. No sub-group shuffles or broadcasts, only reductions and SLM.
//
// Every output row depends only on its own input row (and, in attention, on the keys it may see), with a summation order
// that does not depend on the row count or the row's index. So a suffix window should give the full padded sequence's
// bits for the real rows, which the reference's row-count-dependent GEMM does not.
// ---------------------------------------------------------------------------------------------------------------------
namespace gpu {

namespace syclex = sycl::ext::oneapi::experimental;
inline constexpr int kSg = 16;

inline auto kernel_properties() {
    return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<kSg>};
}

enum class MatmulInput {
    Plain,
    Scaled,         // x * scale
    ScaledBf16,     // round_bf16(x * scale), and the biased sum is rounded to BF16
};

// y[M][N] = x[M][K] * w[N][K]^T + bias, BF16 weights and FP32 activations. One sub-group computes MT rows by NT outputs;
// lane i sums k = i, i + 16, ... and the lanes are reduced at the end.
template <MatmulInput In>
struct MatmulKernel {
    static constexpr int MT = 8, NT = 4, kSubGroups = 8;
    const float* x;
    const uint16_t* w;
    const uint16_t* bias;
    float* y;
    int M, N, K;
    float scale;

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    float input(float v) const {
        if constexpr (In == MatmulInput::Plain) return v;
        else if constexpr (In == MatmulInput::Scaled) return v * scale;
        else return round_bf16(v * scale);
    }

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m0 = static_cast<int>(it.get_group(0)) * MT;
        const int n0 = (static_cast<int>(it.get_group(1)) * kSubGroups + static_cast<int>(sg.get_group_linear_id())) * NT;
        if (n0 >= N) return;
        // Tiles past the last row or output repeat the last one and drop the result, so the loops stay constant.
        float acc[MT][NT] = {};
        for (int k = lane; k < K; k += kSg) {
            float xv[MT], wv[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i) xv[i] = input(x[static_cast<size_t>(sycl::min(m0 + i, M - 1)) * K + k]);
#pragma unroll
            for (int j = 0; j < NT; ++j) wv[j] = bf16_to_f32(w[static_cast<size_t>(sycl::min(n0 + j, N - 1)) * K + k]);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) acc[i][j] = sycl::fma(xv[i], wv[j], acc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                float v = sycl::reduce_over_group(sg, acc[i][j], sycl::plus<float>());
                if (lane != 0 || m0 + i >= M || n0 + j >= N) continue;
                if (bias) v += bf16_to_f32(bias[n0 + j]);
                if constexpr (In == MatmulInput::ScaledBf16) v = round_bf16(v);
                y[static_cast<size_t>(m0 + i) * N + (n0 + j)] = v;
            }
    }
};

// out = rmsnorm(in) * w, or with Residual: out = (out + rmsnorm(in) * w) * scale. w may be null; in may equal out when
// not Residual. One work-group per vector.
template <bool Residual>
struct RmsNormKernel {
    static constexpr int kWg = 128;
    const float* in;
    const uint16_t* w;
    float* out;
    int dim;
    float eps, scale;

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    void operator()(sycl::nd_item<1> it) const {
        const int lane = static_cast<int>(it.get_local_linear_id());
        const size_t base = it.get_group(0) * static_cast<size_t>(dim);
        float s = 0.0f;
        for (int i = lane; i < dim; i += kWg) s = sycl::fma(in[base + i], in[base + i], s);
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s * (1.0f / static_cast<float>(dim)) + eps);
        for (int i = lane; i < dim; i += kWg) {
            const float v = in[base + i] * inv * (w ? bf16_to_f32(w[i]) : 1.0f);
            if constexpr (Residual) out[base + i] = (out[base + i] + v) * scale;
            else out[base + i] = v;
        }
    }
};

struct RopeKernel {
    float* x;               // [rows][heads][hd]
    const float* table;     // [rows][pairs][2]
    int heads, hd, pairs;

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    void operator()(sycl::item<2> it) const {
        const size_t vec = it.get_id(0), i = it.get_id(1);
        const float* cs = table + 2 * (vec / heads * pairs + i);
        float* a = x + vec * hd + i;
        float* b = a + hd / 2;
        const float av = *a, bv = *b;
        *a = cs[0] * av - cs[1] * bv;
        *b = cs[1] * av + cs[0] * bv;
    }
};

// Causal softmax attention at scale 1, one sub-group per (row, head). Scores go through SLM.
template <int HD>
struct AttentionKernel {
    static_assert(HD % kSg == 0);
    static constexpr int kParts = HD / kSg;
    const float* q;         // [rows][heads][HD]
    const float* k;         // [rows][kv_heads][HD]
    const float* v;
    float* out;             // [rows][heads * HD]
    int heads, kv_heads, first_real_row, sliding_window;
    sycl::local_accessor<float, 1> scores;      // [rows]

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(it.get_group(0)), head = static_cast<int>(it.get_group(1));
        const size_t at = (static_cast<size_t>(row) * heads + head) * HD + lane;
        if (row < first_real_row) {
#pragma unroll
            for (int c = 0; c < kParts; ++c) out[at + c * kSg] = 0.0f;
            return;
        }
        const int lo = sliding_window > 0 ? sycl::max(first_real_row, row - sliding_window + 1) : first_real_row;
        const int n = row - lo + 1;
        const size_t stride = static_cast<size_t>(kv_heads) * HD;
        const size_t kv0 = lo * stride + static_cast<size_t>(head / (heads / kv_heads)) * HD + lane;

        float qv[kParts];
#pragma unroll
        for (int c = 0; c < kParts; ++c) qv[c] = q[at + c * kSg];
        float top = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n; ++j) {
            const float* kp = k + kv0 + j * stride;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < kParts; ++c) s = sycl::fma(qv[c], kp[c * kSg], s);
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            top = sycl::max(top, s);
            if (lane == 0) scores[j] = s;
        }
        sycl::group_barrier(it.get_group());

        float z = 0.0f;
        for (int j = lane; j < n; j += kSg) z += sycl::exp(scores[j] - top);
        z = sycl::reduce_over_group(sg, z, sycl::plus<float>());

        float acc[kParts] = {};
        for (int j = 0; j < n; ++j) {
            const float p = sycl::exp(scores[j] - top) / z;
            const float* vp = v + kv0 + j * stride;
#pragma unroll
            for (int c = 0; c < kParts; ++c) acc[c] = sycl::fma(p, vp[c * kSg], acc[c]);
        }
#pragma unroll
        for (int c = 0; c < kParts; ++c) out[at + c * kSg] = acc[c];
    }
};

struct GegluKernel {
    float* gate;            // in: gate, out: gelu_tanh(gate) * up
    const float* up;

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    void operator()(sycl::item<1> it) const {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const size_t i = it.get_linear_id();
        const float x = gate[i];
        gate[i] = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x))) * up[i];
    }
};

// states[S][N][D] -> concat[N][D * S]: per-(token, layer) RMS normalisation, layer index fastest. One work-group per
// (state, token).
template <bool Bf16>
struct StateNormConcatKernel {
    static constexpr int kWg = 128;
    const float* states;
    float* concat;
    int S, N, D;
    float eps;

    auto get(syclex::properties_tag) const { return kernel_properties(); }

    static float rnd(float v) {
        if constexpr (Bf16) return round_bf16(v);
        else return v;
    }

    void operator()(sycl::nd_item<1> it) const {
        const int lane = static_cast<int>(it.get_local_linear_id());
        const size_t g = it.get_group(0), l = g / N, n = g % N;
        const float* h = states + g * D;
        float* row = concat + n * (static_cast<size_t>(D) * S) + l;
        float s = 0.0f;
        for (int d = lane; d < D; d += kWg) {
            const float v = rnd(h[d]);
            s += rnd(v * v);
        }
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float inv = rnd(sycl::rsqrt(rnd(rnd(s * (1.0f / static_cast<float>(D))) + eps)));
        for (int d = lane; d < D; d += kWg) row[static_cast<size_t>(d) * S] = rnd(rnd(h[d]) * inv);
    }
};

template <MatmulInput In>
void launch_matmul(sycl::queue& q, const float* x, const uint16_t* w, const uint16_t* bias, float* y, int M, int N, int K,
                   float scale = 1.0f) {
    using Kernel = MatmulKernel<In>;
    constexpr int wg_outputs = Kernel::kSubGroups * Kernel::NT;
    if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("ltx25 matmul: M, N and K must be positive");
    if (K % kSg != 0) throw std::invalid_argument("ltx25 matmul: K must be a multiple of 16");
    // The kernel's int indices run up to one work-group past each dimension.
    if (std::max({M, N, K}) > std::numeric_limits<int>::max() - wg_outputs)
        throw std::invalid_argument("ltx25 matmul: dimension is too large");
    const size_t gm = (static_cast<size_t>(M) + Kernel::MT - 1) / Kernel::MT;
    const size_t gn = (static_cast<size_t>(N) + wg_outputs - 1) / wg_outputs;
    const size_t wg = Kernel::kSubGroups * kSg;
    q.parallel_for(sycl::nd_range<2>({gm, gn * wg}, {1, wg}), Kernel{x, w, bias, y, M, N, K, scale});
}

template <bool Residual>
void launch_rms_norm(sycl::queue& q, const float* in, const uint16_t* w, float* out, size_t vectors, int dim, float eps,
                     float scale = 1.0f) {
    constexpr size_t wg = RmsNormKernel<Residual>::kWg;
    q.parallel_for(sycl::nd_range<1>(vectors * wg, wg), RmsNormKernel<Residual>{in, w, out, dim, eps, scale});
}

inline void launch_rope(sycl::queue& q, float* x, const float* table, int rows, int heads, int hd, int pairs) {
    q.parallel_for(sycl::range<2>(static_cast<size_t>(rows) * heads, static_cast<size_t>(pairs)),
                   RopeKernel{x, table, heads, hd, pairs});
}

template <int HD>
void launch_attention(sycl::queue& q, const float* qp, const float* k, const float* v, float* out, int rows, int heads,
                      int kv_heads, int first_real_row, int sliding_window) {
    q.submit([&](sycl::handler& h) {
        const sycl::local_accessor<float, 1> scores(static_cast<size_t>(rows), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(heads) * kSg}, {1, kSg}),
                       AttentionKernel<HD>{qp, k, v, out, heads, kv_heads, first_real_row, sliding_window, scores});
    });
}

inline void launch_geglu(sycl::queue& q, float* gate, const float* up, size_t n) {
    q.parallel_for(sycl::range<1>(n), GegluKernel{gate, up});
}

inline void launch_state_norm_concat(sycl::queue& q, const float* states, float* concat, int S, int N, int D, float eps,
                                     ProjectionMath math) {
    const auto run = [&]<bool Bf16>() {
        constexpr size_t wg = StateNormConcatKernel<Bf16>::kWg;
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(S) * N * wg, wg),
                       StateNormConcatKernel<Bf16>{states, concat, S, N, D, eps});
    };
    if (math == ProjectionMath::Bf16) run.template operator()<true>();
    else run.template operator()<false>();
}

} // namespace gpu

// ---------------------------------------------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25TextEncoderOptions {
    int split = 48;                         // layers [split, n_layers) run on the second queue's card
    int max_rows = 1024;                    // sizes the scratch buffers; caps the rows one encode may compute
    bool allow_f32_rounding = false;        // round F32 weights BF16 cannot hold instead of refusing them
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
};

struct Ltx25EncodeRequest {
    std::span<const int32_t> tokens;        // BOS + text, no padding
    TextWindow window = TextWindow::Suffix;
    int suffix_rows = 0;
    ProjectionMath math = ProjectionMath::Bf16;
    bool return_states = false;
};

// One or two cards. The first owns the final norm and both projections; the second only its layers, whose states and
// output go back through host memory. The embedding table stays in the file: a prompt reads a few rows of its 2 GB.
// Not thread-safe.
class Ltx25TextEncoder {
public:
    Ltx25TextEncoder(std::shared_ptr<const SingleSafetensorsFile> file, const std::vector<sycl::queue>& queues,
                     const Ltx25TextEncoderOptions& options = {}, const Ltx25GemmaConfig& config = {})
        : file_(std::move(file)), cfg_(config), opt_(options) {
        if (!file_) throw std::invalid_argument("Ltx25TextEncoder: no file");
        bind_ = bind_ltx25_text_encoder(*file_, cfg_);
        check_config();
        const bool two = opt_.split < cfg_.n_layers;
        if (opt_.split < 1 || opt_.split > cfg_.n_layers || queues.size() != (two ? 2u : 1u))
            throw std::invalid_argument("Ltx25TextEncoder: needs one queue, or two with 0 < split < layers");
        for (const sycl::queue& q : queues)
            if (!q.is_in_order()) throw std::invalid_argument("Ltx25TextEncoder: queues must be in-order");
        // Each card is checked against its own free memory, so a shared one would be counted twice. A context that spans
        // cards costs host RAM.
        if (two && (queues[0].get_device() == queues[1].get_device() || queues[0].get_context() == queues[1].get_context()))
            throw std::invalid_argument("Ltx25TextEncoder: a split needs two different cards, each with its own context");

        post_free_.armed = true;
        cards_.push_back(std::make_unique<Card>(queues[0], 0, opt_.split));
        if (two) cards_.push_back(std::make_unique<Card>(queues[1], opt_.split, cfg_.n_layers));
        for (auto& c : cards_) load(*c, c == cards_.front());
    }

    Ltx25TextEncoder(const Ltx25TextEncoder&) = delete;
    Ltx25TextEncoder& operator=(const Ltx25TextEncoder&) = delete;

    const Ltx25GemmaConfig& config() const { return cfg_; }
    const Ltx25TextBinding& binding() const { return bind_; }

    Ltx25TextOutput encode(const Ltx25EncodeRequest& req) {
        Ltx25TextOutput out;
        out.layout = make_token_layout(cfg_, req.tokens, req.window, req.suffix_rows);
        const TokenLayout& s = out.layout;
        if (s.rows > opt_.max_rows)
            throw std::invalid_argument("Ltx25TextEncoder: " + std::to_string(s.rows) + " rows exceed max_rows " +
                                        std::to_string(opt_.max_rows));
        const size_t D = static_cast<size_t>(cfg_.hidden_size), N = static_cast<size_t>(s.n_real);
        const size_t S = static_cast<size_t>(cfg_.n_states()), xn = static_cast<size_t>(s.rows) * D, sn = N * D;
        Card& a = *cards_.front();
        DevAlloc<float> states(a.q, S * sn);
        const std::vector<float> host = embed(s);
        ScopedHostStage<float> in_stage(xn, {&a.q});
        std::memcpy(in_stage.data(), host.data(), xn * sizeof(float));
        const QueueDrain drain(a.q);        // after states and in_stage: drains before either is freed

        a.q.memcpy(a.x.get(), in_stage.data(), xn * sizeof(float));
        a.q.wait_and_throw();
        run_layers(a, s, states.get());
        if (cards_.size() == 2) {
            Card& b = *cards_.back();
            const size_t first = static_cast<size_t>(b.first);
            DevAlloc<float> tail(b.q, (S - 1 - first) * sn);
            const QueueDrain tail_drain(b.q);
            hop(a, a.x.get(), b, b.x.get(), xn);
            run_layers(b, s, tail.get());
            hop(b, tail.get(), a, states.get() + first * sn, tail.size());
            hop(b, b.x.get(), a, a.x.get(), xn);
        }
        const float* last = a.x.get() + static_cast<size_t>(s.first_real_row) * D;
        gpu::launch_rms_norm<false>(a.q, last, a.final_norm, states.get() + (S - 1) * sn, N, cfg_.hidden_size, cfg_.rms_eps);

        project(a, states.get(), s.n_real, req.math, out);
        if (req.return_states) {
            out.states.resize(S * sn);
            ScopedHostStage<float> out_stage(out.states.size(), {&a.q});
            a.q.memcpy(out_stage.data(), states.get(), out.states.size() * sizeof(float));
            a.q.wait_and_throw();
            std::memcpy(out.states.data(), out_stage.data(), out.states.size() * sizeof(float));
        }
        return out;
    }

private:
    struct Layer {
        DevAlloc<uint16_t> weights;     // one allocation, 64-byte aligned parts
        const uint16_t *q, *k, *v, *o, *gate, *up, *down;
        const uint16_t *q_norm, *k_norm, *input_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm;
        float scalar;
    };

    struct Card {
        Card(const sycl::queue& queue, int first_layer, int end_layer)
            : q(queue), first(first_layer), end(end_layer), drain(queue) {}
        sycl::queue q;
        int first, end;
        std::vector<Layer> layers;
        DevAlloc<uint16_t> head;        // first card only
        const uint16_t* final_norm = nullptr;
        const uint16_t *video_weight = nullptr, *video_bias = nullptr, *audio_weight = nullptr, *audio_bias = nullptr;
        DevAlloc<float> x, norm, query, key, value, gate, up, rope_swa, rope_global;
        QueueDrain drain;               // last member: destroyed first
    };

    void check_config() const {
        // The attention kernel exists for the two head sizes of Gemma-4 12B.
        if (cfg_.head_dim_swa != 256 || cfg_.head_dim_global != 512)
            throw std::invalid_argument("Ltx25TextEncoder: the GPU path supports head dims 256 (sliding) and 512 (global)");
        if (cfg_.hidden_size % gpu::kSg != 0 || cfg_.ff_size % gpu::kSg != 0)
            throw std::invalid_argument("Ltx25TextEncoder: hidden and FF sizes must be multiples of 16");
        // One FP32 score per row in SLM.
        if (opt_.max_rows < 1 || opt_.max_rows > 8192)
            throw std::invalid_argument("Ltx25TextEncoder: max_rows must be in [1, 8192]");
    }

    // Uploads the tensors into one allocation and writes each part's address to its slot.
    DevAlloc<uint16_t> upload(sycl::queue& q, const std::vector<std::pair<const StTensor*, const uint16_t**>>& parts) {
        uint64_t total = 0;
        for (const auto& [t, slot] : parts) total = detail::checked_add(total, aligned_bf16_elems(t->elems));
        DevAlloc<uint16_t> mem(q, total);
        size_t at = 0;
        for (const auto& [t, slot] : parts) {
            upload_bf16(q, *file_, *t, mem.get() + at, opt_.allow_f32_rounding);
            *slot = mem.get() + at;
            at += static_cast<size_t>(aligned_bf16_elems(t->elems));
        }
        return mem;
    }

    void load(Card& c, bool primary) {
        require_free_vram(c.q, ltx25_text_card_bytes(cfg_, c.first, c.end, primary, opt_.max_rows).total(),
                          opt_.vram_reserve_bytes);

        for (int l = c.first; l < c.end; ++l) {
            const GemmaLayerTensors& t = bind_.layers[static_cast<size_t>(l)];
            Layer d{};
            std::vector<std::pair<const StTensor*, const uint16_t**>> parts = {
                {t.q, &d.q}, {t.k, &d.k}, {t.o, &d.o}, {t.gate, &d.gate}, {t.up, &d.up}, {t.down, &d.down},
                {t.q_norm, &d.q_norm}, {t.k_norm, &d.k_norm}, {t.input_norm, &d.input_norm},
                {t.post_attn_norm, &d.post_attn_norm}, {t.pre_ff_norm, &d.pre_ff_norm}, {t.post_ff_norm, &d.post_ff_norm}};
            if (t.v) parts.push_back({t.v, &d.v});
            d.weights = upload(c.q, parts);
            file_->read_f32(*t.layer_scalar, 0, {&d.scalar, 1});
            c.layers.push_back(std::move(d));
        }
        if (primary)
            c.head = upload(c.q, {{bind_.final_norm, &c.final_norm}, {bind_.video_weight, &c.video_weight},
                                  {bind_.video_bias, &c.video_bias}, {bind_.audio_weight, &c.audio_weight},
                                  {bind_.audio_bias, &c.audio_bias}});

        const size_t rows = static_cast<size_t>(opt_.max_rows);
        const Ltx25ScratchWidths w = ltx25_scratch_widths(cfg_);
        c.x = {c.q, rows * w.hidden};
        c.norm = {c.q, rows * w.hidden};
        c.query = {c.q, rows * w.q};
        c.key = {c.q, rows * w.kv};
        c.value = {c.q, rows * w.kv};
        c.gate = {c.q, rows * w.wide};
        c.up = {c.q, rows * w.wide};
        c.rope_swa = {c.q, rows * w.rope_swa};
        c.rope_global = {c.q, rows * w.rope_global};
    }

    std::vector<float> embed(const TokenLayout& s) const {
        const size_t D = static_cast<size_t>(cfg_.hidden_size);
        const float scale = cfg_.embed_scale();
        std::vector<float> x(s.tokens.size() * D);
        for (size_t r = 0; r < s.tokens.size(); ++r) {
            const std::span<float> row(x.data() + r * D, D);
            file_->read_f32(*bind_.embed, static_cast<uint64_t>(s.tokens[r]) * D, row);
            for (float& v : row) v *= scale;
        }
        return x;
    }

    // Copies floats between cards through a bounded host buffer (leaked on drain failure to prevent DMA UAF).
    static void hop(Card& from, const float* src, Card& to, float* dst, size_t n) {
        ScopedHostStage<float> staging(std::min(n, kLtx25UploadChunk / sizeof(float)), {&from.q, &to.q});
        for_each_chunk(n * sizeof(float), kLtx25UploadChunk, [&](uint64_t off, size_t bytes) {
            const size_t at = static_cast<size_t>(off) / sizeof(float);
            from.q.memcpy(staging.data(), src + at, bytes);
            from.q.wait_and_throw();
            to.q.memcpy(dst + at, staging.data(), bytes);
            to.q.wait_and_throw();
        });
    }

    // Runs the card's layers on c.x; writes the real rows of each layer's input to states[layer - c.first].
    void run_layers(Card& c, const TokenLayout& s, float* states) {
        const int M = s.rows, D = cfg_.hidden_size, H = cfg_.n_heads;
        const size_t rows = static_cast<size_t>(M);
        const size_t sn = static_cast<size_t>(s.n_real) * static_cast<size_t>(D);
        const float eps = cfg_.rms_eps;
        struct RopeTablesGuard {
            sycl::queue q;
            std::unique_ptr<std::array<std::vector<float>, 2>> tables =
                std::make_unique<std::array<std::vector<float>, 2>>();
            explicit RopeTablesGuard(const sycl::queue& q_in) : q(q_in) {}
            ~RopeTablesGuard() noexcept {
                if (!QueueDrain::drain(q)) (void)tables.release();
            }
        } tables_guard(c.q);
        std::array<std::vector<float>, 2>& tables = *tables_guard.tables;       // sliding, global; alive until drain succeeds
        float* const device_tables[2] = {c.rope_swa.get(), c.rope_global.get()};

        for (int l = c.first; l < c.end; ++l) {
            const Layer& w = c.layers[static_cast<size_t>(l - c.first)];
            const bool global = cfg_.is_global(l);
            const int hd = cfg_.head_dim(l), kvh = cfg_.kv_heads(l), qd = cfg_.q_dim(l), kvd = cfg_.kv_dim(l);
            const int pairs = cfg_.rope_pairs(l);
            float* const table = device_tables[global];
            if (tables[global].empty()) {
                tables[global] = make_rope_table(cfg_, l, s.first_position, M);
                c.q.memcpy(table, tables[global].data(), tables[global].size() * sizeof(float));
            }
            c.q.memcpy(states + static_cast<size_t>(l - c.first) * sn, c.x.get() + static_cast<size_t>(s.first_real_row) * D,
                       sn * sizeof(float));

            constexpr auto Plain = gpu::MatmulInput::Plain;
            gpu::launch_rms_norm<false>(c.q, c.x.get(), w.input_norm, c.norm.get(), rows, D, eps);
            gpu::launch_matmul<Plain>(c.q, c.norm.get(), w.q, nullptr, c.query.get(), M, qd, D);
            gpu::launch_matmul<Plain>(c.q, c.norm.get(), w.k, nullptr, c.key.get(), M, kvd, D);
            // V first: on global layers it is the raw K projection, which k_norm then overwrites.
            if (!global) gpu::launch_matmul<Plain>(c.q, c.norm.get(), w.v, nullptr, c.value.get(), M, kvd, D);
            gpu::launch_rms_norm<false>(c.q, global ? c.key.get() : c.value.get(), nullptr, c.value.get(), rows * kvh, hd, eps);
            gpu::launch_rms_norm<false>(c.q, c.query.get(), w.q_norm, c.query.get(), rows * H, hd, eps);
            gpu::launch_rms_norm<false>(c.q, c.key.get(), w.k_norm, c.key.get(), rows * kvh, hd, eps);
            gpu::launch_rope(c.q, c.query.get(), table, M, H, hd, pairs);
            gpu::launch_rope(c.q, c.key.get(), table, M, kvh, hd, pairs);
            const auto attention = global ? &gpu::launch_attention<512> : &gpu::launch_attention<256>;
            attention(c.q, c.query.get(), c.key.get(), c.value.get(), c.gate.get(), M, H, kvh, s.first_real_row,
                      global ? 0 : cfg_.sliding_window);
            gpu::launch_matmul<Plain>(c.q, c.gate.get(), w.o, nullptr, c.norm.get(), M, D, qd);
            gpu::launch_rms_norm<true>(c.q, c.norm.get(), w.post_attn_norm, c.x.get(), rows, D, eps);

            gpu::launch_rms_norm<false>(c.q, c.x.get(), w.pre_ff_norm, c.norm.get(), rows, D, eps);
            gpu::launch_matmul<Plain>(c.q, c.norm.get(), w.gate, nullptr, c.gate.get(), M, cfg_.ff_size, D);
            gpu::launch_matmul<Plain>(c.q, c.norm.get(), w.up, nullptr, c.up.get(), M, cfg_.ff_size, D);
            gpu::launch_geglu(c.q, c.gate.get(), c.up.get(), rows * static_cast<size_t>(cfg_.ff_size));
            gpu::launch_matmul<Plain>(c.q, c.gate.get(), w.down, nullptr, c.norm.get(), M, D, cfg_.ff_size);
            gpu::launch_rms_norm<true>(c.q, c.norm.get(), w.post_ff_norm, c.x.get(), rows, D, eps, w.scalar);
        }
        c.q.wait_and_throw();
    }

    void project(Card& c, const float* states, int n, ProjectionMath math, Ltx25TextOutput& out) {
        const int in_dim = cfg_.proj_in_dim();
        const size_t rows = static_cast<size_t>(n), vn = rows * static_cast<size_t>(cfg_.video_dim),
                     an = rows * static_cast<size_t>(cfg_.audio_dim);
        out.video.resize(vn);
        out.audio.resize(an);
        DevAlloc<float> concat(c.q, rows * static_cast<size_t>(in_dim)), y(c.q, vn + an);
        const QueueDrain drain(c.q);
        gpu::launch_state_norm_concat(c.q, states, concat.get(), cfg_.n_states(), n, cfg_.hidden_size, cfg_.proj_eps, math);
        const auto matmul = math == ProjectionMath::Bf16 ? &gpu::launch_matmul<gpu::MatmulInput::ScaledBf16>
                                                         : &gpu::launch_matmul<gpu::MatmulInput::Scaled>;
        matmul(c.q, concat.get(), c.video_weight, c.video_bias, y.get(), n, cfg_.video_dim, in_dim,
               projection_scale(cfg_.video_dim, cfg_.hidden_size));
        matmul(c.q, concat.get(), c.audio_weight, c.audio_bias, y.get() + vn, n, cfg_.audio_dim, in_dim,
               projection_scale(cfg_.audio_dim, cfg_.hidden_size));
        ScopedHostStage<float> out_stage(vn + an, {&c.q});
        c.q.memcpy(out_stage.data(), y.get(), vn * sizeof(float));
        c.q.memcpy(out_stage.data() + vn, y.get() + vn, an * sizeof(float));
        c.q.wait_and_throw();
        std::memcpy(out.video.data(), out_stage.data(), vn * sizeof(float));
        std::memcpy(out.audio.data(), out_stage.data() + vn, an * sizeof(float));
    }

    std::shared_ptr<const SingleSafetensorsFile> file_;
    Ltx25GemmaConfig cfg_;
    Ltx25TextEncoderOptions opt_;
    Ltx25TextBinding bind_;
    PostFreeDrain post_free_;       // before cards_: runs after their memory is freed, also when the constructor throws
    std::vector<std::unique_ptr<Card>> cards_;
};

// Defined in ltx25_tu.cpp.
std::unique_ptr<Ltx25TextEncoder> make_ltx25_text_encoder(const std::string& path, const std::vector<sycl::queue>& queues,
                                                          const Ltx25TextEncoderOptions& options);

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
