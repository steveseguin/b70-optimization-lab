#pragma once
// models/ltx25_model.hpp — the whole LTX 2.5 audio-video transformer: the 4,349-tensor checkpoint schema, everything around
// the 48 blocks of ltx25_dit.hpp, the distilled 8+3 sampler loop, a CPU reference and a pipeline over 1 to 6 cards.
//
// Verified against ComfyUI at the revision named in ltx25_types.hpp (comfy/ldm/lightricks/{av_model,model,
// embeddings_connector,symmetric_patchifier}.py, comfy/{model_base,model_sampling}.py, comfy/k_diffusion/sampling.py) and
// the header of ltx-2.5-22b-distilled-transformer-bf16.safetensors. Outside the blocks the file has 317 tensors: 258 of the
// two connectors, 48 of the eight timestep embedders and 11 others.
//   connector  Text tokens are padded at the END with the learned registers: position i >= T holds register i % 128, up to
//              max(1024, T) rounded up to 128. No attention mask, so the text attends to the registers. Then 8 blocks of
//              x += attn(rms(x)); x += ff(rms(x)), and a final rms(x). These norms have no weight and eps 1e-6; the q and k
//              norms are weighted, over all heads, with eps 1e-5. Heads are gated by 2 * sigmoid(logit). RoPE is one
//              dimensional over the token index, max_pos 4096, theta 10000, FP64 frequencies, and covers every pair. Both FF
//              layers have biases, unlike the video FF of the blocks.
//   time       emb(t) = [cos(t f), sin(t f)], cosine first, f_i = 10000^(-i / 128), t = 1000 sigma, FP32 rounded to BF16.
//              embedded = linear_2(silu(linear_1(emb))); the parameters are linear(silu(embedded)).
//              Video embedders take one row per latent frame and audio ones one row per token when sigma varies, otherwise
//              one row. The prompt embedders take the largest sigma of their own stream, the cross-attention gates the
//              largest sigma of the OTHER stream: audio for audio-to-video, video for video-to-audio.
//   input      patchify_proj on [tokens][128]; a video token is one latent cell, an audio token one latent step with its
//              8 channels x 16 bins, channels outermost. keyframes_abs_pos_embedding is added to the tokens that start at
//              pixel frame 0, which is the first latent frame.
//   output     LayerNorm without weights, eps 1e-6 (mean-subtracting, not the RMS norm of the blocks), then
//              x * (1 + scale) + shift with shift, scale = scale_shift_table[0, 1] + embedded: both rows add the same
//              vector, the embedder's output BEFORE its last silu and linear. Then proj_out. The two tables are stored F32.
//   sampler    The model predicts the velocity. Its input is the noisy latent as it is and sigma itself is the timestep:
//              x_next = x + (sigma_next - sigma) v, FP32. Stage A runs the 8 steps of SIGMAS_A, stage B the 3 of SIGMAS_B.
//              The lab's certified ComfyUI lane samples both with euler_ancestral, which adds noise between steps, so a
//              comparison with it needs Ltx25Sampler::EulerAncestral and the same noise.
// Not supported: attention masks, guide keyframes, reference audio, STG, clips without audio, and batches.

#include <functional>
#include <optional>
#include <unordered_set>
#include "ltx25_dit.hpp"

#ifndef B70_SHARED_HOST_ONLY
#include <chrono>
#endif

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25ModelConfig {
    // The published checkpoint's values.
    Ltx25AvBlockConfig block = [] {
        Ltx25AvBlockConfig c;
        c.causal_first_frame = c.middle_positions = true;
        c.rope_grid = vid::RopeGridPrecision::Fp64;
        return c;
    }();
    int video_channels = 128;
    int audio_channels = 8, audio_bins = 16;
    int time_dim = 256;                         // width of the sinusoidal embedding
    float time_scale = 1000.0f;
    float cross_gate_time_scale = 1000.0f;      // of the two cross-attention gates
    int connector_layers = 8;
    int registers = 128;
    int connector_min_tokens = 1024;
    double connector_max_pos = 4096.0;

    int audio_dim() const { return detail::checked_int_mul(audio_channels, audio_bins); }

    void validate() const {
        block.validate();
        for (const int v : {video_channels, audio_channels, audio_bins, time_dim, connector_layers, registers, connector_min_tokens})
            if (v <= 0 || v > (1 << 16)) throw std::invalid_argument("Ltx25ModelConfig: sizes must be in [1, 65536]");
        if (int64_t{audio_channels} * audio_bins > (1 << 16)) throw std::invalid_argument("Ltx25ModelConfig: audio tokens are too wide");
        if (time_dim % 2 != 0) throw std::invalid_argument("Ltx25ModelConfig: time_dim must be even");
        for (const double v : {double{time_scale}, double{cross_gate_time_scale}, connector_max_pos})
            if (!(std::isfinite(v) && v > 0.0)) throw std::invalid_argument("Ltx25ModelConfig: scales must be finite and positive");
    }
};

// Reads the "config" metadata entry. Every key that selects a different computation must be there with the supported value.
inline Ltx25ModelConfig ltx25_model_config_from_metadata(const SingleSafetensorsFile& file) {
    Ltx25ModelConfig c;
    c.block = ltx25_av_config_from_metadata(file);
    const JsonVal root = parse_json(file.metadata().at("config"));
    const JsonVal& t = *root.find("transformer");
    using Kind = JsonVal::Kind;
    const auto fail = [&](const std::string& what) { return std::runtime_error(file.path() + ": model config: " + what); };
    const auto get = [&](const char* key) -> const JsonVal& {
        const JsonVal* v = t.find(key);
        if (!v) throw fail(std::string(key) + " is missing");
        return *v;
    };
    const auto number = [&](const char* key) {
        const JsonVal& v = get(key);
        if (v.kind == Kind::Int) return static_cast<double>(v.i);
        if (v.kind != Kind::Double) throw fail(std::string(key) + " is not a number");
        return v.d;
    };
    const auto integer = [&](const char* key) {
        const double v = number(key);
        if (!(v >= 1.0 && v <= 65536.0) || v != std::floor(v)) throw fail(std::string(key) + " is out of range");
        return static_cast<int>(v);
    };
    const auto expect_int = [&](const char* key, int want) {
        if (integer(key) != want) throw fail(std::string(key) + " must be " + std::to_string(want));
    };
    const auto expect_flag = [&](const char* key, bool want) {
        const JsonVal& v = get(key);
        if (v.kind != Kind::Bool || v.b != want) throw fail(std::string(key) + " must be " + (want ? "true" : "false"));
    };
    c.video_channels = integer("in_channels");
    expect_int("out_channels", c.video_channels);
    expect_int("audio_out_channels", c.audio_dim());
    c.time_scale = static_cast<float>(number("timestep_scale_multiplier"));
    c.cross_gate_time_scale = static_cast<float>(number("av_ca_timestep_scale_multiplier"));
    c.connector_layers = integer("connector_num_layers");
    c.registers = integer("connector_num_learnable_registers");
    expect_int("connector_num_attention_heads", c.block.v_heads);
    expect_int("connector_attention_head_dim", c.block.v_head_dim);
    expect_int("audio_connector_num_attention_heads", c.block.a_heads);
    expect_int("audio_connector_attention_head_dim", c.block.a_head_dim);
    // The reference ignores this key and always uses 4096.
    const JsonVal& max_pos = get("connector_positional_embedding_max_pos");
    if (max_pos.kind != Kind::Array || max_pos.arr.size() != 1 || max_pos.arr[0].kind != Kind::Int || max_pos.arr[0].i != 4096)
        throw fail("connector_positional_embedding_max_pos must be [4096]");
    expect_flag("connector_apply_gated_attention", true);
    expect_flag("connector_norm_output", true);
    expect_flag("use_keyframes_abs_pos_embedding", true);
    expect_flag("caption_proj_before_connector", true);
    expect_flag("caption_projection_first_linear", false);      // the text encoder file has the projections
    c.validate();
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensors outside the blocks
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25TimeEmbedderWeights {
    Ltx25Linear linear_1, linear_2, linear;
};

struct Ltx25ConnectorBlockWeights {
    Ltx25AttnWeights attn;
    Ltx25Linear ff_in, ff_out;
};

struct Ltx25ConnectorWeights {
    std::vector<Ltx25ConnectorBlockWeights> blocks;
    const uint16_t* registers = nullptr;                        // [registers][dim]
};

struct Ltx25NonBlockWeights {
    Ltx25Linear patchify, audio_patchify, proj_out, audio_proj_out;
    const uint16_t* scale_shift_table = nullptr;                // [2][v_dim]: shift, scale
    const uint16_t* audio_scale_shift_table = nullptr;          // [2][a_dim]
    const uint16_t* keyframes = nullptr;                        // [v_dim]
    Ltx25TimeEmbedderWeights v_time, a_time;                    // 9 parameters
    Ltx25TimeEmbedderWeights v_prompt, a_prompt;                // 2
    Ltx25TimeEmbedderWeights v_cross, a_cross;                  // 4
    Ltx25TimeEmbedderWeights v_cross_gate, a_cross_gate;        // 1: audio-to-video, video-to-audio
    Ltx25ConnectorWeights v_connector, a_connector;
    vid::WeightLayout layout = vid::WeightLayout::RowMajor;
};

// The tensors outside the blocks; every `slot` points into `w`, which must not move while the list is used. The registers
// and the keyframe embedding are listed as tables because they are never packed. Only the two scale_shift tables are F32.
inline std::vector<Ltx25BlockTensor> ltx25_non_block_tensors(const Ltx25ModelConfig& c, Ltx25NonBlockWeights& w) {
    c.validate();
    std::vector<Ltx25BlockTensor> out;
    const auto linear = [&](const std::string& name, Ltx25Linear& l, int n, int k) {
        out.push_back({name + ".weight", Ltx25TensorKind::Matrix, n, k, &l.w});
        out.push_back({name + ".bias", Ltx25TensorKind::Vector, 1, n, &l.b});
    };
    const auto embedder = [&](const std::string& name, Ltx25TimeEmbedderWeights& e, int dim, int params) {
        linear(name + ".emb.timestep_embedder.linear_1", e.linear_1, dim, c.time_dim);
        linear(name + ".emb.timestep_embedder.linear_2", e.linear_2, dim, dim);
        linear(name + ".linear", e.linear, detail::checked_int_mul(params, dim), dim);
    };
    const auto connector = [&](const std::string& name, Ltx25ConnectorWeights& e, int heads, int dim) {
        e.blocks.assign(static_cast<size_t>(c.connector_layers), {});
        for (size_t i = 0; i < e.blocks.size(); ++i) {
            const std::string p = name + ".transformer_1d_blocks." + std::to_string(i);
            Ltx25AttnWeights& a = e.blocks[i].attn;
            linear(p + ".attn1.to_q", a.q, dim, dim);
            linear(p + ".attn1.to_k", a.k, dim, dim);
            linear(p + ".attn1.to_v", a.v, dim, dim);
            linear(p + ".attn1.to_out.0", a.out, dim, dim);
            linear(p + ".attn1.to_gate_logits", a.gate, heads, dim);
            out.push_back({p + ".attn1.q_norm.weight", Ltx25TensorKind::Vector, 1, dim, &a.q_norm});
            out.push_back({p + ".attn1.k_norm.weight", Ltx25TensorKind::Vector, 1, dim, &a.k_norm});
            linear(p + ".ff.net.0.proj", e.blocks[i].ff_in, detail::checked_int_mul(c.block.ff_mult, dim), dim);
            linear(p + ".ff.net.2", e.blocks[i].ff_out, dim, detail::checked_int_mul(c.block.ff_mult, dim));
        }
        out.push_back({name + ".learnable_registers", Ltx25TensorKind::Table, c.registers, dim, &e.registers});
    };
    const int V = c.block.v_dim(), A = c.block.a_dim();
    linear("patchify_proj", w.patchify, V, c.video_channels);
    linear("audio_patchify_proj", w.audio_patchify, A, c.audio_dim());
    linear("proj_out", w.proj_out, c.video_channels, V);
    linear("audio_proj_out", w.audio_proj_out, c.audio_dim(), A);
    out.push_back({"scale_shift_table", Ltx25TensorKind::Table, 2, V, &w.scale_shift_table});
    out.push_back({"audio_scale_shift_table", Ltx25TensorKind::Table, 2, A, &w.audio_scale_shift_table});
    out.push_back({"keyframes_abs_pos_embedding", Ltx25TensorKind::Table, 1, V, &w.keyframes});
    embedder("adaln_single", w.v_time, V, 9);
    embedder("audio_adaln_single", w.a_time, A, 9);
    embedder("prompt_adaln_single", w.v_prompt, V, 2);
    embedder("audio_prompt_adaln_single", w.a_prompt, A, 2);
    embedder("av_ca_video_scale_shift_adaln_single", w.v_cross, V, 4);
    embedder("av_ca_audio_scale_shift_adaln_single", w.a_cross, A, 4);
    embedder("av_ca_a2v_gate_adaln_single", w.v_cross_gate, V, 1);
    embedder("av_ca_v2a_gate_adaln_single", w.a_cross_gate, A, 1);
    connector("video_embeddings_connector", w.v_connector, c.block.v_heads, V);
    connector("audio_embeddings_connector", w.a_connector, c.block.a_heads, A);
    return out;
}

inline uint64_t ltx25_non_block_elems(const Ltx25ModelConfig& c, vid::WeightLayout layout) {
    Ltx25NonBlockWeights w;
    uint64_t total = 0;
    for (const Ltx25BlockTensor& t : ltx25_non_block_tensors(c, w)) total = detail::checked_add(total, ltx25_stored_elems(t, layout));
    return total;
}

// ---------------------------------------------------------------------------------------------------------------------
// Schema of the whole file
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25SchemaEntry {
    std::string name;               // below the prefix
    StDtype dtype;
    std::vector<int64_t> shape;
};

struct Ltx25Schema {
    std::vector<Ltx25SchemaEntry> non_block, block;
};

inline Ltx25Schema ltx25_model_schema(const Ltx25ModelConfig& c) {
    Ltx25Schema s;
    Ltx25NonBlockWeights nw;
    for (const Ltx25BlockTensor& t : ltx25_non_block_tensors(c, nw))
        s.non_block.push_back({t.name, t.name.ends_with("scale_shift_table") ? StDtype::F32 : StDtype::BF16, t.shape()});
    Ltx25AvBlockWeights bw;
    const std::vector<Ltx25BlockTensor> block = ltx25_av_block_tensors(c.block, bw);
    for (int b = 0; b < c.block.n_blocks; ++b)
        for (const Ltx25BlockTensor& t : block)
            s.block.push_back({"transformer_blocks." + std::to_string(b) + "." + t.name,
                               t.kind == Ltx25TensorKind::Table ? StDtype::F32 : StDtype::BF16, t.shape()});
    return s;
}

struct Ltx25SchemaReport {
    std::string prefix;
    size_t non_block_tensors = 0, block_tensors = 0;
    uint64_t bytes = 0;
};

// The file must hold exactly the schema's tensors, with their dtypes and shapes, and nothing else. Reads only the header.
inline Ltx25SchemaReport check_ltx25_schema(const SingleSafetensorsFile& file, const Ltx25ModelConfig& c) {
    const Ltx25Schema schema = ltx25_model_schema(c);
    Ltx25SchemaReport r{ltx25_dit_prefix(file), schema.non_block.size(), schema.block.size(), 0};
    std::string problems;
    size_t count = 0;
    const auto report = [&](const std::string& what) {
        if (++count <= 5) problems += "\n  " + what;
    };
    const auto dims = [](const std::vector<int64_t>& shape) {
        std::string s = "[";
        for (const int64_t d : shape) s += (s.size() > 1 ? ", " : "") + std::to_string(d);
        return s + "]";
    };
    std::unordered_set<std::string> known;
    for (const auto* part : {&schema.non_block, &schema.block})
        for (const Ltx25SchemaEntry& e : *part) {
            const std::string name = r.prefix + e.name;
            known.insert(name);
            const StTensor* t = file.find(name);
            if (!t) {
                report("missing tensor " + name);
                continue;
            }
            if (t->shape != e.shape) report(name + " has shape " + dims(t->shape) + ", expected " + dims(e.shape));
            if (t->dtype != e.dtype) report(name + " has dtype " + dtype_name(t->dtype) + ", expected " + dtype_name(e.dtype));
            r.bytes = detail::checked_add(r.bytes, t->bytes);
        }
    for (const StTensor& t : file.tensors())
        if (!known.contains(t.name)) report("unexpected tensor " + t.name);
    if (count)
        throw std::runtime_error(file.path() + ": not the expected LTX 2.5 transformer, " + std::to_string(count) + " problem(s):" + problems);
    return r;
}

namespace detail {
// Streams the tensors into `mem` one after another and sets their slots. put(dst, tensor, pack, first_row, rows, src) stores
// one chunk of BF16 rows and must be done with src when it returns. Returns how many table values were rounded.
template <class Put>
size_t load_ltx25_tensors(const SingleSafetensorsFile& file, const std::string& prefix, const std::vector<Ltx25BlockTensor>& want,
                          vid::WeightLayout layout, size_t chunk, uint16_t* mem, Put&& put, const std::function<void()>& drain = {}) {
    size_t rounded = 0;
    for (const Ltx25BlockTensor& e : want) {
        const bool pack = ltx25_stored_layout(e, layout) == vid::WeightLayout::Vnni16;
        rounded += stream_bf16_rows(file, file.require(prefix + e.name), e, pack ? 16 : 1, chunk,
                                    [&](int first, int rows, const std::byte* src) { put(mem, e, pack, first, rows, src); }, drain);
        *e.slot = mem;
        mem += static_cast<size_t>(ltx25_stored_elems(e, layout));
    }
    return rounded;
}
} // namespace detail

// The whole model in host memory, for small configs. Move-only: the weights point into the storage.
struct Ltx25ModelHost {
    Ltx25ModelConfig cfg;
    std::vector<uint16_t> storage;
    Ltx25NonBlockWeights non_block;
    std::vector<Ltx25AvBlockHost> blocks;

    Ltx25ModelHost() = default;
    Ltx25ModelHost(Ltx25ModelHost&&) = default;
    Ltx25ModelHost& operator=(Ltx25ModelHost&&) = default;
};

inline Ltx25ModelHost load_ltx25_model_host(const SingleSafetensorsFile& file, const Ltx25ModelConfig& c,
                                            vid::WeightLayout layout = vid::WeightLayout::RowMajor, size_t chunk = kLtx25UploadChunk) {
    const std::string prefix = check_ltx25_schema(file, c).prefix;
    Ltx25ModelHost h;
    h.cfg = c;
    h.non_block.layout = layout;
    h.storage.resize(static_cast<size_t>(ltx25_non_block_elems(c, layout)));
    std::vector<uint16_t> rows;
    detail::load_ltx25_tensors(file, prefix, ltx25_non_block_tensors(c, h.non_block), layout, chunk, h.storage.data(),
                               [&](uint16_t* dst, const Ltx25BlockTensor& e, bool pack, int first, int count, const std::byte* src) {
                                   const size_t cols = static_cast<size_t>(e.cols), n = static_cast<size_t>(count) * cols;
                                   if (!pack) {
                                       std::memcpy(dst + static_cast<size_t>(first) * cols, src, n * 2);
                                       return;
                                   }
                                   rows.resize(n);
                                   std::memcpy(rows.data(), src, n * 2);
                                   vid::cpu_pack_bf16_vnni(rows.data(), dst + vid::weight_elements(layout, first, e.cols), count, e.cols);
                               });
    for (int b = 0; b < c.block.n_blocks; ++b) h.blocks.push_back(load_ltx25_av_block_host(file, c.block, b, layout, chunk));
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------
// Shapes and host-side conversions
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25ClipShape {
    int frames = 0, height = 0, width = 0;      // latent cells
    int audio_tokens = 0;
    double fps = 24.0;

    int tokens_per_frame() const { return detail::checked_int_mul(height, width); }
    int video_tokens() const { return detail::checked_int_mul(frames, tokens_per_frame()); }
    void validate() const {
        if (frames < 1 || height < 1 || width < 1 || audio_tokens < 1) throw std::invalid_argument("Ltx25ClipShape: sizes must be positive");
        if (video_tokens() > (1 << 21) || audio_tokens > (1 << 21)) throw std::invalid_argument("Ltx25ClipShape: too many tokens");
        if (!(std::isfinite(fps) && fps > 0.0)) throw std::invalid_argument("Ltx25ClipShape: fps must be positive");
    }
    size_t video_elems(const Ltx25ModelConfig& c) const { return static_cast<size_t>(video_tokens()) * static_cast<size_t>(c.video_channels); }
    size_t audio_elems(const Ltx25ModelConfig& c) const { return static_cast<size_t>(audio_tokens) * static_cast<size_t>(c.audio_dim()); }
};

// Noise levels of one forward pass: one value for the stream, or one per latent frame (video) and per token (audio).
struct Ltx25Sigmas {
    std::span<const float> video, audio;
};

inline void check_ltx25_sigmas(const Ltx25Sigmas& s, const Ltx25ClipShape& clip) {
    if ((s.video.size() != 1 && s.video.size() != static_cast<size_t>(clip.frames)) ||
        (s.audio.size() != 1 && s.audio.size() != static_cast<size_t>(clip.audio_tokens)))
        throw std::invalid_argument("LTX 2.5: need one sigma, or one per video latent frame and one per audio token");
    for (const auto& part : {s.video, s.audio})
        for (const float v : part)
            if (!(v >= 0.0f && v <= 1.0f)) throw std::invalid_argument("LTX 2.5: sigmas must be in [0, 1]");
}

// Tokens after the connectors: at least connector_min_tokens and a multiple of the register count.
inline int ltx25_context_tokens(const Ltx25ModelConfig& c, int text_tokens) {
    if (c.registers < 1) throw std::invalid_argument("LTX 2.5: registers must be positive");
    if (text_tokens < 1 || text_tokens > (1 << 20)) throw std::invalid_argument("LTX 2.5: bad text token count");
    return static_cast<int>((static_cast<int64_t>(std::max(c.connector_min_tokens, text_tokens)) + c.registers - 1) / c.registers * c.registers);
}

// [channels][frames * height * width] FP32 to [tokens][channels] BF16.
inline void ltx25_patchify_video(std::span<const float> latent, int channels, uint16_t* tokens) {
    if (channels < 1 || latent.size() % static_cast<size_t>(channels) != 0)
        throw std::invalid_argument("LTX 2.5: bad video patchify shape");
    if (!latent.empty() && !tokens) throw std::invalid_argument("LTX 2.5: null video tokens buffer");
    const size_t C = static_cast<size_t>(channels), n = latent.size() / C;
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < C; ++c) tokens[t * C + c] = f32_to_bf16(latent[c * n + t]);
}
inline void ltx25_unpatchify_video(const uint16_t* tokens, int channels, std::span<float> latent) {
    if (channels < 1 || latent.size() % static_cast<size_t>(channels) != 0)
        throw std::invalid_argument("LTX 2.5: bad video unpatchify shape");
    if (!latent.empty() && !tokens) throw std::invalid_argument("LTX 2.5: null video tokens buffer");
    const size_t C = static_cast<size_t>(channels), n = latent.size() / C;
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < C; ++c) latent[c * n + t] = bf16_to_f32(tokens[t * C + c]);
}
// [channels][steps][bins] FP32 to [steps][channels * bins] BF16.
inline void ltx25_patchify_audio(std::span<const float> latent, int channels, int bins, uint16_t* tokens) {
    if (channels < 1 || bins < 1) throw std::invalid_argument("LTX 2.5: bad audio patchify shape");
    const size_t C = static_cast<size_t>(channels), B = static_cast<size_t>(bins);
    if (latent.size() % (C * B) != 0) throw std::invalid_argument("LTX 2.5: audio latent size not divisible by channels*bins");
    if (!latent.empty() && !tokens) throw std::invalid_argument("LTX 2.5: null audio tokens buffer");
    const size_t n = latent.size() / (C * B);
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < C; ++c)
            for (size_t b = 0; b < B; ++b) tokens[(t * C + c) * B + b] = f32_to_bf16(latent[(c * n + t) * B + b]);
}
inline void ltx25_unpatchify_audio(const uint16_t* tokens, int channels, int bins, std::span<float> latent) {
    if (channels < 1 || bins < 1) throw std::invalid_argument("LTX 2.5: bad audio unpatchify shape");
    const size_t C = static_cast<size_t>(channels), B = static_cast<size_t>(bins);
    if (latent.size() % (C * B) != 0) throw std::invalid_argument("LTX 2.5: audio latent size not divisible by channels*bins");
    if (!latent.empty() && !tokens) throw std::invalid_argument("LTX 2.5: null audio tokens buffer");
    const size_t n = latent.size() / (C * B);
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < C; ++c)
            for (size_t b = 0; b < B; ++b) latent[(c * n + t) * B + b] = bf16_to_f32(tokens[(t * C + c) * B + b]);
}

// One row [cos(t f_0) .. cos(t f_h-1), sin(t f_0) ..], h = dim / 2.
inline void ltx25_timestep_embedding(float t, int dim, uint16_t* out) {
    if (dim < 2 || dim % 2 != 0 || !out) throw std::invalid_argument("LTX 2.5: bad timestep embedding dim or null output");
    const int half = dim / 2;
    const float log_period = static_cast<float>(-std::log(10000.0));
    for (int i = 0; i < half; ++i) {
        const float angle = t * std::exp(log_period * static_cast<float>(i) / static_cast<float>(half));
        out[i] = f32_to_bf16(std::cos(angle));
        out[half + i] = f32_to_bf16(std::sin(angle));
    }
}

// The embedders' inputs, [v_rows + a_rows + 4][time_dim]: the video rows, the audio rows, the largest video and audio
// timestep for the prompts, and the two gates' (audio-to-video first).
inline void ltx25_time_inputs(const Ltx25ModelConfig& c, const Ltx25Sigmas& s, uint16_t* out) {
    if (c.time_dim < 2 || c.time_dim % 2 != 0 || !out)
        throw std::invalid_argument("LTX 2.5: bad time_dim or null output");
    if (s.video.empty() || s.audio.empty())
        throw std::invalid_argument("LTX 2.5: empty sigma span");
    if (!(std::isfinite(c.time_scale) && c.time_scale > 0.0f && std::isfinite(c.cross_gate_time_scale)))
        throw std::invalid_argument("LTX 2.5: invalid time scale");
    const auto put = [&](float t) {
        ltx25_timestep_embedding(t, c.time_dim, out);
        out += c.time_dim;
    };
    const float v_max = *std::max_element(s.video.begin(), s.video.end()) * c.time_scale;
    const float a_max = *std::max_element(s.audio.begin(), s.audio.end()) * c.time_scale;
    const float gate = static_cast<float>(double{c.cross_gate_time_scale} / double{c.time_scale});
    for (const float v : s.video) put(v * c.time_scale);
    for (const float v : s.audio) put(v * c.time_scale);
    put(v_max);
    put(a_max);
    put(a_max * gate);
    put(v_max * gate);
}

// ---------------------------------------------------------------------------------------------------------------------
// The steps around the blocks. Ops runs each one in order; the CPU reference and the cards execute exactly these sequences.
// Ops is Ltx25CpuOps or Ltx25GpuOps with four more operations.
// ---------------------------------------------------------------------------------------------------------------------
// The embedders' outputs, one contiguous array so that it moves between cards in one copy.
struct Ltx25TimeBlock {
    uint16_t *v_time = nullptr, *a_time = nullptr, *v_prompt = nullptr, *a_prompt = nullptr;
    uint16_t *v_cross = nullptr, *a_cross = nullptr, *v_gate = nullptr, *a_gate = nullptr;
};

// Returns the number of elements; when base is not null also points `b` into it.
inline uint64_t plan_ltx25_time_block(const Ltx25ModelConfig& c, int v_rows, int a_rows, uint16_t* base, Ltx25TimeBlock& b) {
    const uint64_t V = detail::to_u64(c.block.v_dim()), A = detail::to_u64(c.block.a_dim());
    const uint64_t vr = detail::to_u64(v_rows), ar = detail::to_u64(a_rows);
    uint64_t total = 0;
    const auto take = [&](uint16_t*& slot, uint64_t elems) {
        if (base) slot = base + total;
        total += ltx25_align32(elems);
    };
    take(b.v_time, vr * 9 * V);
    take(b.a_time, ar * 9 * A);
    take(b.v_prompt, 2 * V);
    take(b.a_prompt, 2 * A);
    take(b.v_cross, vr * 4 * V);
    take(b.a_cross, ar * 4 * A);
    take(b.v_gate, V);
    take(b.a_gate, A);
    return total;
}

// Everything the steps below need besides the streams.
struct Ltx25HeadScratch {
    uint16_t *v_embedded = nullptr, *a_embedded = nullptr;      // [rows][dim], for the output modulation
    uint16_t *time_hidden = nullptr, *time_unused = nullptr;    // [max rows][dim]
    uint16_t *zeros = nullptr, *ones = nullptr;                 // [v_dim], filled by the owner
    uint16_t *norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr, *gate = nullptr, *ff = nullptr;
    int ff_rows = 0;
};

inline uint64_t plan_ltx25_head_scratch(const Ltx25ModelConfig& c, int v_rows, int a_rows, int context_tokens, int ff_rows,
                                        uint16_t* base, Ltx25HeadScratch& s) {
    if (ff_rows < 1) throw std::invalid_argument("LTX 2.5: ff_rows must be positive");
    const uint64_t V = detail::to_u64(c.block.v_dim()), A = detail::to_u64(c.block.a_dim()), D = std::max(V, A);
    const uint64_t vr = detail::to_u64(v_rows), ar = detail::to_u64(a_rows), T = detail::to_u64(context_tokens);
    uint64_t total = 0;
    const auto take = [&](uint16_t*& slot, uint64_t elems) {
        if (base) slot = base + total;
        total += ltx25_align32(elems);
    };
    take(s.v_embedded, vr * V);
    take(s.a_embedded, ar * A);
    take(s.time_hidden, std::max(vr * V, ar * A));
    take(s.time_unused, std::max(vr * V, ar * A));
    take(s.zeros, D);
    take(s.ones, D);
    for (uint16_t** slot : {&s.norm, &s.q, &s.k, &s.v, &s.attn}) take(*slot, T * D);
    take(s.gate, T * detail::to_u64(std::max(c.block.v_heads, c.block.a_heads)));
    take(s.ff, std::min(T, detail::to_u64(ff_rows)) * D * detail::to_u64(c.block.ff_mult));
    s.ff_rows = ff_rows;
    return total;
}

// embedded = linear_2(silu(linear_1(emb))), out = linear(silu(embedded)).
template <class Ops>
void run_ltx25_time_embedder(Ops& ops, const Ltx25TimeEmbedderWeights& w, vid::WeightLayout layout, const uint16_t* emb, int rows,
                             int time_dim, int dim, int params, uint16_t* hidden, uint16_t* embedded, uint16_t* out) {
    constexpr auto None = vid::Activation::None;
    ops.gemm(emb, {w.linear_1.w, layout}, w.linear_1.b, hidden, rows, dim, time_dim, None);
    ops.silu(hidden, hidden, rows, dim);
    ops.gemm(hidden, {w.linear_2.w, layout}, w.linear_2.b, embedded, rows, dim, dim, None);
    ops.silu(embedded, hidden, rows, dim);
    ops.gemm(hidden, {w.linear.w, layout}, w.linear.b, out, rows, params * dim, dim, None);
}

// All eight embedders. `emb` is laid out by ltx25_time_inputs().
template <class Ops>
void run_ltx25_time(Ops& ops, const Ltx25ModelConfig& c, const Ltx25NonBlockWeights& w, const uint16_t* emb, int v_rows, int a_rows,
                    const Ltx25HeadScratch& s, const Ltx25TimeBlock& out) {
    const int V = c.block.v_dim(), A = c.block.a_dim();
    const auto row = [&](int r) { return emb + static_cast<size_t>(r) * static_cast<size_t>(c.time_dim); };
    const auto run = [&](const Ltx25TimeEmbedderWeights& e, int first, int rows, int dim, int params, uint16_t* embedded, uint16_t* dst) {
        run_ltx25_time_embedder(ops, e, w.layout, row(first), rows, c.time_dim, dim, params, s.time_hidden, embedded, dst);
    };
    const int n = v_rows + a_rows;
    run(w.v_time, 0, v_rows, V, 9, s.v_embedded, out.v_time);
    run(w.a_time, v_rows, a_rows, A, 9, s.a_embedded, out.a_time);
    run(w.v_cross, 0, v_rows, V, 4, s.time_unused, out.v_cross);
    run(w.a_cross, v_rows, a_rows, A, 4, s.time_unused, out.a_cross);
    run(w.v_prompt, n, 1, V, 2, s.time_unused, out.v_prompt);
    run(w.a_prompt, n + 1, 1, A, 2, s.time_unused, out.a_prompt);
    run(w.v_cross_gate, n + 2, 1, V, 1, s.time_unused, out.v_gate);
    run(w.a_cross_gate, n + 3, 1, A, 1, s.time_unused, out.a_gate);
}

// x [tokens][heads * head_dim] holds text_tokens rows of text on entry and the context on return.
template <class Ops>
void run_ltx25_connector(Ops& ops, const Ltx25ModelConfig& c, const Ltx25ConnectorWeights& w, vid::WeightLayout layout, int heads,
                         int head_dim, uint16_t* x, int text_tokens, int tokens, const Ltx25RopeView& rope, const Ltx25HeadScratch& s) {
    constexpr auto None = vid::Activation::None;
    const int dim = heads * head_dim, hidden = dim * c.block.ff_mult;
    const size_t width = static_cast<size_t>(dim);
    for (int at = text_tokens; at < tokens;) {
        const int reg = at % c.registers, n = std::min(c.registers - reg, tokens - at);
        ops.copy(x + static_cast<size_t>(at) * width, w.registers + static_cast<size_t>(reg) * width, static_cast<size_t>(n) * width);
        at += n;
    }
    const auto gemm = [&](const uint16_t* a, const Ltx25Linear& l, uint16_t* out, int rows, int n, int k, vid::Activation act) {
        ops.gemm(a, {l.w, layout}, l.b, out, rows, n, k, act);
    };
    const vid::FrameParam one{s.ones, nullptr, width, 1, tokens};       // x + y * 1 is a plain sum with one rounding
    for (const Ltx25ConnectorBlockWeights& b : w.blocks) {
        ops.rms_norm_to(x, s.norm, tokens, dim, c.block.ada_eps);
        gemm(s.norm, b.attn.q, s.q, tokens, dim, dim, None);
        gemm(s.norm, b.attn.k, s.k, tokens, dim, dim, None);
        gemm(s.norm, b.attn.v, s.v, tokens, dim, dim, None);
        gemm(s.norm, b.attn.gate, s.gate, tokens, heads, dim, None);
        ops.rms_norm(s.q, b.attn.q_norm, tokens, dim, c.block.qk_eps);
        ops.rms_norm(s.k, b.attn.k_norm, tokens, dim, c.block.qk_eps);
        ops.rope(s.q, rope, tokens, heads, head_dim);
        ops.rope(s.k, rope, tokens, heads, head_dim);
        ops.attention(s.q, s.k, s.v, s.gate, s.attn, tokens, tokens, heads, head_dim, 2.0f);
        gemm(s.attn, b.attn.out, s.norm, tokens, dim, dim, None);
        ops.residual(x, s.norm, one, tokens, dim, false);
        ops.rms_norm_to(x, s.norm, tokens, dim, c.block.ada_eps);
        for (int first = 0; first < tokens; first += s.ff_rows) {
            const int rows = std::min(s.ff_rows, tokens - first);
            uint16_t* const part = s.norm + static_cast<size_t>(first) * width;
            gemm(part, b.ff_in, s.ff, rows, hidden, dim, vid::Activation::GeluTanh);
            gemm(s.ff, b.ff_out, part, rows, dim, hidden, None);
        }
        ops.residual(x, s.norm, one, tokens, dim, false);
    }
    ops.rms_norm(x, nullptr, tokens, dim, c.block.ada_eps);
}

// The RoPE table of one connector.
inline vid::RopeTable<uint16_t> build_ltx25_connector_rope(const Ltx25ModelConfig& c, int tokens, int heads, int head_dim) {
    std::vector<float> positions(static_cast<size_t>(tokens));
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<float>(i);
    return vid::cpu_build_rope_1d<uint16_t>(positions, c.connector_max_pos, {heads, head_dim, 10000.0, vid::RopeGridPrecision::Fp64});
}

template <class Ops>
void run_ltx25_input(Ops& ops, const Ltx25ModelConfig& c, const Ltx25NonBlockWeights& w, const uint16_t* v_latent, const uint16_t* a_latent,
                     int v_tokens, int a_tokens, int tokens_per_frame, const Ltx25HeadScratch& s, uint16_t* vx, uint16_t* ax) {
    const int V = c.block.v_dim(), A = c.block.a_dim();
    const size_t stride = static_cast<size_t>(V);
    ops.gemm(v_latent, {w.patchify.w, w.layout}, w.patchify.b, vx, v_tokens, V, c.video_channels, vid::Activation::None);
    // x * (1 + 0) + embedding is exactly x + embedding.
    ops.adaln(vx, vx, {s.zeros, nullptr, stride, 1, tokens_per_frame}, {w.keyframes, nullptr, stride, 1, tokens_per_frame},
              tokens_per_frame, V, c.block.ada_eps, false);
    ops.gemm(a_latent, {w.audio_patchify.w, w.layout}, w.audio_patchify.b, ax, a_tokens, A, c.audio_dim(), vid::Activation::None);
}

// Overwrites vx and ax. The velocities have the latents' token layout.
template <class Ops>
void run_ltx25_output(Ops& ops, const Ltx25ModelConfig& c, const Ltx25NonBlockWeights& w, uint16_t* vx, uint16_t* ax, int v_tokens,
                      int a_tokens, int v_rows, int a_rows, const Ltx25HeadScratch& s, uint16_t* v_velocity, uint16_t* a_velocity) {
    const auto stream = [&](uint16_t* x, int tokens, int rows, int dim, int channels, const uint16_t* table, const uint16_t* embedded,
                            const Ltx25Linear& proj, uint16_t* out) {
        const size_t d = static_cast<size_t>(dim);
        const vid::FrameParam shift{embedded, table, d, rows, tokens / rows}, scale{embedded, table + d, d, rows, tokens / rows};
        ops.layer_norm(x, tokens, dim, c.block.ada_eps);
        ops.adaln(x, x, scale, shift, tokens, dim, c.block.ada_eps, false);
        ops.gemm(x, {proj.w, w.layout}, proj.b, out, tokens, channels, dim, vid::Activation::None);
    };
    stream(vx, v_tokens, v_rows, c.block.v_dim(), c.video_channels, w.scale_shift_table, s.v_embedded, w.proj_out, v_velocity);
    stream(ax, a_tokens, a_rows, c.block.a_dim(), c.audio_dim(), w.audio_scale_shift_table, s.a_embedded, w.audio_proj_out, a_velocity);
}

// The blocks' view of the time block and the streams.
inline Ltx25AvBlockInputs ltx25_block_inputs(const Ltx25ClipShape& clip, int context_tokens, int v_rows, int a_rows, uint16_t* vx,
                                             uint16_t* ax, const uint16_t* v_context, const uint16_t* a_context, const Ltx25TimeBlock& t) {
    const int vm = clip.video_tokens(), am = clip.audio_tokens;
    Ltx25AvBlockInputs in;
    in.v_tokens = vm, in.a_tokens = am;
    in.v_context_tokens = in.a_context_tokens = context_tokens;
    in.vx = vx, in.ax = ax, in.v_context = v_context, in.a_context = a_context;
    in.v_time = {t.v_time, v_rows, vm / v_rows}, in.a_time = {t.a_time, a_rows, am / a_rows};
    in.v_cross = {t.v_cross, v_rows, vm / v_rows}, in.a_cross = {t.a_cross, a_rows, am / a_rows};
    in.v_prompt = {t.v_prompt, 1, context_tokens}, in.a_prompt = {t.a_prompt, 1, context_tokens};
    in.v_cross_gate = {t.v_gate, 1, vm}, in.a_cross_gate = {t.a_gate, 1, am};
    return in;
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25ModelCpuOps : Ltx25CpuOps {
    void silu(const uint16_t* x, uint16_t* out, int rows, int dim) { vid::cpu_silu(x, out, rows, dim); }
    void rms_norm_to(const uint16_t* x, uint16_t* out, int tokens, int dim, float eps) { vid::cpu_rms_norm(x, nullptr, out, tokens, dim, eps); }
    void layer_norm(uint16_t* x, int tokens, int dim, float eps) { vid::cpu_layer_norm(x, x, tokens, dim, eps); }
    void copy(uint16_t* dst, const uint16_t* src, size_t elems) { std::memcpy(dst, src, elems * 2); }
};

struct Ltx25ContextHost {
    int tokens = 0;
    std::vector<uint16_t> video, audio;         // [tokens][v_dim], [tokens][a_dim]
};

// The text encoder's two projections, [text_tokens][v_dim] and [text_tokens][a_dim], without padding.
struct Ltx25TextStates {
    std::span<const float> video, audio;
    int tokens = 0;

    void check(const Ltx25ModelConfig& c) const {
        const size_t n = static_cast<size_t>(std::max(tokens, 0));
        if (n == 0 || video.size() != n * static_cast<size_t>(c.block.v_dim()) || audio.size() != n * static_cast<size_t>(c.block.a_dim()))
            throw std::invalid_argument("LTX 2.5: the text states do not match the token count and the stream widths");
    }
};

namespace detail {
struct Ltx25HeadHost {
    std::vector<uint16_t> memory;
    Ltx25HeadScratch s;

    Ltx25HeadHost(const Ltx25ModelConfig& c, int v_rows, int a_rows, int context_tokens) {
        constexpr int kFfRows = 256;
        memory.resize(static_cast<size_t>(plan_ltx25_head_scratch(c, v_rows, a_rows, context_tokens, kFfRows, nullptr, s)));
        plan_ltx25_head_scratch(c, v_rows, a_rows, context_tokens, kFfRows, memory.data(), s);
        std::fill_n(s.ones, std::max(c.block.v_dim(), c.block.a_dim()), f32_to_bf16(1.0f));
    }
};
} // namespace detail

inline Ltx25ContextHost run_ltx25_connectors_cpu_ref(const Ltx25ModelHost& m, const Ltx25TextStates& text) {
    const Ltx25ModelConfig& c = m.cfg;
    text.check(c);
    Ltx25ContextHost out;
    out.tokens = ltx25_context_tokens(c, text.tokens);
    const detail::Ltx25HeadHost head(c, 1, 1, out.tokens);
    Ltx25ModelCpuOps ops;
    const auto run = [&](const Ltx25ConnectorWeights& w, int heads, int head_dim, std::span<const float> states, std::vector<uint16_t>& x) {
        x.resize(static_cast<size_t>(out.tokens) * static_cast<size_t>(heads * head_dim));
        std::transform(states.begin(), states.end(), x.begin(), f32_to_bf16);
        const vid::RopeTable<uint16_t> rope = build_ltx25_connector_rope(c, out.tokens, heads, head_dim);
        run_ltx25_connector(ops, c, w, m.non_block.layout, heads, head_dim, x.data(), text.tokens, out.tokens,
                            {rope.cos.data(), rope.sin.data()}, head.s);
    };
    run(m.non_block.v_connector, c.block.v_heads, c.block.v_head_dim, text.video, out.video);
    run(m.non_block.a_connector, c.block.a_heads, c.block.a_head_dim, text.audio, out.audio);
    return out;
}

struct Ltx25Velocity {
    std::vector<float> video, audio;            // the latents' layouts
};

// One forward pass with plain loops, for small configs. Latents are [channels][frames][height][width] and
// [channels][steps][bins].
inline Ltx25Velocity run_ltx25_full_cpu_ref(const Ltx25ModelHost& m, const Ltx25ClipShape& clip, const Ltx25ContextHost& context,
                                            std::span<const float> v_latent, std::span<const float> a_latent, const Ltx25Sigmas& sigmas) {
    const Ltx25ModelConfig& c = m.cfg;
    c.validate();
    clip.validate();
    check_ltx25_sigmas(sigmas, clip);
    if (v_latent.size() != clip.video_elems(c) || a_latent.size() != clip.audio_elems(c))
        throw std::invalid_argument("LTX 2.5: the latents do not match the clip shape");
    if (context.tokens < 1 || context.video.size() != static_cast<size_t>(context.tokens) * static_cast<size_t>(c.block.v_dim()) ||
        context.audio.size() != static_cast<size_t>(context.tokens) * static_cast<size_t>(c.block.a_dim()))
        throw std::invalid_argument("LTX 2.5: the context does not match its token count");
    const int vm = clip.video_tokens(), am = clip.audio_tokens;
    const int vr = static_cast<int>(sigmas.video.size()), ar = static_cast<int>(sigmas.audio.size());

    std::vector<uint16_t> v_tokens(v_latent.size()), a_tokens(a_latent.size());
    ltx25_patchify_video(v_latent, c.video_channels, v_tokens.data());
    ltx25_patchify_audio(a_latent, c.audio_channels, c.audio_bins, a_tokens.data());
    std::vector<uint16_t> emb(static_cast<size_t>(vr + ar + 4) * static_cast<size_t>(c.time_dim));
    ltx25_time_inputs(c, sigmas, emb.data());

    const detail::Ltx25HeadHost head(c, vr, ar, 1);
    Ltx25TimeBlock time;
    std::vector<uint16_t> time_memory(static_cast<size_t>(plan_ltx25_time_block(c, vr, ar, nullptr, time)));
    plan_ltx25_time_block(c, vr, ar, time_memory.data(), time);
    std::vector<uint16_t> vx(static_cast<size_t>(vm) * static_cast<size_t>(c.block.v_dim()));
    std::vector<uint16_t> ax(static_cast<size_t>(am) * static_cast<size_t>(c.block.a_dim()));

    Ltx25ModelCpuOps ops;
    run_ltx25_time(ops, c, m.non_block, emb.data(), vr, ar, head.s, time);
    run_ltx25_input(ops, c, m.non_block, v_tokens.data(), a_tokens.data(), vm, am, clip.tokens_per_frame(), head.s, vx.data(), ax.data());
    const Ltx25RopeHost rope = build_ltx25_rope(c.block, clip.frames, clip.height, clip.width, am, clip.fps);
    const Ltx25AvBlockInputs in = ltx25_block_inputs(clip, context.tokens, vr, ar, vx.data(), ax.data(), context.video.data(), context.audio.data(), time);
    for (const Ltx25AvBlockHost& b : m.blocks) run_av_block_cpu_ref(c.block, b.weights, in, rope);
    run_ltx25_output(ops, c, m.non_block, vx.data(), ax.data(), vm, am, vr, ar, head.s, v_tokens.data(), a_tokens.data());

    Ltx25Velocity out{std::vector<float>(v_latent.size()), std::vector<float>(a_latent.size())};
    ltx25_unpatchify_video(v_tokens.data(), c.video_channels, out.video);
    ltx25_unpatchify_audio(a_tokens.data(), c.audio_channels, c.audio_bins, out.audio);
    return out;
}
inline Ltx25Velocity run_ltx25_full_cpu_ref(const Ltx25ModelHost& m, const Ltx25ClipShape& clip, const Ltx25TextStates& text,
                                            std::span<const float> v_latent, std::span<const float> a_latent, const Ltx25Sigmas& sigmas) {
    return run_ltx25_full_cpu_ref(m, clip, run_ltx25_connectors_cpu_ref(m, text), v_latent, a_latent, sigmas);
}

// ---------------------------------------------------------------------------------------------------------------------
// Sampler loop, FP32 on the host
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25StepsA = static_cast<int>(SIGMAS_A.size()) - 1, kLtx25StepsB = static_cast<int>(SIGMAS_B.size()) - 1;
static_assert(kLtx25StepsA == 8 && kLtx25StepsB == 3);

// x <- x + (sigma_next - sigma) velocity
inline void flow_euler_step(std::span<float> x, std::span<const float> velocity, float sigma, float sigma_next) {
    detail::check_step(x.size(), velocity.size(), sigma, sigma_next);
    const float dt = sigma_next - sigma;
    for (size_t i = 0; i < x.size(); ++i) x[i] += dt * velocity[i];
}

// x <- sigma noise + (1 - sigma) x: the start of a stage from a clean latent. At sigma = 1 it is the noise.
inline void flow_add_noise(std::span<float> x, std::span<const float> noise, float sigma) {
    if (x.size() != noise.size()) throw std::invalid_argument("flow_add_noise: sizes differ");
    if (!(sigma >= 0.0f && sigma <= 1.0f)) throw std::invalid_argument("flow_add_noise: sigma must be in [0, 1]");
    for (size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + (1.0f - sigma) * x[i];
}

struct Ltx25DenoiseOptions {
    Ltx25Sampler sampler = Ltx25Sampler::Euler;
    float eta = 1.0f, s_noise = 1.0f;                                               // EulerAncestral only
    std::function<void(int step, std::span<float> video, std::span<float> audio)> noise;   // standard normal; same
};

// Buffers of the loop. Nothing is allocated between the steps.
struct Ltx25DenoiseWork {
    std::vector<float> v_velocity, a_velocity, v_noise, a_noise;
};

// Runs forward(step, video, audio, sigma, video_velocity, audio_velocity) for every step and updates the latents in place.
template <class Forward>
void ltx25_denoise(Forward&& forward, std::span<float> video, std::span<float> audio, std::span<const float> sigmas,
                   const Ltx25DenoiseOptions& options, Ltx25DenoiseWork& work) {
    if (sigmas.size() < 2) throw std::invalid_argument("LTX 2.5 sampler: a schedule needs two sigmas");
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) detail::check_step(0, 0, sigmas[i], sigmas[i + 1]);
    if (options.sampler != Ltx25Sampler::Euler && options.sampler != Ltx25Sampler::EulerAncestral)
        throw std::invalid_argument("LTX 2.5 sampler: unknown sampler");
    if (options.sampler == Ltx25Sampler::EulerAncestral) {
        if (!(std::isfinite(options.eta) && options.eta >= 0.0f && options.eta <= 1.0f))
            throw std::invalid_argument("LTX 2.5 sampler: eta must be in [0, 1]");
        if (!(std::isfinite(options.s_noise) && options.s_noise >= 0.0f))
            throw std::invalid_argument("LTX 2.5 sampler: s_noise must be finite and non-negative");
    }
    const bool ancestral = options.sampler == Ltx25Sampler::EulerAncestral && options.eta > 0.0f;
    if (ancestral && !options.noise) throw std::invalid_argument("LTX 2.5 sampler: euler_ancestral needs a noise source");
    work.v_velocity.resize(video.size());
    work.a_velocity.resize(audio.size());
    work.v_noise.resize(ancestral ? video.size() : 0);
    work.a_noise.resize(ancestral ? audio.size() : 0);
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        const float sigma = sigmas[i], next = sigmas[i + 1];
        const int step = static_cast<int>(i);
        forward(step, std::span<const float>(video), std::span<const float>(audio), sigma, std::span<float>(work.v_velocity),
                std::span<float>(work.a_velocity));
        if (!ancestral) {
            flow_euler_step(video, work.v_velocity, sigma, next);
            flow_euler_step(audio, work.a_velocity, sigma, next);
            continue;
        }
        if (next != 0.0f) options.noise(step, work.v_noise, work.a_noise);
        const auto update = [&](std::span<float> x, std::vector<float>& v, const std::vector<float>& noise) {
            for (size_t j = 0; j < x.size(); ++j) v[j] = x[j] - v[j] * sigma;       // the denoised latent
            euler_ancestral_step(x, v, noise, sigma, next, options.eta, options.s_noise);
        };
        update(video, work.v_velocity, work.v_noise);
        update(audio, work.a_velocity, work.a_noise);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Block placement
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25MaxCards = 6;

inline void check_ltx25_split(const std::vector<int>& split, int cards, int n_blocks) {
    if (cards < 1 || cards > kLtx25MaxCards) throw std::invalid_argument("LTX 2.5 pipeline: needs 1 to 6 cards");
    if (split.size() != static_cast<size_t>(cards)) throw std::invalid_argument("LTX 2.5 pipeline: needs one block count per card");
    int64_t total = 0;
    for (const int n : split) {
        if (n < 1) throw std::invalid_argument("LTX 2.5 pipeline: every card needs a block");
        total += n;
    }
    if (total != n_blocks) throw std::invalid_argument("LTX 2.5 pipeline: the split covers " + std::to_string(total) + " of " + std::to_string(n_blocks) + " blocks");
}

// Blocks per card. Card 0 also holds the tensors outside the blocks, which weigh as much as about six blocks.
inline std::vector<int> ltx25_default_split(int cards, int n_blocks = 48) {
    if (cards < 1 || cards > kLtx25MaxCards || n_blocks < cards || n_blocks > (1 << 20))
        throw std::invalid_argument("LTX 2.5 pipeline: needs 1 to 6 cards and a block for each");
    if (cards == 4 && n_blocks == 48) return {10, 13, 13, 12};
    if (cards == 1) return {n_blocks};
    std::vector<int> split = {static_cast<int>(std::max<int64_t>(1, (int64_t{n_blocks} + 6) / cards - 6))};
    for (int left = n_blocks - split[0], card = 1; card < cards; ++card) {
        split.push_back((left + cards - card - 1) / (cards - card));
        left -= split.back();
    }
    check_ltx25_split(split, cards, n_blocks);
    return split;
}

struct Ltx25StepTiming {
    int cards = 0, hops = 0;
    double prepare_ms = 0.0;                                // upload, timestep embedders and patchify on card 0
    double broadcast_ms = 0.0;                              // timestep embeddings to the other cards
    std::array<double, kLtx25MaxCards> blocks_ms{};         // per card
    std::array<double, kLtx25MaxCards> hop_ms{};            // hop i leaves card i; the last one returns to card 0
    double output_ms = 0.0;                                 // norm, projection and download on card 0
    double total_ms = 0.0;
    // Device timestamps (B70_PROF=1 only; all zero otherwise). Block op buckets are summed across cards.
    double dev_total_ms = 0.0, dev_prepare_ms = 0.0, dev_broadcast_ms = 0.0, dev_hop_ms = 0.0, dev_output_ms = 0.0;
    double dev_self_attn_ms = 0.0, dev_text_attn_ms = 0.0, dev_cross_attn_ms = 0.0, dev_ffn_ms = 0.0;
    uint64_t dev_incomplete_steps = 0;                          // count of missing constituent device timestamp pairs
};

struct Ltx25ModelLimits {
    int frames = 0, v_tokens = 0, a_tokens = 0;             // latent frames and tokens of the largest clip
    int text_tokens = 1024;
    int ff_rows = 4096;
};

struct Ltx25ModelWorkspace {
    uint64_t card = 0, head_extra = 0;                       // elements, excluding block and non-block weights
};

// Exact non-weight allocations used by the pipeline's VRAM admission and by the E2E shape-specific planner.
inline Ltx25ModelWorkspace plan_ltx25_model_workspace(const Ltx25ModelLimits& limits, const Ltx25ModelConfig& cfg = {}) {
    cfg.validate();
    const int ct = ltx25_context_tokens(cfg, limits.text_tokens);
    const Ltx25AvLimits block_limits{limits.v_tokens, limits.a_tokens, ct, ct, limits.ff_rows};
    check_ltx25_limits(block_limits);
    const uint64_t vt = detail::to_u64(limits.v_tokens), at = detail::to_u64(limits.a_tokens), context = detail::to_u64(ct);
    const uint64_t v = detail::to_u64(cfg.block.v_dim()), a = detail::to_u64(cfg.block.a_dim());
    const uint64_t rope = 2 * (ltx25_align32(vt * v / 2) + ltx25_align32(vt * a / 2) + 2 * ltx25_align32(at * a / 2));
    Ltx25AvScratch av_scratch;
    Ltx25TimeBlock time;
    Ltx25HeadScratch head;
    const uint64_t common_io = detail::checked_sum(ltx25_align32(vt * v), ltx25_align32(at * a), ltx25_align32(context * v),
                                                   ltx25_align32(context * a),
                                                   plan_ltx25_time_block(cfg, limits.frames, limits.a_tokens, nullptr, time));
    const uint64_t head_io = detail::checked_sum(ltx25_align32(vt * detail::to_u64(cfg.video_channels)),
                                                 ltx25_align32(at * detail::to_u64(cfg.audio_dim())),
                                                 ltx25_align32((detail::to_u64(limits.frames) + at + 4) * detail::to_u64(cfg.time_dim)),
                                                 2 * ltx25_align32(context * v / 2), 2 * ltx25_align32(context * a / 2));
    return {detail::checked_sum(plan_ltx25_scratch(cfg.block, block_limits, nullptr, av_scratch), rope, common_io),
            detail::checked_add(head_io, plan_ltx25_head_scratch(cfg, limits.frames, limits.a_tokens, ct, limits.ff_rows, nullptr, head))};
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25ModelGpuOps : Ltx25GpuOps {
    void silu(const uint16_t* x, uint16_t* out, int rows, int dim) { vid::launch_silu(q_, x, out, rows, dim); }
    void rms_norm_to(const uint16_t* x, uint16_t* out, int tokens, int dim, float eps) {
        vid::launch_rms_norm<uint16_t>(q_, x, nullptr, out, tokens, dim, eps);
    }
    void layer_norm(uint16_t* x, int tokens, int dim, float eps) { vid::launch_layer_norm<uint16_t>(q_, x, x, tokens, dim, eps); }
    void copy(uint16_t* dst, const uint16_t* src, size_t elems) { q_.memcpy(dst, src, elems * 2); }
};

enum class Ltx25Hop {
    HostStaged,     // through one pageable host buffer; works with separate contexts
    PeerToPeer,     // card to card; needs one shared context and peer access between the cards
};

struct Ltx25PipelineOptions {
    std::vector<int> split;                                 // blocks per card; empty takes ltx25_default_split()
    Ltx25Hop hop = Ltx25Hop::HostStaged;
    bool prepack = true;
    size_t upload_chunk = kLtx25UploadChunk;
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;        // per card
    // Large products run on the 256-GRF kernels of xe2_video_l0_gemm.hpp (opt-in; default false because 128-GRF ESIMD is
    // faster end-to-end on LTX 2.5 M=304..1216 shapes in Wave-58C, 5.14 s vs 5.20 s at exact 0-ULP parity).
    bool use_l0_256grf_gemm = false;
};

// The model on 1 to 6 in-order queues, one per card. The cards run one after another: more of them hold a larger model, they
// do not make one clip faster. 48 blocks take 34.6 GiB, so the full checkpoint needs at least two 32 GB cards.
//
// The constructor allocates all card memory after checking every card; forward() allocates nothing. Not thread-safe.
class Ltx25PipelineModel {
public:
    Ltx25PipelineModel(const std::vector<sycl::queue>& queues, const SingleSafetensorsFile& file, const Ltx25ModelLimits& limits,
                       const Ltx25ModelConfig& config = {}, const Ltx25PipelineOptions& options = {})
        : cfg_(config), limits_(limits), hop_(options.hop) {
        cfg_.validate();
        const int n = static_cast<int>(std::min<size_t>(queues.size(), kLtx25MaxCards + 1));
        const std::vector<int> split = options.split.empty() ? ltx25_default_split(n, cfg_.block.n_blocks) : options.split;
        check_ltx25_split(split, n, cfg_.block.n_blocks);
        context_limit_ = ltx25_context_tokens(cfg_, limits_.text_tokens);
        block_limits_ = {limits_.v_tokens, limits_.a_tokens, context_limit_, context_limit_, limits_.ff_rows};
        check_ltx25_limits(block_limits_);
        if (limits_.a_tokens < 1 || limits_.frames < 1 || limits_.frames > limits_.v_tokens)
            throw std::invalid_argument("Ltx25PipelineModel: bad clip limits");
        if (options.upload_chunk == 0 || options.upload_chunk > kLtx25UploadChunk)
            throw std::invalid_argument("Ltx25PipelineModel: upload_chunk must be in (0, 16 MiB]");
        for (const sycl::queue& q : queues)
            if (!q.is_in_order()) throw std::invalid_argument("Ltx25PipelineModel: the queues must be in-order");
        const std::string prefix = check_ltx25_schema(file, cfg_).prefix;
        const auto layout = options.prepack ? vid::WeightLayout::Vnni16 : vid::WeightLayout::RowMajor;
        check_memory(queues, split, layout, options);
        if (hop_ == Ltx25Hop::PeerToPeer) peer_guard_.enable(queues);

        for (int i = 0, first = 0; i < n; first += split[static_cast<size_t>(i)], ++i) {
            cards_.push_back(std::make_unique<Card>(queues[static_cast<size_t>(i)]));
            Card& card = *cards_.back();
            card.first = first;
            card.end = first + split[static_cast<size_t>(i)];
            if (options.use_l0_256grf_gemm && card.l0_owner.init(card.q)) card.l0_gemm = &card.l0_owner;
            card.post_free.armed = true;
            card.io ={card.q, static_cast<size_t>(plan_io(i == 0, nullptr, card))};
            plan_io(i == 0, card.io.get(), card);
            if (i == 0) load_non_block(file, prefix, layout, options.upload_chunk);
            Ltx25AvRunnerOptions ro;
            ro.prepack = options.prepack;
            ro.upload_chunk = options.upload_chunk;
            ro.vram_reserve_bytes = options.vram_reserve_bytes;
            ro.l0_gemm = card.l0_gemm;
            card.runner = std::make_unique<Ltx25AvBlockRunner>(card.q, file, card.first, card.end, block_limits_, cfg_.block, ro);
        }
        Card& head = *cards_[0];
        head.q.fill(head_.zeros, uint16_t{0}, width(std::max(V(), A())));
        head.q.fill(head_.ones, f32_to_bf16(1.0f), width(std::max(V(), A())));
        head.q.wait_and_throw();

        // The host side of every copy that is not a weight.
        Ltx25TimeBlock unused;
        const size_t streams = width(limits_.v_tokens) * width(V()) + width(limits_.a_tokens) * width(A());
        const size_t inputs = width(limits_.v_tokens) * width(cfg_.video_channels) + width(limits_.a_tokens) * width(cfg_.audio_dim()) +
                              width(limits_.frames + limits_.a_tokens + 4) * width(cfg_.time_dim);
        const size_t context = width(context_limit_) * width(V() + A());
        const size_t time = static_cast<size_t>(plan_ltx25_time_block(cfg_, limits_.frames, limits_.a_tokens, nullptr, unused));
        stage_owner_ = std::make_unique<std::vector<uint16_t>>(std::max({streams, inputs, context, time}));
    }

    // Last card first, after every queue is idle: a peer copy may touch two cards.
    // If any drain fails, quarantine all device allocations AND host staging so neither is freed under a live queue/DMA.
    ~Ltx25PipelineModel() {
        const bool ok = drain_all() && !peer_drain_failed_;
        if (!ok) {
            for (const auto& card : cards_) {
                card->non_block.leak();
                card->io.leak();
                if (card->runner) card->runner->quarantine();
                card->post_free.armed = false;
            }
            (void)stage_owner_.release();
        }
        while (!cards_.empty()) cards_.pop_back();
    }
    Ltx25PipelineModel(const Ltx25PipelineModel&) = delete;
    Ltx25PipelineModel& operator=(const Ltx25PipelineModel&) = delete;

    const Ltx25ModelConfig& config() const { return cfg_; }
    int cards() const { return static_cast<int>(cards_.size()); }
    std::pair<int, int> card_blocks(int card) const {
        const Card& c = *cards_.at(static_cast<size_t>(card));
        return {c.first, c.end};
    }
    // Cards whose large products run on the 256-GRF kernels, and the products launched there so far on all cards.
    int l0_gemm_cards() const {
        int n = 0;
        for (const auto& card : cards_) n += card->l0_gemm && card->l0_gemm->available() ? 1 : 0;
        return n;
    }
    uint64_t l0_gemm_launches() const {
        uint64_t n = 0;
        for (const auto& card : cards_) n += card->l0_gemm ? card->l0_gemm->launches() : uint64_t{0};
        return n;
    }
    bool drain_failed() const noexcept { return drain_failed_; }
    // Bytes that cross between two cards for one hop of the current clip.
    uint64_t hop_bytes() const { return 2 * (detail::to_u64(clip_.video_tokens()) * width(V()) + detail::to_u64(clip_.audio_tokens) * width(A())); }

    // Runs both connectors on card 0 and copies the contexts to every card. Returns milliseconds.
    double set_text(const Ltx25TextStates& text) {
        if (drain_failed_) throw std::runtime_error("Ltx25PipelineModel: poisoned after an earlier drain failure");
        text.check(cfg_);
        const int tokens = ltx25_context_tokens(cfg_, text.tokens);
        if (tokens > context_limit_) throw std::invalid_argument("Ltx25PipelineModel: the text exceeds the limits");
        const auto start = Clock::now();
        const DrainAll drain{*this};
        context_tokens_ = 0;        // in case something below throws
        Card& head = *cards_[0];
        Ltx25ModelGpuOps ops{{head.q, head.l0_gemm}};
        const auto run = [&](const Ltx25ConnectorWeights& w, int heads, int head_dim, std::span<const float> states, uint16_t* x,
                             const Ltx25RopeView& rope) {
            const vid::RopeTable<uint16_t> table = build_ltx25_connector_rope(cfg_, tokens, heads, head_dim);
            ScopedHostStage<uint16_t> rope_stage(table.cos.size() + table.sin.size(), {&head.q});
            std::copy(table.cos.begin(), table.cos.end(), rope_stage.data());
            std::copy(table.sin.begin(), table.sin.end(), rope_stage.data() + table.cos.size());
            std::transform(states.begin(), states.end(), stage_owner_->begin(), f32_to_bf16);
            head.q.memcpy(x, stage_owner_->data(), states.size() * 2);
            // The views are const for the kernels; the memory is this object's own.
            head.q.memcpy(const_cast<uint16_t*>(rope.cos), rope_stage.data(), table.cos.size() * 2);
            head.q.memcpy(const_cast<uint16_t*>(rope.sin), rope_stage.data() + table.cos.size(), table.sin.size() * 2);
            head.q.wait_and_throw();
            run_ltx25_connector(ops, cfg_, w, non_block_.layout, heads, head_dim, x, text.tokens, tokens, rope, head_);
            head.q.wait_and_throw();
        };
        run(non_block_.v_connector, cfg_.block.v_heads, cfg_.block.v_head_dim, text.video, head.v_context, v_connector_rope_);
        run(non_block_.a_connector, cfg_.block.a_heads, cfg_.block.a_head_dim, text.audio, head.a_context, a_connector_rope_);
        if (!drain_ltx25_l0(head.l0_gemm)) {
            drain_failed_ = true;
            throw std::runtime_error("Ltx25PipelineModel: L0 GEMM drain failed in set_text()");
        }
        for (size_t i = 1; i < cards_.size(); ++i)
            transfer(head, *cards_[i], {{head.v_context, cards_[i]->v_context, width(tokens) * width(V())},
                                        {head.a_context, cards_[i]->a_context, width(tokens) * width(A())}});
        context_tokens_ = tokens;
        return ms_since(start);
    }

    // The contexts of set_text(), read back from a card.
    Ltx25ContextHost read_context(int card = 0) {
        if (drain_failed_) throw std::runtime_error("Ltx25PipelineModel: poisoned after an earlier drain failure");
        if (context_tokens_ == 0) throw std::logic_error("Ltx25PipelineModel: set_text() first");
        Card& c = *cards_.at(static_cast<size_t>(card));
        const size_t v_elems = width(context_tokens_) * width(V());
        const size_t a_elems = width(context_tokens_) * width(A());
        Ltx25ContextHost out{context_tokens_, std::vector<uint16_t>(v_elems), std::vector<uint16_t>(a_elems)};
        ScopedHostStage<uint16_t> stage(v_elems + a_elems, {&c.q});
        c.q.memcpy(stage.data(), c.v_context, v_elems * 2);
        c.q.memcpy(stage.data() + v_elems, c.a_context, a_elems * 2);
        c.q.wait_and_throw();
        std::memcpy(out.video.data(), stage.data(), v_elems * 2);
        std::memcpy(out.audio.data(), stage.data() + v_elems, a_elems * 2);
        return out;
    }

    // Builds the RoPE tables of a clip shape on every card. They stay until the next call.
    void set_clip(const Ltx25ClipShape& clip) {
        if (drain_failed_) throw std::runtime_error("Ltx25PipelineModel: poisoned after an earlier drain failure");
        clip.validate();
        if (clip.frames > limits_.frames || clip.video_tokens() > limits_.v_tokens || clip.audio_tokens > limits_.a_tokens)
            throw std::invalid_argument("Ltx25PipelineModel: the clip exceeds the limits");
        clip_ = {};
        const Ltx25RopeHost rope = build_ltx25_rope(cfg_.block, clip.frames, clip.height, clip.width, clip.audio_tokens, clip.fps);
        for (const auto& card : cards_) card->runner->set_rope(rope);
        clip_ = clip;
    }

    // One pass through all blocks. Latents and velocities are FP32 in the layout of run_ltx25_full_cpu_ref(). The timing is
    // overwritten by the next call.
    const Ltx25StepTiming& forward(std::span<const float> v_latent, std::span<const float> a_latent, const Ltx25Sigmas& sigmas,
                                   std::span<float> v_velocity, std::span<float> a_velocity) {
        if (drain_failed_) throw std::runtime_error("Ltx25PipelineModel: poisoned after an earlier drain failure");
        if (clip_.frames == 0 || context_tokens_ == 0) throw std::logic_error("Ltx25PipelineModel: set_text() and set_clip() first");
        check_ltx25_sigmas(sigmas, clip_);
        const size_t v_elems = clip_.video_elems(cfg_), a_elems = clip_.audio_elems(cfg_);
        if (v_latent.size() != v_elems || v_velocity.size() != v_elems || a_latent.size() != a_elems || a_velocity.size() != a_elems)
            throw std::invalid_argument("Ltx25PipelineModel: the latents do not match the clip shape");
        const int vm = clip_.video_tokens(), am = clip_.audio_tokens;
        const int vr = static_cast<int>(sigmas.video.size()), ar = static_cast<int>(sigmas.audio.size());
        const DrainAll drain{*this};
        Card& head = *cards_[0];
        Ltx25ModelGpuOps ops{{head.q, head.l0_gemm}};
        timing_ = {};
        timing_.cards = cards();
        const bool prof_on = head.q.has_property<sycl::property::queue::enable_profiling>();
        std::optional<sycl::event> step_b0, prep_b0, prep_b1, out_b0, out_b1;
        if (prof_on) { step_b0 = head.q.ext_oneapi_submit_barrier(); prep_b0 = head.q.ext_oneapi_submit_barrier(); }
        const auto start = Clock::now();
        auto mark = start;
        const auto lap = [&] {
            const auto now = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
            return ms;
        };

        uint16_t* const emb = stage_owner_->data() + v_elems + a_elems;
        ltx25_patchify_video(v_latent, cfg_.video_channels, stage_owner_->data());
        ltx25_patchify_audio(a_latent, cfg_.audio_channels, cfg_.audio_bins, stage_owner_->data() + v_elems);
        ltx25_time_inputs(cfg_, sigmas, emb);
        head.q.memcpy(v_tokens_, stage_owner_->data(), v_elems * 2);
        head.q.memcpy(a_tokens_, stage_owner_->data() + v_elems, a_elems * 2);
        head.q.memcpy(time_input_, emb, width(vr + ar + 4) * width(cfg_.time_dim) * 2);
        head.q.wait_and_throw();
        Ltx25TimeBlock time;
        const size_t time_elems = static_cast<size_t>(plan_ltx25_time_block(cfg_, vr, ar, head.time, time));
        run_ltx25_time(ops, cfg_, non_block_, time_input_, vr, ar, head_, time);
        run_ltx25_input(ops, cfg_, non_block_, v_tokens_, a_tokens_, vm, am, clip_.tokens_per_frame(), head_, head.vx, head.ax);
        if (!drain_ltx25_l0(head.l0_gemm)) {
            drain_failed_ = true;
            throw std::runtime_error("Ltx25PipelineModel: L0 GEMM drain failed in forward() prepare");
        }
        if (prof_on) prep_b1 = head.q.ext_oneapi_submit_barrier();
        head.q.wait_and_throw();
        if (prof_on) {
            bool ok = false;
            timing_.dev_prepare_ms = prof_span_ms(prep_b0, prep_b1, &ok);
            if (!ok) ++timing_.dev_incomplete_steps;
        }
        timing_.prepare_ms = lap();

        for (size_t i = 1; i < cards_.size(); ++i) transfer(head, *cards_[i], {{head.time, cards_[i]->time, time_elems}}, prof_on ? &timing_.dev_broadcast_ms : nullptr, &timing_.dev_incomplete_steps);
        timing_.broadcast_ms = lap();

        for (size_t i = 0; i < cards_.size(); ++i) {
            Card& card = *cards_[i];
            plan_ltx25_time_block(cfg_, vr, ar, card.time, time);
            card.runner->run(ltx25_block_inputs(clip_, context_tokens_, vr, ar, card.vx, card.ax, card.v_context, card.a_context, time));
            if (prof_on) {
                const Ltx25BlockDevProf& bd = card.runner->dev_prof_last();
                timing_.dev_self_attn_ms += bd.self_attn_ms;
                timing_.dev_text_attn_ms += bd.text_attn_ms;
                timing_.dev_cross_attn_ms += bd.cross_attn_ms;
                timing_.dev_ffn_ms += bd.ffn_ms;
                timing_.dev_incomplete_steps += bd.incomplete_steps;
            }
            timing_.blocks_ms[i] = lap();
            if (cards_.size() == 1) break;
            Card& next = *cards_[(i + 1) % cards_.size()];
            transfer(card, next, {{card.vx, next.vx, width(vm) * width(V())}, {card.ax, next.ax, width(am) * width(A())}}, prof_on ? &timing_.dev_hop_ms : nullptr, &timing_.dev_incomplete_steps);
            timing_.hop_ms[i] = lap();
            ++timing_.hops;
        }

        if (prof_on) out_b0 = head.q.ext_oneapi_submit_barrier();
        run_ltx25_output(ops, cfg_, non_block_, head.vx, head.ax, vm, am, vr, ar, head_, v_tokens_, a_tokens_);
        if (!drain_ltx25_l0(head.l0_gemm)) {
            drain_failed_ = true;
            throw std::runtime_error("Ltx25PipelineModel: L0 GEMM drain failed in forward() output");
        }
        head.q.memcpy(stage_owner_->data(), v_tokens_, v_elems * 2);
        head.q.memcpy(stage_owner_->data() + v_elems, a_tokens_, a_elems * 2);
        if (prof_on) out_b1 = head.q.ext_oneapi_submit_barrier();
        head.q.wait_and_throw();
        if (prof_on) {
            bool ok_out = false, ok_total = false;
            timing_.dev_output_ms = prof_span_ms(out_b0, out_b1, &ok_out);
            timing_.dev_total_ms = prof_span_ms(step_b0, out_b1, &ok_total);
            if (!ok_out) ++timing_.dev_incomplete_steps;
            if (!ok_total) ++timing_.dev_incomplete_steps;
        }
        ltx25_unpatchify_video(stage_owner_->data(), cfg_.video_channels, v_velocity);
        ltx25_unpatchify_audio(stage_owner_->data() + v_elems, cfg_.audio_channels, cfg_.audio_bins, a_velocity);
        timing_.output_ms = lap();
        timing_.total_ms = std::chrono::duration<double, std::milli>(mark - start).count();
        return timing_;
    }

    // One stage: every step of `sigmas` on the current clip, in place. Appends one timing per step.
    void denoise(std::span<float> video, std::span<float> audio, std::span<const float> sigmas, const Ltx25DenoiseOptions& options = {},
                 std::vector<Ltx25StepTiming>* timings = nullptr) {
        if (timings) timings->reserve(timings->size() + sigmas.size());
        ltx25_denoise(
            [&](int, std::span<const float> v, std::span<const float> a, float sigma, std::span<float> v_out, std::span<float> a_out) {
                const std::span<const float> one(&sigma, 1);
                const Ltx25StepTiming& t = forward(v, a, {one, one}, v_out, a_out);
                if (timings) timings->push_back(t);
            },
            video, audio, sigmas, options, work_);
    }

    // Both distilled stages, 8 + 3 steps. `next_stage` runs in between: it must upscale stage A's result and put the noisy
    // start latents of stage B (flow_add_noise at SIGMAS_B[0]) into video_b and audio_b.
    std::vector<Ltx25StepTiming> denoise_8plus3(const Ltx25ClipShape& clip_a, std::span<float> video_a, std::span<float> audio_a,
                                                const Ltx25ClipShape& clip_b, std::span<float> video_b, std::span<float> audio_b,
                                                const std::function<void()>& next_stage, const Ltx25DenoiseOptions& options_a = {},
                                                const Ltx25DenoiseOptions& options_b = {}) {
        if (!next_stage) throw std::invalid_argument("Ltx25PipelineModel: denoise_8plus3 needs a next_stage function");
        std::vector<Ltx25StepTiming> timings;
        timings.reserve(kLtx25StepsA + kLtx25StepsB + 2);
        set_clip(clip_a);
        denoise(video_a, audio_a, SIGMAS_A, options_a, &timings);
        next_stage();
        set_clip(clip_b);
        denoise(video_b, audio_b, SIGMAS_B, options_b, &timings);
        return timings;
    }

private:
    using Clock = std::chrono::steady_clock;

    struct Card {
        explicit Card(const sycl::queue& queue) : q(queue) {}
        sycl::queue q;
        int first = 0, end = 0;
        uint16_t *vx = nullptr, *ax = nullptr, *v_context = nullptr, *a_context = nullptr, *time = nullptr;
        PostFreeDrain post_free;                    // before the allocations: runs after they are freed
        DevAlloc<uint16_t> non_block, io;
        Ltx25L0Gemm l0_owner;                       // after the queue and the allocations: waits and goes before either does
        Ltx25L0Gemm* l0_gemm = nullptr;             // &l0_owner, or null for the ESIMD kernels only
        std::unique_ptr<Ltx25AvBlockRunner> runner;
        QueueDrain drain{q};                        // last member: destroyed first
    };
    struct DrainAll {
        Ltx25PipelineModel& m;
        ~DrainAll() { m.drain_all(); }
    };
    struct Move {
        const uint16_t* src;
        uint16_t* dst;
        size_t elems;
    };

    int V() const { return cfg_.block.v_dim(); }
    int A() const { return cfg_.block.a_dim(); }
    static size_t width(int v) { return static_cast<size_t>(v); }
    static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    bool drain_all() noexcept {
        bool ok = true;
        for (const auto& card : cards_) {
            if (!drain_ltx25_l0(card->l0_gemm)) ok = false;
            if (!QueueDrain::drain(card->q)) ok = false;
        }
        if (!ok) drain_failed_ = true;
        return ok;
    }

    static double prof_span_ms(const std::optional<sycl::event>& a, const std::optional<sycl::event>& b, bool* ok_out = nullptr) noexcept {
        if (ok_out) *ok_out = false;
        if (!a || !b) return 0.0;
        uint64_t ta = 0, tb = 0;
        try {
            ta = a->get_profiling_info<sycl::info::event_profiling::command_start>();
            tb = b->get_profiling_info<sycl::info::event_profiling::command_end>();
        } catch (...) {
            return 0.0;         // only timestamp query failures are recoverable as missing measurements
        }
        if (tb < ta) return 0.0;
        if (ok_out) *ok_out = true;
        return static_cast<double>(tb - ta) * 1e-6;
    }

    // Both queues are idle before and after.
    void transfer(Card& from, Card& to, std::initializer_list<Move> moves, double* dev_ms_out = nullptr,
                  uint64_t* missing_out = nullptr) {
        const bool prof_from = dev_ms_out && from.q.has_property<sycl::property::queue::enable_profiling>();
        const bool prof_to = dev_ms_out && to.q.has_property<sycl::property::queue::enable_profiling>();
        const auto add_span = [](double* dst, uint64_t* miss, const std::optional<sycl::event>& a, const std::optional<sycl::event>& b) {
            bool ok = false;
            const double ms = prof_span_ms(a, b, &ok);
            if (ok) { if (dst) *dst += ms; }
            else if (miss) ++*miss;
        };
        if (hop_ == Ltx25Hop::PeerToPeer) {
            std::optional<sycl::event> p0, p1;
            try {
                if (prof_from) p0 = from.q.ext_oneapi_submit_barrier();
                for (const Move& m : moves) from.q.memcpy(m.dst, m.src, m.elems * 2);
                if (prof_from) p1 = from.q.ext_oneapi_submit_barrier();
                from.q.wait_and_throw();
                if (prof_from) add_span(dev_ms_out, missing_out, p0, p1);
            } catch (...) {
                const bool df = QueueDrain::drain(from.q);
                const bool dt = QueueDrain::drain(to.q);
                if (!df || !dt) peer_drain_failed_ = true;
                throw;
            }
            return;
        }
        std::optional<sycl::event> d0, d1, h0, h1;
        try {
            if (prof_from) d0 = from.q.ext_oneapi_submit_barrier();
            size_t at = 0;
            for (const Move& m : moves) {
                from.q.memcpy(stage_owner_->data() + at, m.src, m.elems * 2);
                at += m.elems;
            }
            if (prof_from) d1 = from.q.ext_oneapi_submit_barrier();
            from.q.wait_and_throw();
            if (prof_from) add_span(dev_ms_out, missing_out, d0, d1);
            if (prof_to) h0 = to.q.ext_oneapi_submit_barrier();
            at = 0;
            for (const Move& m : moves) {
                to.q.memcpy(m.dst, stage_owner_->data() + at, m.elems * 2);
                at += m.elems;
            }
            if (prof_to) h1 = to.q.ext_oneapi_submit_barrier();
            to.q.wait_and_throw();
            if (prof_to) add_span(dev_ms_out, missing_out, h0, h1);
        } catch (...) {
            const bool df = QueueDrain::drain(from.q);
            const bool dt = QueueDrain::drain(to.q);
            if (!df || !dt) peer_drain_failed_ = true;
            throw;
        }
    }

    // Validates all pairs before enabling any, tracks enabled pairs, and disables them in reverse order on teardown.
    struct PeerAccessGuard {
        std::vector<std::pair<sycl::device, sycl::device>> enabled;
        PeerAccessGuard() = default;
        PeerAccessGuard(const PeerAccessGuard&) = delete;
        PeerAccessGuard& operator=(const PeerAccessGuard&) = delete;
        ~PeerAccessGuard() noexcept {
            for (auto it = enabled.rbegin(); it != enabled.rend(); ++it) {
                try {
                    it->first.ext_oneapi_disable_peer_access(it->second);
                } catch (...) {
                }
            }
        }
        void enable(const std::vector<sycl::queue>& queues) {
            for (size_t i = 0; i < queues.size(); ++i)
                for (size_t j = 0; j < queues.size(); ++j) {
                    if (queues[i].get_context() != queues[j].get_context())
                        throw std::invalid_argument("Ltx25PipelineModel: peer-to-peer hops need queues on one shared context");
                    sycl::device a = queues[i].get_device();
                    const sycl::device b = queues[j].get_device();
                    if (a == b) continue;
                    if (!a.ext_oneapi_can_access_peer(b))
                        throw std::runtime_error("Ltx25PipelineModel: the cards cannot access each other's memory");
                }
            for (size_t i = 0; i < queues.size(); ++i)
                for (size_t j = 0; j < queues.size(); ++j) {
                    sycl::device a = queues[i].get_device();
                    const sycl::device b = queues[j].get_device();
                    if (a == b) continue;
                    a.ext_oneapi_enable_peer_access(b);
                    enabled.emplace_back(a, b);
                }
        }
    };

    // Returns the elements of a card's buffers other than weights and the runner's own; with a base also places them.
    uint64_t plan_io(bool is_head, uint16_t* base, Card& card) {
        const uint64_t vt = detail::to_u64(limits_.v_tokens), at = detail::to_u64(limits_.a_tokens), ct = detail::to_u64(context_limit_);
        const uint64_t v = detail::to_u64(V()), a = detail::to_u64(A());
        uint64_t total = 0;
        const auto take = [&](auto*& slot, uint64_t elems) {
            if (base) slot = base + total;
            total += ltx25_align32(elems);
        };
        Ltx25TimeBlock unused;
        take(card.vx, vt * v);
        take(card.ax, at * a);
        take(card.v_context, ct * v);
        take(card.a_context, ct * a);
        take(card.time, plan_ltx25_time_block(cfg_, limits_.frames, limits_.a_tokens, nullptr, unused));
        if (!is_head) return total;
        take(v_tokens_, vt * detail::to_u64(cfg_.video_channels));
        take(a_tokens_, at * detail::to_u64(cfg_.audio_dim()));
        take(time_input_, (detail::to_u64(limits_.frames) + at + 4) * detail::to_u64(cfg_.time_dim));
        for (const uint16_t** slot : {&v_connector_rope_.cos, &v_connector_rope_.sin}) take(*slot, ct * v / 2);
        for (const uint16_t** slot : {&a_connector_rope_.cos, &a_connector_rope_.sin}) take(*slot, ct * a / 2);
        return total + plan_ltx25_head_scratch(cfg_, limits_.frames, limits_.a_tokens, context_limit_, limits_.ff_rows,
                                               base ? base + total : nullptr, head_);
    }

    // Everything each card will hold, against its free memory, before the first allocation. Queues on one card add up.
    void check_memory(const std::vector<sycl::queue>& queues, const std::vector<int>& split, vid::WeightLayout layout,
                      const Ltx25PipelineOptions& options) {
        const Ltx25ModelWorkspace workspace = plan_ltx25_model_workspace(limits_, cfg_);
        const uint64_t block = ltx25_av_block_elems(cfg_.block, layout);
        std::vector<uint64_t> bytes;
        for (size_t i = 0; i < queues.size(); ++i) {
            const uint64_t elems = detail::checked_sum(detail::checked_mul(block, detail::to_u64(split[i])), workspace.card,
                                                       i == 0 ? workspace.head_extra : uint64_t{0},
                                                       i == 0 ? ltx25_non_block_elems(cfg_, layout) : uint64_t{0});
            bytes.push_back(detail::checked_mul(elems, 2));
        }
        for (size_t i = 0; i < queues.size(); ++i) {
            uint64_t need = options.prepack ? options.upload_chunk : 0;
            bool first = true;
            for (size_t j = 0; j < queues.size(); ++j) {
                if (!(queues[j].get_device() == queues[i].get_device())) continue;
                first = first && j >= i;
                need = detail::checked_add(need, bytes[j]);
            }
            if (first) require_free_vram(queues[i], need, options.vram_reserve_bytes);
        }
    }

    void load_non_block(const SingleSafetensorsFile& file, const std::string& prefix, vid::WeightLayout layout, size_t chunk) {
        Card& head = *cards_[0];
        head.non_block = {head.q, static_cast<size_t>(ltx25_non_block_elems(cfg_, layout))};
        ScopedHostStage<std::byte> host_stage(chunk, {&head.q});
        DevAlloc<uint16_t> staging;
        if (layout == vid::WeightLayout::Vnni16) staging = {head.q, chunk / 2};
        non_block_.layout = layout;
        detail::load_ltx25_tensors(file, prefix, ltx25_non_block_tensors(cfg_, non_block_), layout, chunk, head.non_block.get(),
                                   [&](uint16_t* dst, const Ltx25BlockTensor& e, bool pack, int first, int rows, const std::byte* src) {
                                       const size_t cols = width(e.cols);
                                       const size_t bytes = width(rows) * cols * 2;
                                       std::memcpy(host_stage.data(), src, bytes);
                                       head.q.memcpy(pack ? staging.get() : dst + width(first) * cols, host_stage.data(), bytes);
                                       head.q.wait_and_throw();
                                       if (!pack) return;
                                       vid::launch_pack_bf16_vnni(head.q, staging.get(), dst, first, rows, e.rows, e.cols);
                                       head.q.wait_and_throw();
                                   },
                                   [&] { (void)QueueDrain::drain(head.q); });
    }

    Ltx25ModelConfig cfg_;
    Ltx25ModelLimits limits_;
    Ltx25AvLimits block_limits_;
    Ltx25Hop hop_;
    int context_limit_ = 0, context_tokens_ = 0;
    bool peer_drain_failed_ = false;
    bool drain_failed_ = false;
    Ltx25ClipShape clip_;
    Ltx25StepTiming timing_;
    Ltx25DenoiseWork work_;
    // On card 0.
    Ltx25NonBlockWeights non_block_;
    Ltx25HeadScratch head_;
    Ltx25RopeView v_connector_rope_, a_connector_rope_;
    uint16_t *v_tokens_ = nullptr, *a_tokens_ = nullptr, *time_input_ = nullptr;    // latents in, velocities out; sinusoids
    std::unique_ptr<std::vector<uint16_t>> stage_owner_;                            // host side of copies; quarantined on drain failure
    PeerAccessGuard peer_guard_;                                                    // before cards_: disabled after cards drain and free
    std::vector<std::unique_ptr<Card>> cards_;
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
