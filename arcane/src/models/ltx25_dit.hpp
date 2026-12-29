#pragma once
// models/ltx25_dit.hpp — the LTX 2.5 audio-video transformer block (BasicAVTransformerBlock): 84 tensors, one CPU
// reference and one Xe2 runner that share a single description of the block.
//
// Verified against comfy/ldm/lightricks/{model,av_model,symmetric_patchifier}.py at the revision named in ltx25_types.hpp,
// comfy-kitchen 0.2.33 (rms_adaln, apply_rope_split_half) and data/native-block-header-census.json:
//   sites      video self, video text, audio self, audio text, audio-to-video, video-to-audio, video FF, audio FF, in that
//              order. Every site reads the stream the previous one updated.
//   AdaLN      rms_norm(x, eps 1e-6) * (1 + scale) + shift. Parameters are learned table + timestep embedding, in BF16.
//              scale_shift_table rows: 0..2 shift, scale, gate of self attention; 3..5 of the FF; 6..8 of text attention.
//              scale_shift_table_a2v_ca_* rows have scale BEFORE shift: 0, 1 for audio-to-video; 2, 3 for video-to-audio;
//              4 is the gate (the video table's for audio-to-video, the audio table's for video-to-audio).
//   text       context * (1 + scale) + shift, without a norm, from prompt_scale_shift_table (0 shift, 1 scale).
//   attention  q_norm and k_norm span ALL heads (weighted RMSNorm over heads * head_dim, eps 1e-5); V has no norm. RoPE
//              follows the norms; text attention has none. Every head's output is multiplied by 2 * sigmoid(gate logit),
//              not by the sigmoid; the logits come from the modulated query input.
//   cross      audio-to-video and video-to-audio attend with the AUDIO heads (32 x 64), time-only RoPE at the middle of
//              each token, video times for video tokens and audio times for audio tokens.
//   FF         gelu_tanh, 4x. The video FF has no bias and the audio FF has one.
//   residual   x + y * gate with one rounding, except text attention, which rounds y * gate first.
//   norms      12 weighted q/k norms and 10 modulated ones per block. (The "15" of the lab's FX census counts the 12 plus
//              the 3 audio norms that graph did not fuse.)
//   dtypes     the six tables are stored F32 and cast to BF16 before use, everything else is BF16.
// Not supported: attention masks, guide tokens, the STG value passthrough, and batches of more than one clip.

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include "kernels/video/xe2_video_l0_gemm.hpp"
#include "kernels/video/xe2_video_ops.hpp"
#include "ltx25_loader.hpp"

namespace b70::ltx25 {

namespace vid = b70::kernels::video;

// Cached B70_PROF gate (1/true/yes/on, case-insensitive, default false). Defined in ltx25_dit_tu.cpp; no env reads here.
bool ltx25_dev_prof_enabled() noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25AvBlockConfig {
    int n_blocks = 48;
    int v_heads = 32, v_head_dim = 128, v_context_dim = 4096;
    int a_heads = 32, a_head_dim = 64, a_context_dim = 2048;
    int ff_mult = 4;
    bool ff_bias = false, audio_ff_bias = true;
    float ada_eps = 1e-6f, qk_eps = 1e-5f;

    // RoPE. The defaults are ComfyUI's constructor defaults; the checkpoint's own values are in its metadata, which
    // ltx25_av_config_from_metadata() reads.
    std::array<double, 3> video_max_pos = {20.0, 2048.0, 2048.0};
    double audio_max_pos = 20.0;
    std::array<int, 3> video_cell = {8, 32, 32};
    bool causal_first_frame = false;
    bool middle_positions = false;          // of the two self attentions; the cross attentions always use the middle
    vid::RopeGridPrecision rope_grid = vid::RopeGridPrecision::Fp32;

    int v_dim() const { return detail::checked_int_mul(v_heads, v_head_dim); }
    int a_dim() const { return detail::checked_int_mul(a_heads, a_head_dim); }
    int v_ff() const { return detail::checked_int_mul(v_dim(), ff_mult); }
    int a_ff() const { return detail::checked_int_mul(a_dim(), ff_mult); }

    void validate() const {
        for (const int v : {n_blocks, v_heads, v_head_dim, v_context_dim, a_heads, a_head_dim, a_context_dim, ff_mult})
            if (v <= 0) throw std::invalid_argument("Ltx25AvBlockConfig: sizes must be positive");
        if (v_head_dim % 2 != 0 || a_head_dim % 2 != 0)
            throw std::invalid_argument("Ltx25AvBlockConfig: head dimensions must be even");
        // The prompt tables are as wide as the streams and are applied to the contexts.
        if (v_context_dim != v_dim() || a_context_dim != a_dim())
            throw std::invalid_argument("Ltx25AvBlockConfig: each text context must be as wide as its stream");
        if (!(std::isfinite(ada_eps) && ada_eps > 0.0f && std::isfinite(qk_eps) && qk_eps > 0.0f))
            throw std::invalid_argument("Ltx25AvBlockConfig: epsilons must be positive");
        for (const double m : video_max_pos)
            if (!(std::isfinite(m) && m > 0.0)) throw std::invalid_argument("Ltx25AvBlockConfig: video_max_pos must be finite and positive");
        if (!(std::isfinite(audio_max_pos) && audio_max_pos > 0.0))
            throw std::invalid_argument("Ltx25AvBlockConfig: audio_max_pos must be finite and positive");
        for (const int cell : video_cell)
            if (cell <= 0 || cell > 4096) throw std::invalid_argument("Ltx25AvBlockConfig: video_cell must be in [1, 4096]");
        // Bounds every product below, and the scale tables' nine rows.
        for (const int64_t d : {int64_t{v_heads} * v_head_dim, int64_t{a_heads} * a_head_dim, int64_t{v_context_dim},
                                int64_t{a_context_dim}, int64_t{v_heads} * v_head_dim * ff_mult,
                                int64_t{a_heads} * a_head_dim * ff_mult})
            if (d > (1 << 20)) throw std::invalid_argument("Ltx25AvBlockConfig: a dimension is too large");
    }
};

// Reads the "config" metadata entry the way ComfyUI's model_detection.py does. Throws when the file has none, and when the
// model is not one this header implements (interleaved RoPE, no gates, no text AdaLN).
inline Ltx25AvBlockConfig ltx25_av_config_from_metadata(const SingleSafetensorsFile& file) {
    const auto fail = [&](const std::string& what) { return std::runtime_error(file.path() + ": model config: " + what); };
    const auto entry = file.metadata().find("config");
    if (entry == file.metadata().end()) throw fail("the file has no config metadata");
    const JsonVal root = parse_json(entry->second);
    const JsonVal* t = root.find("transformer");
    if (!t || t->kind != JsonVal::Kind::Object) throw fail("no transformer section");

    using Kind = JsonVal::Kind;
    const auto as_number = [&](const JsonVal& v, const std::string& key) {
        if (v.kind != Kind::Int && v.kind != Kind::Double) throw fail(key + " is not a number");
        return v.kind == Kind::Int ? static_cast<double>(v.i) : v.d;
    };
    const auto integer = [&](const char* key, int fallback) {
        const JsonVal* v = t->find(key);
        if (!v) return fallback;
        if (v->kind != Kind::Int || v->i <= 0 || v->i > (1 << 20)) throw fail(std::string(key) + " is out of range");
        return static_cast<int>(v->i);
    };
    const auto flag = [&](const char* key, bool fallback) {
        const JsonVal* v = t->find(key);
        if (v && v->kind != Kind::Bool) throw fail(std::string(key) + " is not a boolean");
        return v ? v->b : fallback;
    };
    const auto text = [&](const char* key, const char* fallback) {
        const JsonVal* v = t->find(key);
        if (v && v->kind != Kind::String) throw fail(std::string(key) + " is not a string");
        return v ? v->s : std::string(fallback);
    };
    const auto array = [&](const char* key, size_t n) -> const JsonVal* {
        const JsonVal* v = t->find(key);
        if (v && (v->kind != Kind::Array || v->arr.size() != n)) throw fail(std::string(key) + " has the wrong shape");
        return v;
    };

    if (text("rope_type", "interleaved") != "split") throw fail("only split RoPE is supported");
    if (!flag("apply_gated_attention", false) || !flag("cross_attention_adaln", false))
        throw fail("the block needs gated attention and text AdaLN");
    Ltx25AvBlockConfig c;
    c.n_blocks = integer("num_layers", c.n_blocks);
    c.v_heads = integer("num_attention_heads", c.v_heads);
    c.v_head_dim = integer("attention_head_dim", c.v_head_dim);
    c.v_context_dim = integer("cross_attention_dim", c.v_context_dim);
    c.a_heads = integer("audio_num_attention_heads", c.a_heads);
    c.a_head_dim = integer("audio_attention_head_dim", c.a_head_dim);
    c.a_context_dim = integer("audio_cross_attention_dim", c.a_context_dim);
    c.ff_bias = flag("ff_bias", true);
    c.audio_ff_bias = flag("audio_ff_bias", true);
    c.causal_first_frame = flag("causal_temporal_positioning", false);
    c.middle_positions = flag("use_middle_indices_grid", false);
    const std::string precision = text("frequencies_precision", "float32");
    if (precision != "float32" && precision != "float64") throw fail("unknown frequencies_precision " + precision);
    c.rope_grid = precision == "float64" ? vid::RopeGridPrecision::Fp64 : vid::RopeGridPrecision::Fp32;
    if (const JsonVal* v = array("positional_embedding_max_pos", 3))
        for (size_t i = 0; i < 3; ++i) c.video_max_pos[i] = as_number(v->arr[i], "positional_embedding_max_pos");
    if (const JsonVal* v = array("audio_positional_embedding_max_pos", 1))
        c.audio_max_pos = as_number(v->arr[0], "audio_positional_embedding_max_pos");
    if (const JsonVal* v = array("vae_scale_factors", 3))
        for (size_t i = 0; i < 3; ++i) {
            const double n = as_number(v->arr[i], "vae_scale_factors");
            if (!(n >= 1.0 && n <= 4096.0) || n != std::floor(n)) throw fail("vae_scale_factors is out of range");
            c.video_cell[i] = static_cast<int>(n);
        }
    // positional_embedding_theta is not read: the reference stores it but always builds the tables with 10000.
    c.validate();
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Weights: 84 tensors per block
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25Linear {
    const uint16_t* w = nullptr;
    const uint16_t* b = nullptr;
};

struct Ltx25AttnWeights {
    Ltx25Linear q, k, v, out, gate;
    const uint16_t* q_norm = nullptr;
    const uint16_t* k_norm = nullptr;
};

// Pointers into one allocation, on the host or on a card. Every tensor is BF16; the matrices have the layout `layout`, except
// for ff_in: see ltx25_ff_in_layout().
struct Ltx25AvBlockWeights {
    Ltx25AttnWeights attn1, attn2, audio_attn1, audio_attn2, audio_to_video, video_to_audio;
    Ltx25Linear ff_in, ff_out, audio_ff_in, audio_ff_out;
    const uint16_t* scale_shift_table = nullptr;                // [9][v_dim]
    const uint16_t* audio_scale_shift_table = nullptr;          // [9][a_dim]
    const uint16_t* prompt_scale_shift_table = nullptr;         // [2][v_dim]
    const uint16_t* audio_prompt_scale_shift_table = nullptr;   // [2][a_dim]
    const uint16_t* ca_video_table = nullptr;                   // [5][v_dim], scale_shift_table_a2v_ca_video
    const uint16_t* ca_audio_table = nullptr;                   // [5][a_dim], scale_shift_table_a2v_ca_audio
    vid::WeightLayout layout = vid::WeightLayout::RowMajor;
};

enum class Ltx25TensorKind { Matrix, Vector, Table };

struct Ltx25BlockTensor {
    std::string name;               // below "transformer_blocks.N."
    Ltx25TensorKind kind;
    int rows, cols;                 // rows = 1 for a vector
    const uint16_t** slot;
    vid::WeightLayout packed = vid::WeightLayout::Vnni16;       // of this matrix in a Vnni16 model

    std::vector<int64_t> shape() const {
        return kind == Ltx25TensorKind::Vector ? std::vector<int64_t>{cols} : std::vector<int64_t>{rows, cols};
    }
};

// The layout of the video ff_in in a model of layout `layout`. Above 4096 outputs the GEMM walks its output tiles in the outer
// dimension (gemm_grid), and there reading row-major weights with transposing 2D loads is faster than reading packed tiles. The
// other wide case, the audio ff_in, and every other matrix stay packed: a row-major ff_out was measured to be slower.
inline vid::WeightLayout ltx25_ff_in_layout(const Ltx25AvBlockConfig& c, vid::WeightLayout layout) {
    return c.v_ff() > 4096 ? vid::WeightLayout::RowMajor : layout;
}

// The block's tensors with their expected shapes; `slot` points into `w`.
inline std::vector<Ltx25BlockTensor> ltx25_av_block_tensors(const Ltx25AvBlockConfig& c, Ltx25AvBlockWeights& w) {
    c.validate();
    std::vector<Ltx25BlockTensor> out;
    const auto linear = [&](const std::string& name, Ltx25Linear& l, int n, int k, bool bias) {
        out.push_back({name + ".weight", Ltx25TensorKind::Matrix, n, k, &l.w});
        if (bias) out.push_back({name + ".bias", Ltx25TensorKind::Vector, 1, n, &l.b});
    };
    const auto attention = [&](const std::string& name, Ltx25AttnWeights& a, int q_dim, int kv_dim, int heads, int inner) {
        linear(name + ".to_q", a.q, inner, q_dim, true);
        linear(name + ".to_k", a.k, inner, kv_dim, true);
        linear(name + ".to_v", a.v, inner, kv_dim, true);
        linear(name + ".to_out.0", a.out, q_dim, inner, true);
        linear(name + ".to_gate_logits", a.gate, heads, q_dim, true);
        out.push_back({name + ".q_norm.weight", Ltx25TensorKind::Vector, 1, inner, &a.q_norm});
        out.push_back({name + ".k_norm.weight", Ltx25TensorKind::Vector, 1, inner, &a.k_norm});
    };
    const int V = c.v_dim(), A = c.a_dim();
    attention("attn1", w.attn1, V, V, c.v_heads, V);
    attention("attn2", w.attn2, V, c.v_context_dim, c.v_heads, V);
    attention("audio_attn1", w.audio_attn1, A, A, c.a_heads, A);
    attention("audio_attn2", w.audio_attn2, A, c.a_context_dim, c.a_heads, A);
    attention("audio_to_video_attn", w.audio_to_video, V, A, c.a_heads, A);
    attention("video_to_audio_attn", w.video_to_audio, A, V, c.a_heads, A);
    linear("ff.net.0.proj", w.ff_in, c.v_ff(), V, c.ff_bias);
    out[out.size() - (c.ff_bias ? 2 : 1)].packed = ltx25_ff_in_layout(c, vid::WeightLayout::Vnni16);
    linear("ff.net.2", w.ff_out, V, c.v_ff(), c.ff_bias);
    linear("audio_ff.net.0.proj", w.audio_ff_in, c.a_ff(), A, c.audio_ff_bias);
    linear("audio_ff.net.2", w.audio_ff_out, A, c.a_ff(), c.audio_ff_bias);
    const auto table = [&](const char* name, const uint16_t*& slot, int rows, int dim) {
        out.push_back({name, Ltx25TensorKind::Table, rows, dim, &slot});
    };
    table("scale_shift_table", w.scale_shift_table, 9, V);
    table("audio_scale_shift_table", w.audio_scale_shift_table, 9, A);
    table("prompt_scale_shift_table", w.prompt_scale_shift_table, 2, V);
    table("audio_prompt_scale_shift_table", w.audio_prompt_scale_shift_table, 2, A);
    table("scale_shift_table_a2v_ca_video", w.ca_video_table, 5, V);
    table("scale_shift_table_a2v_ca_audio", w.ca_audio_table, 5, A);
    return out;
}

// "model.diffusion_model." in the published checkpoint; the shorter forms are what ComfyUI exports.
inline std::string ltx25_dit_prefix(const SingleSafetensorsFile& file) {
    std::string found;
    int layouts = 0;
    for (const char* prefix : {"model.diffusion_model.", "diffusion_model.", ""})
        if (file.find(std::string(prefix) + "transformer_blocks.0.scale_shift_table")) {
            found = prefix;
            ++layouts;
        }
    if (layouts != 1) throw std::runtime_error(file.path() + ": expected exactly one LTX 2.5 transformer");
    return found;
}

// The file's tensors for one block, in the order of `want`. Any missing, extra, misshapen or oddly typed tensor throws.
// F32 is expected for the tables; elsewhere it is accepted here and must convert to BF16 exactly when it is loaded.
inline std::vector<const StTensor*> bind_ltx25_av_block(const SingleSafetensorsFile& file, const std::string& prefix, int block,
                                                        const std::vector<Ltx25BlockTensor>& want) {
    const std::string p = prefix + "transformer_blocks." + std::to_string(block) + ".";
    std::vector<const StTensor*> out;
    for (const Ltx25BlockTensor& e : want) {
        const StTensor& t = file.require(p + e.name);
        if (t.shape != e.shape()) throw std::runtime_error(t.name + ": unexpected shape");
        if (t.dtype != StDtype::BF16 && t.dtype != StDtype::F32)
            throw std::runtime_error(t.name + ": dtype " + dtype_name(t.dtype) + " is not BF16 or F32");
        out.push_back(&t);
    }
    size_t in_block = 0;
    for (const StTensor& t : file.tensors()) in_block += t.name.starts_with(p);
    if (in_block != out.size())
        throw std::runtime_error(file.path() + ": block " + std::to_string(block) + " has " + std::to_string(in_block) +
                                 " tensors, expected " + std::to_string(out.size()));
    return out;
}

// BF16 elements rounded up to a 64-byte boundary.
inline uint64_t ltx25_align32(uint64_t elems) { return detail::checked_add(elems, 31) / 32 * 32; }

// The layout a tensor is stored in when the model has layout `layout`.
inline vid::WeightLayout ltx25_stored_layout(const Ltx25BlockTensor& t, vid::WeightLayout layout) {
    return t.kind == Ltx25TensorKind::Matrix && layout == vid::WeightLayout::Vnni16 ? t.packed : vid::WeightLayout::RowMajor;
}

inline uint64_t ltx25_stored_elems(const Ltx25BlockTensor& t, vid::WeightLayout layout) {
    return ltx25_align32(vid::weight_elements(ltx25_stored_layout(t, layout), t.rows, t.cols));
}

inline uint64_t ltx25_av_block_elems(const Ltx25AvBlockConfig& c, vid::WeightLayout layout) {
    Ltx25AvBlockWeights w;
    uint64_t total = 0;
    for (const Ltx25BlockTensor& t : ltx25_av_block_tensors(c, w)) total = detail::checked_add(total, ltx25_stored_elems(t, layout));
    return total;
}

namespace detail {
template <class Fn>
struct ScopeGuard {
    Fn fn;
    bool active = true;
    ~ScopeGuard() {
        if (active) fn();
    }
};

// Streams a tensor as BF16 rows: fn(first_row, row_count, const uint16_t* or const std::byte* data). A chunk is at most
// `chunk` file bytes and, except for the last, a multiple of `group` rows. fn must be done with the data when it returns:
// the file pages are dropped right after. Returns how many F32 values were rounded; only a Table may round.
template <class Fn>
size_t stream_bf16_rows(const SingleSafetensorsFile& file, const StTensor& t, const Ltx25BlockTensor& e, int group, size_t chunk,
                        Fn&& fn, std::function<void()> on_before_release = {}) {
    if (chunk == 0 || chunk > kLtx25UploadChunk) throw std::invalid_argument("LTX 2.5 blocks: chunks are at most 16 MiB");
    const uint64_t row_bytes = checked_mul(to_u64(e.cols), dtype_bytes(t.dtype));
    const uint64_t groups = chunk / checked_mul(row_bytes, to_u64(group));
    if (groups == 0) throw std::invalid_argument(t.name + ": the upload chunk is smaller than one group of rows");
    const uint64_t step = checked_mul(groups, to_u64(group)), rows = to_u64(e.rows);
    std::vector<uint16_t> converted;
    // Drain any in-flight device copy before `converted` is destroyed or pages are released on exception unwind.
    ScopeGuard drain_guard{[&]() noexcept {
        try {
            if (on_before_release) on_before_release();
        } catch (...) {
        }
    }};
    size_t rounded = 0;
    for (uint64_t row = 0; row < rows; row += step) {
        const uint64_t count = std::min(step, rows - row);
        const std::byte* src = file.bytes(t, row * row_bytes, count * row_bytes);
        ScopeGuard page_guard{[&]() noexcept {
            try {
                if (on_before_release) on_before_release();
            } catch (...) {
            }
            (void)file.release(t, row * row_bytes, count * row_bytes);
        }};
        if (t.dtype == StDtype::F32) {
            converted.resize(static_cast<size_t>(count * to_u64(e.cols)));
            rounded += convert_f32_to_bf16(src, converted);
            if (rounded && e.kind != Ltx25TensorKind::Table)
                throw std::runtime_error(t.name + ": has values BF16 cannot hold");
            src = reinterpret_cast<const std::byte*>(converted.data());
        }
        fn(static_cast<int>(row), static_cast<int>(count), src);
        page_guard.active = false;
        if (!file.release(t, row * row_bytes, count * row_bytes))
            throw std::runtime_error(file.path() + ": cannot drop the file pages of " + t.name + ": " + std::strerror(errno));
    }
    drain_guard.active = false;
    return rounded;
}
} // namespace detail

// One block in host memory. Move-only: the weights point into the storage.
struct Ltx25AvBlockHost {
    std::vector<uint16_t> storage;
    Ltx25AvBlockWeights weights;
    size_t rounded_table_values = 0;

    Ltx25AvBlockHost() = default;
    Ltx25AvBlockHost(Ltx25AvBlockHost&&) = default;
    Ltx25AvBlockHost& operator=(Ltx25AvBlockHost&&) = default;
};

inline Ltx25AvBlockHost load_ltx25_av_block_host(const SingleSafetensorsFile& file, const Ltx25AvBlockConfig& c, int block,
                                                 vid::WeightLayout layout = vid::WeightLayout::RowMajor,
                                                 size_t chunk = kLtx25UploadChunk) {
    Ltx25AvBlockHost h;
    h.weights.layout = layout;
    const std::vector<Ltx25BlockTensor> want = ltx25_av_block_tensors(c, h.weights);
    const std::vector<const StTensor*> have = bind_ltx25_av_block(file, ltx25_dit_prefix(file), block, want);
    h.storage.resize(static_cast<size_t>(ltx25_av_block_elems(c, layout)));
    size_t at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const Ltx25BlockTensor& e = want[i];
        uint16_t* const dst = h.storage.data() + at;
        const bool pack = ltx25_stored_layout(e, layout) == vid::WeightLayout::Vnni16;
        const size_t cols = static_cast<size_t>(e.cols);
        std::vector<uint16_t> rows;
        h.rounded_table_values += detail::stream_bf16_rows(
            file, *have[i], e, pack ? 16 : 1, chunk, [&](int first, int count, const std::byte* src) {
                const size_t n = static_cast<size_t>(count) * cols;
                if (!pack) {
                    std::memcpy(dst + static_cast<size_t>(first) * cols, src, n * 2);
                    return;
                }
                rows.resize(n);
                std::memcpy(rows.data(), src, n * 2);
                vid::cpu_pack_bf16_vnni(rows.data(), dst + vid::weight_elements(layout, first, e.cols), count, e.cols);
            });
        *e.slot = dst;
        at += static_cast<size_t>(ltx25_stored_elems(e, layout));
    }
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------
// RoPE tables, BF16 as the reference stores them
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25RopeHost {
    vid::RopeTable<uint16_t> v_self, a_self, v_cross, a_cross;
};

// Start and end time of audio token i in seconds: 16 kHz, hop 160, 4 mel frames per latent, causal.
inline float ltx25_audio_token_time(int i) {
    const float mel = std::max(static_cast<float>(i) * 4.0f + 1.0f - 4.0f, 0.0f);
    return mel * 160.0f / 16000.0f;
}

// height and width are latent cells.
inline Ltx25RopeHost build_ltx25_rope(const Ltx25AvBlockConfig& c, int frames, int height, int width, int audio_tokens, double fps) {
    c.validate();
    if (audio_tokens < 1 || audio_tokens > (1 << 21)) throw std::invalid_argument("LTX 2.5 RoPE: bad audio token count");
    vid::VideoGrid grid{frames, height, width, c.video_cell, fps, c.causal_first_frame, c.middle_positions};
    const vid::RopeSpec video{c.v_heads, c.v_head_dim, 10000.0, c.rope_grid}, audio{c.a_heads, c.a_head_dim, 10000.0, c.rope_grid};
    const auto audio_times = [&](bool middle) {
        std::vector<float> t;
        for (int i = 0; i < audio_tokens; ++i) {
            const float start = ltx25_audio_token_time(i);
            t.push_back(middle ? (start + ltx25_audio_token_time(i + 1)) / 2.0f : start);
        }
        return t;
    };
    Ltx25RopeHost r;
    r.v_self = vid::cpu_build_rope_3d_video<uint16_t>(grid, c.video_max_pos, video);
    r.a_self = vid::cpu_build_rope_1d<uint16_t>(audio_times(c.middle_positions), c.audio_max_pos, audio);
    grid.middle = true;
    const std::vector<float> coords = vid::cpu_video_coords(grid);
    std::vector<float> video_times;
    for (size_t i = 0; i < coords.size(); i += 3) video_times.push_back(coords[i]);
    const double cross_max = std::max(c.video_max_pos[0], c.audio_max_pos);
    r.v_cross = vid::cpu_build_rope_1d<uint16_t>(video_times, cross_max, audio);
    r.a_cross = vid::cpu_build_rope_1d<uint16_t>(audio_times(true), cross_max, audio);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Inputs and scratch
// ---------------------------------------------------------------------------------------------------------------------
// A timestep embedding, [rows][params * dim]. Token t uses row t / tokens_per_row (CompressedTimestep).
struct Ltx25Timestep {
    const uint16_t* data = nullptr;
    int rows = 0;
    int tokens_per_row = 1;
};

struct Ltx25RopeView {
    const uint16_t* cos = nullptr;
    const uint16_t* sin = nullptr;
};

// BF16 arrays on the host for the CPU reference and on the card for the runner. vx and ax are updated in place.
struct Ltx25AvBlockInputs {
    int v_tokens = 0, a_tokens = 0;             // a_tokens = 0: video only
    int v_context_tokens = 0, a_context_tokens = 0;
    uint16_t* vx = nullptr;                     // [v_tokens][v_dim]
    uint16_t* ax = nullptr;                     // [a_tokens][a_dim]
    const uint16_t* v_context = nullptr;        // [v_context_tokens][v_context_dim]
    const uint16_t* a_context = nullptr;        // [a_context_tokens][a_context_dim]
    Ltx25Timestep v_time, a_time;               // 9 params
    Ltx25Timestep v_prompt, a_prompt;           // 2 params, over the context tokens
    Ltx25Timestep v_cross, a_cross;             // 4 params
    Ltx25Timestep v_cross_gate, a_cross_gate;   // 1 param: audio-to-video, video-to-audio
    bool audio_to_video = true, video_to_audio = true;
};

struct Ltx25AvLimits {
    int v_tokens = 0, a_tokens = 0, v_context_tokens = 0, a_context_tokens = 0;
    int ff_rows = 4096;                         // rows per FF pass; the hidden activations are 4x as wide as the stream
};

// Every buffer one block needs besides its inputs, carved out of one allocation of `elems` BF16 values.
struct Ltx25AvScratch {
    uint16_t *v_norm = nullptr, *a_norm = nullptr, *context = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    uint16_t *attn = nullptr, *gate = nullptr, *ff = nullptr;
    int ff_rows = 0;
};

inline void check_ltx25_limits(const Ltx25AvLimits& m) {
    constexpr int kMax = 1 << 21;
    if (m.v_tokens < 1 || m.a_tokens < 0 || m.v_context_tokens < 1 || m.a_context_tokens < 0 || m.ff_rows < 1 ||
        std::max({m.v_tokens, m.a_tokens, m.v_context_tokens, m.a_context_tokens, m.ff_rows}) > kMax)
        throw std::invalid_argument("LTX 2.5 block: token limits are out of range");
    if (m.a_tokens > 0 && m.a_context_tokens < 1) throw std::invalid_argument("LTX 2.5 block: audio needs a text context");
}

// Returns the number of elements; when base is not null also points `s` into it. Sizes are bounded by the checks in
// validate() and check_ltx25_limits(), so no product below can overflow.
inline uint64_t plan_ltx25_scratch(const Ltx25AvBlockConfig& c, const Ltx25AvLimits& m, uint16_t* base, Ltx25AvScratch& s) {
    c.validate();
    check_ltx25_limits(m);
    const uint64_t V = detail::to_u64(c.v_dim()), A = detail::to_u64(c.a_dim());
    const uint64_t vt = detail::to_u64(m.v_tokens), at = detail::to_u64(m.a_tokens);
    const uint64_t vc = detail::to_u64(m.v_context_tokens), ac = detail::to_u64(m.a_context_tokens);
    const uint64_t query = std::max({vt * V, at * A, vt * A});                                  // audio-to-video: vt x A
    const uint64_t keys = std::max({vt * V, vc * V, at * A, ac * A, vt * A});                   // video-to-audio: vt x A
    uint64_t total = 0;
    const auto take = [&](uint16_t*& slot, uint64_t elems) {
        if (base) slot = base + total;
        total += ltx25_align32(elems);
    };
    take(s.v_norm, vt * V);
    take(s.a_norm, at * A);
    take(s.context, std::max(vc * detail::to_u64(c.v_context_dim), ac * detail::to_u64(c.a_context_dim)));
    take(s.q, query);
    take(s.k, keys);
    take(s.v, keys);
    take(s.attn, query);
    take(s.gate, std::max(vt, at) * detail::to_u64(std::max(c.v_heads, c.a_heads)));
    const uint64_t rows = detail::to_u64(m.ff_rows);
    take(s.ff, std::max(std::min(vt, rows) * detail::to_u64(c.v_ff()), std::min(at, rows) * detail::to_u64(c.a_ff())));
    s.ff_rows = m.ff_rows;
    return total;
}

struct Ltx25RopeViews {
    Ltx25RopeView v_self, a_self, v_cross, a_cross;
};

inline void check_ltx25_inputs(const Ltx25AvBlockInputs& in) {
    const auto need = [](bool ok, const char* what) {
        if (!ok) throw std::invalid_argument(std::string("LTX 2.5 block: ") + what);
    };
    const auto time = [&](const Ltx25Timestep& t, int tokens, const char* what) {
        need(t.data && t.rows > 0 && t.tokens_per_row > 0 && int64_t{t.rows} * t.tokens_per_row == tokens, what);
    };
    need(in.v_tokens > 0 && in.vx && in.v_context_tokens > 0 && in.v_context, "missing video inputs");
    time(in.v_time, in.v_tokens, "v_time does not cover the video tokens");
    time(in.v_prompt, in.v_context_tokens, "v_prompt does not cover the video context");
    need(in.a_tokens >= 0, "negative audio token count");
    if (in.a_tokens == 0) return;
    need(in.ax && in.a_context_tokens > 0 && in.a_context, "missing audio inputs");
    time(in.a_time, in.a_tokens, "a_time does not cover the audio tokens");
    time(in.a_prompt, in.a_context_tokens, "a_prompt does not cover the audio context");
    if (in.audio_to_video || in.video_to_audio) {
        time(in.v_cross, in.v_tokens, "v_cross does not cover the video tokens");
        time(in.a_cross, in.a_tokens, "a_cross does not cover the audio tokens");
    }
    if (in.audio_to_video) time(in.v_cross_gate, in.v_tokens, "v_cross_gate does not cover the video tokens");
    if (in.video_to_audio) time(in.a_cross_gate, in.a_tokens, "a_cross_gate does not cover the audio tokens");
}

// Per-card device-time accumulators for one block-runner pass (zeroed per run; null when B70_PROF=0).
struct Ltx25BlockDevProf {
    double self_attn_ms = 0.0, text_attn_ms = 0.0, cross_attn_ms = 0.0, ffn_ms = 0.0;
    uint64_t incomplete_steps = 0;              // missing/invalid constituent device timestamps in this pass
};

// Generic no-op fallbacks so CPU references and custom test Ops never need profiling methods.
template <class Ops>
auto ltx25_block_prof_begin(Ops& ops, double Ltx25BlockDevProf::*slot) {
    if constexpr (requires { ops.prof_begin(slot); }) return ops.prof_begin(slot);
    else return 0;
}

template <class Ops, class Span>
void ltx25_block_prof_end(Ops& ops, Span& span) {
    if constexpr (requires { ops.prof_end(span); }) { ops.prof_end(span); }
    else { (void)ops; (void)span; }
}

// ---------------------------------------------------------------------------------------------------------------------
// The block. Ops runs each step in order; the CPU reference and the card execute exactly this sequence.
// ---------------------------------------------------------------------------------------------------------------------
template <class Ops>
void run_ltx25_av_block(Ops& ops, const Ltx25AvBlockConfig& c, const Ltx25AvBlockWeights& w, const Ltx25AvBlockInputs& in,
                        const Ltx25RopeViews& rope, const Ltx25AvScratch& s) {
    const int V = c.v_dim(), A = c.a_dim();
    const auto gemm = [&](const uint16_t* a, const Ltx25Linear& l, uint16_t* out, int m, int n, int k, vid::Activation act) {
        ops.gemm(a, vid::Bf16Weights{l.w, w.layout}, l.b, out, m, n, k, act);
    };
    // Row `row` of a table plus parameter `param` of a timestep embedding with `params` parameters.
    const auto ada = [](const uint16_t* table, int row, const Ltx25Timestep& t, int param, int params, int dim) {
        const size_t d = static_cast<size_t>(dim);
        return vid::FrameParam{t.data + static_cast<size_t>(param) * d, table + static_cast<size_t>(row) * d,
                               static_cast<size_t>(params) * d, t.rows, t.tokens_per_row};
    };
    struct Site {
        const Ltx25AttnWeights& w;
        int heads, head_dim;
        const Ltx25RopeView *q_rope, *k_rope;       // null: no RoPE
    };
    // x [m][x_dim] attends to y [n][y_dim]; the result overwrites x.
    const auto attend = [&](const Site& site, uint16_t* x, int m, int x_dim, const uint16_t* y, int n, int y_dim) {
        const Ltx25AttnWeights& a = site.w;
        const int inner = site.heads * site.head_dim;
        constexpr auto None = vid::Activation::None;
        gemm(x, a.q, s.q, m, inner, x_dim, None);
        gemm(x, a.gate, s.gate, m, site.heads, x_dim, None);
        gemm(y, a.k, s.k, n, inner, y_dim, None);
        gemm(y, a.v, s.v, n, inner, y_dim, None);
        ops.rms_norm(s.q, a.q_norm, m, inner, c.qk_eps);
        ops.rms_norm(s.k, a.k_norm, n, inner, c.qk_eps);
        if (site.q_rope) ops.rope(s.q, *site.q_rope, m, site.heads, site.head_dim);
        if (site.k_rope) ops.rope(s.k, *site.k_rope, n, site.heads, site.head_dim);
        ops.attention(s.q, s.k, s.v, s.gate, s.attn, m, n, site.heads, site.head_dim, 2.0f);
        gemm(s.attn, a.out, x, m, x_dim, inner, None);
    };
    const auto self_attention = [&](uint16_t* x, uint16_t* norm, int m, int dim, const Site& site, const uint16_t* table,
                                    const Ltx25Timestep& t) {
        auto prof_s = ltx25_block_prof_begin(ops, &Ltx25BlockDevProf::self_attn_ms);
        ops.adaln(x, norm, ada(table, 1, t, 1, 9, dim), ada(table, 0, t, 0, 9, dim), m, dim, c.ada_eps, true);
        attend(site, norm, m, dim, norm, m, dim);
        ops.residual(x, norm, ada(table, 2, t, 2, 9, dim), m, dim, false);
        ltx25_block_prof_end(ops, prof_s);
    };
    const auto text_attention = [&](uint16_t* x, uint16_t* norm, int m, int dim, const uint16_t* context, int n, int context_dim,
                                    const Site& site, const uint16_t* table, const Ltx25Timestep& t, const uint16_t* prompt_table,
                                    const Ltx25Timestep& prompt) {
        auto prof_s = ltx25_block_prof_begin(ops, &Ltx25BlockDevProf::text_attn_ms);
        ops.adaln(x, norm, ada(table, 7, t, 7, 9, dim), ada(table, 6, t, 6, 9, dim), m, dim, c.ada_eps, true);
        ops.adaln(context, s.context, ada(prompt_table, 1, prompt, 1, 2, context_dim), ada(prompt_table, 0, prompt, 0, 2, context_dim),
                  n, context_dim, c.ada_eps, false);
        attend(site, norm, m, dim, s.context, n, context_dim);
        ops.residual(x, norm, ada(table, 8, t, 8, 9, dim), m, dim, true);
        ltx25_block_prof_end(ops, prof_s);
    };
    const auto feed_forward = [&](uint16_t* x, uint16_t* norm, int m, int dim, int hidden, const Ltx25Linear& up, vid::WeightLayout up_layout,
                                  const Ltx25Linear& down, const uint16_t* table, const Ltx25Timestep& t) {
        auto prof_s = ltx25_block_prof_begin(ops, &Ltx25BlockDevProf::ffn_ms);
        ops.adaln(x, norm, ada(table, 4, t, 4, 9, dim), ada(table, 3, t, 3, 9, dim), m, dim, c.ada_eps, true);
        for (int first = 0; first < m; first += s.ff_rows) {
            const int rows = std::min(s.ff_rows, m - first);
            uint16_t* const part = norm + static_cast<size_t>(first) * static_cast<size_t>(dim);
            ops.gemm(part, vid::Bf16Weights{up.w, up_layout}, up.b, s.ff, rows, hidden, dim, vid::Activation::GeluTanh);
            gemm(s.ff, down, part, rows, dim, hidden, vid::Activation::None);
        }
        ops.residual(x, norm, ada(table, 5, t, 5, 9, dim), m, dim, false);
        ltx25_block_prof_end(ops, prof_s);
    };

    const bool audio = in.a_tokens > 0;
    const int mv = in.v_tokens, ma = in.a_tokens;
    self_attention(in.vx, s.v_norm, mv, V, {w.attn1, c.v_heads, c.v_head_dim, &rope.v_self, &rope.v_self}, w.scale_shift_table, in.v_time);
    text_attention(in.vx, s.v_norm, mv, V, in.v_context, in.v_context_tokens, c.v_context_dim,
                   {w.attn2, c.v_heads, c.v_head_dim, nullptr, nullptr}, w.scale_shift_table, in.v_time, w.prompt_scale_shift_table,
                   in.v_prompt);
    if (audio) {
        self_attention(in.ax, s.a_norm, ma, A, {w.audio_attn1, c.a_heads, c.a_head_dim, &rope.a_self, &rope.a_self},
                       w.audio_scale_shift_table, in.a_time);
        text_attention(in.ax, s.a_norm, ma, A, in.a_context, in.a_context_tokens, c.a_context_dim,
                       {w.audio_attn2, c.a_heads, c.a_head_dim, nullptr, nullptr}, w.audio_scale_shift_table, in.a_time,
                       w.audio_prompt_scale_shift_table, in.a_prompt);
        // Both directions modulate both streams; `first` is the scale row.
        const auto modulate_pair = [&](int first) {
            ops.adaln(in.vx, s.v_norm, ada(w.ca_video_table, first, in.v_cross, first, 4, V),
                      ada(w.ca_video_table, first + 1, in.v_cross, first + 1, 4, V), mv, V, c.ada_eps, true);
            ops.adaln(in.ax, s.a_norm, ada(w.ca_audio_table, first, in.a_cross, first, 4, A),
                      ada(w.ca_audio_table, first + 1, in.a_cross, first + 1, 4, A), ma, A, c.ada_eps, true);
        };
        auto prof_cs = ltx25_block_prof_begin(ops, &Ltx25BlockDevProf::cross_attn_ms);
        if (in.audio_to_video) {
            modulate_pair(0);
            attend({w.audio_to_video, c.a_heads, c.a_head_dim, &rope.v_cross, &rope.a_cross}, s.v_norm, mv, V, s.a_norm, ma, A);
            ops.residual(in.vx, s.v_norm, ada(w.ca_video_table, 4, in.v_cross_gate, 0, 1, V), mv, V, false);
        }
        if (in.video_to_audio) {
            modulate_pair(2);
            attend({w.video_to_audio, c.a_heads, c.a_head_dim, &rope.a_cross, &rope.v_cross}, s.a_norm, ma, A, s.v_norm, mv, V);
            ops.residual(in.ax, s.a_norm, ada(w.ca_audio_table, 4, in.a_cross_gate, 0, 1, A), ma, A, false);
        }
        ltx25_block_prof_end(ops, prof_cs);
    }
    feed_forward(in.vx, s.v_norm, mv, V, c.v_ff(), w.ff_in, ltx25_ff_in_layout(c, w.layout), w.ff_out, w.scale_shift_table, in.v_time);
    if (audio) feed_forward(in.ax, s.a_norm, ma, A, c.a_ff(), w.audio_ff_in, w.layout, w.audio_ff_out, w.audio_scale_shift_table, in.a_time);
}

struct Ltx25CpuOps {
    void gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k, vid::Activation act) {
        vid::cpu_bf16_gemm(a, w, bias, out, m, n, k, act);
    }
    void rms_norm(uint16_t* x, const uint16_t* weight, int tokens, int dim, float eps) {
        vid::cpu_rms_norm(x, weight, x, tokens, dim, eps);
    }
    void rope(uint16_t* x, const Ltx25RopeView& t, int tokens, int heads, int head_dim) {
        vid::cpu_apply_rope_split_half(x, t.cos, t.sin, tokens, heads, head_dim);
    }
    void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate, uint16_t* out, int m, int n,
                   int heads, int head_dim, float gate_scale) {
        vid::cpu_bidir_attn(q, k, v, gate, out, m, n, heads, head_dim, gate_scale);
    }
    void adaln(const uint16_t* x, uint16_t* out, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens, int dim,
               float eps, bool normalize) {
        vid::cpu_adaln_rms_modulate(x, out, scale, shift, tokens, dim, eps, normalize);
    }
    void residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product) {
        vid::cpu_gated_residual_add(x, y, gate, tokens, dim, round_product);
    }
};

// Plain loops, for small configs. Updates in.vx and in.ax.
inline void run_av_block_cpu_ref(const Ltx25AvBlockConfig& c, const Ltx25AvBlockWeights& w, const Ltx25AvBlockInputs& in,
                                 const Ltx25RopeHost& rope, int ff_rows = 4096) {
    c.validate();
    check_ltx25_inputs(in);
    const auto view = [](const vid::RopeTable<uint16_t>& t, int tokens, int dim) {
        if (t.tokens != tokens || t.half != dim / 2 ||
            t.cos.size() != static_cast<size_t>(t.tokens) * static_cast<size_t>(t.half) || t.sin.size() != t.cos.size())
            throw std::invalid_argument("LTX 2.5 block: a RoPE table does not match the tokens");
        return Ltx25RopeView{t.cos.data(), t.sin.data()};
    };
    Ltx25RopeViews r;
    r.v_self = view(rope.v_self, in.v_tokens, c.v_dim());
    if (in.a_tokens > 0) {
        r.a_self = view(rope.a_self, in.a_tokens, c.a_dim());
        r.v_cross = view(rope.v_cross, in.v_tokens, c.a_dim());
        r.a_cross = view(rope.a_cross, in.a_tokens, c.a_dim());
    }
    const Ltx25AvLimits limits{in.v_tokens, in.a_tokens, in.v_context_tokens, in.a_context_tokens, ff_rows};
    Ltx25AvScratch s;
    std::vector<uint16_t> memory(static_cast<size_t>(plan_ltx25_scratch(c, limits, nullptr, s)));
    plan_ltx25_scratch(c, limits, memory.data(), s);
    Ltx25CpuOps ops;
    run_ltx25_av_block(ops, c, w, in, r, s);
}

#ifndef B70_SHARED_HOST_ONLY

using Ltx25L0Gemm = b70::video::L0Bf16Xmx256Runner;

// Waits for the launches of `l0`, which a wait on the SYCL queue may not cover. A failure counts like one of QueueDrain.
inline bool drain_ltx25_l0(Ltx25L0Gemm* l0) noexcept {
    if (!l0 || l0->drain()) return true;
    g_ltx25_drain_or_free_failures.fetch_add(1, std::memory_order_acq_rel);
    return false;
}

struct Ltx25ProfSpan {
    std::optional<sycl::event> b0;          // disengaged unless profiling is active (zero heap alloc when B70_PROF=0)
    double Ltx25BlockDevProf::*slot = nullptr;
    bool active = false;
};

struct Ltx25GpuOps {
    sycl::queue& q_;
    Ltx25L0Gemm* l0_gemm_ = nullptr;        // of the same queue; null runs every product on the ESIMD kernels
    Ltx25BlockDevProf* dev_prof = nullptr;   // non-null only when profiling enabled; stack pair read on sync and dropped at once

    sycl::queue* ltx25_prof_queue() { return (dev_prof && q_.has_property<sycl::property::queue::enable_profiling>()) ? &q_ : nullptr; }

    Ltx25ProfSpan prof_begin(double Ltx25BlockDevProf::*slot) {
        Ltx25ProfSpan s;
        if (!ltx25_prof_queue()) return s;
        s.b0 = q_.ext_oneapi_submit_barrier();
        s.slot = slot;
        s.active = true;
        return s;
    }

    void prof_end(Ltx25ProfSpan& s) {
        if (!s.active) return;
        s.active = false;
        std::optional<sycl::event> b0 = std::move(s.b0);
        sycl::event b1 = q_.ext_oneapi_submit_barrier();
        b1.wait_and_throw();
        if (!drain_ltx25_l0(l0_gemm_))
            throw std::runtime_error("LTX 2.5: Level Zero drain failed during block profiling");
        if (!dev_prof) return;
        uint64_t a = 0, b = 0;
        try {
            a = b0->get_profiling_info<sycl::info::event_profiling::command_start>();
            b = b1.get_profiling_info<sycl::info::event_profiling::command_end>();
        } catch (...) {
            ++dev_prof->incomplete_steps;   // only unavailable timestamps are treated as missing measurements
            return;
        }
        if (b >= a) dev_prof->*s.slot += static_cast<double>(b - a) * 1e-6;
        else ++dev_prof->incomplete_steps;
    }

    void gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k, vid::Activation act) {
        if (l0_gemm_) {
            if (l0_gemm_->try_gemm(q_, a, w.data, bias, out, m, n, k, w.layout, act)) return;
            if (l0_gemm_->failed()) throw std::runtime_error("LTX 2.5: a Level Zero GEMM launch failed; its output is undefined");
        }
        vid::launch_bf16_xmx_gemm(q_, a, w, bias, out, m, n, k, act);
    }
    void rms_norm(uint16_t* x, const uint16_t* weight, int tokens, int dim, float eps) {
        vid::launch_rms_norm<uint16_t>(q_, x, weight, x, tokens, dim, eps);
    }
    void rope(uint16_t* x, const Ltx25RopeView& t, int tokens, int heads, int head_dim) {
        vid::launch_rope_split_half(q_, x, t.cos, t.sin, tokens, heads, head_dim);
    }
    void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate, uint16_t* out, int m, int n,
                   int heads, int head_dim, float gate_scale) {
        vid::launch_bidir_attn(q_, q, k, v, gate, out, m, n, heads, head_dim, gate_scale);
    }
    void adaln(const uint16_t* x, uint16_t* out, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens, int dim,
               float eps, bool normalize) {
        vid::launch_adaln_rms_modulate(q_, x, out, scale, shift, tokens, dim, eps, normalize);
    }
    void residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product) {
        vid::launch_gated_residual_add(q_, x, y, gate, tokens, dim, round_product);
    }
};

struct Ltx25AvRunnerOptions {
    bool prepack = true;                                    // VNNI tiles, except ltx25_ff_in_layout(); same size at 22B
    size_t upload_chunk = kLtx25UploadChunk;                // staging per copy, at most 16 MiB
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
    Ltx25L0Gemm* l0_gemm = nullptr;                         // of the same queue; must outlive the runner
};

// Blocks [first, end) on one card. All memory is allocated by the constructor; run() allocates nothing. Not thread-safe.
class Ltx25AvBlockRunner {
public:
    Ltx25AvBlockRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, int first, int end, const Ltx25AvLimits& limits,
                       const Ltx25AvBlockConfig& config = {}, const Ltx25AvRunnerOptions& options = {})
        : q_(queue), l0_gemm_(options.l0_gemm), cfg_(config), limits_(limits), first_(first), end_(end) {
        cfg_.validate();
        check_ltx25_limits(limits_);
        if (!q_.is_in_order()) throw std::invalid_argument("Ltx25AvBlockRunner: the queue must be in-order");
        if (options.upload_chunk == 0 || options.upload_chunk > kLtx25UploadChunk)
            throw std::invalid_argument("Ltx25AvBlockRunner: upload_chunk must be in (0, 16 MiB]");
        if (first < 0 || end <= first || end > cfg_.n_blocks) throw std::invalid_argument("Ltx25AvBlockRunner: bad block range");
        for (const int hd : {cfg_.v_head_dim, cfg_.a_head_dim})
            if (hd != 64 && hd != 128) throw std::invalid_argument("Ltx25AvBlockRunner: head dimensions must be 64 or 128");
        const auto layout = options.prepack ? vid::WeightLayout::Vnni16 : vid::WeightLayout::RowMajor;

        // Everything that can be refused is checked before the first allocation.
        const std::string prefix = ltx25_dit_prefix(file);
        std::vector<Ltx25AvBlockWeights> weights(static_cast<size_t>(end - first));
        std::vector<std::vector<Ltx25BlockTensor>> want;
        std::vector<std::vector<const StTensor*>> have;
        for (int b = first; b < end; ++b) {
            Ltx25AvBlockWeights& w = weights[static_cast<size_t>(b - first)];
            w.layout = layout;
            want.push_back(ltx25_av_block_tensors(cfg_, w));
            have.push_back(bind_ltx25_av_block(file, prefix, b, want.back()));
        }
        const uint64_t block_elems = ltx25_av_block_elems(cfg_, layout);
        Ltx25AvScratch unused;
        const uint64_t scratch_elems = plan_ltx25_scratch(cfg_, limits_, nullptr, unused), rope_elems = plan_rope(nullptr);
        const uint64_t elems = detail::checked_sum(detail::checked_mul(block_elems, weights.size()), scratch_elems, rope_elems);
        require_free_vram(q_, detail::checked_add(detail::checked_mul(elems, 2), options.prepack ? options.upload_chunk : 0),
                          options.vram_reserve_bytes);

        post_free_.armed = true;
        scratch_mem_ = {q_, static_cast<size_t>(scratch_elems)};
        rope_mem_ = {q_, static_cast<size_t>(rope_elems)};
        plan_ltx25_scratch(cfg_, limits_, scratch_mem_.get(), scratch_);
        plan_rope(rope_mem_.get());
        DevAlloc<uint16_t> staging;
        if (options.prepack) staging = {q_, options.upload_chunk / 2};
        const QueueDrain drain(q_);     // after staging: drains before it is freed
        for (size_t i = 0; i < weights.size(); ++i) {
            block_mem_.emplace_back(q_, static_cast<size_t>(block_elems));
            load(file, want[i], have[i], layout, options.upload_chunk, staging.get(), block_mem_.back().get());
        }
        blocks_ = std::move(weights);
    }

    // The buffers are freed only after the Level Zero launches that use them are done.
    ~Ltx25AvBlockRunner() {
        if (!drain_ltx25_l0(l0_gemm_)) quarantine();
    }
    Ltx25AvBlockRunner(const Ltx25AvBlockRunner&) = delete;
    Ltx25AvBlockRunner& operator=(const Ltx25AvBlockRunner&) = delete;

    const Ltx25AvBlockConfig& config() const { return cfg_; }
    int first_block() const { return first_; }
    int end_block() const { return end_; }
    size_t rounded_table_values() const { return rounded_; }

    // Uploads the RoPE tables of a clip shape. They stay until the next call.
    void set_rope(const Ltx25RopeHost& r) {
        if (quarantined_) throw std::runtime_error("Ltx25AvBlockRunner: quarantined after an earlier drain failure");
        const auto check = [](const vid::RopeTable<uint16_t>& t, int tokens, int limit, int dim) {
            if (t.tokens != tokens || tokens > limit || t.half != dim / 2 ||
                t.cos.size() != static_cast<size_t>(t.tokens) * static_cast<size_t>(t.half) || t.sin.size() != t.cos.size())
                throw std::invalid_argument("Ltx25AvBlockRunner: a RoPE table does not match the config or the limits");
        };
        const bool audio = limits_.a_tokens > 0;
        check(r.v_self, r.v_self.tokens, limits_.v_tokens, cfg_.v_dim());
        if (audio) {
            check(r.v_cross, r.v_self.tokens, limits_.v_tokens, cfg_.a_dim());
            check(r.a_self, r.a_self.tokens, limits_.a_tokens, cfg_.a_dim());
            check(r.a_cross, r.a_self.tokens, limits_.a_tokens, cfg_.a_dim());
        }
        rope_v_tokens_ = rope_a_tokens_ = 0;        // in case a copy throws
        const QueueDrain drain(q_);
        const auto put = [&](const vid::RopeTable<uint16_t>& t, const Ltx25RopeView& to) {
            // The views are const for the kernels; the memory is this object's own.
            copy_in(const_cast<uint16_t*>(to.cos), t.cos);
            copy_in(const_cast<uint16_t*>(to.sin), t.sin);
        };
        put(r.v_self, rope_.v_self);
        if (audio) {
            put(r.v_cross, rope_.v_cross);
            put(r.a_self, rope_.a_self);
            put(r.a_cross, rope_.a_cross);
        }
        rope_v_tokens_ = r.v_self.tokens;
        rope_a_tokens_ = audio ? r.a_self.tokens : 0;
    }

    // Runs blocks [first, end) of the model on device arrays and waits. set_rope() must match the token counts.
    void run(const Ltx25AvBlockInputs& in, int first, int end) {
        if (quarantined_) throw std::runtime_error("Ltx25AvBlockRunner: quarantined after an earlier drain failure");
        if (first < first_ || end <= first || end > end_) throw std::invalid_argument("Ltx25AvBlockRunner: blocks are not on this card");
        check_ltx25_inputs(in);
        if (in.v_tokens > limits_.v_tokens || in.a_tokens > limits_.a_tokens || in.v_context_tokens > limits_.v_context_tokens ||
            (in.a_tokens > 0 && in.a_context_tokens > limits_.a_context_tokens))
            throw std::invalid_argument("Ltx25AvBlockRunner: inputs exceed the limits");
        if (in.v_tokens != rope_v_tokens_ || (in.a_tokens > 0 && in.a_tokens != rope_a_tokens_))
            throw std::invalid_argument("Ltx25AvBlockRunner: the RoPE tables are for another clip shape");
        const QueueDrain drain(q_);
        struct L0DrainGuard {
            Ltx25AvBlockRunner& self;
            bool active = true;
            ~L0DrainGuard() { if (active && !drain_ltx25_l0(self.l0_gemm_)) self.quarantine(); }
        } l0_drain{*this};
        Ltx25GpuOps ops{q_, l0_gemm_};
        dev_prof_ = {};
        if (q_.has_property<sycl::property::queue::enable_profiling>()) ops.dev_prof = &dev_prof_;
        for (int b = first; b < end; ++b)
            run_ltx25_av_block(ops, cfg_, blocks_[static_cast<size_t>(b - first_)], in, rope_, scratch_);
        q_.wait_and_throw();        // every block ends with a SYCL kernel, so this covers the Level Zero launches too
        if (!drain_ltx25_l0(l0_gemm_)) {
            quarantine();
            throw std::runtime_error("Ltx25AvBlockRunner: Level Zero drain failed");
        }
        l0_drain.active = false;
    }
    void run(const Ltx25AvBlockInputs& in) { run(in, first_, end_); }
    const Ltx25BlockDevProf& dev_prof_last() const { return dev_prof_; }
    // Drops ownership of all device buffers without freeing (used when a cross-card peer drain fails).
    void quarantine() noexcept {
        quarantined_ = true;
        for (auto& m : block_mem_) m.leak();
        scratch_mem_.leak();
        rope_mem_.leak();
        post_free_.armed = false;
    }

private:
    void copy_in(uint16_t* dst, const std::vector<uint16_t>& src) {
        if (src.empty()) return;
        ScopedHostStage<uint16_t> host(std::min(src.size(), kLtx25UploadChunk / 2), {&q_});
        for_each_chunk(src.size() * 2, kLtx25UploadChunk, [&](uint64_t off, size_t n) {
            std::memcpy(host.data(), src.data() + off / 2, n);
            q_.memcpy(dst + off / 2, host.data(), n);
            q_.wait_and_throw();
        });
    }

    uint64_t plan_rope(uint16_t* base) {
        const uint64_t vt = detail::to_u64(limits_.v_tokens), at = detail::to_u64(limits_.a_tokens);
        const uint64_t v_half = detail::to_u64(cfg_.v_dim()) / 2, a_half = detail::to_u64(cfg_.a_dim()) / 2;
        uint64_t total = 0;
        const auto take = [&](Ltx25RopeView& view, uint64_t elems) {
            for (const uint16_t** slot : {&view.cos, &view.sin}) {
                if (base) *slot = base + total;
                total += ltx25_align32(elems);
            }
        };
        take(rope_.v_self, vt * v_half);
        take(rope_.v_cross, at ? vt * a_half : 0);
        take(rope_.a_self, at * a_half);
        take(rope_.a_cross, at * a_half);
        return total;
    }

    void load(const SingleSafetensorsFile& file, const std::vector<Ltx25BlockTensor>& want, const std::vector<const StTensor*>& have,
              vid::WeightLayout layout, size_t chunk, uint16_t* staging, uint16_t* mem) {
        ScopedHostStage<std::byte> host_stage(chunk, {&q_});
        for (size_t i = 0; i < want.size(); ++i) {
            const Ltx25BlockTensor& e = want[i];
            const bool pack = ltx25_stored_layout(e, layout) == vid::WeightLayout::Vnni16;
            rounded_ += detail::stream_bf16_rows(file, *have[i], e, pack ? 16 : 1, chunk, [&](int first, int count, const std::byte* src) {
                const size_t cols = static_cast<size_t>(e.cols), bytes = static_cast<size_t>(count) * cols * 2;
                std::memcpy(host_stage.data(), src, bytes);
                q_.memcpy(pack ? staging : mem + static_cast<size_t>(first) * cols, host_stage.data(), bytes);
                q_.wait_and_throw();
                if (!pack) return;
                vid::launch_pack_bf16_vnni(q_, staging, mem, first, count, e.rows, e.cols);
                q_.wait_and_throw();
            }, [&]() { (void)QueueDrain::drain(q_); });
            *e.slot = mem;
            mem += static_cast<size_t>(ltx25_stored_elems(e, layout));
        }
    }

    sycl::queue q_;
    Ltx25L0Gemm* l0_gemm_;                      // not owned
    Ltx25AvBlockConfig cfg_;
    Ltx25AvLimits limits_;
    int first_, end_;
    size_t rounded_ = 0;
    int rope_v_tokens_ = 0, rope_a_tokens_ = 0;
    bool quarantined_ = false;
    Ltx25AvScratch scratch_;
    Ltx25RopeViews rope_;
    Ltx25BlockDevProf dev_prof_{};
    std::vector<Ltx25AvBlockWeights> blocks_;
    PostFreeDrain post_free_;                   // before the allocations: runs after they are freed
    std::vector<DevAlloc<uint16_t>> block_mem_;
    DevAlloc<uint16_t> scratch_mem_, rope_mem_;
    QueueDrain drain_{q_};                      // last member: destroyed first
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
