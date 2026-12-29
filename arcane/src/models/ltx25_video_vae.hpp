#pragma once
// models/ltx25_video_vae.hpp — the LTX 2.5 video VAE decoder (NADiffusionDecoder, 312 BF16 tensors; the 84 encoder.* tensors
// of the same file are skipped).
//
// Follows comfy/ldm/lightricks/vae/na_diffusion_decoder.py and the eager comfy_kitchen na3d / rms_rope_:
//   stages 1-4   conv_in, then per stage some NABlocks (neighborhood attention + SwiGLU, pre-RMSNorm, residual adds) and a
//                linear pixel-shuffle upsample. The result is the context volume.
//   stage 5      8 DiffusionNABlocks denoise 4x4 pixel patches, guided by the context and by AdaLN scale and shift. The
//                published checkpoint takes one step and predicts x0; more steps and "v" prediction are implemented too.
//
// The decoder takes UN-NORMALIZED latents, as the reference module does. Ltx25LatentStats converts.
//
// Precision: BF16 activations, rounded where an eager PyTorch BF16 graph writes a tensor. Sums are FP32 on the GPU and FP64
// in the CPU reference. RoPE tables are FP32.
//
// One description of the graph (run_ltx25_vae_context, run_ltx25_vae_diffusion) drives the CPU reference and the GPU runner.
// Activations are channels last: [frames][height][width][channels]. Everything but Q, K and V is computed for a few frames at
// a time, which bounds the workspace without changing the result.

#include "ltx25_upscaler.hpp"
#include "ltx25_e2e.hpp"

#include <atomic>
#include <chrono>
#include <optional>
#include <numbers>
#include <string>

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------------------
enum class Ltx25VaeOutput { X0, V };

struct Ltx25VaeUpsample {
    std::array<int, 3> stride = {1, 1, 1};
    int reduction = 1;              // of the channels

    bool operator==(const Ltx25VaeUpsample&) const = default;
};

struct Ltx25VideoVaeConfig {
    static constexpr int kMaxStages = 8;
    static constexpr int kFreqDim = 256;        // of the timestep embedding; fixed in the reference

    int in_channels = 128;
    int out_channels = 3;
    int patch_size = 4;
    int head_dim = 64;
    // One entry per deterministic stage, then the diffusion stage.
    std::vector<int> stage_channels = {2048, 1024, 512, 512, 256};
    std::vector<int> stage_depths = {4, 6, 4, 2, 8};
    std::vector<std::array<int, 3>> stage_kernels = {{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}, {11, 11, 11}};
    std::vector<Ltx25VaeUpsample> upsamples = {{{1, 2, 2}, 2}, {{2, 1, 1}, 2}, {{2, 2, 2}, 1}, {{2, 2, 2}, 2}};
    std::array<int, 3> stage5_kernel = {11, 11, 11};
    int t_emb_dim = 384;
    int inference_steps = 1;
    double timestep_scale = 1000.0;
    Ltx25VaeOutput output = Ltx25VaeOutput::X0;
    float norm_eps = 1e-6f;
    double rope_base = 10000.0;

    int stages() const { return static_cast<int>(upsamples.size()); }
    int noised_channels() const { return out_channels * patch_size * patch_size; }
    // Row width of the pixel patches: whole cache lines, so that the XMX GEMM can read and write them.
    int noised_stride() const { return (noised_channels() + 31) / 32 * 32; }
    static int mlp_hidden(int dim) { return (4 * dim + 15) / 16 * 16; }
    static int volume(const std::array<int, 3>& s) { return s[0] * s[1] * s[2]; }
    int upsample_out(int stage) const {
        const Ltx25VaeUpsample& u = upsamples[static_cast<size_t>(stage)];
        return volume(u.stride) * stage_channels[static_cast<size_t>(stage)] / u.reduction;
    }
    // The last latent frame is repeated this often in front of stage 1, and the frames it yields are cropped after stage 4.
    int trailing_frames() const { return stage_kernels[0][0] / 2 * 2; }
    int temporal_upscale() const {
        int f = 1;
        for (const Ltx25VaeUpsample& u : upsamples) f *= u.stride[0];
        return f;
    }

    void validate() const {
        const auto need = [](bool ok, const char* what) {
            if (!ok) throw std::invalid_argument(std::string("Ltx25VideoVaeConfig: ") + what);
        };
        need(!upsamples.empty() && upsamples.size() <= static_cast<size_t>(kMaxStages), "there must be 1 to 8 upsamples");
        const size_t n = upsamples.size() + 1;
        need(stage_channels.size() == n && stage_depths.size() == n && stage_kernels.size() == n,
             "channels, depths and kernels need one entry per upsample plus one");
        need(in_channels > 0 && in_channels <= 4096, "in_channels is out of range");
        need(out_channels > 0 && out_channels <= 16 && patch_size > 0 && patch_size <= 16, "out_channels or patch_size is out of range");
        need(head_dim >= 16 && head_dim <= 256 && head_dim % 16 == 0, "head_dim must be a multiple of 16 in [16, 256]");
        for (const int c : stage_channels) need(c > 0 && c <= 4096 && c % head_dim == 0, "stage channels must be multiples of head_dim, at most 4096");
        for (const int d : stage_depths) need(d > 0 && d <= 64, "stage depths must be in [1, 64]");
        const auto kernel_ok = [](const std::array<int, 3>& k) { return std::all_of(k.begin(), k.end(), [](int v) { return v > 0 && v <= 64; }); };
        need(std::all_of(stage_kernels.begin(), stage_kernels.end(), kernel_ok) && kernel_ok(stage5_kernel), "attention kernels must be in [1, 64]");
        int64_t up_t = 1, up_h = patch_size, up_w = patch_size;
        for (size_t i = 0; i + 1 < n; ++i) {
            const Ltx25VaeUpsample& u = upsamples[i];
            for (const int s : u.stride) need(s > 0 && s <= 8, "upsample strides must be in [1, 8]");
            const int wide = volume(u.stride) * stage_channels[i];
            need(u.reduction > 0 && wide % u.reduction == 0 && wide / u.reduction % volume(u.stride) == 0, "an upsample does not divide its channels");
            need(wide / u.reduction / volume(u.stride) == stage_channels[i + 1], "an upsample does not yield the channels of the next stage");
            need(wide / u.reduction <= (1 << 15), "an upsample is too wide");
            up_t *= u.stride[0];
            up_h *= u.stride[1];
            up_w *= u.stride[2];
        }
        need(std::max({up_t, up_h, up_w}) <= (1 << 12), "the upsampling factor is too large");
        need(t_emb_dim > 0 && t_emb_dim <= 8192, "t_emb_dim is out of range");
        need(inference_steps > 0 && inference_steps <= 1000, "the number of inference steps must be in [1, 1000]");
        need(std::isfinite(timestep_scale) && timestep_scale > 0.0 &&
                 std::isfinite(static_cast<float>(timestep_scale)) && static_cast<float>(timestep_scale) > 0.0f,
             "timestep_scale must be finite and positive in FP32");
        need(std::isfinite(norm_eps) && norm_eps > 0.0f, "norm_eps must be finite and positive");
        need(std::isfinite(rope_base) && rope_base > 1.0, "rope_base must be finite and above 1");
    }
};

// Reads the file's "config" metadata. Throws when it describes a variant this header does not implement.
inline Ltx25VideoVaeConfig ltx25_video_vae_config_from_metadata(const SingleSafetensorsFile& file) {
    using Kind = JsonVal::Kind;
    const JsonVal root = detail::config_metadata(file);
    const detail::ConfigReader vae = detail::ConfigReader{file, root, "video"}.child("vae");
    vae.expect("_class_name", "CausalDiffusionVAE");
    if (vae.integer("dims") != 3) throw vae.fail("only dims 3 is supported");
    vae.expect("spatial_padding_mode", "zeros");
    const std::string& output = vae.need("model_output_type", Kind::String).s;
    if (output != "x0" && output != "v") throw vae.fail("model_output_type must be x0 or v");

    const detail::ConfigReader d = vae.child("decoder");
    static constexpr std::array<const char*, 15> kAllowedDecoderKeys = {
        "_class_name", "in_channels", "out_channels", "patch_size", "head_dim",
        "stage_channels", "stage_depths", "stage_kernels", "upsamples",
        "spatial_padding_mode", "resampler_kind", "stage5_kernel",
        "timestep_scale_multiplier", "default_num_inference_steps", "t_emb_dim",
    };
    for (const auto& [key, _] : d.obj.obj) {
        if (std::find(kAllowedDecoderKeys.begin(), kAllowedDecoderKeys.end(), key) == kAllowedDecoderKeys.end())
            throw d.fail("unsupported decoder config key: " + key);
    }
    d.expect("_class_name", "NADiffusionDecoder");
    d.expect("resampler_kind", "linear");
    d.expect("spatial_padding_mode", "zeros");
    const auto triple = [&](const JsonVal& v, const char* key) {
        if (v.kind != Kind::Array || v.arr.size() != 3) throw d.fail(std::string(key) + " needs three integers per entry");
        const std::vector<int> i = d.integers(v, key);
        return std::array<int, 3>{i[0], i[1], i[2]};
    };
    Ltx25VideoVaeConfig c;
    c.output = output == "v" ? Ltx25VaeOutput::V : Ltx25VaeOutput::X0;
    c.in_channels = d.integer("in_channels");
    c.out_channels = d.integer("out_channels");
    c.patch_size = d.integer("patch_size");
    c.head_dim = d.integer("head_dim");
    c.stage_channels = d.integers("stage_channels");
    c.stage_depths = d.integers("stage_depths");
    c.stage_kernels.clear();
    for (const JsonVal& k : d.need("stage_kernels", Kind::Array).arr) c.stage_kernels.push_back(triple(k, "stage_kernels"));
    c.stage5_kernel = triple(d.need("stage5_kernel", Kind::Array), "stage5_kernel");
    c.upsamples.clear();
    for (const JsonVal& u : d.need("upsamples", Kind::Array).arr) {
        if (u.kind != Kind::Array || u.arr.size() != 2 || u.arr[1].kind != Kind::Int || u.arr[1].i <= 0 || u.arr[1].i > (1 << 20))
            throw d.fail("upsamples needs [[t, h, w], reduction] entries");
        c.upsamples.push_back({triple(u.arr[0], "upsamples"), static_cast<int>(u.arr[1].i)});
    }
    if (d.obj.find("t_emb_dim")) c.t_emb_dim = d.integer("t_emb_dim");      // not in the published file
    c.inference_steps = d.integer("default_num_inference_steps");
    const JsonVal* scale = d.obj.find("timestep_scale_multiplier");
    if (!scale || (scale->kind != Kind::Double && scale->kind != Kind::Int)) throw d.fail("timestep_scale_multiplier is missing or has the wrong type");
    c.timestep_scale = scale->kind == Kind::Double ? scale->d : static_cast<double>(scale->i);
    c.validate();
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Layers and schema
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25VaeVector {
    std::string name;
    int size = 0;
    const uint16_t* w = nullptr;
};

// One NABlock or DiffusionNABlock. A linear layer is an Ltx25Conv with one tap and no spatial axes.
struct Ltx25VaeBlock {
    int dim = 0, hidden = 0;
    std::array<int, 3> kernel = {1, 1, 1};
    Ltx25VaeVector norm1, norm2, q_norm, k_norm;
    Ltx25Conv qkv, proj, up, gate, down;
    Ltx25Conv context;                  // diffusion blocks only: context.out > 0
};

// The layers with their names and shapes; the weight pointers are set when a file is loaded.
struct Ltx25VideoVaeNet {
    Ltx25VideoVaeConfig cfg;
    Ltx25Conv conv_in, conv_in_x_t, conv_out;
    std::vector<std::vector<Ltx25VaeBlock>> stages;
    std::vector<Ltx25Conv> upsamples;
    std::vector<Ltx25VaeBlock> diffusion;
    Ltx25VaeVector norm_out;
    // Conditioning. Evaluated once on the host, for every step of the schedule.
    Ltx25Conv t_mlp0, t_mlp2, adaln;
    std::vector<Ltx25VaeVector> tables;     // [7][dim] per diffusion block
    Ltx25VaeVector mean, std;               // per_channel_statistics

    static Ltx25Conv linear(const std::string& name, int in, int out, bool bias = true) {
        Ltx25Conv l;
        l.name = name;
        l.in = l.in_stride = in;
        l.out = l.out_stride = out;
        l.rank = 0;
        l.bias = bias;
        return l;
    }

    explicit Ltx25VideoVaeNet(const Ltx25VideoVaeConfig& c = {}) : cfg(c) {
        c.validate();
        const auto block = [&](const std::string& p, int dim, const std::array<int, 3>& kernel) {
            Ltx25VaeBlock b;
            b.dim = dim;
            b.hidden = Ltx25VideoVaeConfig::mlp_hidden(dim);
            b.kernel = kernel;
            b.norm1 = {p + "norm1.weight", dim};
            b.norm2 = {p + "norm2.weight", dim};
            b.q_norm = {p + "attn.q_norm.weight", c.head_dim};
            b.k_norm = {p + "attn.k_norm.weight", c.head_dim};
            b.qkv = linear(p + "attn.qkv", dim, 3 * dim);
            b.proj = linear(p + "attn.proj", dim, dim);
            b.up = linear(p + "mlp.w_up", dim, b.hidden, false);
            b.gate = linear(p + "mlp.w_gate", dim, b.hidden, false);
            b.down = linear(p + "mlp.w_down", b.hidden, dim, false);
            return b;
        };
        const std::string d = "decoder.";
        const int wide = c.stage_channels.back();
        conv_in = linear(d + "conv_in", c.in_channels, c.stage_channels[0]);
        for (int s = 0; s < c.stages(); ++s) {
            const size_t i = static_cast<size_t>(s);
            stages.emplace_back();
            for (int n = 0; n < c.stage_depths[i]; ++n)
                stages.back().push_back(block(d + "det_stages." + std::to_string(s) + "." + std::to_string(n) + ".", c.stage_channels[i], c.stage_kernels[i]));
            upsamples.push_back(linear(d + "upsamples." + std::to_string(s) + ".proj", c.stage_channels[i], c.upsample_out(s)));
        }
        conv_in_x_t = linear(d + "conv_in_x_t", c.noised_channels(), wide);
        conv_in_x_t.in_stride = c.noised_stride();
        for (int n = 0; n < c.stage_depths.back(); ++n) {
            const std::string p = d + "diff_blocks." + std::to_string(n) + ".";
            diffusion.push_back(block(p, wide, c.stage5_kernel));
            diffusion.back().context = linear(p + "context_proj", wide, wide);
            tables.push_back({p + "scale_shift_table", 7 * wide});
        }
        norm_out = {d + "norm_out.weight", wide};
        conv_out = linear(d + "conv_out", wide, c.noised_channels());
        conv_out.out_stride = c.noised_stride();
        t_mlp0 = linear(d + "t_embedder.mlp.0", Ltx25VideoVaeConfig::kFreqDim, c.t_emb_dim);
        t_mlp2 = linear(d + "t_embedder.mlp.2", c.t_emb_dim, c.t_emb_dim);
        adaln = linear(d + "shared_adaln.proj", c.t_emb_dim, 7 * wide);
        mean = {"per_channel_statistics.mean-of-means", c.in_channels};
        std = {"per_channel_statistics.std-of-means", c.in_channels};
    }

    // The layers the decoder multiplies activations with.
    template <class LinearFn, class VectorFn>
    void visit(LinearFn&& on_linear, VectorFn&& on_vector) {
        const auto block = [&](Ltx25VaeBlock& b) {
            if (b.context.out > 0) on_linear(b.context);
            on_vector(b.norm1);
            on_linear(b.qkv);
            on_vector(b.q_norm);
            on_vector(b.k_norm);
            on_linear(b.proj);
            on_vector(b.norm2);
            on_linear(b.gate);
            on_linear(b.up);
            on_linear(b.down);
        };
        on_linear(conv_in);
        for (size_t s = 0; s < stages.size(); ++s) {
            for (Ltx25VaeBlock& b : stages[s]) block(b);
            on_linear(upsamples[s]);
        }
        on_linear(conv_in_x_t);
        for (Ltx25VaeBlock& b : diffusion) block(b);
        on_vector(norm_out);
        on_linear(conv_out);
    }
    template <class LinearFn, class VectorFn>
    void visit_conditioning(LinearFn&& on_linear, VectorFn&& on_vector) {
        on_linear(t_mlp0);
        on_linear(t_mlp2);
        on_linear(adaln);
        for (Ltx25VaeVector& t : tables) on_vector(t);
        on_vector(mean);
        on_vector(std);
    }
};

inline std::vector<Ltx25NamedTensor> ltx25_video_vae_tensors(const Ltx25VideoVaeConfig& c = {}) {
    std::vector<Ltx25NamedTensor> out;
    Ltx25VideoVaeNet net(c);
    const auto linear = [&](Ltx25Conv& l) { ltx25_conv_tensors(l, out); };
    const auto vector = [&](Ltx25VaeVector& v) { out.push_back({v.name, {v.size}}); };
    net.visit(linear, vector);
    net.visit_conditioning(linear, vector);
    for (Ltx25NamedTensor& t : out)
        if (t.name.ends_with("scale_shift_table")) t.shape = {7, c.stage_channels.back()};
    out.push_back({"decoder.type_emb", {c.in_channels}});       // in the file, but the decoder never reads it
    return out;
}

// Exactly the decoder's tensors and the latent statistics (312 for the published config), plus any encoder.* tensors.
inline Ltx25FileReport check_ltx25_video_vae_schema(const SingleSafetensorsFile& file, const Ltx25VideoVaeConfig& c = {}) {
    return check_ltx25_named_tensors(file, ltx25_video_vae_tensors(c), "LTX 2.5 video VAE decoder", "encoder.");
}

namespace detail {
template <class Visit>
uint64_t vae_group_bytes(Visit&& visit, Ltx25ConvLayout layout) {
    uint64_t total = 0;
    visit([&](Ltx25Conv& l) { total = checked_add(total, ltx25_conv_bytes(l, layout)); },
          [&](Ltx25VaeVector& v) { total = checked_add(total, ltx25_align64(2 * to_u64(v.size))); });
    return total;
}

// load_conv() writes a Reference layer in pieces of a whole tap; the widest layers here are larger than its chunk.
template <class Writer>
void load_vae_linear(const SingleSafetensorsFile& file, Ltx25Conv& c, Ltx25ConvLayout layout, Writer& out) {
    if (layout == Ltx25ConvLayout::Packed) return load_conv(file, c, layout, out);
    const StTensor& t = file.require(c.name + ".weight");
    if (t.dtype != StDtype::BF16 || t.shape != c.shape()) throw std::runtime_error(t.name + ": unexpected dtype or shape");
    const std::byte* src = file.bytes(t);
    const int step = static_cast<int>(std::clamp<uint64_t>(out.chunk() / (2 * to_u64(c.out)), 1, 1 << 20));
    c.w = out.address_u16();
    for (int first = 0; first < c.in; first += step) {
        const int rows = std::min(step, c.in - first);
        const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(c.out);
        uint16_t* dst = out.begin_u16(elems);
        for (int i = first; i < first + rows; ++i)
            for (int o = 0; o < c.out; ++o) *dst++ = load_u16(src, c.file_index(o, i, 0));
        out.commit_u16(elems);
    }
    out.align_u16();
    drop_pages(file, t, 0, t.bytes);
    if (c.bias) c.b = load_vector(file, c.name + ".bias", to_u64(c.out_stride), out);
}

template <class Writer>
void load_vae_decoder(const SingleSafetensorsFile& file, Ltx25VideoVaeNet& net, Ltx25ConvLayout layout, Writer& out) {
    net.visit([&](Ltx25Conv& l) { load_vae_linear(file, l, layout, out); },
              [&](Ltx25VaeVector& v) { v.w = load_vector(file, v.name, to_u64(v.size), out); });
}
template <class Writer>
void load_vae_conditioning(const SingleSafetensorsFile& file, Ltx25VideoVaeNet& net, Writer& out) {
    net.visit_conditioning([&](Ltx25Conv& l) { load_vae_linear(file, l, Ltx25ConvLayout::Reference, out); },
                           [&](Ltx25VaeVector& v) { v.w = load_vector(file, v.name, to_u64(v.size), out); });
}
} // namespace detail

inline uint64_t ltx25_video_vae_weight_bytes(const Ltx25VideoVaeConfig& c, Ltx25ConvLayout layout) {
    Ltx25VideoVaeNet net(c);
    return detail::vae_group_bytes([&](auto&& l, auto&& v) { net.visit(l, v); }, layout);
}
inline uint64_t ltx25_video_vae_conditioning_bytes(const Ltx25VideoVaeConfig& c) {      // Reference layout
    Ltx25VideoVaeNet net(c);
    return detail::vae_group_bytes([&](auto&& l, auto&& v) { net.visit_conditioning(l, v); }, Ltx25ConvLayout::Reference);
}

// ---------------------------------------------------------------------------------------------------------------------
// Latent statistics
// ---------------------------------------------------------------------------------------------------------------------
// per_channel_statistics of the file. Latents are [channels][cells]; out may be the input. T = uint16_t rounds like a BF16
// tensor would, T = float computes in FP32.
struct Ltx25LatentStats {
    std::vector<float> mean, std;

    // normalized latent -> what the decoder and the latent upscaler take
    template <vid::Element T = float>
    void un_normalize(std::span<const float> in, std::span<float> out) const {
        each(in, out, [](float v, float m, float s) { return vid::round_as<T>(vid::round_as<T>(vid::round_as<T>(v) * s) + m); });
    }
    template <vid::Element T = float>
    void normalize(std::span<const float> in, std::span<float> out) const {
        each(in, out, [](float v, float m, float s) { return vid::round_as<T>(vid::round_as<T>(vid::round_as<T>(v) - m) / s); });
    }

private:
    template <class Fn>
    void each(std::span<const float> in, std::span<float> out, Fn&& fn) const {
        const size_t channels = mean.size();
        if (channels == 0 || std.size() != channels) throw std::invalid_argument("Ltx25LatentStats: no statistics are loaded");
        if (in.size() != out.size() || in.size() % channels != 0) throw std::invalid_argument("Ltx25LatentStats: the latent has the wrong size");
        const size_t cells = in.size() / channels;
        for (size_t c = 0; c < channels; ++c) {
            if (!std::isfinite(mean[c]) || !std::isfinite(std[c]) || std[c] <= 0.0f)
                throw std::invalid_argument("Ltx25LatentStats: mean must be finite and std must be finite and positive");
            for (size_t i = c * cells; i < (c + 1) * cells; ++i) out[i] = fn(in[i], mean[c], std[c]);
        }
    }
};

namespace detail {
inline Ltx25LatentStats vae_stats(const Ltx25VideoVaeNet& net) {
    Ltx25LatentStats s;
    for (int i = 0; i < net.cfg.in_channels; ++i) {
        const float m = bf16_to_f32(net.mean.w[i]);
        const float sd = bf16_to_f32(net.std.w[i]);
        if (!std::isfinite(m) || !std::isfinite(sd) || sd <= 0.0f)
            throw std::runtime_error("LTX 2.5 video VAE: per_channel_statistics mean must be finite and std must be finite and positive");
        s.mean.push_back(m);
        s.std.push_back(sd);
    }
    return s;
}
} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Index rules shared by the CPU reference and the kernels. Usable in device code.
// ---------------------------------------------------------------------------------------------------------------------
// First key of the window of query i on one axis, NATTEN style: exactly min(kernel, length) keys, centered on the query and
// shifted inward at the borders. `window` is min(kernel, length).
constexpr int ltx25_na_window_start(int i, int window, int length) {
    const int s = i - window / 2, last = length - window;
    return s < 0 ? 0 : s > last ? last : s;
}

// Channel of pixel (ph, pw) of color c inside a patch: "b c f (h q) (w r) -> b (c r q) f h w". The column comes before the row.
constexpr int ltx25_vae_patch_channel(int c, int ph, int pw, int patch) { return (c * patch + pw) * patch + ph; }

// LinearPixelShuffleUpsample, "b t h w (c p1 p2 p3) -> b (t p1) (h p2) (w p3) c". Cells and channel of the projection that
// element c of output cell (t, h, w) comes from; `drop` leading output frames are skipped.
struct Ltx25VaeShuffle {
    uint32_t p1 = 1, p2 = 1, p3 = 1;
    uint32_t height = 0, width = 0;     // of the input grid
    uint32_t channels = 0;              // of the output
    uint32_t drop = 0;

    constexpr size_t source(uint32_t t, uint32_t h, uint32_t w, uint32_t c) const {
        const uint32_t f = t + drop, cell = ((f / p1) * height + h / p2) * width + w / p3;
        const uint32_t sub = ((c * p1 + f % p1) * p2 + h % p2) * p3 + w % p3;
        return static_cast<size_t>(cell) * (static_cast<size_t>(channels) * p1 * p2 * p3) + sub;
    }
};

// Pairs of a head that rotate with the time, height and width position (default_rope_dim_split, halved).
constexpr std::array<uint32_t, 3> ltx25_vae_rope_pairs(int head_dim) {
    int t = head_dim / 4 / 2 * 2, hw = (head_dim - t) / 2;
    if (hw % 2 != 0) {
        t -= 2;
        hw = (head_dim - t) / 2;
    }
    return {static_cast<uint32_t>(t / 2), static_cast<uint32_t>(hw / 2), static_cast<uint32_t>(hw / 2)};
}

// FP32 {cos, sin} per axis, position and pair. The frequencies depend only on the head dimension, so all stages share it.
struct Ltx25VaeRope {
    const float* data = nullptr;
    std::array<uint32_t, 3> pairs = {0, 0, 0};
    std::array<uint32_t, 3> offset = {0, 0, 0};

    constexpr size_t index(uint32_t pair, uint32_t t, uint32_t h, uint32_t w) const {
        if (pair < pairs[0])
            return offset[0] + (static_cast<size_t>(t) * pairs[0] + pair) * 2;
        pair -= pairs[0];
        if (pair < pairs[1])
            return offset[1] + (static_cast<size_t>(h) * pairs[1] + pair) * 2;
        pair -= pairs[1];
        return offset[2] + (static_cast<size_t>(w) * pairs[2] + pair) * 2;
    }
};

inline Ltx25VaeRope ltx25_vae_rope_layout(int head_dim, const std::array<int, 3>& positions, const float* data = nullptr) {
    Ltx25VaeRope r{data, ltx25_vae_rope_pairs(head_dim), {}};
    for (size_t a = 1; a < 3; ++a) r.offset[a] = r.offset[a - 1] + static_cast<uint32_t>(positions[a - 1]) * r.pairs[a - 1] * 2;
    return r;
}

// Frequencies in FP64, cast to FP32; angles, cos and sin in FP32.
inline std::vector<float> ltx25_vae_rope_table(int head_dim, const std::array<int, 3>& positions, double base) {
    std::vector<float> out;
    const std::array<uint32_t, 3> pairs = ltx25_vae_rope_pairs(head_dim);
    for (size_t a = 0; a < 3; ++a)
        for (int pos = 0; pos < positions[a]; ++pos)
            for (uint32_t i = 0; i < pairs[a]; ++i) {
                const float freq = static_cast<float>(1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(2 * pairs[a])));
                const float angle = static_cast<float>(pos) * freq;
                out.push_back(std::cos(angle));
                out.push_back(std::sin(angle));
            }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Shapes and buffer sizes
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25VaeChunkTokens = 16384;

// Every grid of one decode. No heap memory: forward() builds one per call. Throws for sizes the kernels cannot index: they use
// 32-bit element indices, an nd_range holds at most 2^31 work-items, and a 2D load takes at most 2^24 rows.
struct Ltx25VideoVaeShape {
    int stages = 0;
    std::array<std::array<int, 3>, Ltx25VideoVaeConfig::kMaxStages + 1> grid{};     // tokens per stage; [stages] = the context, uncropped
    std::array<int, Ltx25VideoVaeConfig::kMaxStages + 1> step{};                    // frames computed at a time; [stages] = the diffusion stage
    int latent_frames = 0, padded_frames = 0;
    int frames = 0;                                                                 // of the video and of the diffusion stage
    int height = 0, width = 0;                                                      // of the video, in pixels
    bool drop = true;

    // Sizes in elements, whole cache lines each.
    uint64_t latent = 0;                        // conv_in rows
    std::array<uint64_t, 2> x{};                // stage i uses x[i % 2]
    uint64_t pairs = 0;                         // of each of Q, K and V
    uint64_t work = 0;
    uint64_t pixels = 0;                        // of x_t, and of the model output
    std::array<int, 3> positions{};             // of the RoPE table

    Ltx25VideoVaeShape(const Ltx25VideoVaeConfig& c, const Ltx25LatentGrid& g, bool drop_leading_frame, bool pad_trailing,
                       int chunk_tokens = kLtx25VaeChunkTokens)
        : stages(c.stages()), latent_frames(g.frames), drop(drop_leading_frame) {
        const auto need = [](bool ok, const char* what) {
            if (!ok) throw std::invalid_argument(std::string("LTX 2.5 video VAE: ") + what);
        };
        c.validate();
        need(chunk_tokens > 0 && chunk_tokens <= (1 << 16), "chunk_tokens must be in [1, 65536]");
        need(g.frames > 0 && g.height > 0 && g.width > 0, "the latent is empty");
        need(g.frames <= kLtx25MaxFrames && g.height <= kLtx25MaxPixels && g.width <= kLtx25MaxPixels, "the latent is too large");
        const int trailing = pad_trailing ? c.trailing_frames() : 0;
        padded_frames = g.frames + trailing;

        // The most tokens a launch can cover. Smaller grids never need more, which `frames * frame size` does not guarantee: a small
        // frame can fill chunk_tokens better than a large one.
        const auto rows = [&](uint64_t tokens, int64_t per_frame) { return std::min(tokens, static_cast<uint64_t>(std::max<int64_t>(chunk_tokens, per_frame))); };
        constexpr int64_t kElems = (int64_t{1} << 31) - 4096;       // less the rounding up to whole work-groups
        const auto check = [&](int64_t t, int64_t h, int64_t w, int64_t dim, int64_t widest, int& frames_per_step) {
            // Below 2^16 * 2^12 per axis, so the products are checked one at a time.
            need(h * w <= (1 << 24) && t * (h * w) <= (1 << 24) && t * h * w * dim <= kElems, "the latent is too large");
            need(static_cast<int64_t>(rows(static_cast<uint64_t>(t * h * w), h * w)) * widest <= kElems, "one launch would be too large");
            frames_per_step = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, chunk_tokens / (h * w)), t));
        };
        const auto grow = [](uint64_t& v, uint64_t elems) { v = std::max(v, aligned(elems)); };
        const auto attention = [&](size_t i, uint64_t tokens, uint64_t n, uint64_t d) {
            const uint64_t hidden = detail::to_u64(Ltx25VideoVaeConfig::mlp_hidden(static_cast<int>(d)));
            grow(pairs, tokens * d / 2);
            grow(work, aligned(n * d) + std::max(aligned(n * 3 * d), 2 * aligned(n * hidden)));
            for (size_t a = 0; a < 3; ++a) positions[a] = std::max(positions[a], grid[i][a]);
        };

        int64_t t = padded_frames, h = g.height, w = g.width;
        for (size_t i = 0; i <= static_cast<size_t>(stages); ++i) {
            const bool last = i == static_cast<size_t>(stages);
            const int dim = c.stage_channels[i];
            const int widest = std::max({3 * dim, Ltx25VideoVaeConfig::mlp_hidden(dim), last ? c.noised_stride() : c.upsample_out(static_cast<int>(i))});
            check(t, h, w, last ? std::max(dim, c.noised_stride()) : dim, widest, step[i]);
            grid[i] = {static_cast<int>(t), static_cast<int>(h), static_cast<int>(w)};
            const uint64_t tokens = static_cast<uint64_t>(t * h * w), d = detail::to_u64(dim);
            grow(x[i % 2], tokens * d);
            if (last) break;
            const uint64_t n = rows(tokens, h * w);
            attention(i, tokens, n, d);
            grow(work, n * detail::to_u64(c.upsample_out(static_cast<int>(i))));
            const std::array<int, 3>& s = c.upsamples[i].stride;
            t = t * s[0] - (s[0] == 2 && drop ? 1 : 0);
            h *= s[1];
            w *= s[2];
        }
        const int64_t kept = t - static_cast<int64_t>(trailing) * c.temporal_upscale();
        need(kept > 0, "no frame is left after cropping the trailing ones");
        frames = static_cast<int>(kept);
        height = static_cast<int>(h) * c.patch_size;
        width = static_cast<int>(w) * c.patch_size;
        const uint64_t d = detail::to_u64(c.stage_channels.back());
        const size_t last = static_cast<size_t>(stages);
        step[last] = std::min(step[last], frames);
        grow(x[(last + 1) % 2], tokens() * d);
        attention(last, tokens(), rows(tokens(), h * w), d);
        latent = aligned(static_cast<uint64_t>(padded_frames) * detail::to_u64(g.height) * detail::to_u64(g.width) * detail::to_u64(c.in_channels));
        pixels = aligned(tokens() * detail::to_u64(c.noised_stride()));
    }

    static uint64_t aligned(uint64_t elems) { return (elems + 31) / 32 * 32; }

    std::array<int, 3> diffusion_grid() const { return {frames, grid[static_cast<size_t>(stages)][1], grid[static_cast<size_t>(stages)][2]}; }
    uint64_t tokens() const {       // of the diffusion stage
        const std::array<int, 3> g = diffusion_grid();
        return static_cast<uint64_t>(g[0]) * static_cast<uint64_t>(g[1]) * static_cast<uint64_t>(g[2]);
    }
    size_t rgb_elems(const Ltx25VideoVaeConfig& c) const {
        return static_cast<size_t>(c.out_channels) * static_cast<size_t>(frames) * static_cast<size_t>(height) * static_cast<size_t>(width);
    }
    // All BF16 activations but Q, K and V.
    uint64_t activation_elems() const { return latent + x[0] + x[1] + work + 2 * pixels; }
    size_t rope_floats(int head_dim) const {
        const std::array<uint32_t, 3> p = ltx25_vae_rope_pairs(head_dim);
        size_t n = 0;
        for (size_t a = 0; a < 3; ++a) n += static_cast<size_t>(positions[a]) * p[a] * 2;
        return n;
    }
    // True when a decode of this shape can run in the buffers of `cap`.
    bool fits(const Ltx25VideoVaeShape& cap) const {
        bool ok = latent <= cap.latent && x[0] <= cap.x[0] && x[1] <= cap.x[1] && pairs <= cap.pairs && work <= cap.work && pixels <= cap.pixels;
        for (size_t a = 0; a < 3; ++a) ok = ok && positions[a] <= cap.positions[a];
        return ok;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Timestep conditioning
// ---------------------------------------------------------------------------------------------------------------------
// torch.linspace(1, 1 / steps, steps) in FP32.
inline float ltx25_vae_timestep(int step, int steps) {
    const float end = static_cast<float>(1.0 / steps);
    if (steps == 1) return 1.0f;
    const float delta = (end - 1.0f) / static_cast<float>(steps - 1);
    return step < steps / 2 ? 1.0f + delta * static_cast<float>(step) : end - delta * static_cast<float>(steps - 1 - step);
}

// get_timestep_embedding(t, out.size(), flip_sin_to_cos = True, downscale_freq_shift = 0): cosines, then sines. FP32.
inline void ltx25_timestep_embedding(float t, std::span<float> out) {
    const size_t half = out.size() / 2;
    if (half == 0 || out.size() % 2 != 0) throw std::invalid_argument("ltx25_timestep_embedding: the size must be even and positive");
    const float log_period = static_cast<float>(-std::log(10000.0));
    for (size_t i = 0; i < half; ++i) {
        const float angle = t * std::exp(log_period * static_cast<float>(i) / static_cast<float>(half));
        out[i] = std::cos(angle);
        out[half + i] = std::sin(angle);
    }
}

// Rows of a block's modulation.
enum Ltx25VaeModRow { kVaeScaleMsa = 0, kVaeShiftMsa = 1, kVaeScaleMlp = 2, kVaeShiftMlp = 3, kVaeModRows = 4 };

// One step: [blocks][kVaeModRows][dim], scale_shift_table included. The gates of the reference (rows 2, 5 and 6) are unused.
template <vid::Element T>
std::vector<T> ltx25_vae_modulation(const Ltx25VideoVaeNet& net, float timestep) {
    const auto row = [](const Ltx25Conv& c, const std::vector<T>& in) {
        std::vector<T> out(static_cast<size_t>(c.out));
        ltx25_cpu_conv<T>(c, ltx25_conv_map(c, {1, 1, 1}), in.data(), out.data());
        return out;
    };
    const auto silu = [](std::vector<T> v) {
        vid::cpu_silu<T>(v.data(), v.data(), 1, static_cast<int>(v.size()));
        return v;
    };
    std::array<float, Ltx25VideoVaeConfig::kFreqDim> emb;
    ltx25_timestep_embedding(static_cast<float>(net.cfg.timestep_scale) * timestep, emb);
    std::vector<T> in;
    for (const float e : emb) in.push_back(vid::store_from_f32<T>(e));
    const std::vector<T> shared = row(net.adaln, silu(row(net.t_mlp2, silu(row(net.t_mlp0, in)))));

    constexpr std::array<size_t, kVaeModRows> kChunk = {0, 1, 3, 4};
    const size_t dim = static_cast<size_t>(net.cfg.stage_channels.back());
    std::vector<T> out;
    for (const Ltx25VaeVector& table : net.tables)
        for (const size_t chunk : kChunk)
            for (size_t d = 0; d < dim; ++d)
                out.push_back(vid::store_from_f32<T>(vid::load_as_f32(shared[chunk * dim + d]) + bf16_to_f32(table.w[chunk * dim + d])));
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Pixels
// ---------------------------------------------------------------------------------------------------------------------
// Standard normal noise as a function of the seed and the element index, so that any part can be made on its own and the CPU
// reference and the card start from the same numbers. This is NOT torch's generator: to reproduce a ComfyUI decode, pass its
// noise to forward_with_noise().
class Ltx25Noise {
public:
    explicit Ltx25Noise(uint64_t seed) : key_(mix(seed + kStep)) {}

    void fill(size_t first, std::span<float> out) const {
        for (size_t i = 0; i < out.size();) {
            const std::array<float, 2> two = pair((first + i) / 2);
            if ((first + i) % 2 != 0) {
                out[i++] = two[1];
                continue;
            }
            out[i++] = two[0];
            if (i < out.size()) out[i++] = two[1];
        }
    }

private:
    static constexpr uint64_t kStep = 0x9E3779B97F4A7C15u;
    static uint64_t mix(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return z ^ (z >> 31);
    }
    std::array<float, 2> pair(uint64_t index) const {       // Box-Muller on two 32-bit uniforms
        const uint64_t z = mix(key_ + (index + 1) * kStep);
        const double r = std::sqrt(-2.0 * std::log((static_cast<double>(z >> 32) + 0.5) * 0x1p-32));
        const double a = 2.0 * std::numbers::pi * (static_cast<double>(z & 0xFFFFFFFFu) * 0x1p-32);
        return {static_cast<float>(r * std::cos(a)), static_cast<float>(r * std::sin(a))};
    }
    uint64_t key_;
};

namespace detail {
// fn(index into [out_channels][frames][height][width] of the first pixel, pixels, patch rows, patch row, color) for each run of
// pixels in token rows [first, first + rows). A token row is one (frame, patch height) line of the diffusion grid.
template <class Fn>
void each_patch_run(const Ltx25VideoVaeConfig& c, const Ltx25VideoVaeShape& s, size_t first, size_t rows, Fn&& fn) {
    const size_t p = static_cast<size_t>(c.patch_size), wide = static_cast<size_t>(s.width) / p, high = static_cast<size_t>(s.height) / p;
    constexpr size_t kTokens = 32;
    for (size_t r = 0; r < rows; ++r)
        for (int color = 0; color < c.out_channels; ++color)
            for (size_t ph = 0; ph < p; ++ph) {
                const size_t frame = (first + r) / high, line = (first + r) % high * p + ph;
                const size_t base = ((static_cast<size_t>(color) * static_cast<size_t>(s.frames) + frame) * static_cast<size_t>(s.height) + line) * static_cast<size_t>(s.width);
                for (size_t w = 0; w < wide; w += kTokens) fn(base + w * p, std::min(kTokens, wide - w) * p, r * wide + w, static_cast<int>(ph), color);
            }
}
} // namespace detail

// Token rows [first, first + rows) of patchify(x_t), noised_stride() elements per token. source(index, span) yields consecutive
// elements of the planar video.
template <vid::Element T, class Source>
void ltx25_vae_patchify(const Ltx25VideoVaeConfig& c, const Ltx25VideoVaeShape& s, size_t first, size_t rows, Source&& source, T* out) {
    const size_t p = static_cast<size_t>(c.patch_size), stride = static_cast<size_t>(c.noised_stride());
    std::fill_n(out, rows * (static_cast<size_t>(s.width) / p) * stride, T{0});
    detail::each_patch_run(c, s, first, rows, [&](size_t at, size_t n, size_t token, int ph, int color) {
        std::array<float, 32 * 16> line;
        source(at, std::span<float>(line.data(), n));
        for (size_t i = 0; i < n; ++i)
            out[(token + i / p) * stride + static_cast<size_t>(ltx25_vae_patch_channel(color, ph, static_cast<int>(i % p), c.patch_size))] =
                vid::store_from_f32<T>(line[i]);
    });
}

// The reverse, into the planar video.
template <vid::Element T>
void ltx25_vae_unpatchify(const Ltx25VideoVaeConfig& c, const Ltx25VideoVaeShape& s, size_t first, size_t rows, const T* in, std::span<float> rgb) {
    const size_t p = static_cast<size_t>(c.patch_size), stride = static_cast<size_t>(c.noised_stride());
    detail::each_patch_run(c, s, first, rows, [&](size_t at, size_t n, size_t token, int ph, int color) {
        for (size_t i = 0; i < n; ++i)
            rgb[at + i] = vid::load_as_f32(in[(token + i / p) * stride + static_cast<size_t>(ltx25_vae_patch_channel(color, ph, static_cast<int>(i % p), c.patch_size))]);
    });
}

// Cells [first, first + count) of the conv_in rows: channels last, the last latent frame repeated past the end.
template <vid::Element T>
void ltx25_vae_latent_rows(const Ltx25VideoVaeConfig& c, const Ltx25LatentGrid& g, std::span<const float> latent, size_t first, size_t count, T* out) {
    const size_t channels = static_cast<size_t>(c.in_channels), per_frame = static_cast<size_t>(g.height) * static_cast<size_t>(g.width), cells = g.cells();
    for (size_t i = 0; i < count; ++i) {
        const size_t cell = first + i, frame = std::min(cell / per_frame, static_cast<size_t>(g.frames) - 1);
        for (size_t k = 0; k < channels; ++k) *out++ = vid::store_from_f32<T>(latent[k * cells + frame * per_frame + cell % per_frame]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------------------------------------
// Pair holds two consecutive elements of a head: the two a RoPE rotation mixes.
template <class T, class Pair>
struct Ltx25VaeBuffers {
    const T* latent = nullptr;          // [padded frames * height * width][in_channels]
    std::array<T*, 2> x{};
    Pair *q = nullptr, *k = nullptr, *v = nullptr;      // [tokens][heads][head_dim / 2]
    T* work = nullptr;
    T* pixels = nullptr;                // x_t, [tokens][noised_stride]
    T* output = nullptr;                // of the model, the same shape
    const T* modulation = nullptr;      // [steps][blocks][kVaeModRows][dim]
    Ltx25VaeRope rope;
};

// Where the first token of a launch sits, and the grid around it.
struct Ltx25VaeSlice {
    std::array<int, 3> grid = {1, 1, 1};
    size_t first = 0, rows = 0;         // tokens
};

// Na3dXmx64Kernel: one thread computes 8 queries of one head, 2 rows by 4 columns of a frame, and reads the keys of one window
// row with a single 16-row load.
inline constexpr int kLtx25Na3dRows = 2, kLtx25Na3dCols = 4, kLtx25Na3dKeys = 16;

// Whether that kernel can take a launch; the SPMD kernels take the rest. kw is the window width after clipping to the grid, and
// qkv the bitwise OR of the three addresses.
constexpr bool ltx25_na3d_use_xmx(int head_dim, int kw, const Ltx25VaeSlice& s, uintptr_t qkv, uintptr_t out) {
    if (head_dim != 64 || kw <= 0 || kLtx25Na3dCols + kw - 1 > kLtx25Na3dKeys ||
        s.grid[0] <= 0 || s.grid[1] <= 0 || s.grid[2] <= 0 || s.rows <= 0) return false;
    const size_t per_frame = static_cast<size_t>(s.grid[1]) * static_cast<size_t>(s.grid[2]);
    return s.first % per_frame == 0 && s.rows % per_frame == 0 && qkv % 64 == 0 && out % 16 == 0;
}

// Its threads: head and frame, then query tiles down and across. A work-group stays inside one head and frame, where the
// windows overlap most, and has at most 16 threads.
struct Ltx25Na3dGrid {
    std::array<size_t, 3> global{}, local{};
};
constexpr Ltx25Na3dGrid ltx25_na3d_grid(int heads, const Ltx25VaeSlice& s) {
    const size_t height = static_cast<size_t>(s.grid[1]), width = static_cast<size_t>(s.grid[2]);
    const size_t down = (height + kLtx25Na3dRows - 1) / kLtx25Na3dRows, across = (width + kLtx25Na3dCols - 1) / kLtx25Na3dCols;
    return {{static_cast<size_t>(heads) * (s.rows / (height * width)), down, across}, {1, vid::local_size(down, 4), vid::local_size(across, 4)}};
}

namespace detail {
template <class Fn>
void each_vae_slice(const std::array<int, 3>& grid, int step, Fn&& fn) {
    const size_t per_frame = static_cast<size_t>(grid[1]) * static_cast<size_t>(grid[2]);
    for (int t = 0; t < grid[0]; t += step)
        fn(Ltx25VaeSlice{grid, static_cast<size_t>(t) * per_frame, static_cast<size_t>(std::min(step, grid[0] - t)) * per_frame});
}
} // namespace detail

// The attention and the MLP of one block, both added to x. mod is null or [kVaeModRows][dim].
template <class Ops, class T, class Pair>
void run_ltx25_vae_block(Ops& ops, const Ltx25VaeBlock& b, const std::array<int, 3>& grid, int step, T* x, const T* mod, const Ltx25VaeBuffers<T, Pair>& buf) {
    const size_t dim = static_cast<size_t>(b.dim), hidden = static_cast<size_t>(b.hidden);
    const auto row = [&](size_t i) { return mod ? mod + i * dim : nullptr; };
    detail::each_vae_slice(grid, step, [&](const Ltx25VaeSlice& s) {
        T* const raw = buf.work + Ltx25VideoVaeShape::aligned(s.rows * dim);
        ops.pre_norm(b.norm1, row(kVaeScaleMsa), row(kVaeShiftMsa), x + s.first * dim, buf.work, s.rows);
        ops.linear(b.qkv, buf.work, raw, s.rows);
        ops.split_qkv(b, s, raw, buf);
    });
    // Q, K and V are complete, so x may change from here on.
    detail::each_vae_slice(grid, step, [&](const Ltx25VaeSlice& s) {
        T* const y = buf.work + Ltx25VideoVaeShape::aligned(s.rows * dim);
        ops.attention(b, s, buf, buf.work);
        ops.linear(b.proj, buf.work, y, s.rows);
        ops.add(x + s.first * dim, y, s.rows * dim);
    });
    detail::each_vae_slice(grid, step, [&](const Ltx25VaeSlice& s) {
        T* const gate = buf.work + Ltx25VideoVaeShape::aligned(s.rows * dim);
        T* const up = gate + Ltx25VideoVaeShape::aligned(s.rows * hidden);
        ops.pre_norm(b.norm2, row(kVaeScaleMlp), row(kVaeShiftMlp), x + s.first * dim, buf.work, s.rows);
        ops.linear(b.gate, buf.work, gate, s.rows);
        ops.linear(b.up, buf.work, up, s.rows);
        ops.swiglu(gate, up, s.rows * hidden);
        ops.linear(b.down, gate, buf.work, s.rows);
        ops.add(x + s.first * dim, buf.work, s.rows * dim);
    });
}

// Stages 1-4. Returns the context; its trailing frames are to be ignored.
template <class Ops, class T, class Pair>
const T* run_ltx25_vae_context(Ops& ops, const Ltx25VideoVaeNet& net, const Ltx25VideoVaeShape& s, const Ltx25VaeBuffers<T, Pair>& buf) {
    const std::array<int, 3>& first = s.grid[0];
    ops.linear(net.conv_in, buf.latent, buf.x[0], static_cast<size_t>(first[0]) * static_cast<size_t>(first[1]) * static_cast<size_t>(first[2]));
    for (size_t i = 0; i < net.stages.size(); ++i) {
        T *const x = buf.x[i % 2], *const next = buf.x[(i + 1) % 2];
        for (const Ltx25VaeBlock& b : net.stages[i]) run_ltx25_vae_block(ops, b, s.grid[i], s.step[i], x, static_cast<const T*>(nullptr), buf);

        const Ltx25Conv& up = net.upsamples[i];
        const std::array<int, 3>& p = net.cfg.upsamples[i].stride;
        const int drop = p[0] == 2 && s.drop ? 1 : 0, channels = net.cfg.stage_channels[i + 1];
        const Ltx25VaeShuffle map{static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]), static_cast<uint32_t>(p[2]), static_cast<uint32_t>(s.grid[i][1]),
                                  static_cast<uint32_t>(s.grid[i][2]), static_cast<uint32_t>(channels), 0};
        const size_t out_frame = static_cast<size_t>(s.grid[i + 1][1]) * static_cast<size_t>(s.grid[i + 1][2]) * static_cast<size_t>(channels);
        const size_t in_frame = static_cast<size_t>(s.grid[i][1]) * static_cast<size_t>(s.grid[i][2]);
        detail::each_vae_slice(s.grid[i], s.step[i], [&](const Ltx25VaeSlice& at) {
            ops.linear(up, x + at.first * static_cast<size_t>(up.in), buf.work, at.rows);
            Ltx25VaeShuffle m = map;
            m.drop = at.first == 0 ? static_cast<uint32_t>(drop) : 0;
            const size_t t0 = at.first / in_frame * static_cast<size_t>(p[0]), frames = at.rows / in_frame * static_cast<size_t>(p[0]) - m.drop;
            ops.shuffle(m, buf.work, next + (at.first == 0 ? 0 : t0 - static_cast<size_t>(drop)) * out_frame, frames * out_frame);
        });
    }
    return buf.x[net.stages.size() % 2];
}

// Stage 5, every step of the schedule. Returns buf.output or buf.pixels, whichever holds the video.
template <class Ops, class T, class Pair>
const T* run_ltx25_vae_diffusion(Ops& ops, const Ltx25VideoVaeNet& net, const Ltx25VideoVaeShape& s, const T* context, const Ltx25VaeBuffers<T, Pair>& buf) {
    const Ltx25VideoVaeConfig& c = net.cfg;
    const std::array<int, 3> grid = s.diffusion_grid();
    const size_t dim = static_cast<size_t>(c.stage_channels.back()), tokens = static_cast<size_t>(s.tokens()), stride = static_cast<size_t>(c.noised_stride());
    const int step = s.step[static_cast<size_t>(s.stages)];
    T* const x = buf.x[(net.stages.size() + 1) % 2];
    const T* mod = buf.modulation;
    for (int n = 0; n < c.inference_steps; ++n) {
        ops.linear(net.conv_in_x_t, buf.pixels, x, tokens);
        for (const Ltx25VaeBlock& b : net.diffusion) {
            detail::each_vae_slice(grid, step, [&](const Ltx25VaeSlice& at) {
                ops.linear(b.context, context + at.first * dim, buf.work, at.rows);
                ops.add(x + at.first * dim, buf.work, at.rows * dim);
            });
            run_ltx25_vae_block(ops, b, grid, step, x, mod, buf);
            mod += kVaeModRows * dim;
        }
        detail::each_vae_slice(grid, step, [&](const Ltx25VaeSlice& at) {
            ops.pre_norm(net.norm_out, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), x + at.first * dim, buf.work, at.rows);
            ops.linear(net.conv_out, buf.work, buf.output + at.first * stride, at.rows);
        });
        const bool last = n == c.inference_steps - 1;
        if (last && c.output == Ltx25VaeOutput::X0) return buf.output;
        const float now = ltx25_vae_timestep(n, c.inference_steps), next = last ? 0.0f : ltx25_vae_timestep(n + 1, c.inference_steps);
        // velocity = (x_t - x0) / now for x0 prediction; x_t -= (now - next) * velocity
        ops.euler(buf.pixels, buf.output, tokens * stride, now - next, c.output == Ltx25VaeOutput::X0 ? now : 0.0f);
    }
    return buf.pixels;
}

// Wall times of one forward().
struct Ltx25VideoVaeTimings {
    double upload_ms = 0.0, context_ms = 0.0, diffusion_ms = 0.0, download_ms = 0.0;
    double total_ms = 0.0;
};

namespace detail {
class VaeClock {
public:
    explicit VaeClock(Ltx25VideoVaeTimings* out) : out_(out) {}
    explicit operator bool() const { return out_ != nullptr; }
    void lap(double Ltx25VideoVaeTimings::*slot) {
        if (!out_) return;
        const auto now = Clock::now();
        out_->*slot = ms(last_, now);
        out_->total_ms = ms(start_, now);
        last_ = now;
    }

private:
    using Clock = std::chrono::steady_clock;
    static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
    Ltx25VideoVaeTimings* out_;
    Clock::time_point start_ = Clock::now(), last_ = start_;
};

inline void check_vae_spans(const Ltx25VideoVaeConfig& c, const Ltx25VideoVaeShape& s, const Ltx25LatentGrid& g, size_t latent, size_t rgb) {
    if (latent != g.cells() * static_cast<size_t>(c.in_channels)) throw std::invalid_argument("LTX 2.5 video VAE: the latent has the wrong size");
    if (rgb != s.rgb_elems(c)) throw std::invalid_argument("LTX 2.5 video VAE: the noise or the video has the wrong size");
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------------------------------
template <vid::Element T>
struct Ltx25VideoVaeCpuOps {
    using Pair = std::array<T, 2>;
    using Buffers = Ltx25VaeBuffers<T, Pair>;
    const Ltx25VideoVaeConfig& cfg;

    static double inverse_rms(const T* x, size_t n, float eps) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += double{vid::load_as_f32(x[i])} * vid::load_as_f32(x[i]);
        return 1.0 / std::sqrt(s / static_cast<double>(n) + eps);
    }

    void linear(const Ltx25Conv& c, const T* x, T* y, size_t rows) { ltx25_cpu_conv<T>(c, ltx25_conv_map(c, {1, 1, static_cast<int>(rows)}), x, y); }

    void pre_norm(const Ltx25VaeVector& w, const T* scale, const T* shift, const T* x, T* y, size_t rows) {
        const size_t dim = static_cast<size_t>(w.size);
        for (size_t r = 0; r < rows; ++r, x += dim, y += dim) {
            const double inv = inverse_rms(x, dim, cfg.norm_eps);
            for (size_t d = 0; d < dim; ++d) {
                float v = vid::round_as<T>(static_cast<float>(vid::load_as_f32(x[d]) * inv * bf16_to_f32(w.w[d])));
                if (scale) v = vid::modulate<T>(v, vid::load_as_f32(scale[d]), vid::load_as_f32(shift[d]));
                y[d] = vid::store_from_f32<T>(v);
            }
        }
    }

    // raw is [rows][3][heads][head_dim].
    void split_qkv(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const T* raw, const Buffers& buf) {
        const size_t hd = static_cast<size_t>(cfg.head_dim), heads = static_cast<size_t>(b.dim) / hd, dim = heads * hd;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (size_t r = 0; r < s.rows; ++r) {
            const size_t token = s.first + r, line = token / static_cast<size_t>(s.grid[2]);
            const uint32_t w = static_cast<uint32_t>(token % static_cast<size_t>(s.grid[2])), h = static_cast<uint32_t>(line % static_cast<size_t>(s.grid[1]));
            const uint32_t t = static_cast<uint32_t>(line / static_cast<size_t>(s.grid[1]));
            for (size_t head = 0; head < heads; ++head) {
                const T* in = raw + r * 3 * dim + head * hd;
                const size_t at = (token * heads + head) * hd / 2;
                const auto rotate = [&](const T* x, const uint16_t* weight, float scale, Pair* out) {
                    const double inv = inverse_rms(x, hd, cfg.norm_eps);
                    const auto norm = [&](size_t d) {
                        const float wd = vid::round_as<T>(bf16_to_f32(weight[d]) * scale);
                        return vid::round_as<T>(static_cast<float>(vid::load_as_f32(x[d]) * inv * wd));
                    };
                    for (size_t p = 0; p < hd / 2; ++p) {
                        const float *cs = buf.rope.data + buf.rope.index(static_cast<uint32_t>(p), t, h, w), a = norm(2 * p), c = norm(2 * p + 1);
                        out[p] = {vid::store_from_f32<T>(cs[0] * a - cs[1] * c), vid::store_from_f32<T>(cs[1] * a + cs[0] * c)};
                    }
                };
                rotate(in, b.q_norm.w, q_scale, buf.q + at);
                rotate(in + dim, b.k_norm.w, 1.0f, buf.k + at);
                for (size_t p = 0; p < hd / 2; ++p) buf.v[at + p] = {in[2 * dim + 2 * p], in[2 * dim + 2 * p + 1]};
            }
        }
    }

    void attention(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const Buffers& buf, T* out) {
        const size_t hd = static_cast<size_t>(cfg.head_dim), heads = static_cast<size_t>(b.dim) / hd, pairs = hd / 2;
        std::array<int, 3> window;
        for (size_t a = 0; a < 3; ++a) window[a] = std::min(b.kernel[a], s.grid[a]);
        const auto value = [](const Pair* p, size_t d) { return double{vid::load_as_f32(p[d / 2][d % 2])}; };
        std::vector<double> score(static_cast<size_t>(window[0]) * static_cast<size_t>(window[1]) * static_cast<size_t>(window[2])), acc(hd);
        for (size_t r = 0; r < s.rows; ++r) {
            const int token = static_cast<int>(s.first + r), line = token / s.grid[2];
            const int t0 = ltx25_na_window_start(line / s.grid[1], window[0], s.grid[0]), h0 = ltx25_na_window_start(line % s.grid[1], window[1], s.grid[1]);
            const int w0 = ltx25_na_window_start(token % s.grid[2], window[2], s.grid[2]);
            for (size_t head = 0; head < heads; ++head) {
                const Pair* q = buf.q + (static_cast<size_t>(token) * heads + head) * pairs;
                const auto each_key = [&](auto&& fn) {
                    size_t j = 0;
                    for (int t = t0; t < t0 + window[0]; ++t)
                        for (int h = h0; h < h0 + window[1]; ++h)
                            for (int w = w0; w < w0 + window[2]; ++w)
                                fn(j++, (static_cast<size_t>((t * s.grid[1] + h) * s.grid[2] + w) * heads + head) * pairs);
                };
                double top = -std::numeric_limits<double>::infinity(), sum = 0.0;
                each_key([&](size_t j, size_t key) {
                    score[j] = 0.0;
                    for (size_t d = 0; d < hd; ++d) score[j] += value(q, d) * value(buf.k + key, d);
                    top = std::max(top, score[j]);
                });
                for (double& e : score) sum += e = std::exp(e - top);
                std::fill(acc.begin(), acc.end(), 0.0);
                each_key([&](size_t j, size_t key) {
                    for (size_t d = 0; d < hd; ++d) acc[d] += score[j] * value(buf.v + key, d);
                });
                for (size_t d = 0; d < hd; ++d) out[(r * heads + head) * hd + d] = vid::store_from_f32<T>(static_cast<float>(acc[d] / sum));
            }
        }
    }

    // gate = silu(gate) * up
    void swiglu(T* gate, const T* up, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const float g = vid::load_as_f32(gate[i]);
            gate[i] = vid::store_from_f32<T>(vid::round_as<T>(g / (1.0f + std::exp(-g))) * vid::load_as_f32(up[i]));
        }
    }
    void add(T* x, const T* y, size_t n) {
        for (size_t i = 0; i < n; ++i) x[i] = vid::store_from_f32<T>(vid::load_as_f32(x[i]) + vid::load_as_f32(y[i]));
    }
    void shuffle(const Ltx25VaeShuffle& m, const T* in, T* out, size_t n) {
        const uint32_t high = m.height * m.p2, wide = m.width * m.p3;
        for (uint32_t t = 0; static_cast<size_t>(t) * high * wide * m.channels < n; ++t)
            for (uint32_t h = 0; h < high; ++h)
                for (uint32_t w = 0; w < wide; ++w)
                    for (uint32_t c = 0; c < m.channels; ++c) *out++ = in[m.source(t, h, w, c)];
    }
    // x -= dt * v, where v = y, or (x - y) / now when now > 0.
    void euler(T* x, const T* y, size_t n, float dt, float now) {
        for (size_t i = 0; i < n; ++i) {
            const float a = vid::load_as_f32(x[i]), b = vid::load_as_f32(y[i]);
            x[i] = vid::store_from_f32<T>(a - dt * (now > 0.0f ? (a - b) / now : b));
        }
    }
};

// The decoder on the host. T = uint16_t is the model as published (BF16); T = float is the same graph without the BF16
// rounding. Move-only: the layers point into the storage.
class Ltx25VideoVaeCpuRef {
public:
    explicit Ltx25VideoVaeCpuRef(const SingleSafetensorsFile& file, int chunk_tokens = kLtx25VaeChunkTokens)
        : Ltx25VideoVaeCpuRef(file, ltx25_video_vae_config_from_metadata(file), chunk_tokens) {}
    Ltx25VideoVaeCpuRef(const SingleSafetensorsFile& file, const Ltx25VideoVaeConfig& config, int chunk_tokens = kLtx25VaeChunkTokens)
        : net_(config), chunk_tokens_(chunk_tokens) {
        report_ = check_ltx25_video_vae_schema(file, config);
        const uint64_t bytes = detail::checked_add(ltx25_video_vae_weight_bytes(config, Ltx25ConvLayout::Reference), ltx25_video_vae_conditioning_bytes(config));
        storage_.resize(static_cast<size_t>(bytes / 2));
        detail::HostWriter out(storage_.data(), bytes);
        detail::load_vae_decoder(file, net_, Ltx25ConvLayout::Reference, out);
        detail::load_vae_conditioning(file, net_, out);
        stats_ = detail::vae_stats(net_);
    }
    Ltx25VideoVaeCpuRef(Ltx25VideoVaeCpuRef&&) = default;
    Ltx25VideoVaeCpuRef& operator=(Ltx25VideoVaeCpuRef&&) = default;

    const Ltx25VideoVaeConfig& config() const { return net_.cfg; }
    const Ltx25VideoVaeNet& net() const { return net_; }
    const Ltx25FileReport& report() const { return report_; }
    const Ltx25LatentStats& stats() const { return stats_; }
    Ltx25VideoVaeShape shape(const Ltx25LatentGrid& g, bool drop_leading_frame = true, bool pad_trailing = true) const {
        return {net_.cfg, g, drop_leading_frame, pad_trailing, chunk_tokens_};
    }

    // latent [in_channels][frames][height][width], un-normalized. x_t, the noise the sampler starts from, and out_rgb have the
    // size of the video, [out_channels][shape().frames][shape().height][shape().width]. A caller that decodes a video in
    // temporal tiles passes drop_leading_frame only for the tile with the first latent frame, and pad_trailing only for the one
    // with the last.
    template <vid::Element T = uint16_t>
    void forward_with_noise(std::span<const float> latent, std::span<const float> x_t, std::span<float> out_rgb, const Ltx25LatentGrid& grid,
                            bool drop_leading_frame = true, bool pad_trailing = true, Ltx25VideoVaeTimings* timings = nullptr) const {
        if (x_t.size() != out_rgb.size()) throw std::invalid_argument("LTX 2.5 video VAE: the noise or the video has the wrong size");
        decode<T>(latent, [x_t](size_t first, std::span<float> dst) { std::copy_n(x_t.data() + first, dst.size(), dst.data()); }, out_rgb, grid,
                  drop_leading_frame, pad_trailing, timings);
    }
    // Starts from Ltx25Noise(seed).
    template <vid::Element T = uint16_t>
    void forward(std::span<const float> latent, uint64_t seed, std::span<float> out_rgb, const Ltx25LatentGrid& grid, bool drop_leading_frame = true,
                 bool pad_trailing = true, Ltx25VideoVaeTimings* timings = nullptr) const {
        const Ltx25Noise noise(seed);
        decode<T>(latent, [&](size_t first, std::span<float> dst) { noise.fill(first, dst); }, out_rgb, grid, drop_leading_frame, pad_trailing, timings);
    }

private:
    template <vid::Element T, class Source>
    void decode(std::span<const float> latent, Source&& source, std::span<float> rgb, const Ltx25LatentGrid& g, bool drop, bool pad, Ltx25VideoVaeTimings* timings) const {
        const Ltx25VideoVaeConfig& c = net_.cfg;
        const Ltx25VideoVaeShape s = shape(g, drop, pad);
        detail::check_vae_spans(c, s, g, latent.size(), rgb.size());
        detail::VaeClock clock(timings);
        using Ops = Ltx25VideoVaeCpuOps<T>;
        std::vector<T> in(s.latent), x0(s.x[0]), x1(s.x[1]), work(s.work), pixels(s.pixels), output(s.pixels), modulation;
        std::vector<typename Ops::Pair> q(s.pairs), k(s.pairs), v(s.pairs);
        const std::vector<float> rope = ltx25_vae_rope_table(c.head_dim, s.positions, c.rope_base);
        for (int n = 0; n < c.inference_steps; ++n) {
            const std::vector<T> m = ltx25_vae_modulation<T>(net_, ltx25_vae_timestep(n, c.inference_steps));
            modulation.insert(modulation.end(), m.begin(), m.end());
        }
        const size_t cells = static_cast<size_t>(s.padded_frames) * static_cast<size_t>(g.height) * static_cast<size_t>(g.width);
        const size_t rows = static_cast<size_t>(s.frames) * static_cast<size_t>(s.height / c.patch_size);
        ltx25_vae_latent_rows<T>(c, g, latent, 0, cells, in.data());
        ltx25_vae_patchify<T>(c, s, 0, rows, source, pixels.data());
        clock.lap(&Ltx25VideoVaeTimings::upload_ms);
        const typename Ops::Buffers buf{in.data(), {x0.data(), x1.data()}, q.data(), k.data(), v.data(), work.data(), pixels.data(), output.data(),
                                        modulation.data(), ltx25_vae_rope_layout(c.head_dim, s.positions, rope.data())};
        Ops ops{c};
        const T* context = run_ltx25_vae_context(ops, net_, s, buf);
        clock.lap(&Ltx25VideoVaeTimings::context_ms);
        const T* video = run_ltx25_vae_diffusion(ops, net_, s, context, buf);
        clock.lap(&Ltx25VideoVaeTimings::diffusion_ms);
        ltx25_vae_unpatchify<T>(c, s, 0, rows, video, rgb);
        clock.lap(&Ltx25VideoVaeTimings::download_ms);
    }

    std::vector<uint16_t> storage_;
    Ltx25VideoVaeNet net_;
    Ltx25FileReport report_;
    Ltx25LatentStats stats_;
    int chunk_tokens_;
};

// ---------------------------------------------------------------------------------------------------------------------
// Card memory
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25VideoVaeOptions {
    size_t upload_chunk = kLtx25UploadChunk;            // heap staging per copy, at most 16 MiB
    int chunk_tokens = kLtx25VaeChunkTokens;            // tokens per launch; a launch covers at least one frame
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
};

struct Ltx25VideoVaeMemory {
    uint64_t weights = 0;           // with the modulation tables
    uint64_t activations = 0;       // latent rows, the two x buffers, workspace, x_t and the model output
    uint64_t qkv = 0;
    uint64_t rope = 0;

    uint64_t total() const { return detail::checked_sum(weights, activations, qkv, rope); }
};

// The buffers for every latent up to `limits`, with or without the leading and trailing frames: keeping the leading frames and
// padding is the largest case.
inline Ltx25VideoVaeShape ltx25_video_vae_capacity(const Ltx25VideoVaeConfig& c, const Ltx25LatentGrid& limits, int chunk_tokens = kLtx25VaeChunkTokens) {
    return {c, limits, false, true, chunk_tokens};
}

inline Ltx25VideoVaeMemory plan_ltx25_video_vae(const Ltx25VideoVaeConfig& c, const Ltx25VideoVaeShape& cap) {
    c.validate();
    Ltx25VideoVaeMemory m;
    const uint64_t modulation = detail::checked_mul(detail::to_u64(c.inference_steps),
                                                    2 * detail::to_u64(c.stage_depths.back()) * kVaeModRows * detail::to_u64(c.stage_channels.back()));
    m.weights = detail::checked_add(ltx25_video_vae_weight_bytes(c, Ltx25ConvLayout::Packed), ltx25_align64(modulation));
    m.activations = detail::checked_mul(cap.activation_elems(), 2);
    m.qkv = detail::checked_mul(cap.pairs, 3 * 4);
    m.rope = uint64_t{cap.rope_floats(c.head_dim)} * 4;
    return m;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels: 8 (Na3dKernel counts twice). The linear layers run on the BF16 XMX GEMM of xe2_video_ops.hpp.
// ---------------------------------------------------------------------------------------------------------------------
namespace vae_gpu {

using conv_gpu::round_up;
using vid::gpu::kWg;
inline constexpr uint32_t kHeadWg = 16;

// Kernels with one sub-group per (token, head). The work-group size is part of the kernel, so the compiler knows that a group
// reduction stays inside one hardware thread.
struct HeadKernel : vid::gpu::SpmdKernel {
    auto get(vid::gpu::syclex::properties_tag) const {
        return vid::gpu::syclex::properties{sycl::ext::intel::experimental::grf_size<128>, vid::gpu::syclex::sub_group_size<vid::gpu::kSg>,
                                            vid::gpu::syclex::work_group_size<kHeadWg>};
    }
};

// Two BF16 values of a head in one word: element 2i in the low half, 2i + 1 in the high half.
constexpr uint32_t pack_pair(float a, float b) { return static_cast<uint32_t>(f32_to_bf16(a)) | static_cast<uint32_t>(f32_to_bf16(b)) << 16; }
constexpr float pair_lo(uint32_t v) { return bf16_to_f32(static_cast<uint16_t>(v & 0xFFFFu)); }
constexpr float pair_hi(uint32_t v) { return bf16_to_f32(static_cast<uint16_t>(v >> 16)); }

// One work-group per token: y = rms_norm(x) * w, then * (1 + scale) + shift when given.
struct VaePreNormKernel : vid::gpu::SpmdKernel {
    const uint16_t* x;
    const uint16_t* w;
    const uint16_t* scale;
    const uint16_t* shift;
    uint16_t* y;
    int dim;
    float eps;

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_group(0) * static_cast<size_t>(dim);
        const float inv = vid::gpu::inverse_rms(it, x + base, dim, eps);
        for (int d = static_cast<int>(it.get_local_linear_id()); d < dim; d += kWg) {
            float v = round_bf16(bf16_to_f32(x[base + static_cast<size_t>(d)]) * inv * bf16_to_f32(w[d]));
            if (scale) v = vid::modulate<uint16_t>(v, bf16_to_f32(scale[d]), bf16_to_f32(shift[d]));
            y[base + static_cast<size_t>(d)] = f32_to_bf16(v);
        }
    }
};

// Splits the fused projection [rows][3][heads][head_dim]; normalizes and rotates Q and K. One work-group per (token, head).
struct VaeQkvKernel : HeadKernel {
    const uint16_t* raw;
    const uint16_t* q_norm;
    const uint16_t* k_norm;
    uint32_t *q, *k, *v;
    Ltx25VaeRope rope;
    uint32_t first, heads, pairs;       // first token of the slice; pairs per head
    uint32_t height, width;
    float q_scale, eps;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t group = static_cast<uint32_t>(it.get_group(0)), lane = static_cast<uint32_t>(it.get_local_linear_id());
        const uint32_t row = group / heads, head = group % heads, dim = heads * pairs * 2, token = first + row;
        const uint16_t* qr = raw + static_cast<size_t>(row) * (3 * dim) + head * pairs * 2;
        const uint16_t *kr = qr + dim, *vr = kr + dim;
        const size_t out = (static_cast<size_t>(token) * heads + head) * pairs;
        float qs = 0.0f, ks = 0.0f;
        for (uint32_t p = lane; p < pairs; p += kHeadWg) {
            const float a = bf16_to_f32(qr[2 * p]), b = bf16_to_f32(qr[2 * p + 1]), c = bf16_to_f32(kr[2 * p]), d = bf16_to_f32(kr[2 * p + 1]);
            qs = sycl::fma(b, b, sycl::fma(a, a, qs));
            ks = sycl::fma(d, d, sycl::fma(c, c, ks));
        }
        const float per_dim = 1.0f / static_cast<float>(2 * pairs);
        const float qi = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), qs, sycl::plus<float>()) * per_dim + eps);
        const float ki = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ks, sycl::plus<float>()) * per_dim + eps);
        const uint32_t line = token / width, w = token % width, h = line % height, t = line / height;
        for (uint32_t p = lane; p < pairs; p += kHeadWg) {
            const float* cs = rope.data + rope.index(p, t, h, w);
            const float c = cs[0], s = cs[1];
            const float qa = round_bf16(bf16_to_f32(qr[2 * p]) * qi * round_bf16(bf16_to_f32(q_norm[2 * p]) * q_scale));
            const float qb = round_bf16(bf16_to_f32(qr[2 * p + 1]) * qi * round_bf16(bf16_to_f32(q_norm[2 * p + 1]) * q_scale));
            const float ka = round_bf16(bf16_to_f32(kr[2 * p]) * ki * bf16_to_f32(k_norm[2 * p]));
            const float kb = round_bf16(bf16_to_f32(kr[2 * p + 1]) * ki * bf16_to_f32(k_norm[2 * p + 1]));
            q[out + p] = pack_pair(c * qa - s * qb, s * qa + c * qb);
            k[out + p] = pack_pair(c * ka - s * kb, s * ka + c * kb);
            v[out + p] = static_cast<uint32_t>(vr[2 * p]) | static_cast<uint32_t>(vr[2 * p + 1]) << 16;
        }
    }
};

// Neighborhood attention. One work-group, a single sub-group, per (token, head): lane i holds pairs i, i + 16, ... of the head
// and walks the window with an online FP32 softmax. 16 lanes read one whole cache line per 32 elements of K or V. No SLM and no
// explicit barrier. Slots is the most pairs a lane can hold: 2 up to head_dim 64, 8 up to 256.
template <int Slots>
struct Na3dKernel : HeadKernel {
    const uint32_t *q, *k, *v;          // [tokens][heads][pairs]
    uint16_t* out;                      // [rows][heads][2 * pairs]
    uint32_t first, rows, heads, pairs;
    int frames, height, width;          // the grid
    int kt, kh, kw;                     // the window, at most the grid

    void operator()(sycl::nd_item<1> it) const {
        // Neighbors in the launch order share a head and most of their window.
        const uint32_t group = static_cast<uint32_t>(it.get_group(0)), lane = static_cast<uint32_t>(it.get_local_linear_id());
        const uint32_t row = group % rows, head = group / rows;
        const int token = static_cast<int>(first + row), line = token / width;
        const int t0 = ltx25_na_window_start(line / height, kt, frames), h0 = ltx25_na_window_start(line % height, kh, height);
        const int w0 = ltx25_na_window_start(token % width, kw, width);

        // A slot past the end of the head repeats the last pair with a zero query, and its result is not stored. That keeps the
        // loops over the slots constant.
        uint32_t at[Slots];
        float qa[Slots], qb[Slots], a[Slots], b[Slots];
        const uint32_t* query = q + (static_cast<size_t>(token) * heads + head) * pairs;
#pragma unroll
        for (int i = 0; i < Slots; ++i) {
            const uint32_t pair = lane + kHeadWg * static_cast<uint32_t>(i);
            at[i] = sycl::min(pair, pairs - 1);
            const uint32_t two = query[at[i]];
            qa[i] = pair < pairs ? pair_lo(two) : 0.0f;
            qb[i] = pair < pairs ? pair_hi(two) : 0.0f;
            a[i] = b[i] = 0.0f;
        }

        float top = -INFINITY, sum = 0.0f;
        const uint32_t next = heads * pairs;
        for (int t = t0; t < t0 + kt; ++t)
            for (int h = h0; h < h0 + kh; ++h) {
                uint32_t key = (static_cast<uint32_t>((t * height + h) * width + w0) * heads + head) * pairs;
                for (int w = 0; w < kw; ++w, key += next) {
                    const uint32_t *kp = k + key, *vp = v + key;
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < Slots; ++i) {
                        const uint32_t pair = lane + kHeadWg * static_cast<uint32_t>(i);
                        if (pair < pairs) {
                            const uint32_t two = kp[at[i]];
                            dot = sycl::fma(qb[i], pair_hi(two), sycl::fma(qa[i], pair_lo(two), dot));
                        }
                    }
                    const float score = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
                    float p = 0.0f;
                    if (score > top) {
                        const float shrink = (top == -INFINITY) ? 0.0f : sycl::exp(top - score);
                        top = score;
                        sum *= shrink;
#pragma unroll
                        for (int i = 0; i < Slots; ++i) {
                            a[i] *= shrink;
                            b[i] *= shrink;
                        }
                        p = 1.0f;
                    } else if (score == top) {
                        p = (top == -INFINITY) ? 0.0f : 1.0f;
                    } else {
                        p = (top == INFINITY) ? 0.0f : sycl::exp(score - top);
                    }
                    sum += p;
#pragma unroll
                    for (int i = 0; i < Slots; ++i) {
                        const uint32_t two = vp[at[i]];
                        a[i] = sycl::fma(p, pair_lo(two), a[i]);
                        b[i] = sycl::fma(p, pair_hi(two), b[i]);
                    }
                }
            }

        const float inv_sum = (sum > 0.0f && sycl::isfinite(sum)) ? (1.0f / sum) : 0.0f;
        uint16_t* y = out + (static_cast<size_t>(row) * heads + head) * (2 * pairs);
#pragma unroll
        for (int i = 0; i < Slots; ++i) {
            const uint32_t pair = lane + kHeadWg * static_cast<uint32_t>(i);
            if (pair >= pairs) continue;
            y[2 * pair] = f32_to_bf16(a[i] * inv_sum);
            y[2 * pair + 1] = f32_to_bf16(b[i] * inv_sum);
        }
    }
};

// The same attention for head_dim 64 on XMX, after BidirAttnKernel<64>: see ltx25_na3d_use_xmx() and ltx25_na3d_grid(). Q, K and
// V are read in place, [tokens][heads][64] BF16. A 2D surface is one head of one grid row: `width` rows of 128 bytes. The
// window is walked one (frame, row) line at a time with an online FP32 softmax. The 8 queries share every load, so a line and a
// column range cover the union of their windows and each query masks the keys outside its own. No SLM and no barrier.
// VaeQkvKernel has already multiplied Q by 1 / sqrt(64), so the scores are not scaled here.
struct Na3dXmx64Kernel : vid::gpu::EsimdKernel {
    using bf = vid::gpu::bf;
    static constexpr int BH = kLtx25Na3dRows, BW = kLtx25Na3dCols, BQ = BH * BW, BK = kLtx25Na3dKeys, HD = 64, kTiles = HD / 16;
    static_assert(BQ == 8 && BK == 16);

    const bf *q, *k, *v;
    uint16_t* out;                      // [slice frames][height][width][heads][64]
    int first_frame, slice_frames, heads;
    int frames, height, width;          // the grid
    int kt, kh, kw;                     // the window, at most the grid

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = vid::gpu::es;
        namespace esx = vid::gpu::esx;
        namespace xmx = vid::gpu::xmx;
        const int id = static_cast<int>(it.get_global_id(0)), head = id / slice_frames, frame = id % slice_frames;
        const int t = first_frame + frame, h = static_cast<int>(it.get_global_id(1)) * BH, w = static_cast<int>(it.get_global_id(2)) * BW;
        const unsigned row_bytes = HD * 2u - 1u, last_row = static_cast<unsigned>(width) - 1u;        // 2D surfaces are minus-1 encoded
        const unsigned pitch = static_cast<unsigned>(heads * HD) * 2u - 1u;

        // A query past the bottom edge repeats the last row, and one past the right edge reads as zero. Neither is stored.
        const int h_next = h + 1 < height ? h + 1 : h;
        es::simd<bf, 128 * kTiles> query;
#pragma unroll
        for (int y = 0; y < BH; ++y) {
            const bf* from = q + line(t, y == 0 ? h : h_next, head);
#pragma unroll
            for (int c = 0; c < kTiles; ++c)
                query.template select<16 * BW, 1>(c * 128 + y * 16 * BW) =
                    esx::lsc_load_2d<bf, 16, BW, 1, false, false>(from, row_bytes, last_row, pitch, c * 16, w);
        }

        // Window starts never decrease, so the first query has the lowest and the last one the highest.
        const int t0 = ltx25_na_window_start(t, kt, frames), w0 = ltx25_na_window_start(w, kw, width);
        const int h0 = ltx25_na_window_start(h, kh, height), h1 = ltx25_na_window_start(h_next, kh, height);
        const es::simd<int32_t, BK> lanes(0, 1);
        es::simd<uint16_t, BW * BK> inside;         // 1 where key column w0 + lane is in the window of a query column
#pragma unroll
        for (int x = 0; x < BW; ++x) {
            const int from = ltx25_na_window_start(w + x < width ? w + x : width - 1, kw, width) - w0, to = from + kw;
            es::simd<uint16_t, BK> in = uint16_t{1};
            in.merge(uint16_t{0}, lanes < from);
            in.merge(uint16_t{0}, lanes >= to);
            inside.template select<BK, 1>(x * BK) = in;
        }

        constexpr float kLowest = std::numeric_limits<float>::lowest();
        es::simd<float, 128 * kTiles> acc = 0.0f;
        es::simd<float, BQ> top = kLowest, sum = 0.0f;
        for (int f = t0; f < t0 + kt; ++f)
            for (int row = h0; row < h1 + kh; ++row) {
                const size_t at = line(f, row, head);
                // Keys past the end of the grid row read as zero and are masked.
                es::simd<float, 128> score = 0.0f;
#pragma unroll
                for (int c = 0; c < kTiles; ++c) {
                    es::simd<uint32_t, 128> pairs = esx::lsc_load_2d<uint32_t, 8, BK, 1, true, false>(
                        reinterpret_cast<const uint32_t*>(k + at), row_bytes, last_row, pitch, c * 8, w0);
                    const es::simd<bf, 256> keys = pairs.template bit_cast_view<bf>();
                    const es::simd<bf, 128> queries = query.template select<128, 1>(c * 128);
                    score = xmx::dpas<8, 8, float>(score, keys, queries);
                }

                // A key counts when inside >= need. 2 masks the whole line for the query row whose window does not have it.
                const uint16_t need_first = row < h0 + kh ? 1 : 2, need_second = row >= h1 ? 1 : 2;
                es::simd<float, 128> prob;
                es::simd<float, BQ> keep;
#pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const es::simd<uint16_t, BK> in = inside.template select<BK, 1>(r % BW * BK);
                    const es::simd_mask<BK> drop = in < (r < BW ? need_first : need_second);
                    es::simd<float, BK> s = score.template select<BK, 1>(r * BK);
                    s.merge(kLowest, drop);
                    const float before = top[r];
                    const float largest = es::hmax<float>(s);
                    const float now = largest > before ? largest : before;
                    const float shrink = now == before ? 1.0f : static_cast<float>(es::exp(before - now));
                    es::simd<float, BK> p = es::exp(s - now);
                    p.merge(0.0f, drop);
                    const float total = es::reduce<float>(p, std::plus<>());
                    sum[r] = sum[r] * shrink + total;
                    top[r] = now;
                    keep[r] = shrink;
                    prob.template select<BK, 1>(r * BK) = p;
                }
                if ((keep != 1.0f).any()) {
#pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        const float shrink = keep[r];
#pragma unroll
                        for (int c = 0; c < kTiles; ++c) acc.template select<16, 1>(c * 128 + r * 16) *= shrink;
                    }
                }

                // Two BF16 parts carry 16 bits of each probability; one part alone would lose about 0.2% per term.
                const es::simd<bf, 128> p_hi = es::convert<bf>(prob);
                prob -= es::convert<float>(p_hi);
                const es::simd<bf, 128> p_lo = es::convert<bf>(prob);
#pragma unroll
                for (int c = 0; c < kTiles; ++c) {
                    const es::simd<bf, 256> values = esx::lsc_load_2d<bf, 16, BK, 1, false, true>(v + at, row_bytes, last_row, pitch, c * 16, w0);
                    es::simd<float, 128> s = acc.template select<128, 1>(c * 128);
                    s = xmx::dpas<8, 8, float>(s, values, p_hi);
                    s = xmx::dpas<8, 8, float>(s, values, p_lo);
                    acc.template select<128, 1>(c * 128) = s;
                }
            }

#pragma unroll
        for (int r = 0; r < BQ; ++r) {
            if (h + r / BW >= height || w + r % BW >= width) continue;
            const float sr = static_cast<float>(sum[r]);
            const float inv_sum = (sr > 0.0f && sr <= 3.4e38f) ? (1.0f / sr) : 0.0f;
            uint16_t* y = out + line(frame, h + r / BW, head) + static_cast<size_t>(w + r % BW) * static_cast<size_t>(heads * HD);
#pragma unroll
            for (int c = 0; c < kTiles; ++c) {
                const es::simd<float, 16> x = acc.template select<16, 1>(c * 128 + r * 16);
                vid::gpu::store_activated<uint16_t, vid::Activation::None>(y + c * 16, x * inv_sum);
            }
        }
    }

    // First element of a head in line (frame, row) of the grid.
    ESIMD_INLINE size_t line(int frame, int row, int head) const SYCL_ESIMD_FUNCTION {
        return (static_cast<size_t>(frame * height + row) * static_cast<size_t>(width) * static_cast<size_t>(heads) + static_cast<size_t>(head)) * HD;
    }
};

// gate = silu(gate) * up
struct VaeSwiGluKernel : vid::gpu::SpmdKernel {
    uint16_t* gate;
    const uint16_t* up;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        const float g = bf16_to_f32(gate[i]);
        gate[i] = f32_to_bf16(round_bf16(g / (1.0f + sycl::exp(-g))) * bf16_to_f32(up[i]));
    }
};

struct VaeShuffleKernel : vid::gpu::SpmdKernel {
    const uint16_t* in;
    uint16_t* out;
    Ltx25VaeShuffle map;
    uint32_t total;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id());
        if (i >= total) return;
        const uint32_t high = map.height * map.p2, wide = map.width * map.p3;
        const uint32_t cell = i / map.channels, c = i % map.channels, line = cell / wide;
        out[i] = in[map.source(line / high, line % high, cell % wide, c)];
    }
};

// x -= dt * v, where v = y, or (x - y) / now when now > 0. dt = -1 and now = 0 is a residual add.
struct VaeStepKernel : vid::gpu::SpmdKernel {
    uint16_t* x;
    const uint16_t* y;
    size_t total;
    float dt, now;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        const float a = bf16_to_f32(x[i]), b = bf16_to_f32(y[i]);
        x[i] = f32_to_bf16(a - dt * (now > 0.0f ? (a - b) / now : b));
    }
};

} // namespace vae_gpu

// The decoder on one card. The constructor allocates everything for latents up to `limits`, for any combination of the two
// frame flags; forward*() allocates nothing. The queue must be in-order. Not thread-safe.
class Ltx25VideoVaeRunner {
public:
    Ltx25VideoVaeRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25LatentGrid& limits,
                        const Ltx25VideoVaeOptions& options = {})
        : Ltx25VideoVaeRunner(queue, file, limits, ltx25_video_vae_config_from_metadata(file), options) {}
    Ltx25VideoVaeRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25LatentGrid& limits, const Ltx25VideoVaeConfig& config,
                        const Ltx25VideoVaeOptions& options = {})
        : q_(queue), net_(config), cap_(ltx25_video_vae_capacity(config, limits, options.chunk_tokens)), chunk_tokens_(options.chunk_tokens) {
        // Everything that can be refused is checked before the first allocation.
        if (!q_.is_in_order()) throw std::invalid_argument("Ltx25VideoVaeRunner: the queue must be in-order");
        conv_gpu::check_upload_chunk(options.upload_chunk);
        uint64_t min_pack_chunk = 64;
        net_.visit([&](Ltx25Conv& l) { min_pack_chunk = std::max(min_pack_chunk, detail::checked_mul(32, vid::round_up16(l.gemm_k()))); },
                   [](Ltx25VaeVector&) {});
        if (options.upload_chunk < min_pack_chunk)
            throw std::invalid_argument("Ltx25VideoVaeRunner: upload_chunk is smaller than 16 rows of the widest layer");
        const uint64_t staging = std::min<uint64_t>(options.upload_chunk / 2, std::max(cap_.latent, cap_.pixels));
        if (staging < std::max(token_row(cap_), static_cast<size_t>(config.in_channels)))
            throw std::invalid_argument("Ltx25VideoVaeRunner: upload_chunk is smaller than one row of pixel patches");
        report_ = check_ltx25_video_vae_schema(file, config);
        memory_ = plan_ltx25_video_vae(config, cap_);
        require_free_vram(q_, memory_.total(), options.vram_reserve_bytes);

        post_free_.armed = true;
        weights_ = {q_, static_cast<size_t>(memory_.weights / 2)};
        activations_ = {q_, static_cast<size_t>(memory_.activations / 2)};
        qkv_ = {q_, static_cast<size_t>(memory_.qkv / 4)};
        rope_ = {q_, static_cast<size_t>(memory_.rope / 4)};
        latent_ = activations_.get();
        buf_.latent = latent_;
        buf_.x[0] = latent_ + cap_.latent;
        buf_.x[1] = buf_.x[0] + cap_.x[0];
        buf_.work = buf_.x[1] + cap_.x[1];
        buf_.pixels = buf_.work + cap_.work;
        buf_.output = buf_.pixels + cap_.pixels;
        buf_.q = qkv_.get();
        buf_.k = buf_.q + cap_.pairs;
        buf_.v = buf_.k + cap_.pairs;
        buf_.rope = ltx25_vae_rope_layout(config.head_dim, cap_.positions, rope_.get());
        upload_weights(file, options.upload_chunk);
        host_ = conv_gpu::HostStaging<uint16_t>(q_, static_cast<size_t>(staging));     // after the loader has freed its own
    }

    Ltx25VideoVaeRunner(const Ltx25VideoVaeRunner&) = delete;
    Ltx25VideoVaeRunner& operator=(const Ltx25VideoVaeRunner&) = delete;

    const Ltx25VideoVaeConfig& config() const { return net_.cfg; }
    const Ltx25FileReport& report() const { return report_; }
    const Ltx25LatentStats& stats() const { return stats_; }
    const Ltx25VideoVaeMemory& memory() const { return memory_; }
    uint64_t device_bytes() const { return memory_.total(); }
    Ltx25VideoVaeShape shape(const Ltx25LatentGrid& g, bool drop_leading_frame = true, bool pad_trailing = true) const {
        return {net_.cfg, g, drop_leading_frame, pad_trailing, chunk_tokens_};
    }

    // Host arrays as in Ltx25VideoVaeCpuRef. Waits. With `timings` it also waits between the phases.
    void forward_with_noise(std::span<const float> latent, std::span<const float> x_t, std::span<float> out_rgb, const Ltx25LatentGrid& grid,
                            bool drop_leading_frame = true, bool pad_trailing = true, Ltx25VideoVaeTimings* timings = nullptr) {
        if (x_t.size() != out_rgb.size()) throw std::invalid_argument("LTX 2.5 video VAE: the noise or the video has the wrong size");
        decode(latent, [x_t](size_t first, std::span<float> dst) { std::copy_n(x_t.data() + first, dst.size(), dst.data()); }, out_rgb, grid,
               drop_leading_frame, pad_trailing, timings);
    }
    // Starts from Ltx25Noise(seed), as the CPU reference.
    void forward(std::span<const float> latent, uint64_t seed, std::span<float> out_rgb, const Ltx25LatentGrid& grid, bool drop_leading_frame = true,
                 bool pad_trailing = true, Ltx25VideoVaeTimings* timings = nullptr) {
        const Ltx25Noise noise(seed);
        decode(latent, [&](size_t first, std::span<float> dst) { noise.fill(first, dst); }, out_rgb, grid, drop_leading_frame, pad_trailing, timings);
    }

private:
    using Buffers = Ltx25VaeBuffers<uint16_t, uint32_t>;

    // Elements of one row of patches.
    size_t token_row(const Ltx25VideoVaeShape& s) const {
        return static_cast<size_t>(s.width / net_.cfg.patch_size) * static_cast<size_t>(net_.cfg.noised_stride());
    }

    void upload_weights(const SingleSafetensorsFile& file, size_t chunk) {
        const Ltx25VideoVaeConfig& c = net_.cfg;
        // The conditioning layers are small and stay on the host. Only their result goes to the card.
        const uint64_t bytes = ltx25_video_vae_conditioning_bytes(c);
        std::vector<uint16_t> small(static_cast<size_t>(bytes / 2));
        detail::HostWriter host(small.data(), bytes);
        detail::load_vae_conditioning(file, net_, host);
        stats_ = detail::vae_stats(net_);

        conv_gpu::DeviceWriter out(q_, reinterpret_cast<std::byte*>(weights_.get()), memory_.weights, chunk);
        detail::load_vae_decoder(file, net_, Ltx25ConvLayout::Packed, out);
        buf_.modulation = out.address_u16();
        const size_t mod_step = std::max<size_t>(1, chunk / 2);
        for (int n = 0; n < c.inference_steps; ++n) {
            const std::vector<uint16_t> m = ltx25_vae_modulation<uint16_t>(net_, ltx25_vae_timestep(n, c.inference_steps));
            for (size_t i = 0; i < m.size(); i += mod_step) {
                const size_t k = std::min(mod_step, m.size() - i);
                std::copy_n(m.data() + i, k, out.begin_u16(k));
                out.commit_u16(k);
            }
        }
        net_.visit_conditioning([](Ltx25Conv& l) { l.w = l.b = nullptr; }, [](Ltx25VaeVector& v) { v.w = nullptr; });

        const std::vector<float> table = ltx25_vae_rope_table(c.head_dim, cap_.positions, c.rope_base);
        if (!table.empty()) {
            const size_t stage_floats = std::max<size_t>(1, std::min<size_t>(table.size(), chunk / sizeof(float)));
            conv_gpu::HostStaging<float> rope_stage(q_, stage_floats);
            for (size_t i = 0; i < table.size(); i += stage_floats) {
                const size_t n = std::min(stage_floats, table.size() - i);
                std::copy_n(table.data() + i, n, rope_stage.data());
                q_.memcpy(rope_.get() + i, rope_stage.data(), n * sizeof(float));
                q_.wait_and_throw();
            }
        }
    }

    template <class Source>
    void decode(std::span<const float> latent, Source&& source, std::span<float> rgb, const Ltx25LatentGrid& g, bool drop, bool pad, Ltx25VideoVaeTimings* timings) {
        if (poisoned_) throw std::runtime_error("Ltx25VideoVaeRunner: runner is poisoned after a failed queue drain");
        const Ltx25VideoVaeConfig& c = net_.cfg;
        const Ltx25VideoVaeShape s = shape(g, drop, pad);
        detail::check_vae_spans(c, s, g, latent.size(), rgb.size());
        const size_t row = token_row(s), channels = static_cast<size_t>(c.in_channels);
        if (!s.fits(cap_) || row > host_.size()) throw std::invalid_argument("Ltx25VideoVaeRunner: the latent exceeds the limits");
        detail::VaeClock clock(timings);
        const QueueDrain drain(q_);
        const bool dev_prof_on = q_.has_property<sycl::property::queue::enable_profiling>();
        std::optional<sycl::event> up0, up1, cx0, cx1, df0, df1, dl0, dl1;
        const auto read_pair = [](const std::optional<sycl::event>& a, const std::optional<sycl::event>& b, std::atomic<double>& slot) {
            if (!a || !b) return;
            uint64_t ta = 0, tb = 0;
            try {
                ta = a->get_profiling_info<sycl::info::event_profiling::command_start>();
                tb = b->get_profiling_info<sycl::info::event_profiling::command_end>();
            } catch (...) {
                return;     // missing timestamp only; queue waits above propagate sync failures
            }
            if (tb >= ta) slot.fetch_add(static_cast<double>(tb - ta) * 1e-6, std::memory_order_relaxed);
        };
        auto& dsums = ltx25_video_vae_active_stage_sums();
        try {
            const auto lap = [&](double Ltx25VideoVaeTimings::*slot) {
                if (clock) q_.wait_and_throw();
                clock.lap(slot);
            };
            // fn(first unit, units) in pieces that fit the staging buffer.
            const auto staged = [&](size_t units, size_t elems_per_unit, auto&& fn) {
                const size_t step = host_.size() / elems_per_unit;
                for (size_t i = 0; i < units; i += step) fn(i, std::min(step, units - i));
            };
            if (dev_prof_on) up0 = q_.ext_oneapi_submit_barrier();
            staged(static_cast<size_t>(s.padded_frames) * static_cast<size_t>(g.height) * static_cast<size_t>(g.width), channels, [&](size_t first, size_t n) {
                ltx25_vae_latent_rows<uint16_t>(c, g, latent, first, n, host_.data());
                q_.memcpy(latent_ + first * channels, host_.data(), n * channels * 2);
                q_.wait_and_throw();
            });
            const size_t rows = static_cast<size_t>(s.frames) * static_cast<size_t>(s.height / c.patch_size);
            staged(rows, row, [&](size_t first, size_t n) {
                ltx25_vae_patchify<uint16_t>(c, s, first, n, source, host_.data());
                q_.memcpy(buf_.pixels + first * row, host_.data(), n * row * 2);
                q_.wait_and_throw();
            });
            if (dev_prof_on) up1 = q_.ext_oneapi_submit_barrier();
            lap(&Ltx25VideoVaeTimings::upload_ms);
            if (dev_prof_on) { up1->wait_and_throw(); read_pair(up0, up1, dsums.upload); up0.reset(); up1.reset(); cx0 = q_.ext_oneapi_submit_barrier(); }

            Ops ops{*this};
            const uint16_t* context = run_ltx25_vae_context(ops, net_, s, buf_);
            if (dev_prof_on) cx1 = q_.ext_oneapi_submit_barrier();
            lap(&Ltx25VideoVaeTimings::context_ms);
            if (dev_prof_on) { cx1->wait_and_throw(); read_pair(cx0, cx1, dsums.context); cx0.reset(); cx1.reset(); df0 = q_.ext_oneapi_submit_barrier(); }
            const uint16_t* video = run_ltx25_vae_diffusion(ops, net_, s, context, buf_);
            if (dev_prof_on) df1 = q_.ext_oneapi_submit_barrier();
            q_.wait_and_throw();
            if (dev_prof_on) { read_pair(df0, df1, dsums.diffusion); df0.reset(); df1.reset(); dl0 = q_.ext_oneapi_submit_barrier(); }
            lap(&Ltx25VideoVaeTimings::diffusion_ms);

            staged(rows, row, [&](size_t first, size_t n) {
                q_.memcpy(host_.data(), video + first * row, n * row * 2);
                q_.wait_and_throw();
                ltx25_vae_unpatchify<uint16_t>(c, s, first, n, host_.data(), rgb);
            });
            if (dev_prof_on) dl1 = q_.ext_oneapi_submit_barrier();
            lap(&Ltx25VideoVaeTimings::download_ms);
            if (dev_prof_on) { dl1->wait_and_throw(); read_pair(dl0, dl1, dsums.download); dl0.reset(); dl1.reset(); }
        } catch (...) {
            if (!QueueDrain::drain(q_)) poisoned_ = true;
            throw;
        }
    }

    struct Ops {
        Ltx25VideoVaeRunner& r;

        // Submits a one-dimensional kernel over at least n work-items.
        template <class Kernel>
        void over(size_t n, const Kernel& kernel) {
            r.q_.parallel_for(sycl::nd_range<1>(vae_gpu::round_up(n, vae_gpu::kWg), vae_gpu::kWg), kernel);
        }

        void linear(const Ltx25Conv& c, const uint16_t* x, uint16_t* y, size_t rows) {
            vid::launch_bf16_xmx_gemm<uint16_t>(r.q_, x, {c.w, vid::WeightLayout::Vnni16}, c.b, y, static_cast<int>(rows), c.gemm_n(), c.gemm_k());
        }
        void pre_norm(const Ltx25VaeVector& w, const uint16_t* scale, const uint16_t* shift, const uint16_t* x, uint16_t* y, size_t rows) {
            over(rows * vae_gpu::kWg, vae_gpu::VaePreNormKernel{{}, x, w.w, scale, shift, y, w.size, r.net_.cfg.norm_eps});
        }
        void split_qkv(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const uint16_t* raw, const Buffers& buf) {
            const uint32_t hd = static_cast<uint32_t>(r.net_.cfg.head_dim), heads = static_cast<uint32_t>(b.dim) / hd;
            const sycl::nd_range<1> range(s.rows * heads * vae_gpu::kHeadWg, vae_gpu::kHeadWg);
            r.q_.parallel_for(range, vae_gpu::VaeQkvKernel{{}, raw, b.q_norm.w, b.k_norm.w, buf.q, buf.k, buf.v, buf.rope, static_cast<uint32_t>(s.first), heads, hd / 2,
                                                           static_cast<uint32_t>(s.grid[1]), static_cast<uint32_t>(s.grid[2]),
                                                           1.0f / std::sqrt(static_cast<float>(hd)), r.net_.cfg.norm_eps});
        }
        void attention(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const Buffers& buf, uint16_t* out) {
            const uintptr_t qkv = reinterpret_cast<uintptr_t>(buf.q) | reinterpret_cast<uintptr_t>(buf.k) | reinterpret_cast<uintptr_t>(buf.v);
            if (ltx25_na3d_use_xmx(r.net_.cfg.head_dim, std::min(b.kernel[2], s.grid[2]), s, qkv, reinterpret_cast<uintptr_t>(out))) attention_xmx(b, s, buf, out);
            else if (r.net_.cfg.head_dim <= 64) attention_slots<2>(b, s, buf, out);
            else attention_slots<8>(b, s, buf, out);
        }
        void attention_xmx(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const Buffers& buf, uint16_t* out) {
            using Kernel = vae_gpu::Na3dXmx64Kernel;
            const std::array<int, 3>& g = s.grid;
            const size_t per_frame = static_cast<size_t>(g[1]) * static_cast<size_t>(g[2]);
            const int heads = b.dim / Kernel::HD;
            const Ltx25Na3dGrid n = ltx25_na3d_grid(heads, s);
            const auto bits = [](const uint32_t* p) { return reinterpret_cast<const Kernel::bf*>(p); };
            r.q_.parallel_for(sycl::nd_range<3>({n.global[0], n.global[1], n.global[2]}, {n.local[0], n.local[1], n.local[2]}),
                              Kernel{{}, bits(buf.q), bits(buf.k), bits(buf.v), out, static_cast<int>(s.first / per_frame), static_cast<int>(s.rows / per_frame), heads,
                                     g[0], g[1], g[2], std::min(b.kernel[0], g[0]), std::min(b.kernel[1], g[1]), std::min(b.kernel[2], g[2])});
        }
        template <int Slots>
        void attention_slots(const Ltx25VaeBlock& b, const Ltx25VaeSlice& s, const Buffers& buf, uint16_t* out) {
            const uint32_t hd = static_cast<uint32_t>(r.net_.cfg.head_dim), heads = static_cast<uint32_t>(b.dim) / hd;
            const std::array<int, 3>& g = s.grid;
            const sycl::nd_range<1> range(s.rows * heads * vae_gpu::kHeadWg, vae_gpu::kHeadWg);
            r.q_.parallel_for(range, vae_gpu::Na3dKernel<Slots>{{}, buf.q, buf.k, buf.v, out, static_cast<uint32_t>(s.first), static_cast<uint32_t>(s.rows), heads,
                                                                   hd / 2, g[0], g[1], g[2], std::min(b.kernel[0], g[0]), std::min(b.kernel[1], g[1]),
                                                                   std::min(b.kernel[2], g[2])});
        }
        void swiglu(uint16_t* gate, const uint16_t* up, size_t n) { over(n, vae_gpu::VaeSwiGluKernel{{}, gate, up, n}); }
        void add(uint16_t* x, const uint16_t* y, size_t n) { euler(x, y, n, -1.0f, 0.0f); }
        void shuffle(const Ltx25VaeShuffle& m, const uint16_t* in, uint16_t* out, size_t n) {
            over(n, vae_gpu::VaeShuffleKernel{{}, in, out, m, static_cast<uint32_t>(n)});
        }
        void euler(uint16_t* x, const uint16_t* y, size_t n, float dt, float now) { over(n, vae_gpu::VaeStepKernel{{}, x, y, n, dt, now}); }
    };

    sycl::queue q_;
    Ltx25VideoVaeNet net_;
    Ltx25FileReport report_;
    Ltx25LatentStats stats_;
    Ltx25VideoVaeShape cap_;
    int chunk_tokens_;
    Ltx25VideoVaeMemory memory_;
    uint16_t* latent_ = nullptr;
    Buffers buf_;
    bool poisoned_ = false;
    conv_gpu::HostStaging<uint16_t> host_;      // bounded <=16 MiB staging quarantined on drain failure
    PostFreeDrain post_free_;                   // before the allocations: runs after they are freed
    DevAlloc<uint16_t> weights_;                // the packed layers, then the modulation tables
    DevAlloc<uint16_t> activations_;
    DevAlloc<uint32_t> qkv_;                    // Q, K and V as BF16 pairs
    DevAlloc<float> rope_;
    QueueDrain drain_{q_};                      // last member: destroyed first
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
