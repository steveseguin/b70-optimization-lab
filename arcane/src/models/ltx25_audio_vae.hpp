#pragma once
// models/ltx25_audio_vae.hpp — LTX 2.5 audio latents to a 48 kHz stereo waveform: the AudioVAE decoder, the 16 kHz AMP1
// (BigVGAN v2) vocoder and the bandwidth extension (BWE) to 48 kHz. 1,285 BF16 tensors; the file's 44 encoder tensors are
// skipped.
//
// Follows comfy/ldm/lightricks/vae/{audio_vae,causal_audio_autoencoder}.py and vocoders/vocoder.py for the published config:
//   latents    [8][T][16] times std-of-means plus mean-of-means, indexed by channel * 16 + bin.
//   decoder    2D convolutions over (time, mel bin), causal in time: two zero rows before and none after, one zero bin on
//              each side. ResnetBlock: PixelNorm (over channels, eps 1e-6), SiLU, conv1, PixelNorm, SiLU, conv2, + the input or
//              its 1x1 nin_shortcut. No attention. Upsample: nearest x2 on both axes, conv, then the first time row is dropped,
//              so T becomes 2T - 1. Output: 4T - 3 mel frames of 64 bins, stereo.
//   vocoder    channels 0..63 are the left mel, 64..127 the right. conv_pre, then per stage a transposed convolution and the
//              mean of three AMP blocks (kernels 3, 7, 11; dilations 1, 3, 5), then act_post and conv_post (no bias).
//              No leaky ReLU between the stages: AMP1 has none.
//   activation x2 up, SnakeBeta, x2 down, with the 12-tap filters stored in the file and replicate padding.
//              SnakeBeta: x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9).
//   16 kHz     the vocoder's output clamped to [-1, 1] (use_tanh_at_final is false), zero-padded to a multiple of 80.
//   log mel    causal STFT with the stored bases (432 zeros before, none after), magnitude, stored mel basis,
//              log(max(mel, 1e-5)).
//   48 kHz     clamp(BWE vocoder without final activation + Hann-windowed sinc x3 of the 16 kHz signal, -1, 1). The sinc filter
//              is not in the file; it is computed here.
// vocoder.mel_stft.stft_fn.inverse_basis is checked but not used by the reference either.
//
// Precision: FP32 activations and BF16 weights, as ComfyUI declares for this model (comfy/sd.py, working_dtypes =
// [torch.float32]). The lab's ComfyUI lane overrode that with --bf16-vae, so its waveforms are not a reference for this code.
// The GPU convolutions split every FP32 activation into three BF16 parts, which loses nothing.
//
// One description of the graph drives the CPU reference and the GPU runner. Activations are channels last, their rows padded
// with zeros to a multiple of 16 channels.

#include "ltx25_e2e.hpp"
#include "ltx25_upscaler.hpp"

#include <chrono>
#include <numbers>

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25VocoderConfig {
    int initial_channels = 1536;
    std::vector<int> rates = {5, 2, 2, 2, 2, 2};
    std::vector<int> kernels = {11, 4, 4, 4, 4, 4};

    int upsample() const {
        int n = 1;
        for (const int r : rates) n = detail::checked_int_mul(n, r);
        return n;
    }
};

struct Ltx25AudioVaeConfig {
    int z_channels = 8;
    int ch = 128;
    std::array<int, 3> ch_mult = {1, 2, 4};
    int res_blocks = 2;                         // the decoder has one more per level
    int mel_bins = 64;                          // also of the BWE's mel spectrogram
    float norm_eps = 1e-6f;
    Ltx25VocoderConfig vocoder;
    Ltx25VocoderConfig bwe{512, {6, 5, 2, 2, 2}, {12, 11, 4, 4, 4}};
    std::vector<int> amp_kernels = {3, 7, 11};
    std::array<int, 3> amp_dilations = {1, 3, 5};
    int n_fft = 512;
    int hop = 80;
    int low_rate = 16000, high_rate = 48000;

    int latent_bins() const { return mel_bins / 4; }
    int ratio() const { return high_rate / low_rate; }
    int freqs() const { return n_fft / 2 + 1; }

    void validate() const {
        const auto fail = [](const std::string& what) { return std::invalid_argument("Ltx25AudioVaeConfig: " + what); };
        for (const int v : {z_channels, ch, ch_mult[0], ch_mult[1], ch_mult[2], res_blocks, mel_bins, n_fft, hop, low_rate, high_rate})
            if (v <= 0) throw fail("sizes must be positive");
        for (const int m : ch_mult)
            if (int64_t{ch} * m > 4096) throw fail("too many channels");
        if (z_channels > 1024 || res_blocks > 16) throw fail("sizes are too large");
        if (mel_bins % 8 != 0 || mel_bins > 1024) throw fail("mel_bins must be a multiple of 8, at most 1024");
        if (!(std::isfinite(norm_eps) && norm_eps > 0.0f)) throw fail("norm_eps must be positive");
        if (n_fft % 2 != 0 || n_fft > 4096 || hop > n_fft) throw fail("bad STFT size");
        if (high_rate % low_rate != 0 || ratio() > 16) throw fail("high_rate must be a small multiple of low_rate");
        if (amp_kernels.empty() || amp_kernels.size() > 8) throw fail("bad AMP kernel list");
        for (const int k : amp_kernels)
            if (k <= 0 || k % 2 == 0 || k > 63) throw fail("AMP kernels must be odd");
        for (const int d : amp_dilations)
            if (d <= 0 || d > 63) throw fail("bad AMP dilation");
        for (const auto* v : {&vocoder, &bwe}) {
            if (v->rates.empty() || v->rates.size() > 12 || v->rates.size() != v->kernels.size()) throw fail("a vocoder needs one kernel per rate");
            if (v->initial_channels <= 0 || v->initial_channels > 4096 || v->initial_channels % (1 << v->rates.size()) != 0)
                throw fail("vocoder channels must halve at every stage");
            for (size_t i = 0; i < v->rates.size(); ++i)
                if (v->rates[i] <= 0 || v->kernels[i] < v->rates[i] || v->kernels[i] > 256 || (v->kernels[i] - v->rates[i]) % 2 != 0)
                    throw fail("a vocoder kernel must be its rate plus an even number");
            if (v->upsample() > (1 << 16)) throw fail("the vocoder rate is too large");
        }
        if (bwe.upsample() != int64_t{hop} * ratio()) throw fail("the BWE must turn one hop into hop * ratio samples");
    }
};

// Reads the file's "config" metadata. Throws when it describes a variant this header does not implement.
inline Ltx25AudioVaeConfig ltx25_audio_vae_config_from_metadata(const SingleSafetensorsFile& file) {
    const JsonVal root = detail::config_metadata(file);
    const detail::ConfigReader top{file, root, "audio"};
    Ltx25AudioVaeConfig c;

    const detail::ConfigReader vae = top.child("audio_vae"), params = vae.child("model").child("params"), dd = params.child("ddconfig");
    if (params.obj.find("encoder") || params.obj.find("decoder")) throw params.fail("separate encoder and decoder sections are not supported");
    c.z_channels = dd.integer("z_channels");
    c.ch = dd.integer("ch");
    c.res_blocks = dd.integer("num_res_blocks");
    c.mel_bins = dd.integer("mel_bins");
    if (dd.integer("out_ch") != 2) throw dd.fail("only stereo is supported");
    const std::vector<int> mult = dd.integers("ch_mult");
    if (mult.size() != c.ch_mult.size()) throw dd.fail("ch_mult must have three levels");
    std::copy(mult.begin(), mult.end(), c.ch_mult.begin());
    if (!dd.integers("attn_resolutions").empty()) throw dd.fail("attention is not supported");
    dd.expect("mid_block_add_attention", false);
    dd.expect("norm_type", "pixel");
    dd.expect("causality_axis", "height");
    for (const char* key : {"tanh_out", "give_pre_end"})
        if (dd.obj.find(key)) dd.expect(key, false);
    if (dd.obj.find("resamp_with_conv")) dd.expect("resamp_with_conv", true);

    const detail::ConfigReader both = top.child("vocoder");
    bool first = true;
    for (const char* key : {"vocoder", "bwe"}) {
        const detail::ConfigReader v = both.child(key);
        v.expect("resblock", "AMP1");
        v.expect("activation", "snakebeta");
        v.expect("stereo", true);
        v.expect("use_tanh_at_final", false);
        v.expect("use_bias_at_final", false);
        if (first && v.obj.find("apply_final_activation")) v.expect("apply_final_activation", true);    // forced off for the BWE
        Ltx25VocoderConfig& to = first ? c.vocoder : c.bwe;
        to = {v.integer("upsample_initial_channel"), v.integers("upsample_rates"), v.integers("upsample_kernel_sizes")};
        const std::vector<int> kernels = v.integers("resblock_kernel_sizes");
        const JsonVal& lists = v.need("resblock_dilation_sizes", JsonVal::Kind::Array);
        if (lists.arr.size() != kernels.size()) throw v.fail("resblock_dilation_sizes does not match the kernels");
        for (const JsonVal& list : lists.arr)
            if (v.integers(list, "resblock_dilation_sizes") != std::vector<int>(c.amp_dilations.begin(), c.amp_dilations.end()))
                throw v.fail("only the dilations 1, 3, 5 are supported");
        if (first) c.amp_kernels = kernels;
        else if (kernels != c.amp_kernels) throw v.fail("both vocoders must use the same AMP kernels");
        first = false;
    }
    const detail::ConfigReader bwe = both.child("bwe");
    c.n_fft = bwe.integer("n_fft");
    if (bwe.obj.find("win_size") && bwe.integer("win_size") != c.n_fft)
        throw bwe.fail("win_size must equal n_fft");
    c.hop = bwe.integer("hop_length");
    c.low_rate = bwe.integer("input_sampling_rate");
    c.high_rate = bwe.integer("output_sampling_rate");
    if (bwe.integer("num_mels") != c.mel_bins) throw bwe.fail("num_mels must equal the decoder's mel_bins");
    c.validate();
    if (params.obj.find("sampling_rate") && params.integer("sampling_rate") != c.low_rate)
        throw params.fail("sampling_rate must equal bwe.input_sampling_rate");
    if (vae.obj.find("preprocessing")) {
        const detail::ConfigReader pre = vae.child("preprocessing");
        if (pre.obj.find("stft")) {
            const detail::ConfigReader stft = pre.child("stft");
            if (stft.obj.find("hop_length") && stft.integer("hop_length") != c.vocoder.upsample())
                throw stft.fail("hop_length must equal vocoder upsample factor");
        }
    }
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Layers and schema
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25AmpTaps = 12;                // of the stored up and down filters
inline constexpr int kLtx25RolloffWidth = 7;            // ceil(6 / 0.99): input samples on each side of the x3 resampler

inline int ltx25_audio_stride(int channels) { return static_cast<int>(vid::round_up16(channels)); }

// The anti-aliased SnakeBeta activation. The pointers hold derived values: see detail::load_amp.
struct Ltx25AmpActivation {
    std::string name;
    int channels = 0;
    const float* rate = nullptr;        // [stride] exp(alpha), zero for the padding
    const float* gain = nullptr;        // [stride] 1 / (exp(beta) + 1e-9), zero for the padding
    const float* up = nullptr;          // [12]
    const float* down = nullptr;        // [12]
};

struct Ltx25AmpBlock {
    std::array<Ltx25AmpActivation, 3> acts1, acts2;
    std::array<Ltx25Conv, 3> convs1, convs2;
};

struct Ltx25VocoderNet {
    Ltx25Conv pre, post;
    std::vector<Ltx25Conv> ups;
    std::vector<Ltx25AmpBlock> blocks;      // [stage * kernels + kernel]
    Ltx25AmpActivation act_post;
};

struct Ltx25ResnetBlock {
    Ltx25Conv conv1, conv2, shortcut;       // shortcut.in == 0: none
};

struct Ltx25AudioNet {
    Ltx25AudioVaeConfig cfg;
    Ltx25Conv conv_in, conv_out;
    std::array<Ltx25ResnetBlock, 2> mid;
    std::array<std::vector<Ltx25ResnetBlock>, 3> up;
    std::array<Ltx25Conv, 3> upsample;      // [0] is unused
    Ltx25VocoderNet vocoder, bwe;

    std::vector<float> mean, std;           // [z_channels * latent_bins], always in host memory
    const float* mel_basis = nullptr;       // [mel_bins][freqs]
    const float* stft_basis = nullptr;      // [2 * freqs][n_fft], the real rows first
    const float* resample = nullptr;        // [2 * 7 * ratio + 1]

    explicit Ltx25AudioNet(const Ltx25AudioVaeConfig& c = {}) : cfg(c) {
        c.validate();
        const auto conv2d = [](const std::string& name, int in, int out, int k) {
            Ltx25Conv l = conv1d(name, in, out, k, 1);
            l.rank = 2;
            l.kernel = {1, k, k};
            l.lead = {0, k - 1, (k - 1) / 2};       // causal in time
            return l;
        };
        const auto resnet = [&](const std::string& p, int in, int out) {
            Ltx25ResnetBlock b{conv2d(p + ".conv1.conv", in, out, 3), conv2d(p + ".conv2.conv", out, out, 3), {}};
            if (in != out) b.shortcut = conv2d(p + ".nin_shortcut.conv", in, out, 1);
            return b;
        };
        const std::string d = "audio_vae.decoder.";
        int width = c.ch * c.ch_mult[2];
        conv_in = conv2d(d + "conv_in.conv", c.z_channels, width, 3);
        mid = {resnet(d + "mid.block_1", width, width), resnet(d + "mid.block_2", width, width)};
        for (size_t level = 3; level-- > 0;) {
            const std::string p = d + "up." + std::to_string(level) + ".";
            const int to = c.ch * c.ch_mult[level];
            for (int b = 0; b <= c.res_blocks; ++b) {
                up[level].push_back(resnet(p + "block." + std::to_string(b), width, to));
                width = to;
            }
            if (level > 0) upsample[level] = conv2d(p + "upsample.conv.conv", width, width, 3);
        }
        conv_out = conv2d(d + "conv_out.conv", width, 2, 3);
        vocoder = make_vocoder("vocoder.vocoder.", c.vocoder);
        bwe = make_vocoder("vocoder.bwe_generator.", c.bwe);
    }

    template <class ConvFn, class ActFn>
    void visit(ConvFn&& on_conv, ActFn&& on_act) {
        const auto resnet = [&](Ltx25ResnetBlock& b) {
            on_conv(b.conv1);
            on_conv(b.conv2);
            if (b.shortcut.in > 0) on_conv(b.shortcut);
        };
        on_conv(conv_in);
        for (Ltx25ResnetBlock& b : mid) resnet(b);
        for (size_t level = 3; level-- > 0;) {
            for (Ltx25ResnetBlock& b : up[level]) resnet(b);
            if (level > 0) on_conv(upsample[level]);
        }
        on_conv(conv_out);
        for (Ltx25VocoderNet* v : {&vocoder, &bwe}) {
            on_conv(v->pre);
            for (Ltx25Conv& c : v->ups) on_conv(c);
            for (Ltx25AmpBlock& b : v->blocks) {
                for (auto* acts : {&b.acts1, &b.acts2})
                    for (Ltx25AmpActivation& a : *acts) on_act(a);
                for (auto* convs : {&b.convs1, &b.convs2})
                    for (Ltx25Conv& c : *convs) on_conv(c);
            }
            on_act(v->act_post);
            on_conv(v->post);
        }
    }

private:
    static Ltx25Conv conv1d(const std::string& name, int in, int out, int k, int dilation) {
        Ltx25Conv l;
        l.name = name;
        l.in = in;
        l.out = out;
        l.in_stride = ltx25_audio_stride(in);
        l.out_stride = ltx25_audio_stride(out);
        l.rank = 1;
        l.kernel = {1, 1, k};
        l.dilation = {1, 1, dilation};
        l.lead = {0, 0, (k * dilation - dilation) / 2};
        return l;
    }

    Ltx25VocoderNet make_vocoder(const std::string& p, const Ltx25VocoderConfig& c) const {
        Ltx25VocoderNet v;
        int width = c.initial_channels;
        v.pre = conv1d(p + "conv_pre", 2 * cfg.mel_bins, width, 7, 1);
        for (size_t s = 0; s < c.rates.size(); ++s) {
            Ltx25Conv u = conv1d(p + "ups." + std::to_string(s), width, width / 2, c.kernels[s], 1);
            u.transpose_stride = c.rates[s];
            u.lead = {0, 0, (c.kernels[s] - c.rates[s]) / 2};
            v.ups.push_back(u);
            width /= 2;
            for (const int k : cfg.amp_kernels) {
                const std::string b = p + "resblocks." + std::to_string(v.blocks.size()) + ".";
                Ltx25AmpBlock block;
                for (size_t i = 0; i < 3; ++i) {
                    const std::string n = std::to_string(i);
                    block.acts1[i] = {b + "acts1." + n, width};
                    block.acts2[i] = {b + "acts2." + n, width};
                    block.convs1[i] = conv1d(b + "convs1." + n, width, width, k, cfg.amp_dilations[i]);
                    block.convs2[i] = conv1d(b + "convs2." + n, width, width, k, 1);
                }
                v.blocks.push_back(block);
            }
        }
        v.act_post = {p + "act_post", width};
        v.post = conv1d(p + "conv_post", width, 2, 7, 1);
        v.post.bias = false;
        return v;
    }
};

// Every tensor of the decoder, the statistics, both vocoders and the STFT: 1,285 for the published config.
inline std::vector<Ltx25NamedTensor> ltx25_audio_vae_tensors(const Ltx25AudioVaeConfig& c = {}) {
    Ltx25AudioNet net(c);
    std::vector<Ltx25NamedTensor> out;
    net.visit([&](Ltx25Conv& l) { ltx25_conv_tensors(l, out); },
              [&](Ltx25AmpActivation& a) {
                  out.push_back({a.name + ".act.alpha", {a.channels}});
                  out.push_back({a.name + ".act.beta", {a.channels}});
                  out.push_back({a.name + ".upsample.filter", {1, 1, kLtx25AmpTaps}});
                  out.push_back({a.name + ".downsample.lowpass.filter", {1, 1, kLtx25AmpTaps}});
              });
    const int64_t stats = int64_t{c.z_channels} * c.latent_bins(), freqs = c.freqs();
    out.push_back({"audio_vae.per_channel_statistics.mean-of-means", {stats}});
    out.push_back({"audio_vae.per_channel_statistics.std-of-means", {stats}});
    out.push_back({"vocoder.mel_stft.mel_basis", {c.mel_bins, freqs}});
    out.push_back({"vocoder.mel_stft.stft_fn.forward_basis", {2 * freqs, 1, c.n_fft}});
    out.push_back({"vocoder.mel_stft.stft_fn.inverse_basis", {2 * freqs, 1, c.n_fft}});
    return out;
}

// Exactly the tensors above, plus any "audio_vae.encoder." tensors, which are counted in `ignored`.
inline Ltx25FileReport check_ltx25_audio_vae_schema(const SingleSafetensorsFile& file, const Ltx25AudioVaeConfig& c = {}) {
    return check_ltx25_named_tensors(file, ltx25_audio_vae_tensors(c), "LTX 2.5 audio VAE", "audio_vae.encoder.");
}

// The x`ratio` interpolation filter of UpSample1d(window_type="hann"), in FP32 as torch evaluates it.
inline std::vector<float> ltx25_resample_filter(int ratio) {
    constexpr float kRolloff = 0.99f, kZeros = 6.0f, kPi = std::numbers::pi_v<float>;
    std::vector<float> f(static_cast<size_t>(2 * kLtx25RolloffWidth * ratio + 1));
    for (size_t i = 0; i < f.size(); ++i) {
        const float t = (static_cast<float>(i) / static_cast<float>(ratio) - static_cast<float>(kLtx25RolloffWidth)) * kRolloff;
        const float window = std::cos(std::clamp(t, -kZeros, kZeros) * kPi / kZeros / 2.0f);
        const float sinc = t == 0.0f ? 1.0f : std::sin(t * kPi) / (t * kPi);
        f[i] = sinc * (window * window) * kRolloff / static_cast<float>(ratio);
    }
    return f;
}

inline std::pair<uint64_t, uint64_t> ltx25_audio_vae_weight_split_bytes(const Ltx25AudioVaeConfig& c, Ltx25ConvLayout layout) {
    Ltx25AudioNet net(c);
    uint64_t u16_bytes = 0, f32_bytes = 0;
    const auto floats = [&](uint64_t n) { f32_bytes = detail::checked_add(f32_bytes, ltx25_align64(detail::checked_mul(n, 4))); };
    net.visit([&](Ltx25Conv& l) { u16_bytes = detail::checked_add(u16_bytes, ltx25_conv_bytes(l, layout)); },
              [&](Ltx25AmpActivation& a) {
                  for (int i = 0; i < 2; ++i) floats(detail::to_u64(ltx25_audio_stride(a.channels)));
                  for (int i = 0; i < 2; ++i) floats(kLtx25AmpTaps);
              });
    floats(detail::to_u64(c.mel_bins * c.freqs()));
    floats(detail::to_u64(2 * c.freqs() * c.n_fft));
    floats(detail::to_u64(2 * kLtx25RolloffWidth * c.ratio() + 1));
    return {u16_bytes, f32_bytes};
}

inline uint64_t ltx25_audio_vae_weight_bytes(const Ltx25AudioVaeConfig& c, Ltx25ConvLayout layout) {
    const auto [u16_bytes, f32_bytes] = ltx25_audio_vae_weight_split_bytes(c, layout);
    return detail::checked_add(u16_bytes, f32_bytes);
}

namespace detail {

template <class Writer>
const float* write_floats(Writer& out, std::span<const float> v) {
    const float* at = out.address_f32();
    const size_t max_elems = static_cast<size_t>(out.chunk() / 4);
    if (max_elems == 0) throw std::invalid_argument("LTX 2.5 audio: upload chunk is smaller than one float");
    for (size_t off = 0; off < v.size();) {
        const size_t n = std::min(max_elems, v.size() - off);
        float* dst = out.begin_f32(n);
        std::memcpy(dst, v.data() + off, n * sizeof(float));
        out.commit_f32(n);
        off += n;
    }
    out.align_f32();
    return at;
}

inline std::vector<float> read_floats(const SingleSafetensorsFile& file, const std::string& name) {
    const StTensor& t = file.require(name);
    std::vector<float> v(static_cast<size_t>(t.elems));
    file.read_f32(t, 0, v);
    drop_pages(file, t, 0, t.bytes);
    return v;
}

template <class Writer>
void load_audio_vae(const SingleSafetensorsFile& file, Ltx25AudioNet& net, Ltx25ConvLayout layout, Writer& out) {
    net.visit([&](Ltx25Conv& l) { load_conv(file, l, layout, out); },
              [&](Ltx25AmpActivation& a) {
                  std::vector<float> rate = read_floats(file, a.name + ".act.alpha"), gain = read_floats(file, a.name + ".act.beta");
                  for (float& v : rate) v = std::exp(v);
                  for (float& v : gain) v = 1.0f / (std::exp(v) + 1e-9f);
                  rate.resize(static_cast<size_t>(ltx25_audio_stride(a.channels)));
                  gain.resize(rate.size());
                  a.rate = write_floats(out, rate);
                  a.gain = write_floats(out, gain);
                  a.up = write_floats(out, read_floats(file, a.name + ".upsample.filter"));
                  a.down = write_floats(out, read_floats(file, a.name + ".downsample.lowpass.filter"));
              });
    net.mean = read_floats(file, "audio_vae.per_channel_statistics.mean-of-means");
    net.std = read_floats(file, "audio_vae.per_channel_statistics.std-of-means");
    net.mel_basis = write_floats(out, read_floats(file, "vocoder.mel_stft.mel_basis"));
    net.stft_basis = write_floats(out, read_floats(file, "vocoder.mel_stft.stft_fn.forward_basis"));
    net.resample = write_floats(out, ltx25_resample_filter(net.cfg.ratio()));
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Sizes and index rules shared by the CPU reference and the GPU kernels
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25AudioShape {
    int latents = 0;
    int mel_frames = 0;         // 4 * latents - 3
    int low = 0;                // 16 kHz samples per channel
    int low_padded = 0;         // rounded up to whole hops
    int bwe_frames = 0;
    int high = 0;               // 48 kHz samples per channel

    Ltx25AudioShape(const Ltx25AudioVaeConfig& c, int latent_frames) : latents(latent_frames) {
        if (latent_frames <= 0 || latent_frames > kLtx25MaxAudioLatents)
            throw std::invalid_argument("LTX 2.5 audio: latent frames must be in [1, " + std::to_string(kLtx25MaxAudioLatents) + "]");
        mel_frames = 4 * latent_frames - 3;
        low = detail::checked_int_mul(mel_frames, c.vocoder.upsample());
        if (low > (1 << 24)) throw std::invalid_argument("LTX 2.5 audio: the clip is too long");
        bwe_frames = (low + c.hop - 1) / c.hop;
        low_padded = bwe_frames * c.hop;
        high = detail::checked_int_mul(low, c.ratio());
        if (detail::checked_int_mul(low_padded, c.ratio()) > (1 << 24)) throw std::invalid_argument("LTX 2.5 audio: the clip is too long");
    }
};

// Snake activation: sin(z)^2. Uses the fast polynomial inside |z| <= 1e6 and falls back to full-range sine outside
// (also handles +/-Inf and NaN cleanly without std::isfinite). Math supplies fma(), rint(), and sin().
template <class Math>
inline float ltx25_sin_squared(float z) {
    if (!(z >= -1e6f && z <= 1e6f)) {
        const float s = Math::sin(z);
        return s * s;
    }
    const float k = Math::rint(z * 0.318309886f);
    float r = Math::fma(k, -3.14159274101257324f, z);
    r = Math::fma(k, 8.74227800037248851e-08f, r);
    const float q = r * r;
    float p = 1.60590438368216146e-10f;                 // 1/13!
    p = Math::fma(p, q, -2.50521083854417188e-08f);
    p = Math::fma(p, q, 2.75573192239858907e-06f);
    p = Math::fma(p, q, -1.98412698412698413e-04f);
    p = Math::fma(p, q, 8.33333333333333333e-03f);
    p = Math::fma(p, q, -1.66666666666666667e-01f);
    const float s = Math::fma(r * q, p, r);
    return s * s;
}

// The device compiler must unroll these loops: then every array index is a constant and the arrays stay in registers.
#ifdef B70_SHARED_HOST_ONLY
#define B70_LTX25_UNROLL
#else
#define B70_LTX25_UNROLL _Pragma("unroll")
#endif

// The anti-aliased activation of one channel, outputs [m0, m0 + 8) with m0 a multiple of 8: x2 upsampling, snake, /2
// downsampling. x and y point at the channel in row 0; rows are `stride` apart. The kernel body, shared with the CPU test.
inline constexpr int kLtx25SnakeTile = 8;

template <class Math>
inline void ltx25_snake_tile(const float* x, float* y, const float* up, const float* down, float rate, float gain, int m0, int length, size_t stride) {
    constexpr int kOut = kLtx25SnakeTile, kWide = 2 * kOut + 10, kIn = kOut + 12, kTaps = kLtx25AmpTaps;
    float in[kIn], wide[kWide], fu[kTaps], fd[kTaps];
    B70_LTX25_UNROLL
    for (int i = 0; i < kIn; ++i) {
        const int n = m0 - 6 + i;
        in[i] = x[static_cast<size_t>(n < 0 ? 0 : n < length ? n : length - 1) * stride];
    }
    B70_LTX25_UNROLL
    for (int k = 0; k < kTaps; ++k) {
        fu[k] = up[k];
        fd[k] = down[k];
    }
    // wide[i] is upsampled sample n = 2 * m0 - 5 + i. An even n uses the odd taps and inputs n/2 + 2 .. n/2 - 3; an odd n the
    // even taps and inputs (n-1)/2 + 3 .. (n-1)/2 - 2.
    B70_LTX25_UNROLL
    for (int i = 0; i < kWide; ++i) {
        const int odd = (i + 1) % 2;                    // n is odd when i is even
        const int half = (i + 1) / 2 - 3 + 6;           // floor(n / 2) - m0, as an index into in[]
        float s = 0.0f;
        B70_LTX25_UNROLL
        for (int j = 0; j < kTaps / 2; ++j) s = Math::fma(fu[2 * j + 1 - odd], in[half + 2 + odd - j], s);
        const float v = 2.0f * s;
        wide[i] = v + gain * ltx25_sin_squared<Math>(v * rate);
    }
    // Replicate padding of the upsampled signal: the first value before it, the last one after it.
    if (m0 == 0) {
        B70_LTX25_UNROLL
        for (int i = 0; i < 5; ++i) wide[i] = wide[5];
    }
    B70_LTX25_UNROLL
    for (int i = 6; i < kWide; ++i)
        if (2 * m0 - 5 + i >= 2 * length) wide[i] = wide[i - 1];
    B70_LTX25_UNROLL
    for (int m = 0; m < kOut; ++m) {
        float s = 0.0f;
        B70_LTX25_UNROLL
        for (int k = 0; k < kTaps; ++k) s = Math::fma(fd[k], wide[2 * m + k], s);
        if (m0 + m < length) y[static_cast<size_t>(m0 + m) * stride] = s;
    }
}
#undef B70_LTX25_UNROLL

// ---------------------------------------------------------------------------------------------------------------------
// Graph. Ops implements the layers; rows are padded as described at the top of the file.
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25AudioBuffers {
    float* latent = nullptr;        // [latents * latent_bins][stride(z)], denormalized
    float* mel = nullptr;           // [mel_frames * mel_bins][16]; channel 0 is left, 1 right
    float* vocoder_in = nullptr;    // [mel_frames][2 * mel_bins]
    float* post = nullptr;          // [low][16]
    float* low = nullptr;           // [2][low_padded]
    float* bwe_in = nullptr;        // [bwe_frames][2 * mel_bins]
    float* bwe_post = nullptr;      // [low_padded * ratio][16]
    float* high = nullptr;          // [2][high]
    std::array<float*, 5> work = {};
};

template <class Ops>
void run_ltx25_audio_decoder(Ops& ops, const Ltx25AudioNet& net, const Ltx25AudioShape& s, const Ltx25AudioBuffers& buf) {
    const Ltx25AudioVaeConfig& c = net.cfg;
    float *x = buf.work[0], *t = buf.work[1], *u = buf.work[2];
    const float* const none = nullptr;
    std::array<int, 3> grid = {1, s.latents, c.latent_bins()};
    const auto rows = [&] { return static_cast<size_t>(grid[1]) * static_cast<size_t>(grid[2]); };
    const auto resnet = [&](const Ltx25ResnetBlock& b) {
        ops.pixel_norm_silu(x, t, rows(), b.conv1.in, c.norm_eps);
        ops.conv(b.conv1, ltx25_conv_map(b.conv1, grid), t, u, none);
        ops.pixel_norm_silu(u, u, rows(), b.conv1.out, c.norm_eps);
        const float* residual = x;
        if (b.shortcut.in > 0) {
            ops.conv(b.shortcut, ltx25_conv_map(b.shortcut, grid), x, t, none);
            residual = t;
        }
        ops.conv(b.conv2, ltx25_conv_map(b.conv2, grid), u, x, residual);
    };
    ops.conv(net.conv_in, ltx25_conv_map(net.conv_in, grid), buf.latent, x, none);
    for (const Ltx25ResnetBlock& b : net.mid) resnet(b);
    for (size_t level = 3; level-- > 0;) {
        for (const Ltx25ResnetBlock& b : net.up[level]) resnet(b);
        if (level == 0) break;
        const Ltx25ConvMap map = ltx25_conv_map(net.upsample[level], grid, 1, 1);
        ops.conv(net.upsample[level], map, x, t, none);
        std::swap(x, t);
        grid = map.dst;
    }
    if (grid[1] != s.mel_frames || grid[2] != c.mel_bins) throw std::logic_error("LTX 2.5 audio: wrong decoder output size");
    ops.pixel_norm_silu(x, x, rows(), net.conv_out.in, c.norm_eps);
    ops.conv(net.conv_out, ltx25_conv_map(net.conv_out, grid), x, buf.mel, none);
}

// in [frames][2 * mel_bins], out [frames * upsample][16]. No final activation.
template <class Ops>
void run_ltx25_vocoder(Ops& ops, const Ltx25VocoderNet& v, const float* in, int frames, float* out, const std::array<float*, 5>& work) {
    float *const sum = work[0], *const start = work[1], *const cur = work[2], *const t = work[3], *const u = work[4];
    const float* const none = nullptr;
    const size_t kernels = v.blocks.size() / v.ups.size();
    int length = frames;
    const auto conv = [&](const Ltx25Conv& c, const float* x, float* y, const float* add) {
        ops.conv(c, ltx25_conv_map(c, {1, 1, length}), x, y, add);
    };
    conv(v.pre, in, sum, none);
    for (size_t s = 0; s < v.ups.size(); ++s) {
        ops.conv_transpose(v.ups[s], sum, length, start);
        length *= v.ups[s].transpose_stride;
        for (size_t k = 0; k < kernels; ++k) {
            const Ltx25AmpBlock& b = v.blocks[s * kernels + k];
            float* const to = k == 0 ? sum : cur;
            const float* x = start;
            for (size_t i = 0; i < 3; ++i) {
                ops.activation(b.acts1[i], x, length, t);
                conv(b.convs1[i], t, u, none);
                ops.activation(b.acts2[i], u, length, t);
                conv(b.convs2[i], t, to, x);
                x = to;
            }
            if (k > 0)
                ops.accumulate(sum, cur, static_cast<size_t>(length) * static_cast<size_t>(v.ups[s].out_stride),
                               k + 1 == kernels ? static_cast<float>(kernels) : 1.0f);
        }
    }
    ops.activation(v.act_post, sum, length, t);
    conv(v.post, t, out, none);
}

template <class Ops>
void run_ltx25_vocoder_16k(Ops& ops, const Ltx25AudioNet& net, const Ltx25AudioShape& s, const Ltx25AudioBuffers& buf) {
    ops.join_stereo_mel(buf.mel, buf.vocoder_in, s.mel_frames, net.cfg.mel_bins);
    run_ltx25_vocoder(ops, net.vocoder, buf.vocoder_in, s.mel_frames, buf.post, buf.work);
    ops.low_wave(buf.post, buf.low, s);
}

template <class Ops>
void run_ltx25_bwe(Ops& ops, const Ltx25AudioNet& net, const Ltx25AudioShape& s, const Ltx25AudioBuffers& buf) {
    ops.log_mel(net, buf.low, buf.bwe_in, s);
    run_ltx25_vocoder(ops, net.bwe, buf.bwe_in, s.bwe_frames, buf.bwe_post, buf.work);
    ops.high_wave(net, buf.bwe_post, buf.low, buf.high, s);
}

// Dry run of the graph: how large the shared work buffers must be.
struct Ltx25AudioPlanOps {
    uint64_t work = 0;              // elements of each work buffer
    uint64_t patch = 0;             // elements when every convolution runs in one launch
    uint64_t patch_min = 0;         // for 16 rows of the widest convolution
    uint64_t pieces = 0;            // elements of the transposed convolutions' unsummed output

    static bool direct(const Ltx25Conv& c, const Ltx25ConvMap& m) { return c.taps() == 1 && m.up == 0 && m.skip_h == 0; }

    void conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const float*, float*, const float*) {
        work = std::max(work, detail::checked_mul(m.rows(), detail::to_u64(c.out_stride)));
        if (direct(c, m)) return;
        const uint64_t k = detail::to_u64(c.gemm_k());
        patch = std::max(patch, detail::checked_mul((m.rows() + 15) / 16 * 16, k));
        patch_min = std::max(patch_min, 16 * k);
    }
    void conv_transpose(const Ltx25Conv& c, const float*, int length, float*) {
        pieces = std::max(pieces, detail::checked_mul(detail::to_u64(length), detail::to_u64(c.gemm_n())));
        work = std::max(work, detail::checked_mul(detail::to_u64(length) * detail::to_u64(c.transpose_stride), detail::to_u64(c.out_stride)));
    }
    void activation(const Ltx25AmpActivation&, const float*, int, float*) {}
    void pixel_norm_silu(const float*, float*, size_t, int, float) {}
    void accumulate(float*, const float*, size_t, float) {}
    void join_stereo_mel(const float*, float*, int, int) {}
    void low_wave(const float*, float*, const Ltx25AudioShape&) {}
    void log_mel(const Ltx25AudioNet&, const float*, float*, const Ltx25AudioShape&) {}
    void high_wave(const Ltx25AudioNet&, const float*, const float*, float*, const Ltx25AudioShape&) {}
};

inline Ltx25AudioPlanOps plan_ltx25_audio(const Ltx25AudioNet& net, const Ltx25AudioShape& s) {
    Ltx25AudioPlanOps ops;
    const Ltx25AudioBuffers none;
    run_ltx25_audio_decoder(ops, net, s, none);
    run_ltx25_vocoder_16k(ops, net, s, none);
    run_ltx25_bwe(ops, net, s, none);
    return ops;
}

// Lays the buffers out in one array, 64-byte aligned. Returns the element count; `base` may be null to measure it.
inline uint64_t place_ltx25_audio_buffers(const Ltx25AudioVaeConfig& c, const Ltx25AudioShape& s, uint64_t work, float* base, Ltx25AudioBuffers& buf) {
    using detail::to_u64;
    uint64_t total = 0;
    const auto take = [&](float*& slot, uint64_t elems) {
        if (base) slot = base + total;
        total = detail::checked_add(total, ltx25_align64(detail::checked_mul(elems, 4)) / 4);
    };
    const uint64_t mel_row = 2 * to_u64(c.mel_bins);
    take(buf.latent, to_u64(s.latents) * to_u64(c.latent_bins()) * to_u64(ltx25_audio_stride(c.z_channels)));
    take(buf.mel, to_u64(s.mel_frames) * to_u64(c.mel_bins) * 16);
    take(buf.vocoder_in, to_u64(s.mel_frames) * mel_row);
    take(buf.post, to_u64(s.low) * 16);
    take(buf.low, 2 * to_u64(s.low_padded));
    take(buf.bwe_in, to_u64(s.bwe_frames) * mel_row);
    take(buf.bwe_post, to_u64(s.low_padded) * to_u64(c.ratio()) * 16);
    take(buf.high, 2 * to_u64(s.high));
    for (float*& w : buf.work) take(w, work);
    return total;
}

struct Ltx25AudioVaeMemory {
    Ltx25AudioPlanOps graph;
    uint64_t patch_elems = 0, weight_bytes = 0, floats = 0, device_bytes = 0;
};

// The runner's complete allocation, available to E2E admission before any model is loaded.
inline Ltx25AudioVaeMemory plan_ltx25_audio_vae_memory(const Ltx25AudioVaeConfig& c, int max_latent_frames,
                                                       size_t patch_bytes = size_t{128} << 20) {
    const Ltx25AudioNet net(c);
    const Ltx25AudioShape s(c, max_latent_frames);
    Ltx25AudioVaeMemory m;
    m.graph = plan_ltx25_audio(net, s);
    m.patch_elems = static_cast<size_t>(std::max(m.graph.patch_min, std::min<uint64_t>(m.graph.patch, patch_bytes / 4)));
    m.weight_bytes = ltx25_audio_vae_weight_bytes(c, Ltx25ConvLayout::Packed);
    Ltx25AudioBuffers unused;
    const uint64_t buffers = place_ltx25_audio_buffers(c, s, m.graph.work, nullptr, unused);
    const uint64_t patches = ltx25_align64(m.patch_elems * uint64_t{4}) / 4;
    m.floats = detail::checked_sum(buffers, patches, m.graph.pieces);
    m.device_bytes = detail::checked_add(m.weight_bytes, detail::checked_mul(m.floats, 4));
    return m;
}

// latents [z_channels][total_frames][latent_bins] -> decoder rows for frames [f0, f0 + count), scaled by per-channel stats.
inline void ltx25_denormalize_audio_slice(const Ltx25AudioNet& net, std::span<const float> latents, int total_frames, int f0, int count, float* out) {
    const size_t Z = static_cast<size_t>(net.cfg.z_channels), F = static_cast<size_t>(net.cfg.latent_bins());
    const size_t T = static_cast<size_t>(total_frames), stride = static_cast<size_t>(ltx25_audio_stride(net.cfg.z_channels));
    if (latents.size() != Z * F * T) throw std::invalid_argument("LTX 2.5 audio: the latents have the wrong size");
    if (net.mean.size() != Z * F || net.std.size() != Z * F) throw std::invalid_argument("LTX 2.5 audio: no weights are loaded");
    if (f0 < 0 || count < 0 || f0 > total_frames || count > total_frames - f0)
        throw std::invalid_argument("LTX 2.5 audio: frame slice out of range");
    const size_t N = static_cast<size_t>(count), start = static_cast<size_t>(f0);
    std::fill_n(out, N * F * stride, 0.0f);
    for (size_t z = 0; z < Z; ++z)
        for (size_t t = 0; t < N; ++t)
            for (size_t f = 0; f < F; ++f)
                out[(t * F + f) * stride + z] = latents[(z * T + start + t) * F + f] * net.std[z * F + f] + net.mean[z * F + f];
}

// latents [z_channels][frames][latent_bins] to the decoder's rows, scaled by the per-channel statistics.
inline void ltx25_denormalize_audio(const Ltx25AudioNet& net, std::span<const float> latents, int frames, float* out) {
    ltx25_denormalize_audio_slice(net, latents, frames, 0, frames, out);
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25AudioCpuOps {
    void conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const float* x, float* y, const float* add) { ltx25_cpu_conv<float>(c, m, x, y, add); }

    void conv_transpose(const Ltx25Conv& c, const float* x, int length, float* y) {
        const size_t in = static_cast<size_t>(c.in), out = static_cast<size_t>(c.out), wide = static_cast<size_t>(c.out_stride);
        const int64_t u = c.transpose_stride, p = c.lead[2], k = c.kernel[2], rows = length * u;
        std::vector<double> acc(out);
        for (int64_t n = 0; n < rows; ++n) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t i = 0; i < length; ++i) {
                const int64_t tap = n + p - i * u;
                if (tap < 0) break;
                if (tap >= k) {
                    i += (tap - k) / u;     // skip ahead
                    continue;
                }
                const float* xr = x + static_cast<size_t>(i) * static_cast<size_t>(c.in_stride);
                for (size_t j = 0; j < in; ++j) {
                    const uint16_t* wr = c.w + (static_cast<size_t>(tap) * in + j) * out;
                    for (size_t o = 0; o < out; ++o) acc[o] += double{xr[j]} * bf16_to_f32(wr[o]);
                }
            }
            for (size_t o = 0; o < wide; ++o)
                y[static_cast<size_t>(n) * wide + o] = o < out ? static_cast<float>(acc[o] + (c.bias ? bf16_to_f32(c.b[o]) : 0.0f)) : 0.0f;
        }
    }

    void activation(const Ltx25AmpActivation& a, const float* x, int length, float* y) {
        const size_t stride = static_cast<size_t>(ltx25_audio_stride(a.channels));
        const int64_t L = length;
        std::vector<float> wide(static_cast<size_t>(2 * L));
        for (size_t c = 0; c < stride; ++c) {
            for (int64_t n = 0; n < 2 * L; ++n) {
                // Transposed convolution of the input padded by 5 on each side, stride 2, without its first 15 outputs.
                double s = 0.0;
                for (int64_t k = (n + 15) % 2; k < kLtx25AmpTaps; k += 2)
                    s += double{a.up[k]} * x[static_cast<size_t>(std::clamp<int64_t>((n + 15 - k) / 2 - 5, 0, L - 1)) * stride + c];
                const float v = 2.0f * static_cast<float>(s), wave = std::sin(v * a.rate[c]);
                wide[static_cast<size_t>(n)] = v + a.gain[c] * (wave * wave);
            }
            for (int64_t m = 0; m < L; ++m) {
                double s = 0.0;
                for (int64_t k = 0; k < kLtx25AmpTaps; ++k)
                    s += double{a.down[k]} * wide[static_cast<size_t>(std::clamp<int64_t>(2 * m + k - 5, 0, 2 * L - 1))];
                y[static_cast<size_t>(m) * stride + c] = static_cast<float>(s);
            }
        }
    }

    void pixel_norm_silu(const float* x, float* y, size_t rows, int channels, float eps) {
        const size_t stride = static_cast<size_t>(ltx25_audio_stride(channels));
        for (size_t r = 0; r < rows; ++r, x += stride, y += stride) {
            double s = 0.0;
            for (size_t c = 0; c < stride; ++c) s += double{x[c]} * x[c];
            const float norm = std::sqrt(static_cast<float>(s / channels) + eps);
            for (size_t c = 0; c < stride; ++c) {
                const float v = x[c] / norm;
                y[c] = v / (1.0f + std::exp(-v));
            }
        }
    }

    void accumulate(float* sum, const float* add, size_t n, float divisor) {
        for (size_t i = 0; i < n; ++i) sum[i] = (sum[i] + add[i]) / divisor;
    }

    void join_stereo_mel(const float* mel, float* out, int frames, int bins) {
        for (size_t t = 0; t < static_cast<size_t>(frames); ++t)
            for (size_t c = 0; c < 2; ++c)
                for (size_t f = 0; f < static_cast<size_t>(bins); ++f) *out++ = mel[(t * static_cast<size_t>(bins) + f) * 16 + c];
    }

    static float clamp1(float v) { return v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v; }      // keeps NaN, as torch.clamp does

    void low_wave(const float* post, float* low, const Ltx25AudioShape& s) {
        for (int c = 0; c < 2; ++c)
            for (int n = 0; n < s.low_padded; ++n) *low++ = n < s.low ? clamp1(post[static_cast<size_t>(n) * 16 + static_cast<size_t>(c)]) : 0.0f;
    }

    void log_mel(const Ltx25AudioNet& net, const float* low, float* out, const Ltx25AudioShape& s) {
        const Ltx25AudioVaeConfig& g = net.cfg;
        const int64_t left = g.n_fft - g.hop;
        const size_t freqs = static_cast<size_t>(g.freqs()), fft = static_cast<size_t>(g.n_fft), mels = static_cast<size_t>(g.mel_bins);
        std::vector<float> magnitude(freqs);
        for (int t = 0; t < s.bwe_frames; ++t)
            for (int c = 0; c < 2; ++c) {
                const float* wave = low + static_cast<size_t>(c) * static_cast<size_t>(s.low_padded);
                const auto project = [&](size_t row) {
                    double v = 0.0;
                    for (size_t i = 0; i < fft; ++i) {
                        const int64_t at = int64_t{t} * g.hop - left + static_cast<int64_t>(i);
                        if (at >= 0) v += double{net.stft_basis[row * fft + i]} * wave[at];
                    }
                    return static_cast<float>(v);
                };
                for (size_t f = 0; f < freqs; ++f) {
                    const float re = project(f), im = project(freqs + f);
                    magnitude[f] = std::sqrt(re * re + im * im);
                }
                for (size_t m = 0; m < mels; ++m) {
                    double v = 0.0;
                    for (size_t f = 0; f < freqs; ++f) v += double{net.mel_basis[m * freqs + f]} * magnitude[f];
                    const float mel = static_cast<float>(v);
                    *out++ = std::log(mel < 1e-5f ? 1e-5f : mel);
                }
            }
    }

    void high_wave(const Ltx25AudioNet& net, const float* residual, const float* low, float* high, const Ltx25AudioShape& s) {
        const int64_t R = net.cfg.ratio(), taps = 2 * kLtx25RolloffWidth * R + 1, crop = 2 * kLtx25RolloffWidth * R, L = s.low_padded;
        for (int c = 0; c < 2; ++c)
            for (int64_t n = 0; n < s.high; ++n) {
                // Transposed convolution of the input padded by 7 on each side, stride R, without its first `crop` outputs.
                double v = 0.0;
                for (int64_t k = (n + crop) % R; k < taps; k += R)
                    v += double{net.resample[k]} * low[static_cast<size_t>(c * L + std::clamp<int64_t>((n + crop - k) / R - kLtx25RolloffWidth, 0, L - 1))];
                *high++ = clamp1(residual[static_cast<size_t>(n) * 16 + static_cast<size_t>(c)] + static_cast<float>(R) * static_cast<float>(v));
            }
    }
};

// Weights in host memory. Move-only: the layers point into the typed storage vectors.
struct Ltx25AudioVaeHost {
    std::vector<uint16_t> bf16_storage;
    std::vector<float> f32_storage;
    Ltx25AudioNet net;
    Ltx25FileReport report;

    Ltx25AudioVaeHost() = default;
    Ltx25AudioVaeHost(Ltx25AudioVaeHost&&) = default;
    Ltx25AudioVaeHost& operator=(Ltx25AudioVaeHost&&) = default;
};

inline Ltx25AudioVaeHost load_ltx25_audio_vae_host(const SingleSafetensorsFile& file, const Ltx25AudioVaeConfig& c = {}) {
    Ltx25AudioVaeHost h;
    h.net = Ltx25AudioNet(c);
    h.report = check_ltx25_audio_vae_schema(file, c);
    const auto [u16_bytes, f32_bytes] = ltx25_audio_vae_weight_split_bytes(c, Ltx25ConvLayout::Reference);
    h.bf16_storage.resize(static_cast<size_t>(u16_bytes / 2));
    h.f32_storage.resize(static_cast<size_t>(f32_bytes / 4));
    detail::HostWriter out(h.bf16_storage.data(), u16_bytes, h.f32_storage.data(), f32_bytes);
    detail::load_audio_vae(file, h.net, Ltx25ConvLayout::Reference, out);
    return h;
}

struct Ltx25AudioResult {
    int mel_frames = 0, low_samples = 0, high_samples = 0;
    std::vector<float> mel;             // [2][mel_frames][mel_bins], log mel
    std::vector<float> waveform_16k;    // [2][low_samples]
    std::vector<float> waveform_48k;    // [2][high_samples]
};

// latents is [z_channels][latent_frames][latent_bins], normalized, as the DiT produces them.
inline Ltx25AudioResult run_ltx25_audio_vae_cpu_ref(const Ltx25AudioVaeHost& host, std::span<const float> latents, int latent_frames) {
    const Ltx25AudioNet& net = host.net;
    const Ltx25AudioShape s(net.cfg, latent_frames);
    if (host.bf16_storage.empty()) throw std::invalid_argument("LTX 2.5 audio: no weights are loaded");
    Ltx25AudioBuffers buf;
    const uint64_t work = plan_ltx25_audio(net, s).work;
    std::vector<float> memory(static_cast<size_t>(place_ltx25_audio_buffers(net.cfg, s, work, nullptr, buf)));
    place_ltx25_audio_buffers(net.cfg, s, work, memory.data(), buf);
    ltx25_denormalize_audio(net, latents, latent_frames, buf.latent);
    Ltx25AudioCpuOps ops;
    run_ltx25_audio_decoder(ops, net, s, buf);
    run_ltx25_vocoder_16k(ops, net, s, buf);
    run_ltx25_bwe(ops, net, s, buf);

    Ltx25AudioResult r{s.mel_frames, s.low, s.high, {}, {}, {}};
    for (size_t c = 0; c < 2; ++c) {
        for (size_t i = 0; i < static_cast<size_t>(s.mel_frames) * static_cast<size_t>(net.cfg.mel_bins); ++i) r.mel.push_back(buf.mel[i * 16 + c]);
        const float* low = buf.low + c * static_cast<size_t>(s.low_padded);
        r.waveform_16k.insert(r.waveform_16k.end(), low, low + s.low);
    }
    r.waveform_48k.assign(buf.high, buf.high + 2 * static_cast<size_t>(s.high));
    return r;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels: 9 new ones, plus conv_gpu::PatchKernel of the upscaler
// ---------------------------------------------------------------------------------------------------------------------
namespace conv_gpu {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;

struct DeviceMath {
    static float fma(float a, float b, float c) { return sycl::fma(a, b, c); }
    static float rint(float v) { return sycl::rint(v); }
    static float sin(float v) { return sycl::sin(v); }
};

// out[M][N] = a[M][K] * w[N][K]^T + bias + add for FP32 a and Vnni16 BF16 w; K and N are multiples of 16. An FP32 value is
// the sum of three BF16 values, so each tile takes three DPAS. One thread computes 16 rows by 32 outputs: 32 GRF of
// accumulators, 16 of weights, about 28 of activations. out may equal add.
struct XmxFp32GemmKernel : vid::gpu::EsimdKernel {
    static constexpr int RB = 2, CB = 2, kRows = 8 * RB, kCols = 16 * CB;
    const float* a;
    const bf* w;
    const bf* bias;
    const float* add;
    float* out;
    int M, N, K, col_outer;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int m0 = static_cast<int>(col_outer ? it.get_global_id(1) : it.get_global_id(0)) * kRows;
        const int n0 = static_cast<int>(col_outer ? it.get_global_id(0) : it.get_global_id(1)) * kCols;
        if (m0 >= M || n0 >= N) return;
        const unsigned row_bytes = static_cast<unsigned>(K) * 4u - 1u;      // 2D surfaces are minus-1 encoded
        const size_t tile_row = static_cast<size_t>(K / 16) * 256;
        const bf* tiles = w + static_cast<size_t>(n0 / 16) * tile_row;
        // An odd last column tile is computed twice and stored once.
        const size_t second = n0 + 16 < N ? tile_row : 0;

        es::simd<float, 128 * RB * CB> acc = 0.0f;
        for (int b = 0; b < K / 16; ++b) {
            es::simd<bf, 256 * CB> wt;
            wt.template select<256, 1>(0) = es::block_load<bf, 256>(tiles + static_cast<size_t>(b) * 256, es::properties{es::alignment<64>});
            wt.template select<256, 1>(256) =
                es::block_load<bf, 256>(tiles + second + static_cast<size_t>(b) * 256, es::properties{es::alignment<64>});
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                // Rows past M read as zero.
                es::simd<float, 128> v = esx::lsc_load_2d<float, 16, 8, 1, false, false>(a, row_bytes, static_cast<unsigned>(M) - 1u,
                                                                                         row_bytes, b * 16, m0 + r * 8);
                const es::simd<bf, 128> hi = es::convert<bf>(v);
                v -= es::convert<float>(hi);
                const es::simd<bf, 128> mid = es::convert<bf>(v);
                v -= es::convert<float>(mid);
                const es::simd<bf, 128> lo = es::convert<bf>(v);
#pragma unroll
                for (int c = 0; c < CB; ++c) {
                    const es::simd<bf, 256> tile = wt.template select<256, 1>(c * 256);
                    es::simd<float, 128> s = acc.template select<128, 1>((r * CB + c) * 128);
                    s = xmx::dpas<8, 8, float>(s, tile, lo);
                    s = xmx::dpas<8, 8, float>(s, tile, mid);
                    s = xmx::dpas<8, 8, float>(s, tile, hi);
                    acc.template select<128, 1>((r * CB + c) * 128) = s;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < CB; ++c) {
            const int n = n0 + c * 16;
            if (n >= N) break;
            es::simd<float, 16> offset = 0.0f;
            if (bias) offset = es::convert<float>(es::simd<bf, 16>(es::block_load<bf, 16>(bias + n)));
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (m0 + r >= M) break;
                const size_t at = static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n);
                es::simd<float, 16> v = acc.template select<16, 1>((r / 8 * CB + c) * 128 + r % 8 * 16);
                v += offset;
                if (add) v += es::block_load<float, 16>(add + at);
                es::block_store<float, 16>(out + at, v);
            }
        }
    }
};

inline void launch_fp32_gemm(sycl::queue& q, const float* a, const uint16_t* w, const uint16_t* bias, const float* add, float* out, int M, int N, int K) {
    using Kernel = XmxFp32GemmKernel;
    // 64-byte rows: 2D loads need them, and the block stores 16 bytes.
    const uintptr_t bases = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(bias) |
                            reinterpret_cast<uintptr_t>(add) | reinterpret_cast<uintptr_t>(out);
    if (!a || !w || !out || bases % 64 != 0 || M <= 0 || M > (1 << 24) || N <= 0 || N % 16 != 0 || K <= 0 || K % 16 != 0 || K > (1 << 22))
        throw std::invalid_argument("LTX 2.5 audio: bad GEMM arguments");
    const vid::GemmGrid grid = vid::gemm_grid(round_up(static_cast<size_t>(M), Kernel::kRows) / Kernel::kRows,
                                              round_up(static_cast<size_t>(N), Kernel::kCols) / Kernel::kCols);
    q.parallel_for(sycl::nd_range<2>({grid.global[0], grid.global[1]}, {grid.local[0], grid.local[1]}),
                   Kernel{{}, a, reinterpret_cast<const bf*>(w), reinterpret_cast<const bf*>(bias), add, out, M, N, K, grid.col_outer ? 1 : 0});
}

// Sums the pieces [length][taps][stride] of a transposed convolution: output n is the sum of piece (i, n + pad - i * step).
struct OverlapAddKernel : vid::gpu::SpmdKernel {
    const float* pieces;
    const uint16_t* bias;
    float* out;
    int length, taps, step, pad;
    size_t stride;

    void operator()(sycl::nd_item<2> it) const {
        const int n = static_cast<int>(it.get_global_id(0));
        const size_t c = it.get_global_id(1);
        if (n >= length * step) return;
        const int last = sycl::min((n + pad) / step, length - 1);
        float s = 0.0f;
        for (int i = last; i >= 0; --i) {
            const int tap = n + pad - i * step;
            if (tap >= taps) break;
            s += pieces[(static_cast<size_t>(i) * static_cast<size_t>(taps) + static_cast<size_t>(tap)) * stride + c];
        }
        out[static_cast<size_t>(n) * stride + c] = s + (bias ? bf16_to_f32(bias[c]) : 0.0f);
    }
};

// The anti-aliased activation. A work-item computes 8 consecutive outputs of one channel.
struct SnakeKernel : vid::gpu::SpmdKernel {
    static constexpr int kOut = kLtx25SnakeTile;
    const float* x;
    float* y;
    const float* rate;
    const float* gain;
    const float* up;
    const float* down;
    int length;
    size_t stride;

    void operator()(sycl::nd_item<2> it) const {
        const int m0 = static_cast<int>(it.get_global_id(0)) * kOut;
        const size_t c = it.get_global_id(1);
        if (m0 < length) ltx25_snake_tile<DeviceMath>(x + c, y + c, up, down, rate[c], gain[c], m0, length, stride);
    }
};

// One work-group per row: x / sqrt(mean(x^2) + eps), then SiLU. y may equal x.
struct PixelNormSiluKernel : vid::gpu::SpmdKernel {
    const float* x;
    float* y;
    int channels, stride;
    float eps;

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_group(0) * static_cast<size_t>(stride);
        const int lane = static_cast<int>(it.get_local_linear_id());
        float s = 0.0f;
        for (int c = lane; c < stride; c += kWg) s = sycl::fma(x[base + static_cast<size_t>(c)], x[base + static_cast<size_t>(c)], s);
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float norm = sycl::sqrt(s / static_cast<float>(channels) + eps);
        for (int c = lane; c < stride; c += kWg) {
            const float v = x[base + static_cast<size_t>(c)] / norm;
            y[base + static_cast<size_t>(c)] = v / (1.0f + sycl::exp(-v));
        }
    }
};

struct AccumulateKernel : vid::gpu::SpmdKernel {
    float* sum;
    const float* add;
    size_t total;
    float divisor;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < total) sum[i] = (sum[i] + add[i]) / divisor;
    }
};

// [frames * bins][16] with the channels in columns 0 and 1, to [frames][2 * bins].
struct JoinMelKernel : vid::gpu::SpmdKernel {
    const float* mel;
    float* out;
    uint32_t total, bins;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id());
        if (i >= total) return;
        const uint32_t t = i / (2 * bins), k = i % (2 * bins);
        out[i] = mel[(static_cast<size_t>(t) * bins + k % bins) * 16 + k / bins];
    }
};

inline float clamp1(float v) { return v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v; }      // keeps NaN, as torch.clamp does

struct LowWaveKernel : vid::gpu::SpmdKernel {
    const float* post;
    float* low;
    uint32_t live, padded;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id());
        if (i >= 2 * padded) return;
        const uint32_t c = i / padded, n = i % padded;
        low[i] = n < live ? clamp1(post[static_cast<size_t>(n) * 16 + c]) : 0.0f;
    }
};

// One work-group per (frame, channel): the magnitudes go to SLM, then every lane sums some mel bins.
struct LogMelKernel : vid::gpu::SpmdKernel {
    const float* low;
    const float* stft;
    const float* mel;
    float* out;
    int padded, fft, hop, freqs, mels;
    sycl::local_accessor<float, 1> magnitude;

    void operator()(sycl::nd_item<2> it) const {
        const int frame = static_cast<int>(it.get_group(0)), channel = static_cast<int>(it.get_group(1));
        const int lane = static_cast<int>(it.get_local_linear_id()), start = frame * hop - (fft - hop);
        const float* wave = low + static_cast<size_t>(channel) * static_cast<size_t>(padded);
        for (int f = lane; f < freqs; f += kWg) {
            const float* real = stft + static_cast<size_t>(f) * static_cast<size_t>(fft);
            const float* imag = real + static_cast<size_t>(freqs) * static_cast<size_t>(fft);
            float re = 0.0f, im = 0.0f;
            for (int i = sycl::max(0, -start); i < fft; ++i) {
                const float v = wave[start + i];
                re = sycl::fma(real[i], v, re);
                im = sycl::fma(imag[i], v, im);
            }
            magnitude[static_cast<size_t>(f)] = sycl::sqrt(re * re + im * im);
        }
        it.barrier(sycl::access::fence_space::global_and_local);
        for (int m = lane; m < mels; m += kWg) {
            const float* row = mel + static_cast<size_t>(m) * static_cast<size_t>(freqs);
            float s = 0.0f;
            for (int f = 0; f < freqs; ++f) s = sycl::fma(row[f], magnitude[static_cast<size_t>(f)], s);
            out[(static_cast<size_t>(frame) * 2 + static_cast<size_t>(channel)) * static_cast<size_t>(mels) + static_cast<size_t>(m)] =
                sycl::log(s < 1e-5f ? 1e-5f : s);
        }
    }
};

struct HighWaveKernel : vid::gpu::SpmdKernel {
    const float* residual;
    const float* low;
    const float* filter;
    float* high;
    int samples, padded, ratio;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id()), live = static_cast<uint32_t>(samples);
        if (i >= 2 * live) return;
        const uint32_t c = i / live;
        const int n = static_cast<int>(i % live), crop = 2 * kLtx25RolloffWidth * ratio;
        const float* wave = low + static_cast<size_t>(c) * static_cast<size_t>(padded);
        const int first = (n + crop) % ratio, from = (n + crop) / ratio - kLtx25RolloffWidth;
        float s = 0.0f;
        for (int j = 0; first + j * ratio <= crop; ++j) s = sycl::fma(filter[first + j * ratio], wave[sycl::clamp(from - j, 0, padded - 1)], s);
        high[i] = clamp1(residual[static_cast<size_t>(n) * 16 + c] + static_cast<float>(ratio) * s);
    }
};

} // namespace conv_gpu

struct Ltx25AudioVaeOptions {
    size_t upload_chunk = kLtx25UploadChunk;            // heap staging per copy, at most 16 MiB
    size_t patch_bytes = size_t{128} << 20;             // of the convolution patches; larger layers run in several launches
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
};

// Where forward() writes. Empty spans are skipped; the others must have exactly the size of an Ltx25AudioResult.
struct Ltx25AudioOutputs {
    std::span<float> waveform_48k;          // [2][high_samples]
    std::span<float> waveform_16k = {};     // [2][low_samples]
    std::span<float> mel = {};              // [2][mel_frames][mel_bins]
};

// Wall times of one forward().
struct Ltx25AudioTimings {
    double decoder_ms = 0.0, vocoder_ms = 0.0, bwe_ms = 0.0;
    double total_ms = 0.0;                  // including the copies to and from the host
};

// The audio decoder on one card. The constructor allocates everything for up to `max_latent_frames`; forward() allocates
// nothing. The queue must be in-order. Not thread-safe.
class Ltx25AudioVaeRunner {
public:
    Ltx25AudioVaeRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, int max_latent_frames, const Ltx25AudioVaeConfig& config = {},
                        const Ltx25AudioVaeOptions& options = {})
        : q_(queue), net_(config), max_latents_(max_latent_frames) {
        // Everything that can be refused is checked before the first allocation.
        if (!q_.is_in_order()) throw std::invalid_argument("Ltx25AudioVaeRunner: the queue must be in-order");
        conv_gpu::check_upload_chunk(options.upload_chunk);
        const Ltx25AudioShape s(config, max_latent_frames);
        const size_t min_lat_row = static_cast<size_t>(config.latent_bins()) * static_cast<size_t>(ltx25_audio_stride(config.z_channels));
        const size_t min_mel_row = static_cast<size_t>(2 * config.mel_bins);
        if (options.upload_chunk < 4 * std::max(min_lat_row, min_mel_row))
            throw std::invalid_argument("Ltx25AudioVaeRunner: upload_chunk is smaller than one latent/mel frame");
        report_ = check_ltx25_audio_vae_schema(file, config);

        const Ltx25AudioVaeMemory memory = plan_ltx25_audio_vae_memory(config, max_latent_frames, options.patch_bytes);
        work_ = memory.graph.work;
        patch_elems_ = memory.patch_elems;
        device_bytes_ = memory.device_bytes;
        require_free_vram(q_, device_bytes_, options.vram_reserve_bytes);

        // Bounded <= 16 MiB host staging; forward() transfers in chunks.
        const uint64_t mel = detail::to_u64(s.mel_frames) * detail::to_u64(2 * config.mel_bins);
        const uint64_t latent = detail::to_u64(s.latents) * detail::to_u64(min_lat_row);
        const uint64_t max_transfer = std::max({mel, latent, 2 * detail::to_u64(s.high), detail::to_u64(s.low)});
        const uint64_t host_floats = std::min<uint64_t>(max_transfer, options.upload_chunk / 4);
        host_ = conv_gpu::HostStaging<float>(q_, static_cast<size_t>(host_floats));

        post_free_.armed = true;
        weights_ = {q_, static_cast<size_t>(memory.weight_bytes)};
        floats_ = {q_, static_cast<size_t>(memory.floats)};
        Ltx25AudioBuffers planned;
        const uint64_t buffers = place_ltx25_audio_buffers(config, s, work_, nullptr, planned);
        const uint64_t patches = ltx25_align64(patch_elems_ * uint64_t{4}) / 4;
        patches_ = floats_.get() + buffers;
        pieces_ = patches_ + patches;

        conv_gpu::DeviceWriter writer(q_, weights_.get(), memory.weight_bytes, options.upload_chunk);
        detail::load_audio_vae(file, net_, Ltx25ConvLayout::Packed, writer);
    }

    Ltx25AudioVaeRunner(const Ltx25AudioVaeRunner&) = delete;
    Ltx25AudioVaeRunner& operator=(const Ltx25AudioVaeRunner&) = delete;

    const Ltx25AudioVaeConfig& config() const { return net_.cfg; }
    const Ltx25FileReport& report() const { return report_; }
    uint64_t device_bytes() const { return device_bytes_; }
    Ltx25AudioShape shape(int latent_frames) const { return {net_.cfg, latent_frames}; }

    // latents as in run_ltx25_audio_vae_cpu_ref(). Waits. With `timings` it also waits between the three stages.
    void forward(std::span<const float> latents, int latent_frames, const Ltx25AudioOutputs& out, Ltx25AudioTimings* timings = nullptr) {
        const Ltx25AudioShape s(net_.cfg, latent_frames);
        if (latent_frames > max_latents_) throw std::invalid_argument("Ltx25AudioVaeRunner: the clip exceeds the limit");
        const size_t bins = static_cast<size_t>(net_.cfg.mel_bins), mel_cells = static_cast<size_t>(s.mel_frames) * bins;
        const size_t low = static_cast<size_t>(s.low), padded = static_cast<size_t>(s.low_padded), high = static_cast<size_t>(s.high);
        const auto check = [](std::span<float> v, size_t want) {
            if (!v.empty() && v.size() != want) throw std::invalid_argument("Ltx25AudioVaeRunner: an output has the wrong size");
        };
        check(out.waveform_48k, 2 * high);
        check(out.waveform_16k, 2 * low);
        check(out.mel, 2 * mel_cells);
        Ltx25AudioBuffers buf;
        place_ltx25_audio_buffers(net_.cfg, s, work_, floats_.get(), buf);

        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto last = start;
        const auto lap = [&](double Ltx25AudioTimings::*slot) {
            if (!timings) return;
            q_.wait_and_throw();
            const auto now = Clock::now();
            timings->*slot = std::chrono::duration<double, std::milli>(now - last).count();
            last = now;
        };
        const QueueDrain drain(q_);
        const size_t lat_row = static_cast<size_t>(net_.cfg.latent_bins()) * static_cast<size_t>(ltx25_audio_stride(net_.cfg.z_channels));
        const int lat_chunk_frames = static_cast<int>(std::max<size_t>(1, host_.size() / lat_row));
        for (int f0 = 0; f0 < latent_frames; f0 += lat_chunk_frames) {
            const int nf = std::min(lat_chunk_frames, latent_frames - f0);
            ltx25_denormalize_audio_slice(net_, latents, latent_frames, f0, nf, host_.data());
            const size_t elems = static_cast<size_t>(nf) * lat_row;
            q_.memcpy(buf.latent + static_cast<size_t>(f0) * lat_row, host_.data(), elems * 4);
            q_.wait_and_throw();
        }
        Ops ops{*this};
        run_ltx25_audio_decoder(ops, net_, s, buf);
        lap(&Ltx25AudioTimings::decoder_ms);
        run_ltx25_vocoder_16k(ops, net_, s, buf);
        lap(&Ltx25AudioTimings::vocoder_ms);
        run_ltx25_bwe(ops, net_, s, buf);
        q_.wait_and_throw();
        lap(&Ltx25AudioTimings::bwe_ms);

        const auto fetch_into = [&](const float* from, float* dst, size_t n) {
            for (size_t off = 0; off < n; off += host_.size()) {
                const size_t k = std::min(host_.size(), n - off);
                q_.memcpy(host_.data(), from + off, k * 4);
                q_.wait_and_throw();
                std::memcpy(dst + off, host_.data(), k * 4);
            }
        };
        if (!out.waveform_48k.empty()) {
            fetch_into(buf.high, out.waveform_48k.data(), 2 * high);
        }
        if (!out.waveform_16k.empty()) {
            for (size_t c = 0; c < 2; ++c)
                fetch_into(buf.low + c * padded, out.waveform_16k.data() + c * low, low);
        }
        if (!out.mel.empty()) {
            const size_t mel_row = 2 * bins;
            const size_t mel_chunk_frames = std::max<size_t>(1, host_.size() / mel_row);
            for (size_t t0 = 0; t0 < static_cast<size_t>(s.mel_frames); t0 += mel_chunk_frames) {
                const size_t nt = std::min(mel_chunk_frames, static_cast<size_t>(s.mel_frames) - t0);
                const size_t elems = nt * mel_row;
                q_.memcpy(host_.data(), buf.vocoder_in + t0 * mel_row, elems * 4);
                q_.wait_and_throw();
                for (size_t dt = 0; dt < nt; ++dt) {
                    const size_t t = t0 + dt;
                    for (size_t k = 0; k < mel_row; ++k)
                        out.mel[k / bins * mel_cells + t * bins + k % bins] = host_[dt * mel_row + k];
                }
            }
        }
        if (timings) timings->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

private:
    struct Ops {
        Ltx25AudioVaeRunner& r;

        // Submits a one-dimensional kernel over at least n work-items.
        template <class Kernel>
        void over(size_t n, const Kernel& kernel) {
            r.q_.parallel_for(sycl::nd_range<1>(conv_gpu::round_up(n, conv_gpu::kWg), conv_gpu::kWg), kernel);
        }

        void conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const float* x, float* y, const float* add) {
            const int N = c.gemm_n(), K = c.gemm_k();
            if (Ltx25AudioPlanOps::direct(c, m)) {
                conv_gpu::launch_fp32_gemm(r.q_, x, c.w, c.b, add, y, static_cast<int>(m.rows()), N, K);
                return;
            }
            const size_t step = r.patch_elems_ / static_cast<size_t>(K) / 16 * 16;
            for (size_t first = 0; first < m.rows(); first += step) {
                const size_t count = std::min(step, m.rows() - first), at = first * static_cast<size_t>(N);
                conv_gpu::launch_patches<float>(r.q_, x, r.patches_, m, first, count, c.taps(), c.in_stride);
                conv_gpu::launch_fp32_gemm(r.q_, r.patches_, c.w, c.b, add ? add + at : nullptr, y + at, static_cast<int>(count), N, K);
            }
        }
        void conv_transpose(const Ltx25Conv& c, const float* x, int length, float* y) {
            conv_gpu::launch_fp32_gemm(r.q_, x, c.w, nullptr, nullptr, r.pieces_, length, c.gemm_n(), c.gemm_k());
            const size_t rows = static_cast<size_t>(length) * static_cast<size_t>(c.transpose_stride), stride = static_cast<size_t>(c.out_stride);
            r.q_.parallel_for(sycl::nd_range<2>({conv_gpu::round_up(rows, 4), stride}, {4, 16}),
                              conv_gpu::OverlapAddKernel{{}, r.pieces_, c.b, y, length, c.taps(), c.transpose_stride, c.lead[2], stride});
        }
        void activation(const Ltx25AmpActivation& a, const float* x, int length, float* y) {
            using Kernel = conv_gpu::SnakeKernel;
            const size_t tiles = conv_gpu::round_up(static_cast<size_t>(length), Kernel::kOut) / Kernel::kOut;
            const size_t stride = static_cast<size_t>(ltx25_audio_stride(a.channels));
            r.q_.parallel_for(sycl::nd_range<2>({conv_gpu::round_up(tiles, 4), stride}, {4, 16}),
                              Kernel{{}, x, y, a.rate, a.gain, a.up, a.down, length, stride});
        }
        void pixel_norm_silu(const float* x, float* y, size_t rows, int channels, float eps) {
            over(rows * conv_gpu::kWg, conv_gpu::PixelNormSiluKernel{{}, x, y, channels, ltx25_audio_stride(channels), eps});
        }
        void accumulate(float* sum, const float* add, size_t n, float divisor) { over(n, conv_gpu::AccumulateKernel{{}, sum, add, n, divisor}); }
        void join_stereo_mel(const float* mel, float* out, int frames, int bins) {
            const uint32_t total = static_cast<uint32_t>(frames) * 2u * static_cast<uint32_t>(bins);
            over(total, conv_gpu::JoinMelKernel{{}, mel, out, total, static_cast<uint32_t>(bins)});
        }
        void low_wave(const float* post, float* low, const Ltx25AudioShape& s) {
            over(2 * static_cast<size_t>(s.low_padded), conv_gpu::LowWaveKernel{{}, post, low, static_cast<uint32_t>(s.low), static_cast<uint32_t>(s.low_padded)});
        }
        void log_mel(const Ltx25AudioNet& net, const float* low, float* out, const Ltx25AudioShape& s) {
            const Ltx25AudioVaeConfig& g = net.cfg;
            r.q_.submit([&](sycl::handler& h) {
                const sycl::local_accessor<float, 1> magnitude(sycl::range<1>(static_cast<size_t>(g.freqs())), h);
                h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(s.bwe_frames), 2 * size_t{conv_gpu::kWg}}, {1, conv_gpu::kWg}),
                               conv_gpu::LogMelKernel{{}, low, net.stft_basis, net.mel_basis, out, s.low_padded, g.n_fft, g.hop, g.freqs(), g.mel_bins, magnitude});
            });
        }
        void high_wave(const Ltx25AudioNet& net, const float* residual, const float* low, float* high, const Ltx25AudioShape& s) {
            over(2 * static_cast<size_t>(s.high),
                 conv_gpu::HighWaveKernel{{}, residual, low, net.resample, high, s.high, s.low_padded, net.cfg.ratio()});
        }
    };

    sycl::queue q_;
    Ltx25AudioNet net_;
    Ltx25FileReport report_;
    int max_latents_;
    uint64_t device_bytes_ = 0, work_ = 0;
    size_t patch_elems_ = 0;
    float *patches_ = nullptr, *pieces_ = nullptr;
    conv_gpu::HostStaging<float> host_;         // bounded <=16 MiB staging quarantined on drain failure
    PostFreeDrain post_free_;                   // before the allocations: runs after they are freed
    DevAlloc<std::byte> weights_;
    DevAlloc<float> floats_;                    // the buffers of the graph, then the patches and the pieces
    QueueDrain drain_{q_};                      // last member: destroyed first
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
