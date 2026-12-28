// tests/test_ltx25_upscaler_audio_cpu.cpp — host-only gates for ltx25_upscaler.hpp and ltx25_audio_vae.hpp.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//       arcane/tests/test_ltx25_upscaler_audio_cpu.cpp -o test_ltx25_upscaler_audio_cpu
//
// Without arguments it needs no other file. Optional:
//   --schema FILE          also checks a header: a checkpoint, or a JSON dump {"metadata": {...}, "tensors": [...]}
//   --write-synthetic DIR  writes the small synthetic checkpoints, their inputs and this code's outputs (raw FP32), so that
//                          ComfyUI's own modules can be run on them
//   --compare A B          relative L2 distance of two raw FP32 files
//
// The CPU references are checked against `lit`, a second implementation in FP64 that transcribes the PyTorch modules one
// operation at a time on channels-first arrays. It shares no code with the headers. The GPU kernels are not compiled here,
// but the packing, tap and polynomial rules they use are.
#include "ltx25_audio_vae.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace b70::ltx25;

static int g_failures = 0, g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                       \
    } while (0)

// The expression must throw E (or a type derived from it) with `text` in its message.
#define CHECK_THROWS(E, text, ...)                                                                          \
    do {                                                                                                    \
        ++g_checks;                                                                                         \
        bool right_type = false;                                                                            \
        std::string got = "no exception";                                                                   \
        try {                                                                                               \
            (void)(__VA_ARGS__);                                                                            \
        } catch (const E& e) {                                                                              \
            right_type = true;                                                                              \
            got = e.what();                                                                                 \
        } catch (const std::exception& e) {                                                                 \
            got = e.what();                                                                                 \
        }                                                                                                   \
        if (!right_type || got.find(text) == std::string::npos) {                                           \
            ++g_failures;                                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: wanted %s \"%s\", got%s: %s\n", __FILE__, __LINE__, #E, text, \
                         right_type ? "" : " another type", got.c_str());                                   \
        }                                                                                                   \
    } while (0)

template <class A, class B>
static double rel_l2(const std::vector<A>& got, const std::vector<B>& want) {
    if (got.size() != want.size() || got.empty()) return INFINITY;
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]), w = static_cast<double>(want[i]);
        if (!std::isfinite(g) || !std::isfinite(w)) return INFINITY;
        err += (g - w) * (g - w);
        ref += w * w;
    }
    return std::sqrt(err / std::max(ref, 1e-300));
}
template <class A, class B>
static bool near(const std::vector<A>& got, const std::vector<B>& want, double limit) {
    const double r = rel_l2(got, want);
    if (r <= limit) return true;
    std::fprintf(stderr, "  relL2 %.3g (limit %.3g), sizes %zu and %zu\n", r, limit, got.size(), want.size());
    return false;
}

struct Rng {
    uint64_t state;
    double uniform() {      // [-1, 1)
        uint64_t z = state += 0x9E3779B97F4A7C15u;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1p-52 - 1.0;
    }
    std::vector<float> floats(size_t n, double scale) {
        std::vector<float> v(n);
        for (float& e : v) e = static_cast<float>(scale * uniform());
        return v;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoints under construction
// ---------------------------------------------------------------------------------------------------------------------
struct TempFile {
    std::string path;
    // Sparse up to `size` bytes when that is larger than the content.
    explicit TempFile(const std::string& content, uint64_t size = 0) {
        std::string name = (std::filesystem::temp_directory_path() / "ltx25_upaudio_XXXXXX").string();
        const int raw_fd = ::mkstemp(name.data());
        if (raw_fd < 0) throw std::runtime_error("mkstemp failed");
        struct Guard {
            int fd;
            std::string p;
            bool keep = false;
            ~Guard() {
                if (fd >= 0) ::close(fd);
                if (!keep) ::unlink(p.c_str());
            }
        } g{raw_fd, name, false};
        size_t off = 0;
        while (off < content.size()) {
            const ssize_t n = ::write(g.fd, content.data() + off, content.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("cannot write " + g.p);
            off += static_cast<size_t>(n);
        }
        if (size > content.size() && ::ftruncate(g.fd, static_cast<off_t>(size)) != 0)
            throw std::runtime_error("cannot resize " + g.p);
        const int crc = ::close(g.fd);
        g.fd = -1;
        if (crc != 0) throw std::runtime_error("cannot close " + g.p);
        g.keep = true;
        path = std::move(g.p);
    }
    ~TempFile() { ::unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

// Tensors may have no data: the file is then sparse.
struct Writer {
    std::string entries, data;
    uint64_t size = 0;
    void metadata(const std::string& value) {
        std::string escaped;
        static constexpr char kHex[] = "0123456789abcdef";
        for (const unsigned char c : value) {
            switch (c) {
                case '"': escaped += "\\\""; break;
                case '\\': escaped += "\\\\"; break;
                case '\b': escaped += "\\b"; break;
                case '\f': escaped += "\\f"; break;
                case '\n': escaped += "\\n"; break;
                case '\r': escaped += "\\r"; break;
                case '\t': escaped += "\\t"; break;
                default:
                    if (c < 0x20) {
                        escaped += "\\u00";
                        escaped.push_back(kHex[c >> 4]);
                        escaped.push_back(kHex[c & 0xf]);
                    } else {
                        escaped.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        entries += "\"__metadata__\":{\"config\":\"" + escaped + "\"},";
    }
    void add(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) {
        std::string dims;
        uint64_t bytes = dtype == "F32" ? 4 : 2;
        for (const int64_t d : shape) {
            dims += (dims.empty() ? "" : ",") + std::to_string(d);
            bytes *= static_cast<uint64_t>(d);
        }
        entries += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + dims + "],\"data_offsets\":[" + std::to_string(size) + "," +
                   std::to_string(size + bytes) + "]},";
        size += bytes;
    }
    std::string bytes() const {
        const std::string header = "{" + entries.substr(0, entries.empty() ? 0 : entries.size() - 1) + "}";
        std::string out;
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(uint64_t{header.size()} >> (8 * i)));
        return out + header + data;
    }
    std::unique_ptr<TempFile> finish() const {
        const std::string b = bytes();
        return std::make_unique<TempFile>(b, b.size() - data.size() + size);
    }
};

struct Edits {
    std::string drop = {}, extra = {}, reshape = {}, retype = {}, zero = {};
};

// Lines are "name dimxdimx...", all BF16.
static std::unique_ptr<TempFile> sparse_checkpoint(std::vector<std::string> lines, const Edits& e = {}, const std::string& config = {}) {
    if (!e.extra.empty()) lines.push_back(e.extra + " 4");
    Writer w;
    if (!config.empty()) w.metadata(config);
    for (const std::string& line : lines) {
        const size_t space = line.find(' ');
        const std::string name = line.substr(0, space);
        if (name == e.drop) continue;
        std::vector<int64_t> shape;
        for (size_t at = space + 1; at < line.size();) {
            const size_t end = std::min(line.find('x', at), line.size());
            shape.push_back(std::stoll(line.substr(at, end - at)));
            at = end + 1;
        }
        if (name == e.reshape) std::swap(shape[0], shape[1]);
        if (name == e.zero) shape[0] = 0;
        w.add(name, name == e.retype ? "F32" : "BF16", shape);
    }
    return w.finish();
}

// ---------------------------------------------------------------------------------------------------------------------
// The published headers, written down from the files and not derived from the headers under test
// ---------------------------------------------------------------------------------------------------------------------
static const std::string kUpscalerConfig =
    R"({"_class_name": "LatentUpsampler", "in_channels": 128, "mid_channels": 1024, "num_blocks_per_stage": 4, "dims": 3, )"
    R"("spatial_upsample": true, "temporal_upsample": false, "spatial_scale": 2.0, "rational_resampler": false})";

static std::vector<std::string> published_upscaler() {
    std::vector<std::string> l = {
        "final_conv.bias 128",    "final_conv.weight 128x1024x3x3x3", "initial_conv.bias 1024", "initial_conv.weight 1024x128x3x3x3",
        "initial_norm.bias 1024", "initial_norm.weight 1024",         "upsampler.0.bias 4096",  "upsampler.0.weight 4096x1024x3x3",
    };
    for (const std::string stage : {"post_upsample_res_blocks.", "res_blocks."})
        for (const std::string block : {"0.", "1.", "2.", "3."})
            for (const std::string half : {"1", "2"}) {
                l.push_back(stage + block + "conv" + half + ".bias 1024");
                l.push_back(stage + block + "conv" + half + ".weight 1024x1024x3x3x3");
                l.push_back(stage + block + "norm" + half + ".bias 1024");
                l.push_back(stage + block + "norm" + half + ".weight 1024");
            }
    return l;
}

static const std::string kAudioConfig =
    R"({"audio_vae": {"model": {"params": {"ddconfig": {"double_z": true, "mel_bins": 64, "z_channels": 8, "resolution": 256, )"
    R"("downsample_time": false, "in_channels": 2, "out_ch": 2, "ch": 128, "ch_mult": [1, 2, 4], "num_res_blocks": 2, )"
    R"("attn_resolutions": [], "dropout": 0.0, "mid_block_add_attention": false, "norm_type": "pixel", "causality_axis": "height"}, )"
    R"("sampling_rate": 16000}}, "preprocessing": {"audio": {"sampling_rate": 16000, "max_wav_value": 32768.0, "duration": 5.12, )"
    R"("stereo": true, "causal_padding": 3}, "stft": {"filter_length": 1024, "hop_length": 160, "win_length": 1024, "causal": true}, )"
    R"("mel": {"n_mel_channels": 64, "mel_fmin": 0, "mel_fmax": 8000}}}, "vocoder": {"vocoder": {"upsample_initial_channel": 1536, )"
    R"("resblock": "AMP1", "upsample_rates": [5, 2, 2, 2, 2, 2], "resblock_kernel_sizes": [3, 7, 11], )"
    R"("upsample_kernel_sizes": [11, 4, 4, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "stereo": true, )"
    R"("use_tanh_at_final": false, "activation": "snakebeta", "use_bias_at_final": false}, "bwe": {"upsample_initial_channel": 512, )"
    R"("resblock": "AMP1", "upsample_rates": [6, 5, 2, 2, 2], "resblock_kernel_sizes": [3, 7, 11], )"
    R"("upsample_kernel_sizes": [12, 11, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "stereo": true, )"
    R"("use_tanh_at_final": false, "activation": "snakebeta", "use_bias_at_final": false, "apply_final_activation": false, )"
    R"("input_sampling_rate": 16000, "output_sampling_rate": 48000, "hop_length": 80, "n_fft": 512, "win_size": 512, "num_mels": 64}}})";

static std::vector<std::string> published_audio() {
    std::vector<std::string> l;
    const auto conv = [&](const std::string& name, const std::string& weight) {
        l.push_back(name + ".weight " + weight);
        l.push_back(name + ".bias " + weight.substr(0, weight.find('x')));
    };
    const std::string d = "audio_vae.decoder.";
    for (const std::string line : {
             "conv_in 512x8x3x3", "conv_out 2x128x3x3", "mid.block_1.conv1 512x512x3x3", "mid.block_1.conv2 512x512x3x3",
             "mid.block_2.conv1 512x512x3x3", "mid.block_2.conv2 512x512x3x3", "up.0.block.0.conv1 128x256x3x3",
             "up.0.block.0.conv2 128x128x3x3", "up.0.block.0.nin_shortcut 128x256x1x1", "up.0.block.1.conv1 128x128x3x3",
             "up.0.block.1.conv2 128x128x3x3", "up.0.block.2.conv1 128x128x3x3", "up.0.block.2.conv2 128x128x3x3",
             "up.1.block.0.conv1 256x512x3x3", "up.1.block.0.conv2 256x256x3x3", "up.1.block.0.nin_shortcut 256x512x1x1",
             "up.1.block.1.conv1 256x256x3x3", "up.1.block.1.conv2 256x256x3x3", "up.1.block.2.conv1 256x256x3x3",
             "up.1.block.2.conv2 256x256x3x3", "up.1.upsample.conv 256x256x3x3", "up.2.block.0.conv1 512x512x3x3",
             "up.2.block.0.conv2 512x512x3x3", "up.2.block.1.conv1 512x512x3x3", "up.2.block.1.conv2 512x512x3x3",
             "up.2.block.2.conv1 512x512x3x3", "up.2.block.2.conv2 512x512x3x3", "up.2.upsample.conv 512x512x3x3"}) {
        const size_t space = line.find(' ');
        conv(d + line.substr(0, space) + ".conv", line.substr(space + 1));
    }
    const auto act = [&](const std::string& name, const std::string& width) {
        l.push_back(name + ".act.alpha " + width);
        l.push_back(name + ".act.beta " + width);
        l.push_back(name + ".upsample.filter 1x1x12");
        l.push_back(name + ".downsample.lowpass.filter 1x1x12");
    };
    const auto vocoder = [&](const std::string& p, const std::vector<std::string>& ups, const std::vector<std::string>& widths) {
        for (size_t s = 0; s < ups.size(); ++s) {
            l.push_back(p + "ups." + std::to_string(s) + ".weight " + ups[s]);      // [in][out][k]
            l.push_back(p + "ups." + std::to_string(s) + ".bias " + widths[s]);
            for (size_t k = 0; k < 3; ++k) {
                const std::string b = p + "resblocks." + std::to_string(3 * s + k) + ".", size = std::array{"3", "7", "11"}[k];
                for (const std::string i : {"0", "1", "2"})
                    for (const std::string half : {"1.", "2."}) {
                        act(b + "acts" + half + i, widths[s]);
                        conv(b + "convs" + half + i, widths[s] + "x" + widths[s] + "x" + size);
                    }
            }
        }
        act(p + "act_post", widths.back());
        l.push_back(p + "conv_post.weight 2x" + widths.back() + "x7");
    };
    conv("vocoder.vocoder.conv_pre", "1536x128x7");
    vocoder("vocoder.vocoder.", {"1536x768x11", "768x384x4", "384x192x4", "192x96x4", "96x48x4", "48x24x4"}, {"768", "384", "192", "96", "48", "24"});
    conv("vocoder.bwe_generator.conv_pre", "512x128x7");
    vocoder("vocoder.bwe_generator.", {"512x256x12", "256x128x11", "128x64x4", "64x32x4", "32x16x4"}, {"256", "128", "64", "32", "16"});
    for (const char* rest : {"audio_vae.per_channel_statistics.mean-of-means 128", "audio_vae.per_channel_statistics.std-of-means 128",
                             "vocoder.mel_stft.mel_basis 64x257", "vocoder.mel_stft.stft_fn.forward_basis 514x1x512",
                             "vocoder.mel_stft.stft_fn.inverse_basis 514x1x512"})
        l.push_back(rest);
    for (int i = 0; i < 44; ++i) l.push_back("audio_vae.encoder.any_" + std::to_string(i) + " 3x4");      // must be skipped
    return l;
}

static void test_upscaler_schema() {
    const Ltx25UpscalerConfig c;
    const auto temp = sparse_checkpoint(published_upscaler(), {}, kUpscalerConfig);
    const SingleSafetensorsFile f(temp->path);
    const Ltx25FileReport r = check_ltx25_upscaler_schema(f, c);
    CHECK(f.tensors().size() == 72 && r.tensors == 72 && r.ignored == 0);
    CHECK(r.bytes == Ltx25DitConfig{}.upscaler_bytes);
    const Ltx25UpscalerConfig read = ltx25_upscaler_config_from_metadata(f);
    CHECK(read.in_channels == 128 && read.mid_channels == 1024 && read.blocks_per_stage == 4);
    CHECK(ltx25_upscaler_weight_bytes(c, Ltx25ConvLayout::Packed) == r.bytes);

    const auto with = [&](const Edits& e) { return check_ltx25_upscaler_schema(SingleSafetensorsFile(sparse_checkpoint(published_upscaler(), e)->path), c).bytes; };
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  missing tensor upsampler.0.bias", with({.drop = "upsampler.0.bias"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor res_blocks.4.conv1.bias", with({.extra = "res_blocks.4.conv1.bias"}));
    CHECK_THROWS(std::runtime_error, "initial_conv.weight has shape [128, 1024, 3, 3, 3], expected [1024, 128, 3, 3, 3]", with({.reshape = "initial_conv.weight"}));
    CHECK_THROWS(std::runtime_error, "final_conv.bias has shape [0], expected [128]", with({.zero = "final_conv.bias"}));
    CHECK_THROWS(std::runtime_error, "initial_norm.weight has dtype F32, expected BF16", with({.retype = "initial_norm.weight"}));
    CHECK_THROWS(std::runtime_error, "not the expected LTX 2.5 audio VAE", check_ltx25_audio_vae_schema(f));

    const auto edited = [&](const std::string& from, const std::string& to) {
        std::string config = kUpscalerConfig;
        const size_t at = config.find(from);
        if (at == std::string::npos) throw std::logic_error("bad test edit");
        config.replace(at, from.size(), to);
        return ltx25_upscaler_config_from_metadata(SingleSafetensorsFile(sparse_checkpoint({"x 1"}, {}, config)->path));
    };
    CHECK(edited("1024", "64").mid_channels == 64);
    CHECK(edited("2.0", "2").in_channels == 128);
    CHECK_THROWS(std::runtime_error, "dims 3", edited("\"dims\": 3", "\"dims\": 2"));
    CHECK_THROWS(std::runtime_error, "temporal_upsample", edited("\"temporal_upsample\": false", "\"temporal_upsample\": true"));
    CHECK_THROWS(std::runtime_error, "spatial_scale", edited("2.0", "1.5"));
    CHECK_THROWS(std::runtime_error, "rational_resampler", edited("\"rational_resampler\": false", "\"rational_resampler\": true"));
    CHECK_THROWS(std::runtime_error, "mid_channels is out of range", edited("1024", "0"));
    CHECK_THROWS(std::runtime_error, "in_channels is missing", edited("\"in_channels\": 128, ", ""));
    CHECK_THROWS(std::invalid_argument, "multiple of the groups", edited("1024", "1000"));
    CHECK_THROWS(std::runtime_error, "no config metadata", ltx25_upscaler_config_from_metadata(SingleSafetensorsFile(sparse_checkpoint({"x 1"})->path)));
}

static void test_audio_schema() {
    const Ltx25AudioVaeConfig c;
    const auto temp = sparse_checkpoint(published_audio(), {}, kAudioConfig);
    const SingleSafetensorsFile f(temp->path);
    const Ltx25FileReport r = check_ltx25_audio_vae_schema(f, c);
    CHECK(f.tensors().size() == 1329 && r.tensors == 1285 && r.ignored == 44);
    const Ltx25AudioVaeConfig m = ltx25_audio_vae_config_from_metadata(f);
    CHECK(m.z_channels == c.z_channels && m.ch == c.ch && m.ch_mult == c.ch_mult && m.res_blocks == c.res_blocks && m.mel_bins == c.mel_bins);
    CHECK(m.vocoder.rates == c.vocoder.rates && m.vocoder.kernels == c.vocoder.kernels && m.vocoder.initial_channels == 1536);
    CHECK(m.bwe.rates == c.bwe.rates && m.bwe.kernels == c.bwe.kernels && m.bwe.initial_channels == 512);
    CHECK(m.amp_kernels == c.amp_kernels && m.n_fft == 512 && m.hop == 80 && m.low_rate == 16000 && m.high_rate == 48000);

    const auto with = [&](const Edits& e) { return check_ltx25_audio_vae_schema(SingleSafetensorsFile(sparse_checkpoint(published_audio(), e)->path), c).tensors; };
    CHECK(with({.drop = "audio_vae.encoder.any_7"}) == 1285);
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  missing tensor vocoder.vocoder.resblocks.17.acts2.2.act.beta", with({.drop = "vocoder.vocoder.resblocks.17.acts2.2.act.beta"}));
    CHECK_THROWS(std::runtime_error, "missing tensor vocoder.mel_stft.stft_fn.inverse_basis", with({.drop = "vocoder.mel_stft.stft_fn.inverse_basis"}));
    CHECK_THROWS(std::runtime_error, "missing tensor audio_vae.per_channel_statistics.std-of-means", with({.drop = "audio_vae.per_channel_statistics.std-of-means"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor vocoder.vocoder.conv_post.bias", with({.extra = "vocoder.vocoder.conv_post.bias"}));
    CHECK_THROWS(std::runtime_error, "unexpected tensor audio_vae.encoders.x", with({.extra = "audio_vae.encoders.x"}));
    CHECK_THROWS(std::runtime_error, "vocoder.vocoder.ups.0.weight has shape [768, 1536, 11], expected [1536, 768, 11]", with({.reshape = "vocoder.vocoder.ups.0.weight"}));
    CHECK_THROWS(std::runtime_error, "vocoder.mel_stft.mel_basis has shape [0, 257], expected [64, 257]", with({.zero = "vocoder.mel_stft.mel_basis"}));
    CHECK_THROWS(std::runtime_error, "conv_in.conv.weight has dtype F32, expected BF16", with({.retype = "audio_vae.decoder.conv_in.conv.weight"}));

    const auto edited = [&](const std::string& from, const std::string& to) {
        std::string config = kAudioConfig;
        const size_t at = config.find(from);
        if (at == std::string::npos) throw std::logic_error("bad test edit");
        config.replace(at, from.size(), to);
        return ltx25_audio_vae_config_from_metadata(SingleSafetensorsFile(sparse_checkpoint({"x 1"}, {}, config)->path));
    };
    CHECK_THROWS(std::runtime_error, "norm_type", edited("\"pixel\"", "\"group\""));
    CHECK_THROWS(std::runtime_error, "causality_axis", edited("\"height\"", "\"width\""));
    CHECK_THROWS(std::runtime_error, "attention is not supported", edited("\"attn_resolutions\": []", "\"attn_resolutions\": [64]"));
    CHECK_THROWS(std::runtime_error, "resblock", edited("AMP1", "1"));
    CHECK_THROWS(std::runtime_error, "activation", edited("snakebeta", "snake"));
    CHECK_THROWS(std::runtime_error, "use_tanh_at_final", edited("\"use_tanh_at_final\": false", "\"use_tanh_at_final\": true"));
    CHECK_THROWS(std::runtime_error, "dilations", edited("[1, 3, 5]]", "[1, 3, 7]]"));
    CHECK_THROWS(std::runtime_error, "num_mels", edited("\"num_mels\": 64", "\"num_mels\": 80"));
    CHECK_THROWS(std::invalid_argument, "one hop", edited("\"hop_length\": 80", "\"hop_length\": 40"));
    CHECK_THROWS(std::runtime_error, "win_size", edited("\"win_size\": 512", "\"win_size\": 256"));
    CHECK_THROWS(std::runtime_error, "sampling_rate must equal", edited("\"sampling_rate\": 16000", "\"sampling_rate\": 24000"));
    CHECK_THROWS(std::runtime_error, "vocoder upsample factor", edited("\"hop_length\": 160", "\"hop_length\": 80"));
    CHECK_THROWS(std::runtime_error, "separate encoder", edited("\"ddconfig\"", "\"decoder\": {}, \"ddconfig\""));
}

static void test_container_refusals() {
    const auto open = [](const std::string& header, size_t data) {
        std::string s;
        for (int i = 0; i < 8; ++i) s.push_back(static_cast<char>(uint64_t{header.size()} >> (8 * i)));
        const TempFile t(s + header + std::string(data, '\0'));
        return check_ltx25_upscaler_schema(SingleSafetensorsFile(t.path)).tensors;
    };
    CHECK_THROWS(std::runtime_error, "overlaps or leaves a hole",
                 open(R"({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[4,12]}})", 12));
    CHECK_THROWS(std::runtime_error, "overlaps or leaves a hole",
                 open(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})", 12));
    CHECK_THROWS(std::runtime_error, "outside the data section", open(R"({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}})", 4));
    CHECK_THROWS(std::runtime_error, "74 problem(s)", open(R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}})", 4));
    CHECK_THROWS(std::runtime_error, "cannot open", SingleSafetensorsFile("no_such_file.safetensors"));
}

// ---------------------------------------------------------------------------------------------------------------------
// lit: the PyTorch modules, literally
// ---------------------------------------------------------------------------------------------------------------------
namespace lit {

using Weights = std::unordered_map<std::string, std::vector<float>>;

struct Volume {         // [c][d][h][w]
    int c = 0, d = 1, h = 1, w = 1;
    std::vector<double> v;
    Volume(int c_, int d_, int h_, int w_) : c(c_), d(d_), h(h_), w(w_), v(static_cast<size_t>(c_ * d_ * h_ * w_)) {}
    double& at(int i, int j, int k, int l) { return v[static_cast<size_t>(((i * d + j) * h + k) * w + l)]; }
    double at(int i, int j, int k, int l) const { return v[static_cast<size_t>(((i * d + j) * h + k) * w + l)]; }
};

// Every PyTorch BF16 op writes its result as BF16.
static bool g_bf16 = false;
static double written(double x) { return g_bf16 ? round_bf16(static_cast<float>(x)) : x; }

// F.pad(x, ...) with zeros: {before, after} for d, h, w.
static Volume pad(const Volume& x, std::array<int, 6> p) {
    Volume y(x.c, x.d + p[0] + p[1], x.h + p[2] + p[3], x.w + p[4] + p[5]);
    for (int c = 0; c < x.c; ++c)
        for (int d = 0; d < x.d; ++d)
            for (int h = 0; h < x.h; ++h)
                for (int w = 0; w < x.w; ++w) y.at(c, d + p[0], h + p[2], w + p[4]) = x.at(c, d, h, w);
    return y;
}

// Convolution without padding; weight [out][in][kd][kh][kw].
static Volume conv(const Volume& x, const std::vector<float>& weight, const std::vector<float>* bias, int out, std::array<int, 3> k, int dilation_w = 1) {
    Volume y(out, x.d - k[0] + 1, x.h - k[1] + 1, x.w - (k[2] - 1) * dilation_w);
    if (weight.size() != static_cast<size_t>(out * x.c * k[0] * k[1] * k[2])) throw std::logic_error("lit::conv: weight size");
    for (int o = 0; o < out; ++o)
        for (int d = 0; d < y.d; ++d)
            for (int h = 0; h < y.h; ++h)
                for (int w = 0; w < y.w; ++w) {
                    double s = bias ? (*bias)[static_cast<size_t>(o)] : 0.0;
                    const float* p = weight.data() + o * x.c * k[0] * k[1] * k[2];
                    for (int c = 0; c < x.c; ++c)
                        for (int i = 0; i < k[0]; ++i)
                            for (int j = 0; j < k[1]; ++j)
                                for (int l = 0; l < k[2]; ++l) s += double{*p++} * x.at(c, d + i, h + j, w + l * dilation_w);
                    y.at(o, d, h, w) = written(s);
                }
    return y;
}

static Volume silu(Volume x) {
    for (double& e : x.v) e = written(e / (1.0 + std::exp(-e)));
    return x;
}
static Volume add(Volume x, const Volume& y) {
    for (size_t i = 0; i < x.v.size(); ++i) x.v[i] = written(x.v[i] + y.v[i]);
    return x;
}

// ---- latent_upsampler.py
static Volume group_norm(const Volume& x, const std::vector<float>& w, const std::vector<float>& b, int groups) {
    Volume y = x;
    const int per = x.c / groups, cells = x.d * x.h * x.w;
    for (int g = 0; g < groups; ++g) {
        const size_t first = static_cast<size_t>(g * per * cells), n = static_cast<size_t>(per * cells);
        double mean = 0.0, var = 0.0;
        for (size_t i = 0; i < n; ++i) mean += x.v[first + i] / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) var += (x.v[first + i] - mean) * (x.v[first + i] - mean) / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t c = (first + i) / static_cast<size_t>(cells);
            y.v[first + i] = written((x.v[first + i] - mean) / std::sqrt(var + 1e-5) * w[c] + b[c]);
        }
    }
    return y;
}

static std::vector<double> upscale(const Weights& w, const std::vector<float>& latent, int channels, int mid, int blocks, int f, int h, int wd) {
    Volume x(channels, f, h, wd);
    for (size_t i = 0; i < latent.size(); ++i) x.v[i] = written(latent[i]);
    const auto conv3 = [&](const Volume& v, const std::string& n, int out) { return conv(pad(v, {1, 1, 1, 1, 1, 1}), w.at(n + ".weight"), &w.at(n + ".bias"), out, {3, 3, 3}); };
    const auto norm = [&](const Volume& v, const std::string& n) { return group_norm(v, w.at(n + ".weight"), w.at(n + ".bias"), 32); };
    const auto res = [&](const Volume& v, const std::string& n) {
        Volume y = silu(norm(conv3(v, n + "conv1", mid), n + "norm1"));
        y = norm(conv3(y, n + "conv2", mid), n + "norm2");
        return silu(add(y, v));
    };
    x = silu(norm(conv3(x, "initial_conv", mid), "initial_norm"));
    for (int i = 0; i < blocks; ++i) x = res(x, "res_blocks." + std::to_string(i) + ".");
    const Volume wide = conv(pad(x, {0, 0, 1, 1, 1, 1}), w.at("upsampler.0.weight"), &w.at("upsampler.0.bias"), 4 * mid, {1, 3, 3});
    Volume big(mid, f, 2 * h, 2 * wd);
    for (int c = 0; c < mid; ++c)
        for (int p1 = 0; p1 < 2; ++p1)
            for (int p2 = 0; p2 < 2; ++p2)
                for (int d = 0; d < f; ++d)
                    for (int i = 0; i < h; ++i)
                        for (int j = 0; j < wd; ++j) big.at(c, d, 2 * i + p1, 2 * j + p2) = wide.at((c * 2 + p1) * 2 + p2, d, i, j);
    for (int i = 0; i < blocks; ++i) big = res(big, "post_upsample_res_blocks." + std::to_string(i) + ".");
    return conv3(big, "final_conv", channels).v;
}

// ---- causal_audio_autoencoder.py: x is [c][1][time][freq]
struct Decoder {
    const Weights& w;

    Volume causal(const Volume& x, const std::string& n, int k) const {
        const std::vector<float>& bias = w.at(n + ".conv.bias");
        const int side = (k - 1) / 2;
        return conv(pad(x, {0, 0, k - 1, 0, side, k - 1 - side}), w.at(n + ".conv.weight"), &bias, static_cast<int>(bias.size()), {1, k, k});
    }
    static Volume pixel_norm(const Volume& x) {
        Volume y = x;
        for (int h = 0; h < x.h; ++h)
            for (int l = 0; l < x.w; ++l) {
                double s = 0.0;
                for (int c = 0; c < x.c; ++c) s += x.at(c, 0, h, l) * x.at(c, 0, h, l);
                for (int c = 0; c < x.c; ++c) y.at(c, 0, h, l) = x.at(c, 0, h, l) / std::sqrt(s / x.c + 1e-6);
            }
        return y;
    }
    Volume resnet(const Volume& x, const std::string& n) const {
        Volume h = causal(silu(pixel_norm(x)), n + ".conv1", 3);
        h = causal(silu(pixel_norm(h)), n + ".conv2", 3);
        return add(w.contains(n + ".nin_shortcut.conv.weight") ? causal(x, n + ".nin_shortcut", 1) : x, h);
    }
    Volume upsample(const Volume& x, const std::string& n) const {
        Volume big(x.c, 1, 2 * x.h, 2 * x.w);
        for (int c = 0; c < x.c; ++c)
            for (int h = 0; h < big.h; ++h)
                for (int l = 0; l < big.w; ++l) big.at(c, 0, h, l) = x.at(c, 0, h / 2, l / 2);
        const Volume y = causal(big, n, 3);
        Volume cut(y.c, 1, y.h - 1, y.w);
        for (int c = 0; c < y.c; ++c)
            for (int h = 1; h < y.h; ++h)
                for (int l = 0; l < y.w; ++l) cut.at(c, 0, h - 1, l) = y.at(c, 0, h, l);
        return cut;
    }
    Volume decode(const Volume& z, int res_blocks) const {
        const std::string d = "audio_vae.decoder.";
        Volume x = causal(z, d + "conv_in", 3);
        x = resnet(resnet(x, d + "mid.block_1"), d + "mid.block_2");
        for (int level = 2; level >= 0; --level) {
            const std::string p = d + "up." + std::to_string(level) + ".";
            for (int b = 0; b <= res_blocks; ++b) x = resnet(x, p + "block." + std::to_string(b));
            if (level) x = upsample(x, p + "upsample.conv");
        }
        return causal(silu(pixel_norm(x)), d + "conv_out", 3);
    }
};

// ---- vocoder.py: signals are Volume(c, 1, 1, length)
static Volume replicate(const Volume& x, int left, int right) {
    Volume y(x.c, 1, 1, x.w + left + right);
    for (int c = 0; c < x.c; ++c)
        for (int l = 0; l < y.w; ++l) y.at(c, 0, 0, l) = x.at(c, 0, 0, std::min(std::max(l - left, 0), x.w - 1));
    return y;
}
// weight [in][out][k]; `depthwise` uses one [k] filter for every channel.
static Volume conv_transpose(const Volume& x, const std::vector<float>& weight, const std::vector<float>* bias, int out, int k, int stride, int padding, bool depthwise) {
    Volume full(out, 1, 1, (x.w - 1) * stride + k);
    for (int i = 0; i < x.c; ++i)
        for (int o = depthwise ? i : 0; o < (depthwise ? i + 1 : out); ++o)
            for (int l = 0; l < x.w; ++l)
                for (int t = 0; t < k; ++t)
                    full.at(o, 0, 0, l * stride + t) += x.at(i, 0, 0, l) * weight[static_cast<size_t>(depthwise ? t : (i * out + o) * k + t)];
    Volume y(out, 1, 1, full.w - 2 * padding);
    for (int o = 0; o < out; ++o)
        for (int l = 0; l < y.w; ++l) y.at(o, 0, 0, l) = full.at(o, 0, 0, l + padding) + (bias ? (*bias)[static_cast<size_t>(o)] : 0.0);
    return y;
}
static Volume slice(const Volume& x, int left, int right) {
    Volume y(x.c, 1, 1, x.w - left - right);
    for (int c = 0; c < x.c; ++c)
        for (int l = 0; l < y.w; ++l) y.at(c, 0, 0, l) = x.at(c, 0, 0, l + left);
    return y;
}

struct Vocoder {
    const Weights& w;
    std::string p;
    std::vector<int> rates, kernels;

    Volume activation(const Volume& x, const std::string& n) const {
        // UpSample1d(2, 12): pad 5, pad_left 5 * 2 + (12 - 2) / 2, pad_right 5 * 2 + (12 - 2 + 1) / 2
        Volume y = slice(conv_transpose(replicate(x, 5, 5), w.at(n + ".upsample.filter"), nullptr, x.c, 12, 2, 0, true), 15, 15);
        for (int c = 0; c < y.c; ++c) {
            const double a = std::exp(double{w.at(n + ".act.alpha")[static_cast<size_t>(c)]}), b = std::exp(double{w.at(n + ".act.beta")[static_cast<size_t>(c)]});
            for (int l = 0; l < y.w; ++l) {
                const double v = 2.0 * y.at(c, 0, 0, l);
                y.at(c, 0, 0, l) = v + 1.0 / (b + 1e-9) * std::pow(std::sin(v * a), 2.0);
            }
        }
        // DownSample1d(2, 12)
        const Volume q = replicate(y, 5, 6);
        Volume out(x.c, 1, 1, (q.w - 12) / 2 + 1);
        for (int c = 0; c < x.c; ++c)
            for (int l = 0; l < out.w; ++l)
                for (int t = 0; t < 12; ++t) out.at(c, 0, 0, l) += q.at(c, 0, 0, 2 * l + t) * w.at(n + ".downsample.lowpass.filter")[static_cast<size_t>(t)];
        return out;
    }
    Volume conv1d(const Volume& x, const std::string& n, int k, int dilation) const {
        const auto bias = w.find(n + ".bias");
        const int side = (k * dilation - dilation) / 2, out = static_cast<int>(w.at(n + ".weight").size()) / (x.c * k);
        return conv(pad(x, {0, 0, 0, 0, side, side}), w.at(n + ".weight"), bias == w.end() ? nullptr : &bias->second, out, {1, 1, k}, dilation);
    }
    Volume run(const Volume& in) const {
        Volume x = conv1d(in, p + "conv_pre", 7, 1);
        for (size_t s = 0; s < rates.size(); ++s) {
            const std::string n = p + "ups." + std::to_string(s);
            x = conv_transpose(x, w.at(n + ".weight"), &w.at(n + ".bias"), x.c / 2, kernels[s], rates[s], (kernels[s] - rates[s]) / 2, false);
            Volume sum(x.c, 1, 1, x.w);
            for (int j = 0; j < 3; ++j) {
                const std::string b = p + "resblocks." + std::to_string(static_cast<int>(s) * 3 + j) + ".";
                Volume y = x;
                for (int i = 0; i < 3; ++i) {
                    const std::string t = std::to_string(i);
                    Volume v = conv1d(activation(y, b + "acts1." + t), b + "convs1." + t, 3 + 4 * j, 1 + 2 * i);
                    v = conv1d(activation(v, b + "acts2." + t), b + "convs2." + t, 3 + 4 * j, 1);
                    y = add(y, v);
                }
                sum = add(sum, y);
            }
            for (double& e : sum.v) e /= 3.0;
            x = sum;
        }
        return conv1d(activation(x, p + "act_post"), p + "conv_post", 7, 1);
    }
};

struct AudioResult {
    std::vector<double> mel, low, high;
};

static AudioResult decode_audio(const Weights& w, const Ltx25AudioVaeConfig& c, const std::vector<float>& latents, int frames) {
    const int bins = c.mel_bins, fbins = bins / 4;
    Volume z(c.z_channels, 1, frames, fbins);
    for (int i = 0; i < z.c; ++i)
        for (int t = 0; t < frames; ++t)
            for (int f = 0; f < fbins; ++f) {
                const size_t k = static_cast<size_t>(i * fbins + f);        // "b c t f -> b t (c f)"
                z.at(i, 0, t, f) = double{latents[static_cast<size_t>((i * frames + t) * fbins + f)]} * w.at("audio_vae.per_channel_statistics.std-of-means")[k] +
                                   w.at("audio_vae.per_channel_statistics.mean-of-means")[k];
            }
    const Volume mel = Decoder{w}.decode(z, c.res_blocks);      // [2][1][time][bins]
    AudioResult r;
    r.mel = mel.v;

    Volume in(2 * bins, 1, 1, mel.h);
    for (int s = 0; s < 2; ++s)
        for (int f = 0; f < bins; ++f)
            for (int t = 0; t < mel.h; ++t) in.at(s * bins + f, 0, 0, t) = mel.at(s, 0, t, f);
    Volume x = Vocoder{w, "vocoder.vocoder.", c.vocoder.rates, c.vocoder.kernels}.run(in);
    for (double& e : x.v) e = std::min(std::max(e, -1.0), 1.0);
    r.low = x.v;
    const int low = x.w;
    const int64_t total64 = int64_t{low} * int64_t{c.high_rate} / int64_t{c.low_rate};
    if (total64 <= 0 || total64 > std::numeric_limits<int>::max()) throw std::overflow_error("waveform length overflows int");
    const int total = static_cast<int>(total64);
    if (low % c.hop != 0) x = pad(x, {0, 0, 0, 0, 0, c.hop - low % c.hop});

    // MelSTFT: each stereo channel on its own.
    const std::vector<float>&basis = w.at("vocoder.mel_stft.stft_fn.forward_basis"), &mels = w.at("vocoder.mel_stft.mel_basis");
    const int freqs = c.n_fft / 2 + 1;
    const Volume y = pad(x, {0, 0, 0, 0, c.n_fft - c.hop, 0});
    Volume log_mel(2 * bins, 1, 1, (y.w - c.n_fft) / c.hop + 1);
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < log_mel.w; ++t) {
            std::vector<double> spec(static_cast<size_t>(2 * freqs));
            for (int f = 0; f < 2 * freqs; ++f)
                for (int i = 0; i < c.n_fft; ++i) spec[static_cast<size_t>(f)] += double{basis[static_cast<size_t>(f * c.n_fft + i)]} * y.at(s, 0, 0, t * c.hop + i);
            for (int m = 0; m < bins; ++m) {
                double e = 0.0;
                for (int f = 0; f < freqs; ++f)
                    e += mels[static_cast<size_t>(m * freqs + f)] * std::sqrt(std::pow(spec[static_cast<size_t>(f)], 2.0) + std::pow(spec[static_cast<size_t>(freqs + f)], 2.0));
                log_mel.at(s * bins + m, 0, 0, t) = std::log(std::max(e, 1e-5));
            }
        }
    const Volume residual = Vocoder{w, "vocoder.bwe_generator.", c.bwe.rates, c.bwe.kernels}.run(log_mel);

    // UpSample1d(ratio, window_type="hann")
    const int ratio = c.high_rate / c.low_rate, width = static_cast<int>(std::ceil(6.0 / 0.99)), k = 2 * width * ratio + 1;
    std::vector<float> filter;
    for (int i = 0; i < k; ++i) {
        const double t = (static_cast<double>(i) / ratio - width) * 0.99, clamped = std::min(std::max(t, -6.0), 6.0);
        const double sinc = t == 0.0 ? 1.0 : std::sin(std::numbers::pi * t) / (std::numbers::pi * t);
        filter.push_back(static_cast<float>(sinc * std::pow(std::cos(clamped * std::numbers::pi / 6.0 / 2.0), 2.0) * 0.99 / ratio));
    }
    const Volume skip = slice(conv_transpose(replicate(x, width, width), filter, nullptr, 2, k, ratio, 0, true), 2 * width * ratio, k - ratio);
    if (skip.w != residual.w) throw std::logic_error("lit: residual and skip lengths differ");
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < total; ++t) r.high.push_back(std::min(std::max(residual.at(s, 0, 0, t) + ratio * skip.at(s, 0, 0, t), -1.0), 1.0));
    return r;
}

} // namespace lit

// ---------------------------------------------------------------------------------------------------------------------
// Small synthetic checkpoints
// ---------------------------------------------------------------------------------------------------------------------
struct Synthetic {
    std::unique_ptr<TempFile> file;
    lit::Weights weights;
    std::string bytes;
};

// scale(name, shape) gives {center, spread} of the uniform values.
template <class Scale>
static Synthetic synthetic(const std::vector<Ltx25NamedTensor>& tensors, const std::string& config, uint64_t seed, Scale&& scale) {
    Synthetic s;
    Writer w;
    w.metadata(config);
    Rng rng{seed};
    for (const Ltx25NamedTensor& t : tensors) {
        size_t n = 1;
        for (const int64_t d : t.shape) n *= static_cast<size_t>(d);
        const std::pair<double, double> range = scale(t.name, t.shape);
        std::vector<float>& v = s.weights[t.name];
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b = f32_to_bf16(static_cast<float>(range.first + range.second * rng.uniform()));
            v.push_back(bf16_to_f32(b));
            w.data.push_back(static_cast<char>(b & 0xFF));
            w.data.push_back(static_cast<char>(b >> 8));
        }
        w.add(t.name, "BF16", t.shape);
    }
    s.bytes = w.bytes();
    s.file = std::make_unique<TempFile>(s.bytes);
    return s;
}

static double fan_in_scale(const std::vector<int64_t>& shape, bool transposed) {
    double fan = 1.0;
    for (size_t i = transposed ? 0 : 1; i < shape.size(); ++i)
        if (!transposed || i != 1) fan *= static_cast<double>(shape[i]);
    return std::sqrt(3.0 / fan);
}

static Ltx25UpscalerConfig small_upscaler_config() {
    Ltx25UpscalerConfig c;
    c.in_channels = 8;
    c.mid_channels = 64;
    c.blocks_per_stage = 2;
    return c;
}
static Synthetic small_upscaler() {
    std::string config = kUpscalerConfig;
    config.replace(config.find("128"), 3, "8");
    config.replace(config.find("1024"), 4, "64");
    config.replace(config.find("stage\": 4"), 9, "stage\": 2");
    return synthetic(ltx25_upscaler_tensors(small_upscaler_config()), config, 11, [](const std::string& name, const std::vector<int64_t>& shape) {
        if (shape.size() > 1) return std::pair{0.0, fan_in_scale(shape, false)};
        return name.find("norm") != std::string::npos && name.ends_with("weight") ? std::pair{1.0, 0.5} : std::pair{0.0, 0.3};
    });
}
static const Ltx25LatentGrid kSmallGrid{2, 3, 5};

// 64 mel bins and 8 latent channels, because ComfyUI fixes the vocoder's 128 inputs and the 128 statistics.
static Ltx25AudioVaeConfig small_audio_config() {
    Ltx25AudioVaeConfig c;
    c.ch = 6;
    c.res_blocks = 1;
    c.vocoder = {24, {5, 2, 2}, {11, 4, 4}};
    c.bwe = {40, {6, 5}, {12, 11}};
    c.n_fft = 32;
    c.hop = 10;
    return c;
}
static std::string small_audio_metadata() {
    std::string s = kAudioConfig;
    const auto swap = [&](const std::string& from, const std::string& to) {
        const size_t at = s.find(from);
        if (at == std::string::npos) throw std::logic_error("bad test edit " + from);
        s.replace(at, from.size(), to);
    };
    swap("\"ch\": 128", "\"ch\": 6");
    swap("\"num_res_blocks\": 2", "\"num_res_blocks\": 1");
    swap("1536", "24");
    swap("[5, 2, 2, 2, 2, 2]", "[5, 2, 2]");
    swap("[11, 4, 4, 4, 4, 4]", "[11, 4, 4]");
    swap("\"upsample_initial_channel\": 512", "\"upsample_initial_channel\": 40");
    swap("[6, 5, 2, 2, 2]", "[6, 5]");
    swap("[12, 11, 4, 4, 4]", "[12, 11]");
    swap("\"hop_length\": 80", "\"hop_length\": 10");
    swap("\"hop_length\": 160", "\"hop_length\": 20");
    swap("\"n_fft\": 512", "\"n_fft\": 32");
    swap("\"win_size\": 512", "\"win_size\": 32");
    return s;
}
static Synthetic small_audio() {
    return synthetic(ltx25_audio_vae_tensors(small_audio_config()), small_audio_metadata(), 12, [](const std::string& name, const std::vector<int64_t>& shape) {
        // The filters are deliberately not symmetric: a reversed one must show.
        if (name.ends_with("filter")) return std::pair{0.08, 0.12};
        if (name.ends_with("mel_basis")) return std::pair{0.05, 0.05};
        if (name.ends_with("_basis")) return std::pair{0.0, 0.5};
        if (name.ends_with("std-of-means")) return std::pair{1.0, 0.5};
        if (name.ends_with("conv_post.weight")) return std::pair{0.0, 0.12};
        if (name.ends_with(".alpha") || name.ends_with(".beta")) return std::pair{0.0, 1.0};
        if (shape.size() > 1) return std::pair{0.0, fan_in_scale(shape, name.find(".ups.") != std::string::npos)};
        return std::pair{0.0, 0.2};
    });
}
static constexpr int kSmallLatents = 3;

static std::vector<float> small_latent() { return Rng{21}.floats(kSmallGrid.cells() * 8, 2.0); }
static std::vector<float> small_audio_latents() { return Rng{22}.floats(static_cast<size_t>(kSmallLatents) * 128, 2.0); }

static void test_upscaler_math() {
    const Ltx25UpscalerConfig c = small_upscaler_config();
    const Synthetic s = small_upscaler();
    const SingleSafetensorsFile f(s.file->path);
    const Ltx25UpscalerConfig read = ltx25_upscaler_config_from_metadata(f);
    CHECK(read.in_channels == 8 && read.mid_channels == 64 && read.blocks_per_stage == 2);
    const Ltx25UpscalerHost host = load_ltx25_upscaler_host(f, c);
    CHECK(host.report.tensors == 40 && host.report.tensors == f.tensors().size());
    const std::vector<float> latent = small_latent();
    const auto literal = [&](bool bf16) {
        lit::g_bf16 = bf16;
        const std::vector<double> v = lit::upscale(s.weights, latent, 8, 64, 2, kSmallGrid.frames, kSmallGrid.height, kSmallGrid.width);
        lit::g_bf16 = false;
        return v;
    };
    const std::vector<double> exact = literal(false);
    const std::vector<float> fp32 = run_ltx25_upscaler_cpu_ref<float>(host, latent, kSmallGrid);
    CHECK(fp32.size() == 4 * latent.size() && near(fp32, exact, 2e-6));
    const std::vector<float> bf16 = run_ltx25_upscaler_cpu_ref(host, latent, kSmallGrid);
    CHECK(near(bf16, literal(true), 1e-3));
    CHECK(near(bf16, exact, 3e-2) && rel_l2(bf16, exact) > 1e-4);       // the BF16 graph really rounds
    CHECK(run_ltx25_upscaler_cpu_ref(host, latent, kSmallGrid) == bf16);

    CHECK_THROWS(std::invalid_argument, "wrong size", run_ltx25_upscaler_cpu_ref(host, std::span(latent).first(latent.size() - 1), kSmallGrid));
    CHECK_THROWS(std::invalid_argument, "empty", run_ltx25_upscaler_cpu_ref(host, latent, {0, 3, 5}));
    CHECK_THROWS(std::invalid_argument, "empty", run_ltx25_upscaler_cpu_ref(host, latent, {2, -3, 5}));
    CHECK_THROWS(std::invalid_argument, "too large", run_ltx25_upscaler_cpu_ref(host, latent, {1, 1 << 14, 1 << 14}));
    CHECK_THROWS(std::invalid_argument, "too large", run_ltx25_upscaler_cpu_ref(host, latent, {std::numeric_limits<int>::max(), 1, 1}));
    CHECK_THROWS(std::invalid_argument, "no weights", run_ltx25_upscaler_cpu_ref(Ltx25UpscalerHost{}, latent, kSmallGrid));
    CHECK_THROWS(std::runtime_error, "not the expected", load_ltx25_upscaler_host(f));

    const auto config = [&](auto&& edit) {
        Ltx25UpscalerConfig e = c;
        edit(e);
        return ltx25_upscaler_tensors(e).size();
    };
    CHECK_THROWS(std::invalid_argument, "positive", config([](auto& e) { e.in_channels = 0; }));
    CHECK_THROWS(std::invalid_argument, "positive", config([](auto& e) { e.blocks_per_stage = -1; }));
    CHECK_THROWS(std::invalid_argument, "even", config([](auto& e) { e.in_channels = 7; }));
    CHECK_THROWS(std::invalid_argument, "multiple of the groups", config([](auto& e) { e.mid_channels = 48; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = 0.0f; }));
    CHECK_THROWS(std::invalid_argument, "too large", config([](auto& e) { e.mid_channels = 1 << 20; }));

    const Ltx25Conv& l = host.net.initial_conv;
    const Ltx25ConvMap m = ltx25_conv_map(l, {1, 1, 1});
    std::vector<float> x(8), y(64);
    CHECK_THROWS(std::invalid_argument, "bad arguments", ltx25_cpu_conv<float>(l, m, nullptr, y.data()), 0);
    CHECK_THROWS(std::invalid_argument, "bad arguments", ltx25_cpu_conv<float>(l, m, x.data(), nullptr), 0);
    CHECK_THROWS(std::invalid_argument, "bad arguments", ltx25_cpu_conv<float>(l, m, y.data(), y.data()), 0);
    CHECK_THROWS(std::invalid_argument, "bad arguments", ltx25_cpu_conv<float>(Ltx25UpscalerNet(c).initial_conv, m, x.data(), y.data()), 0);
}

static void test_audio_math() {
    const Ltx25AudioVaeConfig c = small_audio_config();
    const Synthetic s = small_audio();
    const SingleSafetensorsFile f(s.file->path);
    const Ltx25AudioVaeConfig read = ltx25_audio_vae_config_from_metadata(f);
    CHECK(read.ch == 6 && read.vocoder.rates == c.vocoder.rates && read.bwe.kernels == c.bwe.kernels && read.hop == 10 && read.n_fft == 32);
    const Ltx25AudioVaeHost host = load_ltx25_audio_vae_host(f, c);
    CHECK(host.report.tensors == f.tensors().size());
    const std::vector<float> latents = small_audio_latents();
    const Ltx25AudioResult r = run_ltx25_audio_vae_cpu_ref(host, latents, kSmallLatents);
    const lit::AudioResult want = lit::decode_audio(s.weights, c, latents, kSmallLatents);
    CHECK(r.mel_frames == 9 && r.low_samples == 180 && r.high_samples == 540);
    CHECK(near(r.mel, want.mel, 1e-6));
    CHECK(near(r.waveform_16k, want.low, 3e-6));
    CHECK(near(r.waveform_48k, want.high, 3e-6));
    // The comparison means something only when the signals are neither tiny nor clipped flat.
    const auto clipped = [](const std::vector<float>& v) { return std::count_if(v.begin(), v.end(), [](float e) { return std::abs(e) >= 1.0f; }) / static_cast<double>(v.size()); };
    CHECK(clipped(r.waveform_16k) < 0.2 && clipped(r.waveform_48k) < 0.5);
    double energy = 0.0;
    for (const float e : r.waveform_16k) energy += double{e} * e / static_cast<double>(r.waveform_16k.size());
    CHECK(energy > 1e-3);

    // A clip whose 16 kHz length is not a whole number of hops.
    Ltx25AudioVaeConfig odd = c;
    odd.hop = 15;
    odd.bwe = {40, {9, 5}, {11, 11}};
    const Synthetic so = synthetic(ltx25_audio_vae_tensors(odd), small_audio_metadata(), 13, [](const std::string& name, const std::vector<int64_t>& shape) {
        return shape.size() > 1 && !name.ends_with("filter") ? std::pair{0.0, 0.7 * fan_in_scale(shape, name.find(".ups.") != std::string::npos)} : std::pair{0.1, 0.1};
    });
    const std::vector<float> two(latents.begin(), latents.begin() + 256);
    const Ltx25AudioResult ro = run_ltx25_audio_vae_cpu_ref(load_ltx25_audio_vae_host(SingleSafetensorsFile(so.file->path), odd), two, 2);
    const lit::AudioResult wo = lit::decode_audio(so.weights, odd, two, 2);
    CHECK(ro.low_samples == 100 && Ltx25AudioShape(odd, 2).low_padded == 105 && ro.high_samples == 300);
    CHECK(near(ro.waveform_48k, wo.high, 3e-6));

    // Causality: the first mel frames do not depend on later latents.
    std::vector<float> later = latents;
    for (int z = 0; z < 8; ++z)
        for (int i = 0; i < 16; ++i) later[static_cast<size_t>((z * kSmallLatents + 2) * 16 + i)] += 1.0f;
    const Ltx25AudioResult rl = run_ltx25_audio_vae_cpu_ref(host, later, kSmallLatents);
    CHECK(std::equal(r.mel.begin(), r.mel.begin() + 5 * 64, rl.mel.begin()) &&
          std::equal(r.mel.begin() + 9 * 64, r.mel.begin() + 14 * 64, rl.mel.begin() + 9 * 64) &&
          r.mel != rl.mel);

    CHECK_THROWS(std::invalid_argument, "wrong size", run_ltx25_audio_vae_cpu_ref(host, latents, 2));
    CHECK_THROWS(std::invalid_argument, "latent frames must be in", run_ltx25_audio_vae_cpu_ref(host, latents, 0));
    CHECK_THROWS(std::invalid_argument, "latent frames must be in", run_ltx25_audio_vae_cpu_ref(host, latents, kLtx25MaxAudioLatents + 1));
    CHECK_THROWS(std::invalid_argument, "no weights", run_ltx25_audio_vae_cpu_ref(Ltx25AudioVaeHost{}, latents, kSmallLatents));
    CHECK_THROWS(std::runtime_error, "not the expected", load_ltx25_audio_vae_host(f));

    const auto config = [&](auto&& edit) {
        Ltx25AudioVaeConfig e = c;
        edit(e);
        return ltx25_audio_vae_tensors(e).size();
    };
    CHECK_THROWS(std::invalid_argument, "positive", config([](auto& e) { e.ch = 0; }));
    CHECK_THROWS(std::invalid_argument, "multiple of 8", config([](auto& e) { e.mel_bins = 60; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = -1.0f; }));
    CHECK_THROWS(std::invalid_argument, "one kernel per rate", config([](auto& e) { e.vocoder.kernels.pop_back(); }));
    CHECK_THROWS(std::invalid_argument, "halve", config([](auto& e) { e.vocoder.initial_channels = 28; }));
    CHECK_THROWS(std::invalid_argument, "even number", config([](auto& e) { e.vocoder.kernels[0] = 12; }));
    CHECK_THROWS(std::invalid_argument, "one hop", config([](auto& e) { e.hop = 8; }));
    CHECK_THROWS(std::invalid_argument, "odd", config([](auto& e) { e.amp_kernels[1] = 6; }));
    CHECK_THROWS(std::invalid_argument, "STFT", config([](auto& e) { e.n_fft = 31; }));
    CHECK_THROWS(std::invalid_argument, "small multiple", config([](auto& e) { e.high_rate = 44100; }));
}

// ---------------------------------------------------------------------------------------------------------------------
// The rules the GPU runner relies on, evaluated on the host
// ---------------------------------------------------------------------------------------------------------------------
struct HostMath {
    static float fma(float a, float b, float c) { return std::fma(a, b, c); }
    static float rint(float v) { return std::rint(v); }
    static float sin(float v) { return std::sin(v); }
};

// Gathered patches times the packed weights must equal the reference convolution.
static void test_packed_layers() {
    const Synthetic up = small_upscaler(), audio = small_audio();
    const SingleSafetensorsFile fu(up.file->path), fa(audio.file->path);
    const Ltx25UpscalerConfig cu = small_upscaler_config();
    const Ltx25AudioVaeConfig ca = small_audio_config();
    Ltx25UpscalerHost ref = load_ltx25_upscaler_host(fu, cu);
    Ltx25AudioVaeHost aref = load_ltx25_audio_vae_host(fa, ca);

    const uint64_t up_bytes = ltx25_upscaler_weight_bytes(cu, Ltx25ConvLayout::Packed);
    const auto [au_u16_bytes, au_f32_bytes] = ltx25_audio_vae_weight_split_bytes(ca, Ltx25ConvLayout::Packed);
    const uint64_t audio_bytes = au_u16_bytes + au_f32_bytes;
    std::vector<uint16_t> um(up_bytes / 2), am_u16(au_u16_bytes / 2);
    std::vector<float> am_f32(au_f32_bytes / 4);
    Ltx25UpscalerNet un(cu);
    Ltx25AudioNet an(ca);
    detail::HostWriter uw(um.data(), up_bytes), aw(am_u16.data(), au_u16_bytes, am_f32.data(), au_f32_bytes);
    detail::load_upscaler(fu, un, Ltx25ConvLayout::Packed, uw);
    detail::load_audio_vae(fa, an, Ltx25ConvLayout::Packed, aw);
    CHECK(uw.used() == up_bytes && aw.used() == audio_bytes);
    detail::HostWriter tight(um.data(), up_bytes - 64);
    CHECK_THROWS(std::logic_error, "do not fit", detail::load_upscaler(fu, un, Ltx25ConvLayout::Packed, tight), 0);
    uw = detail::HostWriter(um.data(), up_bytes);
    detail::load_upscaler(fu, un, Ltx25ConvLayout::Packed, uw);

    Rng rng{31};
    const auto check = [&](const Ltx25Conv& packed, const Ltx25Conv& plain, const Ltx25ConvMap& m) {
        const size_t in = static_cast<size_t>(plain.in_stride), out = static_cast<size_t>(plain.out_stride), taps = static_cast<size_t>(plain.taps());
        const size_t src = static_cast<size_t>(m.src[0]) * static_cast<size_t>(m.src[1]) * static_cast<size_t>(m.src[2]);
        std::vector<float> x(src * in);
        for (size_t i = 0; i < src; ++i)
            for (size_t c = 0; c < static_cast<size_t>(plain.in); ++c) x[i * in + c] = round_bf16(static_cast<float>(rng.uniform()));
        std::vector<float> want(m.rows() * out), got(want.size());
        ltx25_cpu_conv<float>(plain, m, x.data(), want.data());
        std::vector<uint16_t> patches(m.rows() * taps * in);
        for (size_t r = 0; r < m.rows(); ++r)
            for (size_t t = 0; t < taps; ++t) {
                const int64_t from = m.source(r, static_cast<int>(t));
                CHECK(from >= -1 && from < static_cast<int64_t>(src));
                for (size_t c = 0; c < in && from >= 0; ++c) patches[(r * taps + t) * in + c] = f32_to_bf16(x[static_cast<size_t>(from) * in + c]);
            }
        vid::cpu_bf16_gemm(patches.data(), {packed.w, vid::WeightLayout::Vnni16}, packed.b, got.data(), static_cast<int>(m.rows()), packed.gemm_n(), packed.gemm_k());
        CHECK(near(got, want, 1e-6));
    };
    check(un.initial_conv, ref.net.initial_conv, ltx25_conv_map(un.initial_conv, {2, 3, 2}));
    check(un.pre[0].conv2, ref.net.pre[0].conv2, ltx25_conv_map(un.pre[0].conv2, {1, 2, 3}));
    check(un.upsampler, ref.net.upsampler, ltx25_conv_map(un.upsampler, {2, 2, 2}));
    check(un.final_conv, ref.net.final_conv, ltx25_conv_map(un.final_conv, {2, 2, 3}));
    check(an.conv_in, aref.net.conv_in, ltx25_conv_map(an.conv_in, {1, 3, 16}));
    check(an.upsample[2], aref.net.upsample[2], ltx25_conv_map(an.upsample[2], {1, 3, 4}, 1, 1));
    check(an.up[1][0].shortcut, aref.net.up[1][0].shortcut, ltx25_conv_map(an.up[1][0].shortcut, {1, 3, 4}));
    check(an.conv_out, aref.net.conv_out, ltx25_conv_map(an.conv_out, {1, 3, 4}));
    check(an.vocoder.pre, aref.net.vocoder.pre, ltx25_conv_map(an.vocoder.pre, {1, 1, 9}));
    check(an.vocoder.blocks[2].convs1[2], aref.net.vocoder.blocks[2].convs1[2], ltx25_conv_map(an.vocoder.blocks[2].convs1[2], {1, 1, 40}));
    check(an.bwe.post, aref.net.bwe.post, ltx25_conv_map(an.bwe.post, {1, 1, 12}));

    // A transposed convolution is a GEMM over its input rows followed by an overlap-add.
    for (const auto& [packed, plain] : {std::pair{&an.vocoder.ups[0], &aref.net.vocoder.ups[0]}, std::pair{&an.bwe.ups[0], &aref.net.bwe.ups[0]},
                                        std::pair{&an.vocoder.ups[2], &aref.net.vocoder.ups[2]}}) {
        const int length = 6, step = plain->transpose_stride, N = packed->gemm_n();
        const size_t in = static_cast<size_t>(plain->in_stride), out = static_cast<size_t>(plain->out_stride);
        std::vector<uint16_t> x(length * in);
        std::vector<float> xf(x.size()), pieces(static_cast<size_t>(length * N)), want(static_cast<size_t>(length * step) * out), got(want.size());
        for (size_t i = 0; i < x.size(); ++i)
            if (i % in < static_cast<size_t>(plain->in)) xf[i] = bf16_to_f32(x[i] = f32_to_bf16(static_cast<float>(rng.uniform())));
        Ltx25AudioCpuOps{}.conv_transpose(*plain, xf.data(), length, want.data());
        vid::cpu_bf16_gemm(x.data(), {packed->w, vid::WeightLayout::Vnni16}, nullptr, pieces.data(), length, N, packed->gemm_k());
        for (int n = 0; n < length * step; ++n)
            for (size_t c = 0; c < out; ++c) {
                float sum = bf16_to_f32(packed->b[c]);
                for (int i = 0; i < length; ++i) {
                    const int tap = n + plain->lead[2] - i * step;
                    if (tap >= 0 && tap < plain->taps()) sum += pieces[static_cast<size_t>(i * N + tap * plain->out_stride) + c];
                }
                got[static_cast<size_t>(n) * out + c] = sum;
            }
        CHECK(near(got, want, 1e-6));
    }
}

static void test_shared_rules() {
    // Against FP64, next to what FP32 sin() followed by an FP32 square gives (the reference computes that).
    for (const float top : {1.6f, 100.0f, 5000.0f, 1e6f}) {
        double worst = 0.0, plain = 0.0;
        for (int i = -400000; i <= 400000; ++i) {
            const float z = static_cast<float>(i) / 400000.0f * top, sf = std::sin(z);
            const double s = std::sin(double{z});
            worst = std::max(worst, std::abs(ltx25_sin_squared<HostMath>(z) - s * s));
            plain = std::max(plain, std::abs(sf * sf - s * s));
        }
        if (worst >= 3e-7) std::fprintf(stderr, "  sin^2 for |z| <= %g: error %.3g, plain FP32 %.3g\n", static_cast<double>(top), worst, plain);
        CHECK(worst < 3e-7);
    }
    for (const float z : {1e-3f, 1e-8f, 0.0f}) CHECK(std::abs(ltx25_sin_squared<HostMath>(z) - z * z) <= 1e-6f * z * z);
    // Past |z| > 1e6, must fall back to full-range sine rather than overflowing the polynomial.
    for (const float z : {1.5e6f, -1.5e6f, 485165184.0f, -485165184.0f, 1e9f}) {
        const float got = ltx25_sin_squared<HostMath>(z);
        const float sf = std::sin(z);
        CHECK(std::isfinite(got) && got >= 0.0f && got <= 1.0f);
        CHECK(std::abs(got - sf * sf) <= 1e-6f);
    }
    CHECK(std::isnan(ltx25_sin_squared<HostMath>(INFINITY)));
    CHECK(std::isnan(ltx25_sin_squared<HostMath>(-INFINITY)));
    CHECK(std::isnan(ltx25_sin_squared<HostMath>(NAN)));

    // The kernel's tiled activation against the reference one, for clips around the tile and filter lengths.
    {
        const Synthetic audio = small_audio();
        const Ltx25AudioVaeHost host = load_ltx25_audio_vae_host(SingleSafetensorsFile(audio.file->path), small_audio_config());
        const Ltx25AmpActivation& a = host.net.vocoder.blocks[0].acts1[0];
        const size_t stride = static_cast<size_t>(ltx25_audio_stride(a.channels));
        Rng rng{41};
        for (const int length : {1, 2, 3, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 17, 24, 61}) {
            const std::vector<float> x = rng.floats(static_cast<size_t>(length) * stride, 3.0);
            std::vector<float> want(x.size()), got(x.size(), NAN);
            Ltx25AudioCpuOps{}.activation(a, x.data(), length, want.data());
            for (int m0 = 0; m0 < length; m0 += kLtx25SnakeTile)
                for (size_t c = 0; c < stride; ++c)
                    ltx25_snake_tile<HostMath>(x.data() + c, got.data() + c, a.up, a.down, a.rate[c], a.gain[c], m0, length, stride);
            CHECK(near(got, want, 1e-6));
        }
    }

    const std::vector<float> f = ltx25_resample_filter(3);
    CHECK(f.size() == 43 && std::abs(f[21] - 0.33f) < 1e-7f);
    for (size_t i = 0; i < f.size(); ++i) CHECK(std::abs(f[i] - f[f.size() - 1 - i]) < 1e-7f);

    // The published clip lengths: 25 latents per second of audio, 1,920 samples per latent.
    const Ltx25AudioVaeConfig c;
    const Ltx25AudioShape s(c, 126);
    CHECK(s.mel_frames == 501 && s.low == 80160 && s.low_padded == s.low && s.bwe_frames == 1002 && s.high == audio_waveform_samples(126));
    const Ltx25AudioShape longest(c, kLtx25MaxAudioLatents);
    CHECK(longest.high < (1 << 26) && longest.low * 3 <= (1 << 24));
    const Ltx25AudioNet net(c);
    const Ltx25AudioPlanOps plan = plan_ltx25_audio(net, s);
    CHECK(plan.work == uint64_t{501} * 64 * 256);                               // the last VAE upsample
    CHECK(plan.pieces == uint64_t{1002 * 6} * 11 * 128);                        // the second BWE stage
    CHECK(plan.patch_min == uint64_t{16} * 11 * 768);
    Ltx25AudioBuffers b;
    std::vector<float> base(1);
    const uint64_t total = place_ltx25_audio_buffers(c, s, plan.work, nullptr, b);
    CHECK(b.latent == nullptr && total % 16 == 0 && total > 5 * plan.work);

    CHECK(ltx25_pixel_shuffle_source(1, 3, 2, 5, 2, 4, 8) == ((1 * 2 + 1) * 4 + 1) * 32 + 5 * 4 + 2);
}

// ---------------------------------------------------------------------------------------------------------------------
// Optional modes
// ---------------------------------------------------------------------------------------------------------------------
static void check_real_header(const std::string& path) {
    std::unique_ptr<TempFile> rebuilt;
    if (path.ends_with(".json")) {
        std::ifstream in(path, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        const JsonVal root = parse_json(text);
        if (root.kind != JsonVal::Kind::Object) throw std::runtime_error(path + ": schema root must be an object");
        Writer w;
        const JsonVal *tensors = root.find("tensors"), *metadata = root.find("metadata");
        if (!tensors || tensors->kind != JsonVal::Kind::Array || !metadata || metadata->kind != JsonVal::Kind::Object)
            throw std::runtime_error(path + ": needs metadata object and tensors array");
        const JsonVal* cfg = metadata->find("config");
        if (!cfg || cfg->kind != JsonVal::Kind::String) throw std::runtime_error(path + ": needs metadata.config string");
        w.metadata(cfg->s);
        for (const JsonVal& t : tensors->arr) {
            if (t.kind != JsonVal::Kind::Object) throw std::runtime_error(path + ": tensor entry must be an object");
            const JsonVal *nm = t.find("name"), *dt = t.find("dtype"), *sh = t.find("shape");
            if (!nm || nm->kind != JsonVal::Kind::String || !dt || dt->kind != JsonVal::Kind::String || !sh || sh->kind != JsonVal::Kind::Array)
                throw std::runtime_error(path + ": tensor entry missing valid name/dtype/shape");
            std::vector<int64_t> shape;
            for (const JsonVal& d : sh->arr) {
                if (d.kind != JsonVal::Kind::Int || d.i < 0 || d.i > (1LL << 32))
                    throw std::runtime_error(path + ": invalid tensor dimension");
                shape.push_back(d.i);
            }
            w.add(nm->s, dt->s, shape);
        }
        rebuilt = w.finish();
    }
    const SingleSafetensorsFile f(rebuilt ? rebuilt->path : path);
    const bool upscaler = f.find("upsampler.0.weight") != nullptr;
    const Ltx25FileReport r = upscaler ? check_ltx25_upscaler_schema(f, ltx25_upscaler_config_from_metadata(f))
                                       : check_ltx25_audio_vae_schema(f, ltx25_audio_vae_config_from_metadata(f));
    CHECK(upscaler ? r.tensors == 72 && r.ignored == 0 : r.tensors == 1285 && r.ignored == 44);
    // The lists in this test must be the published ones too.
    std::vector<std::string> listed, real;
    for (std::string& l : upscaler ? published_upscaler() : published_audio())
        if (!l.starts_with("audio_vae.encoder.")) listed.push_back(l);
    for (const StTensor& t : f.tensors()) {
        if (t.name.starts_with("audio_vae.encoder.")) continue;
        std::string dims;
        for (const int64_t d : t.shape) dims += (dims.empty() ? "" : "x") + std::to_string(d);
        real.push_back(t.name + " " + dims);
    }
    std::sort(listed.begin(), listed.end());
    std::sort(real.begin(), real.end());
    CHECK(listed == real);
    std::printf("%s: %zu tensors checked, %zu ignored, %llu bytes\n", path.c_str(), r.tensors, r.ignored, static_cast<unsigned long long>(r.bytes));
}

static void write_synthetic(const std::string& dir) {
    const auto put = [&](const std::string& name, const void* p, size_t n) {
        const std::string full = (std::filesystem::path(dir) / name).string();
        const int raw_fd = ::open(full.c_str(), O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY, 0600);
        if (raw_fd < 0) throw std::runtime_error("refusing to overwrite or cannot create " + full + ": " + std::strerror(errno));
        struct Guard {
            int fd;
            std::string path;
            bool ok = false;
            ~Guard() {
                if (fd >= 0) ::close(fd);
                if (!ok) ::unlink(path.c_str());
            }
        } g{raw_fd, full, false};
        const auto* bytes = static_cast<const char*>(p);
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::write(g.fd, bytes + off, n - off);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) throw std::runtime_error("cannot write " + full + ": " + std::strerror(errno));
            off += static_cast<size_t>(w);
        }
        const int crc = ::close(g.fd);
        g.fd = -1;
        if (crc != 0) throw std::runtime_error("cannot close " + full + ": " + std::strerror(errno));
        g.ok = true;
    };
    const auto floats = [&](const std::string& name, const std::vector<float>& v) { put(name, v.data(), v.size() * 4); };
    const Synthetic up = small_upscaler(), audio = small_audio();
    put("upscaler.safetensors", up.bytes.data(), up.bytes.size());
    put("audio.safetensors", audio.bytes.data(), audio.bytes.size());
    const std::vector<float> latent = small_latent(), latents = small_audio_latents();
    floats("upscaler_in.f32", latent);
    floats("audio_in.f32", latents);
    const Ltx25UpscalerHost host = load_ltx25_upscaler_host(SingleSafetensorsFile(up.file->path), small_upscaler_config());
    floats("upscaler_bf16.arcane.f32", run_ltx25_upscaler_cpu_ref(host, latent, kSmallGrid));
    floats("upscaler_fp32.arcane.f32", run_ltx25_upscaler_cpu_ref<float>(host, latent, kSmallGrid));
    const Ltx25AudioResult r =
        run_ltx25_audio_vae_cpu_ref(load_ltx25_audio_vae_host(SingleSafetensorsFile(audio.file->path), small_audio_config()), latents, kSmallLatents);
    floats("audio_mel.arcane.f32", r.mel);
    floats("audio_16k.arcane.f32", r.waveform_16k);
    floats("audio_48k.arcane.f32", r.waveform_48k);
}

static std::vector<float> read_raw(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(in)), {});
    if (!in || s.size() % 4 != 0) throw std::runtime_error("cannot read " + path);
    std::vector<float> v(s.size() / 4);
    std::memcpy(v.data(), s.data(), s.size());
    return v;
}

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        if (args.size() == 2 && args[0] == "--write-synthetic") {
            write_synthetic(args[1]);
            return 0;
        }
        if (args.size() == 3 && args[0] == "--compare") {
            std::printf("relL2 %.4g\n", rel_l2(read_raw(args[1]), read_raw(args[2])));
            return 0;
        }
        test_upscaler_schema();
        test_audio_schema();
        test_container_refusals();
        test_upscaler_math();
        test_audio_math();
        test_packed_layers();
        test_shared_rules();
        for (size_t i = 0; i < args.size(); i += 2) {
            if (args[i] != "--schema" || i + 1 == args.size()) {
                std::fprintf(stderr, "unknown argument %s\n", args[i].c_str());
                return 2;
            }
            check_real_header(args[i + 1]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
