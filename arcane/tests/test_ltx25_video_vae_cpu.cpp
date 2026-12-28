// tests/test_ltx25_video_vae_cpu.cpp — host-only gates for ltx25_video_vae.hpp.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//       arcane/tests/test_ltx25_video_vae_cpu.cpp -o test_ltx25_video_vae_cpu
//
// Without arguments it needs no other file. Optional:
//   --schema FILE          also checks a header: a checkpoint, or a JSON dump {"metadata": {...}, "tensors": [...]}
//   --write-synthetic DIR  writes small synthetic checkpoints, their inputs and this code's outputs (raw FP32), so that
//                          ComfyUI's own module can be run on them
//   --compare A B          relative L2 distance of two raw FP32 files
//
// The CPU reference is checked against `lit`, a second implementation in FP64 that transcribes na_diffusion_decoder.py, na.py,
// rope.py and get_timestep_embedding one operation at a time. It shares no code with the header. The GPU kernels are not
// compiled here, but the packing, window, RoPE, shuffle and patch rules they use are.
#include "ltx25_video_vae.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>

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
// Files under construction
// ---------------------------------------------------------------------------------------------------------------------
// Owns a new file from the moment it exists: closed and, unless kept, removed on every path.
struct NewFile {
    int fd;
    std::string path;
    bool keep = false;
    NewFile(int f, std::string&& p) noexcept : fd(f), path(std::move(p)) {}
    ~NewFile() {
        if (fd >= 0) ::close(fd);
        if (!keep && !path.empty()) ::unlink(path.c_str());
    }
    NewFile(const NewFile&) = delete;
    NewFile& operator=(const NewFile&) = delete;

    void write(const char* p, size_t n) {
        while (n > 0) {
            const ssize_t w = ::write(fd, p, n);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
            p += w;
            n -= static_cast<size_t>(w);
        }
    }
    void close() {
        const int rc = ::close(std::exchange(fd, -1));
        if (rc != 0) throw std::runtime_error("cannot close " + path + ": " + std::strerror(errno));
    }
};

struct TempFile {
    std::string path;
    // Sparse up to `size` bytes when that is larger than the content.
    explicit TempFile(const std::string& content, uint64_t size = 0) {
        std::string name = (std::filesystem::temp_directory_path() / "ltx25_videovae_XXXXXX").string();
        const int raw = ::mkstemp(name.data());
        if (raw < 0) throw std::runtime_error("mkstemp failed");
        NewFile f(raw, std::move(name));
        f.write(content.data(), content.size());
        if (size > content.size() && ::ftruncate(f.fd, static_cast<off_t>(size)) != 0) throw std::runtime_error("cannot resize " + f.path);
        f.close();
        f.keep = true;
        path = std::move(f.path);
    }
    ~TempFile() { if (!path.empty()) ::unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

static void export_file(const std::string& dir, const std::string& name, const void* p, size_t n) {
    std::string full = (std::filesystem::path(dir) / name).string();
    const int raw = ::open(full.c_str(), O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC, 0600);
    if (raw < 0) throw std::runtime_error("refusing to overwrite or cannot create " + full + ": " + std::strerror(errno));
    NewFile f(raw, std::move(full));
    f.write(static_cast<const char*>(p), n);
    f.close();
    f.keep = true;
}

// Tensors may have no data: the file is then sparse.
struct Writer {
    std::string entries, data;
    uint64_t size = 0;
    void metadata(const std::string& value) {
        std::string escaped;
        for (const unsigned char c : value) {
            if (c == '"' || c == '\\') escaped.push_back('\\');
            if (c < 0x20) throw std::logic_error("control character in test metadata");
            escaped.push_back(static_cast<char>(c));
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
        if (name == e.reshape) std::swap(shape.at(0), shape.at(1));
        if (name == e.zero) shape[0] = 0;
        w.add(name, name == e.retype ? "F32" : "BF16", shape);
    }
    return w.finish();
}

static std::string replaced(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos) throw std::logic_error("bad test edit " + from);
    return s.replace(at, from.size(), to);
}

// ---------------------------------------------------------------------------------------------------------------------
// The published header, written down from the file and not derived from the header under test
// ---------------------------------------------------------------------------------------------------------------------
static const std::string kConfig =
    R"({"vae": {"_class_name": "CausalDiffusionVAE", "dims": 3, "encoder": {"_class_name": "Encoder", "dims": 3, "in_channels": 3, )"
    R"("out_channels": 128, "blocks": [["res_x", {"num_layers": 4}], ["compress_space_res", {"multiplier": 2}]], "patch_size": 4, )"
    R"("latent_log_var": "constant", "norm_layer": "pixel_norm", "base_channels": 128, "spatial_padding_mode": "zeros"}, )"
    R"("decoder": {"_class_name": "NADiffusionDecoder", "in_channels": 128, "out_channels": 3, "patch_size": 4, "head_dim": 64, )"
    R"("stage_channels": [2048, 1024, 512, 512, 256], "stage_depths": [4, 6, 4, 2, 8], )"
    R"("stage_kernels": [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]], )"
    R"("upsamples": [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 2]], "spatial_padding_mode": "zeros", )"
    R"("resampler_kind": "linear", "stage5_kernel": [11, 11, 11], "timestep_scale_multiplier": 1000.0, "default_num_inference_steps": 1}, )"
    R"("model_output_type": "x0", "spatial_padding_mode": "zeros"}})";

static std::vector<std::string> published() {
    std::vector<std::string> l = {
        "per_channel_statistics.mean-of-means 128", "per_channel_statistics.std-of-means 128", "decoder.type_emb 128",
        "decoder.conv_in.weight 2048x128", "decoder.conv_in.bias 2048",
        "decoder.upsamples.0.proj.weight 4096x2048", "decoder.upsamples.0.proj.bias 4096",
        "decoder.upsamples.1.proj.weight 1024x1024", "decoder.upsamples.1.proj.bias 1024",
        "decoder.upsamples.2.proj.weight 4096x512", "decoder.upsamples.2.proj.bias 4096",
        "decoder.upsamples.3.proj.weight 2048x512", "decoder.upsamples.3.proj.bias 2048",
        "decoder.t_embedder.mlp.0.weight 384x256", "decoder.t_embedder.mlp.0.bias 384",
        "decoder.t_embedder.mlp.2.weight 384x384", "decoder.t_embedder.mlp.2.bias 384",
        "decoder.shared_adaln.proj.weight 1792x384", "decoder.shared_adaln.proj.bias 1792",
        "decoder.conv_in_x_t.weight 256x48", "decoder.conv_in_x_t.bias 256",
        "decoder.norm_out.weight 256", "decoder.conv_out.weight 48x256", "decoder.conv_out.bias 48",
    };
    const auto block = [&](const std::string& p, const std::string& dim, const std::string& qkv, const std::string& hidden) {
        for (const std::string& t : {"norm1.weight " + dim, "norm2.weight " + dim, "attn.qkv.weight " + qkv + "x" + dim, "attn.qkv.bias " + qkv,
                                     std::string("attn.q_norm.weight 64"), std::string("attn.k_norm.weight 64"), "attn.proj.weight " + dim + "x" + dim,
                                     "attn.proj.bias " + dim, "mlp.w_up.weight " + hidden + "x" + dim, "mlp.w_gate.weight " + hidden + "x" + dim,
                                     "mlp.w_down.weight " + dim + "x" + hidden})
            l.push_back(p + t);
    };
    struct Stage {
        int depth;
        const char *dim, *qkv, *hidden;
    };
    int s = 0;
    for (const Stage& st : {Stage{4, "2048", "6144", "8192"}, Stage{6, "1024", "3072", "4096"}, Stage{4, "512", "1536", "2048"}, Stage{2, "512", "1536", "2048"}}) {
        for (int n = 0; n < st.depth; ++n) block("decoder.det_stages." + std::to_string(s) + "." + std::to_string(n) + ".", st.dim, st.qkv, st.hidden);
        ++s;
    }
    for (int n = 0; n < 8; ++n) {
        const std::string p = "decoder.diff_blocks." + std::to_string(n) + ".";
        block(p, "256", "768", "1024");
        l.push_back(p + "context_proj.weight 256x256");
        l.push_back(p + "context_proj.bias 256");
        l.push_back(p + "scale_shift_table 7x256");
    }
    for (int i = 0; i < 84; ++i) l.push_back("encoder.any_" + std::to_string(i) + " 3x4");      // must be skipped
    return l;
}

static void test_schema() {
    const Ltx25VideoVaeConfig c;
    const auto temp = sparse_checkpoint(published(), {}, kConfig);
    const SingleSafetensorsFile f(temp->path);
    const Ltx25FileReport r = check_ltx25_video_vae_schema(f, c);
    CHECK(f.tensors().size() == 396 && r.tensors == 312 && r.ignored == 84);
    CHECK(r.bytes == 834267488 + 512);          // the decoder and the statistics, as in Ltx25DitConfig::video_vae_bytes
    CHECK(ltx25_video_vae_tensors(c).size() == 312);

    const auto with = [&](const Edits& e) { return check_ltx25_video_vae_schema(SingleSafetensorsFile(sparse_checkpoint(published(), e)->path), c).tensors; };
    CHECK(with({.drop = "encoder.any_7"}) == 312);
    CHECK_THROWS(std::runtime_error, ": not the expected LTX 2.5 video VAE decoder, 1 problem(s):\n  missing tensor decoder.type_emb", with({.drop = "decoder.type_emb"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  missing tensor per_channel_statistics.std-of-means", with({.drop = "per_channel_statistics.std-of-means"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  missing tensor decoder.diff_blocks.7.scale_shift_table", with({.drop = "decoder.diff_blocks.7.scale_shift_table"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor decoder.det_stages.0.4.norm1.weight", with({.extra = "decoder.det_stages.0.4.norm1.weight"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor encoders.x", with({.extra = "encoders.x"}));
    CHECK_THROWS(std::runtime_error, "1 problem(s):\n  unexpected tensor decoder.det_stages.0.0.mlp.w_up.bias", with({.extra = "decoder.det_stages.0.0.mlp.w_up.bias"}));
    CHECK_THROWS(std::runtime_error, "decoder.diff_blocks.0.scale_shift_table has shape [256, 7], expected [7, 256]", with({.reshape = "decoder.diff_blocks.0.scale_shift_table"}));
    CHECK_THROWS(std::runtime_error, "decoder.conv_out.weight has shape [256, 48], expected [48, 256]", with({.reshape = "decoder.conv_out.weight"}));
    CHECK_THROWS(std::runtime_error, "decoder.det_stages.1.5.attn.qkv.weight has shape [1024, 3072], expected [3072, 1024]", with({.reshape = "decoder.det_stages.1.5.attn.qkv.weight"}));
    CHECK_THROWS(std::runtime_error, "decoder.norm_out.weight has shape [0], expected [256]", with({.zero = "decoder.norm_out.weight"}));
    CHECK_THROWS(std::runtime_error, "decoder.det_stages.3.1.attn.q_norm.weight has dtype F32, expected BF16", with({.retype = "decoder.det_stages.3.1.attn.q_norm.weight"}));
}

static void test_metadata() {
    const auto read = [](const std::string& config) { return ltx25_video_vae_config_from_metadata(SingleSafetensorsFile(sparse_checkpoint({"x 1"}, {}, config)->path)); };
    const auto edited = [&](const std::string& from, const std::string& to) { return read(replaced(kConfig, from, to)); };
    const Ltx25VideoVaeConfig d, m = read(kConfig);
    CHECK(m.in_channels == 128 && m.out_channels == 3 && m.patch_size == 4 && m.head_dim == 64 && m.t_emb_dim == 384);
    CHECK(m.stage_channels == d.stage_channels && m.stage_depths == d.stage_depths && m.stage_kernels == d.stage_kernels && m.upsamples == d.upsamples);
    CHECK(m.stage5_kernel == d.stage5_kernel && m.inference_steps == 1 && m.timestep_scale == 1000.0 && m.output == Ltx25VaeOutput::X0);
    CHECK(m.trailing_frames() == 2 && m.temporal_upscale() == 8 && m.noised_channels() == 48 && m.noised_stride() == 64);
    CHECK(edited("\"x0\"", "\"v\"").output == Ltx25VaeOutput::V);
    CHECK(edited("_steps\": 1", "_steps\": 4").inference_steps == 4);
    CHECK(edited("1000.0", "500").timestep_scale == 500.0);
    CHECK(edited("\"head_dim\": 64", "\"head_dim\": 64, \"t_emb_dim\": 512").t_emb_dim == 512);
    CHECK(edited("stage5_kernel\": [11, 11, 11]", "stage5_kernel\": [5, 7, 9]").stage5_kernel == (std::array<int, 3>{5, 7, 9}));

    CHECK_THROWS(std::runtime_error, "video.vae config: _class_name has an unsupported value", edited("CausalDiffusionVAE", "CausalVideoAutoencoder"));
    CHECK_THROWS(std::runtime_error, "video.vae.decoder config: _class_name has an unsupported value", edited("NADiffusionDecoder", "Decoder"));
    CHECK_THROWS(std::runtime_error, "video.vae.decoder config: resampler_kind has an unsupported value", edited("\"linear\"", "\"conv\""));
    CHECK_THROWS(std::runtime_error, "video.vae.decoder config: spatial_padding_mode has an unsupported value",
                 edited("\"zeros\", \"resampler_kind\"", "\"reflect\", \"resampler_kind\""));
    CHECK_THROWS(std::runtime_error, "video.vae config: spatial_padding_mode has an unsupported value", edited("\"x0\", \"spatial_padding_mode\": \"zeros\"", "\"x0\", \"spatial_padding_mode\": \"reflect\""));
    CHECK_THROWS(std::runtime_error, "video.vae config: only dims 3 is supported", edited("\"dims\": 3", "\"dims\": 2"));
    CHECK_THROWS(std::runtime_error, "video.vae config: model_output_type must be x0 or v", edited("\"x0\"", "\"eps\""));
    CHECK_THROWS(std::runtime_error, "model_output_type is missing", edited("\"model_output_type\": \"x0\", ", ""));
    CHECK_THROWS(std::runtime_error, "resampler_kind is missing", edited("\"resampler_kind\": \"linear\", ", ""));
    CHECK_THROWS(std::runtime_error, "default_num_inference_steps is out of range", edited("_steps\": 1", "_steps\": 0"));
    CHECK_THROWS(std::runtime_error, "stage_kernels needs three integers", edited("[[3, 7, 7], [3, 7, 7]", "[[3, 7], [3, 7, 7]"));
    CHECK_THROWS(std::runtime_error, "upsamples needs", edited("[[1, 2, 2], 2]", "[[1, 2, 2]]"));
    CHECK_THROWS(std::runtime_error, "upsamples needs", edited("[[1, 2, 2], 2]", "[[1, 2, 2], 0]"));
    CHECK_THROWS(std::runtime_error, "timestep_scale_multiplier is missing", edited("1000.0", "\"1000\""));
    CHECK_THROWS(std::runtime_error, "vae is missing", read("{\"audio_vae\": {}}"));
    CHECK_THROWS(std::runtime_error, "decoder is missing", read(replaced(kConfig, "\"decoder\"", "\"other\"")));
    CHECK_THROWS(std::invalid_argument, "one entry per upsample plus one", edited("[4, 6, 4, 2, 8]", "[4, 6, 4, 2]"));
    CHECK_THROWS(std::invalid_argument, "channels of the next stage", edited("[[1, 2, 2], 2]", "[[1, 2, 2], 4]"));
    CHECK_THROWS(std::runtime_error, "no config metadata", ltx25_video_vae_config_from_metadata(SingleSafetensorsFile(sparse_checkpoint({"x 1"})->path)));
    CHECK_THROWS(std::runtime_error, "JSON", read("{\"vae\": "));

    const auto config = [](auto&& edit) {
        Ltx25VideoVaeConfig e;
        edit(e);
        e.validate();
        return 0;
    };
    CHECK_THROWS(std::invalid_argument, "head_dim", config([](auto& e) { e.head_dim = 24; }));
    CHECK_THROWS(std::invalid_argument, "head_dim", config([](auto& e) { e.head_dim = 0; }));
    CHECK_THROWS(std::invalid_argument, "head_dim", config([](auto& e) { e.head_dim = 512; }));
    CHECK_THROWS(std::invalid_argument, "multiples of head_dim", config([](auto& e) { e.head_dim = 48; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = 0.0f; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = -1e-6f; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = NAN; }));
    CHECK_THROWS(std::invalid_argument, "norm_eps", config([](auto& e) { e.norm_eps = INFINITY; }));
    CHECK_THROWS(std::invalid_argument, "timestep_scale", config([](auto& e) { e.timestep_scale = INFINITY; }));
    CHECK_THROWS(std::invalid_argument, "steps", config([](auto& e) { e.inference_steps = 0; }));
    CHECK_THROWS(std::invalid_argument, "attention kernels", config([](auto& e) { e.stage5_kernel[1] = 0; }));
    CHECK_THROWS(std::invalid_argument, "strides", config([](auto& e) { e.upsamples[0].stride[0] = 0; }));
    CHECK_THROWS(std::invalid_argument, "patch_size", config([](auto& e) { e.patch_size = 0; }));
    CHECK_THROWS(std::invalid_argument, "1 to 8 upsamples", config([](auto& e) { e.upsamples.clear(); }));
}

// ---------------------------------------------------------------------------------------------------------------------
// lit: the Python modules, literally
// ---------------------------------------------------------------------------------------------------------------------
namespace lit {

using Weights = std::unordered_map<std::string, std::vector<float>>;

// Every PyTorch BF16 op writes its result as BF16.
static bool g_bf16 = false;
static double written(double x) { return g_bf16 ? round_bf16(static_cast<float>(x)) : x; }

struct Grid {           // batch 1, channels last: [t][h][w][c]
    int t = 0, h = 0, w = 0, c = 0;
    std::vector<double> v;
    Grid(int t_, int h_, int w_, int c_) : t(t_), h(h_), w(w_), c(c_), v(static_cast<size_t>(t_ * h_ * w_ * c_)) {}
    double& at(int i, int j, int k, int l) { return v[static_cast<size_t>(((i * h + j) * w + k) * c + l)]; }
    double at(int i, int j, int k, int l) const { return v[static_cast<size_t>(((i * h + j) * w + k) * c + l)]; }
};
struct Video {          // batch 1, [c][f][h][w]
    int c = 0, f = 0, h = 0, w = 0;
    std::vector<double> v;
    Video(int c_, int f_, int h_, int w_) : c(c_), f(f_), h(h_), w(w_), v(static_cast<size_t>(c_ * f_ * h_ * w_)) {}
    double& at(int i, int j, int k, int l) { return v[static_cast<size_t>(((i * f + j) * h + k) * w + l)]; }
    double at(int i, int j, int k, int l) const { return v[static_cast<size_t>(((i * f + j) * h + k) * w + l)]; }
};

// rearrange(x, "b c (f p) (h q) (w r) -> b (c p r q) f h w")
static Video patchify(const Video& x, int patch_size_hw, int patch_size_t) {
    const int p = patch_size_t, q = patch_size_hw, r = patch_size_hw;
    Video y(x.c * p * r * q, x.f / p, x.h / q, x.w / r);
    for (int c = 0; c < x.c; ++c)
        for (int ip = 0; ip < p; ++ip)
            for (int ir = 0; ir < r; ++ir)
                for (int iq = 0; iq < q; ++iq)
                    for (int f = 0; f < y.f; ++f)
                        for (int h = 0; h < y.h; ++h)
                            for (int w = 0; w < y.w; ++w) y.at(((c * p + ip) * r + ir) * q + iq, f, h, w) = x.at(c, f * p + ip, h * q + iq, w * r + ir);
    return y;
}
static Video unpatchify(const Video& x, int patch_size_hw, int patch_size_t) {
    const int p = patch_size_t, q = patch_size_hw, r = patch_size_hw;
    Video y(x.c / (p * r * q), x.f * p, x.h * q, x.w * r);
    for (int c = 0; c < y.c; ++c)
        for (int f = 0; f < y.f; ++f)
            for (int h = 0; h < y.h; ++h)
                for (int w = 0; w < y.w; ++w) y.at(c, f, h, w) = x.at(((c * p + f % p) * r + w % r) * q + h % q, f / p, h / q, w / r);
    return y;
}

static std::vector<int> default_rope_dim_split(int head_dim) {
    int d_t = head_dim / 4 / 2 * 2;
    int d_hw = (head_dim - d_t) / 2;
    if (d_hw % 2 != 0) {
        d_t -= 2;
        d_hw = (head_dim - d_t) / 2;
    }
    return {d_t, d_hw, d_hw};
}

static std::vector<float> rope_inv_freqs(int dim, double base) {
    std::vector<float> out;
    for (int i = 0; i < dim; i += 2) out.push_back(static_cast<float>(1.0 / std::pow(base, static_cast<double>(i) / dim)));
    return out;
}

// _rope_matrices_slice for one token: [hd/2][2][2], row major. The tables are FP32.
static std::vector<double> rope_matrices(int head_dim, double base, int t, int h, int w) {
    std::vector<double> m;
    const std::vector<int> split = default_rope_dim_split(head_dim);
    const int pos[3] = {t, h, w};
    for (size_t axis = 0; axis < 3; ++axis)
        for (const float inv : rope_inv_freqs(split[axis], base)) {
            const float ang = static_cast<float>(pos[axis]) * inv;
            const float c = std::cos(ang), s = std::sin(ang);
            for (const float e : {c, -s, s, c}) m.push_back(e);
        }
    return m;
}

static std::pair<std::vector<int>, std::vector<int>> window_bounds(int length, int kernel) {
    std::vector<int> starts, ends;
    kernel = std::min(kernel, length);
    const int lo = length - kernel, half = kernel / 2;
    for (int i = 0; i < length; ++i) {
        const int s = std::min(std::max(i - half, 0), lo);
        starts.push_back(s);
        ends.push_back(s + kernel);
    }
    return {starts, ends};
}

// q, k, v [t][h][w][nh * hd]; scale 1. Every key is visited and masked, as the additive mask does.
static Grid na3d(const Grid& q, const Grid& k, const Grid& v, const std::array<int, 3>& kernel, int nh) {
    const int hd = q.c / nh;
    const auto bt = window_bounds(q.t, kernel[0]), bh = window_bounds(q.h, kernel[1]), bw = window_bounds(q.w, kernel[2]);
    const auto visible = [](const std::pair<std::vector<int>, std::vector<int>>& b, int query, int key) {
        return key >= b.first[static_cast<size_t>(query)] && key < b.second[static_cast<size_t>(query)];
    };
    Grid out(q.t, q.h, q.w, q.c);
    for (int t = 0; t < q.t; ++t)
        for (int h = 0; h < q.h; ++h)
            for (int w = 0; w < q.w; ++w)
                for (int n = 0; n < nh; ++n) {
                    std::vector<double> scores;
                    std::vector<std::array<int, 3>> keys;
                    for (int kt = 0; kt < q.t; ++kt)
                        for (int kh = 0; kh < q.h; ++kh)
                            for (int kw = 0; kw < q.w; ++kw) {
                                if (!visible(bt, t, kt) || !visible(bh, h, kh) || !visible(bw, w, kw)) continue;
                                double s = 0.0;
                                for (int d = 0; d < hd; ++d) s += q.at(t, h, w, n * hd + d) * k.at(kt, kh, kw, n * hd + d);
                                scores.push_back(s);
                                keys.push_back({kt, kh, kw});
                            }
                    const double top = *std::max_element(scores.begin(), scores.end());
                    double sum = 0.0;
                    for (double& s : scores) sum += s = std::exp(s - top);
                    for (int d = 0; d < hd; ++d) {
                        double a = 0.0;
                        for (size_t j = 0; j < keys.size(); ++j) a += scores[j] / sum * v.at(keys[j][0], keys[j][1], keys[j][2], n * hd + d);
                        out.at(t, h, w, n * hd + d) = written(a);
                    }
                }
    return out;
}

static std::vector<double> get_timestep_embedding(double timestep, int embedding_dim, bool flip_sin_to_cos, double downscale_freq_shift, double scale) {
    const int half_dim = embedding_dim / 2;
    std::vector<double> sin, cos;
    for (int i = 0; i < half_dim; ++i) {
        const double emb = scale * timestep * std::exp(-std::log(10000.0) * i / (half_dim - downscale_freq_shift));
        sin.push_back(std::sin(emb));
        cos.push_back(std::cos(emb));
    }
    std::vector<double> out = flip_sin_to_cos ? cos : sin;
    const std::vector<double>& rest = flip_sin_to_cos ? sin : cos;
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
}

struct Decoder {
    const Weights& weights;
    int patch_size, head_dim;
    std::vector<int> stage_channels, stage_depths;
    std::vector<std::array<int, 3>> stage_kernels;
    std::vector<std::pair<std::array<int, 3>, int>> up;
    std::array<int, 3> stage5_kernel;
    int default_num_inference_steps;
    double timestep_scale_multiplier;
    std::string model_output_type;

    const std::vector<float>& w(const std::string& name) const { return weights.at("decoder." + name); }

    std::vector<double> linear(const std::string& name, const std::vector<double>& x, bool bias = true) const {
        const std::vector<float>& m = w(name + ".weight");
        const size_t in = x.size(), out = m.size() / in;
        if (m.size() != in * out || (bias && w(name + ".bias").size() != out)) throw std::logic_error("lit: size of " + name);
        std::vector<double> y(out);
        for (size_t o = 0; o < out; ++o) {
            double s = bias ? w(name + ".bias")[o] : 0.0;
            for (size_t i = 0; i < in; ++i) s += double{m[o * in + i]} * x[i];
            y[o] = written(s);
        }
        return y;
    }
    // fn(vector of a token) -> vector of a token
    template <class Fn>
    static Grid map(const Grid& x, Fn&& fn) {
        Grid y(x.t, x.h, x.w, 0);
        for (size_t i = 0; i < x.v.size(); i += static_cast<size_t>(x.c)) {
            const std::vector<double> r = fn(std::vector<double>(x.v.begin() + static_cast<std::ptrdiff_t>(i), x.v.begin() + static_cast<std::ptrdiff_t>(i) + x.c));
            y.v.insert(y.v.end(), r.begin(), r.end());
            y.c = static_cast<int>(r.size());
        }
        return y;
    }
    static Grid add(Grid x, const Grid& y) {
        if (x.v.size() != y.v.size()) throw std::logic_error("lit: add");
        for (size_t i = 0; i < x.v.size(); ++i) x.v[i] = written(x.v[i] + y.v[i]);
        return x;
    }
    static std::vector<double> silu(std::vector<double> x) {
        for (double& e : x) e = written(e / (1.0 + std::exp(-e)));
        return x;
    }
    static std::vector<double> rms_norm(std::vector<double> x, const std::vector<double>& weight) {
        double mean = 0.0;
        for (const double e : x) mean += e * e / static_cast<double>(x.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = written(x[i] / std::sqrt(mean + 1e-6) * weight.at(i));
        return x;
    }
    std::vector<double> norm(const std::string& name, const std::vector<double>& x) const { return rms_norm(x, std::vector<double>(w(name).begin(), w(name).end())); }

    using Pre = std::function<std::vector<double>(const std::vector<double>&)>;

    Grid attention(const std::string& p, const Grid& x, const std::array<int, 3>& kernel, const Pre& pre) const {
        const int num_heads = x.c / head_dim;
        const double scale = std::pow(head_dim, -0.5);
        std::vector<double> q_weight, k_weight;
        for (const float e : w(p + "q_norm.weight")) q_weight.push_back(written(e * scale));
        for (const float e : w(p + "k_norm.weight")) k_weight.push_back(e);
        Grid q(x.t, x.h, x.w, x.c), k = q, v = q;
        for (int t = 0; t < x.t; ++t)
            for (int h = 0; h < x.h; ++h)
                for (int wd = 0; wd < x.w; ++wd) {
                    std::vector<double> token;
                    for (int c = 0; c < x.c; ++c) token.push_back(x.at(t, h, wd, c));
                    const std::vector<double> qkv = linear(p + "qkv", pre(token));
                    const std::vector<double> freqs = rope_matrices(head_dim, 10000.0, t, h, wd);
                    for (int n = 0; n < num_heads; ++n) {
                        const auto rms_rope = [&](int chunk, const std::vector<double>& weight, Grid& out) {
                            const auto from = qkv.begin() + chunk * x.c + n * head_dim;
                            const std::vector<double> a = rms_norm({from, from + head_dim}, weight);
                            for (int i = 0; i < head_dim / 2; ++i)
                                for (int row = 0; row < 2; ++row)
                                    out.at(t, h, wd, n * head_dim + 2 * i + row) =
                                        written(freqs[static_cast<size_t>(i * 4 + row * 2)] * a[static_cast<size_t>(2 * i)] +
                                                freqs[static_cast<size_t>(i * 4 + row * 2 + 1)] * a[static_cast<size_t>(2 * i + 1)]);
                        };
                        rms_rope(0, q_weight, q);
                        rms_rope(1, k_weight, k);
                    }
                    for (int c = 0; c < x.c; ++c) v.at(t, h, wd, c) = qkv[static_cast<size_t>(2 * x.c + c)];
                }
        return map(na3d(q, k, v, kernel, num_heads), [&](const std::vector<double>& t) { return linear(p + "proj", t); });
    }
    Grid mlp(const std::string& p, const Grid& x, const Pre& pre) const {
        return map(x, [&](const std::vector<double>& token) {
            const std::vector<double> sl = pre(token), up_ = linear(p + "w_up", sl, false);
            std::vector<double> y = silu(linear(p + "w_gate", sl, false));
            for (size_t i = 0; i < y.size(); ++i) y[i] = written(y[i] * up_[i]);
            return linear(p + "w_down", y, false);
        });
    }

    Grid upsample(int stage, const Grid& x, bool drop_leading_frame) const {
        const auto [p1, p2, p3] = up[static_cast<size_t>(stage)].first;
        const Grid y = map(x, [&](const std::vector<double>& t) { return linear("upsamples." + std::to_string(stage) + ".proj", t); });
        const int channels = y.c / (p1 * p2 * p3), skip = p1 == 2 && drop_leading_frame ? 1 : 0;
        Grid out(x.t * p1 - skip, x.h * p2, x.w * p3, channels);
        // "b t h w (c p1 p2 p3) -> b (t p1) (h p2) (w p3) c"
        for (int t = 0; t < x.t; ++t)
            for (int h = 0; h < x.h; ++h)
                for (int wd = 0; wd < x.w; ++wd)
                    for (int c = 0; c < channels; ++c)
                        for (int a = 0; a < p1; ++a)
                            for (int b = 0; b < p2; ++b)
                                for (int d = 0; d < p3; ++d)
                                    if (t * p1 + a >= skip) out.at(t * p1 + a - skip, h * p2 + b, wd * p3 + d, c) = y.at(t, h, wd, c * p1 * p2 * p3 + a * p2 * p3 + b * p3 + d);
        return out;
    }

    Grid forward_pre_diffusion(const Video& z, bool drop_leading_frame, bool pad_trailing) const {
        const int n = pad_trailing ? stage_kernels[0][0] / 2 * 2 : 0;
        Grid x(z.f + n, z.h, z.w, z.c);
        for (int t = 0; t < x.t; ++t)
            for (int h = 0; h < x.h; ++h)
                for (int wd = 0; wd < x.w; ++wd)
                    for (int c = 0; c < x.c; ++c) x.at(t, h, wd, c) = z.at(c, std::min(t, z.f - 1), h, wd);
        x = map(x, [&](const std::vector<double>& t) { return linear("conv_in", t); });
        int temporal_upscale = 1;
        for (size_t s = 0; s < up.size(); ++s) {
            for (int b = 0; b < stage_depths[s]; ++b) {
                const std::string p = "det_stages." + std::to_string(s) + "." + std::to_string(b) + ".";
                x = add(x, attention(p + "attn.", x, stage_kernels[s], [&](const std::vector<double>& t) { return norm(p + "norm1.weight", t); }));
                x = add(x, mlp(p + "mlp.", x, [&](const std::vector<double>& t) { return norm(p + "norm2.weight", t); }));
            }
            x = upsample(static_cast<int>(s), x, drop_leading_frame);
            temporal_upscale *= up[s].first[0];
        }
        x.t -= n * temporal_upscale;
        x.v.resize(static_cast<size_t>(x.t * x.h * x.w * x.c));
        return x;
    }

    std::vector<std::vector<double>> modulation(double t) const {       // 7 chunks
        std::vector<double> emb = get_timestep_embedding(timestep_scale_multiplier * t, 256, true, 0.0, 1.0);
        for (double& e : emb) e = written(e);
        const std::vector<double> h = linear("shared_adaln.proj", silu(linear("t_embedder.mlp.2", silu(linear("t_embedder.mlp.0", emb)))));
        std::vector<std::vector<double>> chunks;
        const std::ptrdiff_t dim = static_cast<std::ptrdiff_t>(h.size() / 7);
        for (std::ptrdiff_t i = 0; i < 7; ++i) chunks.emplace_back(h.begin() + i * dim, h.begin() + (i + 1) * dim);
        return chunks;
    }

    Video forward_diff_step(const Grid& context, const Video& x_t, double t) const {
        const Video patches = patchify(x_t, patch_size, 1);
        Grid x(patches.f, patches.h, patches.w, patches.c);
        for (int f = 0; f < x.t; ++f)
            for (int h = 0; h < x.h; ++h)
                for (int wd = 0; wd < x.w; ++wd)
                    for (int c = 0; c < x.c; ++c) x.at(f, h, wd, c) = patches.at(c, f, h, wd);
        x = map(x, [&](const std::vector<double>& token) { return linear("conv_in_x_t", token); });
        const std::vector<std::vector<double>> mod = modulation(t);
        for (int b = 0; b < stage_depths.back(); ++b) {
            const std::string p = "diff_blocks." + std::to_string(b) + ".";
            const std::vector<float>& table = w(p + "scale_shift_table");
            const auto param = [&](size_t i) {
                std::vector<double> r = mod[i];
                for (size_t d = 0; d < r.size(); ++d) r[d] = written(r[d] + table[i * r.size() + d]);
                return r;
            };
            const std::vector<double> scale_msa = param(0), shift_msa = param(1), scale_mlp = param(3), shift_mlp = param(4);
            const auto modulate = [](std::vector<double> s, const std::vector<double>& scale, const std::vector<double>& shift) {
                for (size_t d = 0; d < s.size(); ++d) s[d] = written(written(s[d] * written(1.0 + scale[d])) + shift[d]);
                return s;
            };
            x = add(x, map(context, [&](const std::vector<double>& c) { return linear(p + "context_proj", c); }));
            x = add(x, attention(p + "attn.", x, stage5_kernel, [&](const std::vector<double>& s) { return modulate(norm(p + "norm1.weight", s), scale_msa, shift_msa); }));
            x = add(x, mlp(p + "mlp.", x, [&](const std::vector<double>& s) { return modulate(norm(p + "norm2.weight", s), scale_mlp, shift_mlp); }));
        }
        x = map(x, [&](const std::vector<double>& token) { return linear("conv_out", norm("norm_out.weight", token)); });
        Video out(x.c, x.t, x.h, x.w);
        for (int f = 0; f < x.t; ++f)
            for (int h = 0; h < x.h; ++h)
                for (int wd = 0; wd < x.w; ++wd)
                    for (int c = 0; c < x.c; ++c) out.at(c, f, h, wd) = x.at(f, h, wd, c);
        return unpatchify(out, patch_size, 1);
    }

    Video forward(const Video& z, Video x_t, bool drop_leading_frame, bool pad_trailing) const {
        const Grid context = forward_pre_diffusion(z, drop_leading_frame, pad_trailing);
        const int num_steps = default_num_inference_steps;
        std::vector<double> timesteps;          // torch.linspace(1.0, 1.0 / num_steps, num_steps)
        for (int i = 0; i < num_steps; ++i) timesteps.push_back(num_steps == 1 ? 1.0 : 1.0 + (1.0 / num_steps - 1.0) * i / (num_steps - 1));
        for (int i = 0; i < num_steps; ++i) {
            const double t = timesteps[static_cast<size_t>(i)];
            const Video model_out = forward_diff_step(context, x_t, t);
            Video velocity = model_out;
            if (model_output_type == "x0") {
                if (i == num_steps - 1) return model_out;
                for (size_t j = 0; j < velocity.v.size(); ++j) velocity.v[j] = (x_t.v[j] - model_out.v[j]) / t;
            } else if (i == num_steps - 1) {
                for (size_t j = 0; j < velocity.v.size(); ++j) x_t.v[j] = written(x_t.v[j] - t * velocity.v[j]);
                return x_t;
            }
            const double t_next = i + 1 < num_steps ? timesteps[static_cast<size_t>(i + 1)] : 0.0;
            for (size_t j = 0; j < velocity.v.size(); ++j) x_t.v[j] = written(x_t.v[j] - (t - t_next) * velocity.v[j]);
        }
        return x_t;
    }
};

} // namespace lit

// ---------------------------------------------------------------------------------------------------------------------
// Small synthetic checkpoints
// ---------------------------------------------------------------------------------------------------------------------
struct Synthetic {
    Ltx25VideoVaeConfig config;
    std::unique_ptr<TempFile> file;
    lit::Weights weights;
    std::string bytes;
};

static std::string json_list(const std::vector<int>& v) {
    std::string s;
    for (const int e : v) s += (s.empty() ? "[" : ", ") + std::to_string(e);
    return s + "]";
}

static Synthetic synthetic(const Ltx25VideoVaeConfig& c, uint64_t seed) {
    Synthetic s;
    s.config = c;
    std::string kernels, ups;
    for (const auto& k : c.stage_kernels) kernels += (kernels.empty() ? "[" : ", ") + json_list({k[0], k[1], k[2]});
    for (const auto& u : c.upsamples) ups += (ups.empty() ? "[[" : ", [") + json_list({u.stride[0], u.stride[1], u.stride[2]}) + ", " + std::to_string(u.reduction) + "]";
    std::string m = kConfig;
    const auto swap = [&](const std::string& from, const std::string& to) { m = replaced(m, from, to); };
    swap("\"in_channels\": 128, \"out_channels\": 3, \"patch_size\": 4, \"head_dim\": 64",
         "\"in_channels\": " + std::to_string(c.in_channels) + ", \"out_channels\": " + std::to_string(c.out_channels) + ", \"patch_size\": " + std::to_string(c.patch_size) +
             ", \"head_dim\": " + std::to_string(c.head_dim) + ", \"t_emb_dim\": " + std::to_string(c.t_emb_dim));
    swap("[2048, 1024, 512, 512, 256]", json_list(c.stage_channels));
    swap("[4, 6, 4, 2, 8]", json_list(c.stage_depths));
    swap("[[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]]", kernels + "]");
    swap("[[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 2]]", ups + "]");
    swap("\"stage5_kernel\": [11, 11, 11]", "\"stage5_kernel\": " + json_list({c.stage5_kernel[0], c.stage5_kernel[1], c.stage5_kernel[2]}));
    swap("_steps\": 1", "_steps\": " + std::to_string(c.inference_steps));
    if (c.output == Ltx25VaeOutput::V) swap("\"x0\"", "\"v\"");

    Writer w;
    w.metadata(m);
    Rng rng{seed};
    for (const Ltx25NamedTensor& t : ltx25_video_vae_tensors(c)) {
        size_t n = 1;
        for (const int64_t d : t.shape) n *= static_cast<size_t>(d);
        double center = 0.0, spread = 0.3;
        if (t.shape.size() > 1) spread = t.name.ends_with("table") ? 0.4 : std::sqrt(3.0 / static_cast<double>(t.shape[1]));
        else if (t.name.ends_with("_norm.weight")) center = 2.5, spread = 1.0;       // sharp enough that the softmax matters
        else if (t.name.ends_with("weight") || t.name.ends_with("std-of-means")) center = 1.0, spread = 0.5;
        std::vector<float>& v = s.weights[t.name];
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b = f32_to_bf16(static_cast<float>(center + spread * rng.uniform()));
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

static const Ltx25LatentGrid kGrid{2, 2, 3};

// Unequal kernels on every axis, 4, 2, 1 and 1 heads, and the three stride and reduction patterns of the published file.
static Ltx25VideoVaeConfig small_config() {
    Ltx25VideoVaeConfig c;
    c.in_channels = 8;
    c.head_dim = 16;
    c.stage_channels = {64, 32, 16, 16};
    c.stage_depths = {1, 2, 1, 2};
    c.stage_kernels = {{3, 1, 3}, {3, 5, 3}, {5, 3, 5}, {9, 9, 9}};
    c.upsamples = {{{1, 2, 2}, 2}, {{2, 1, 1}, 2}, {{2, 2, 2}, 1}};
    c.stage5_kernel = {5, 3, 7};
    c.t_emb_dim = 24;
    return c;
}
// Heads of 48, an odd number of pairs per 16 lanes; odd patches; three Euler steps.
static Ltx25VideoVaeConfig stepped_config(Ltx25VaeOutput output) {
    Ltx25VideoVaeConfig c;
    c.in_channels = 4;
    c.out_channels = 2;
    c.patch_size = 3;
    c.head_dim = 48;
    c.stage_channels = {96, 48};
    c.stage_depths = {1, 1};
    c.stage_kernels = {{1, 3, 3}, {3, 3, 3}};
    c.upsamples = {{{2, 1, 2}, 2}};
    c.stage5_kernel = {3, 2, 3};
    c.t_emb_dim = 16;
    c.inference_steps = 3;
    c.output = output;
    return c;
}

static std::vector<float> small_latent(const Ltx25VideoVaeConfig& c, const Ltx25LatentGrid& g) { return Rng{21}.floats(g.cells() * static_cast<size_t>(c.in_channels), 2.0); }

static std::vector<double> literal(const Synthetic& s, const std::vector<float>& latent, const std::vector<float>& noise, const Ltx25LatentGrid& g, bool drop, bool pad, bool bf16) {
    const Ltx25VideoVaeConfig& c = s.config;
    lit::Decoder d{s.weights, c.patch_size, c.head_dim, c.stage_channels, c.stage_depths, c.stage_kernels, {}, c.stage5_kernel, c.inference_steps, c.timestep_scale,
                   c.output == Ltx25VaeOutput::V ? "v" : "x0"};
    int h = g.height * c.patch_size, w = g.width * c.patch_size;
    for (const Ltx25VaeUpsample& u : c.upsamples) {
        d.up.push_back({u.stride, u.reduction});
        h *= u.stride[1];
        w *= u.stride[2];
    }
    lit::g_bf16 = bf16;
    lit::Video z(c.in_channels, g.frames, g.height, g.width), x_t(c.out_channels, static_cast<int>(noise.size()) / (c.out_channels * h * w), h, w);
    for (size_t i = 0; i < latent.size(); ++i) z.v[i] = lit::written(latent[i]);
    for (size_t i = 0; i < noise.size(); ++i) x_t.v[i] = lit::written(noise[i]);
    std::vector<double> v = d.forward(z, x_t, drop, pad).v;
    lit::g_bf16 = false;
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------------------------------------------------
static void test_windows() {
    const auto starts = [](int length, int kernel) {
        std::vector<int> s;
        for (int i = 0; i < length; ++i) s.push_back(ltx25_na_window_start(i, std::min(kernel, length), length));
        return s;
    };
    CHECK(starts(8, 3) == (std::vector<int>{0, 0, 1, 2, 3, 4, 5, 5}));             // interior centered, borders shifted inward
    CHECK(starts(6, 5) == (std::vector<int>{0, 0, 0, 1, 1, 1}));
    CHECK(starts(6, 4) == (std::vector<int>{0, 0, 0, 1, 2, 2}));                    // an even kernel leans to the front
    CHECK(starts(5, 5) == std::vector<int>(5, 0));                                  // L == K
    CHECK(starts(4, 11) == std::vector<int>(4, 0));                                 // L < K
    CHECK(starts(1, 3) == std::vector<int>(1, 0));
    bool same = true;
    for (int length = 1; length <= 24; ++length)
        for (int kernel = 1; kernel <= 26; ++kernel) {
            const auto [first, last] = lit::window_bounds(length, kernel);
            same = same && starts(length, kernel) == first;
            for (size_t i = 0; i < first.size(); ++i) same = same && last[i] - first[i] == std::min(kernel, length) && last[i] <= length;
        }
    CHECK(same);

    // Na3dXmx64Kernel: up to a window of 13, one 16-key load holds the windows of 4 neighboring columns, also at the borders.
    bool fits = true;
    for (int width = 1; width <= 40; ++width)
        for (int kernel = 1; kernel <= 13; ++kernel) {
            const std::vector<int> s = starts(width, kernel);
            for (int w = 0; w < width; ++w) {
                const int from = s[static_cast<size_t>(w)] - s[static_cast<size_t>(w / kLtx25Na3dCols * kLtx25Na3dCols)];
                fits = fits && from >= 0 && from + std::min(kernel, width) <= kLtx25Na3dKeys;
            }
        }
    CHECK(fits);
    const Ltx25VaeSlice slice{{7, 5, 6}, 60, 90}, bad_first{{7, 5, 6}, 61, 90}, bad_rows{{7, 5, 6}, 60, 89};
    CHECK(ltx25_na3d_use_xmx(64, 13, slice, 64, 16) && ltx25_na3d_use_xmx(64, 1, slice, 128, 48));
    CHECK(!ltx25_na3d_use_xmx(64, 14, slice, 64, 16) && !ltx25_na3d_use_xmx(128, 11, slice, 64, 16) && !ltx25_na3d_use_xmx(32, 11, slice, 64, 16));
    CHECK(!ltx25_na3d_use_xmx(64, 11, bad_first, 64, 16) && !ltx25_na3d_use_xmx(64, 11, bad_rows, 64, 16));
    CHECK(!ltx25_na3d_use_xmx(64, 11, slice, 32, 16) && !ltx25_na3d_use_xmx(64, 11, slice, 64, 8));
    const Ltx25Na3dGrid odd = ltx25_na3d_grid(4, slice), full = ltx25_na3d_grid(4, Ltx25VaeSlice{{145, 64, 64}, 0, 16384});
    CHECK((odd.global == std::array<size_t, 3>{12, 3, 2}) && (odd.local == std::array<size_t, 3>{1, 1, 2}));
    CHECK((full.global == std::array<size_t, 3>{16, 32, 16}) && (full.local == std::array<size_t, 3>{1, 4, 4}));

    // The attention itself, on grids below, at and above the kernel, with 1 to 4 heads.
    struct Case {
        std::array<int, 3> grid, kernel;
        int heads, head_dim;
    };
    for (const Case& t : {Case{{5, 6, 7}, {3, 3, 5}, 2, 16}, Case{{2, 3, 4}, {3, 3, 5}, 1, 32}, Case{{3, 5, 4}, {3, 5, 4}, 4, 16}, Case{{1, 1, 9}, {11, 11, 11}, 1, 64},
                          Case{{4, 7, 2}, {4, 2, 3}, 3, 48}, Case{{1, 1, 1}, {3, 3, 3}, 1, 16}}) {
        const auto [T, H, W] = t.grid;
        Ltx25VideoVaeConfig c;
        c.head_dim = t.head_dim;
        Ltx25VaeBlock b;
        b.dim = t.heads * t.head_dim;
        b.kernel = t.kernel;
        lit::Grid q(T, H, W, b.dim), k = q, v = q;
        const size_t n = q.v.size();
        Rng rng{static_cast<uint64_t>(T * 100 + H * 10 + W)};
        using Ops = Ltx25VideoVaeCpuOps<float>;
        std::vector<Ops::Pair> qp(n / 2), kp(n / 2), vp(n / 2);
        const auto fill = [&](lit::Grid& g, std::vector<Ops::Pair>& p, double scale) {
            for (size_t i = 0; i < n; ++i) g.v[i] = p[i / 2][i % 2] = static_cast<float>(scale * rng.uniform());
        };
        fill(q, qp, 1.0);
        fill(k, kp, 1.0);
        fill(v, vp, 2.0);
        Ops::Buffers buf;
        buf.q = qp.data();
        buf.k = kp.data();
        buf.v = vp.data();
        std::vector<float> got(n);
        // In two launches when there is more than one frame.
        const size_t frame = static_cast<size_t>(H * W), cut = static_cast<size_t>(T / 2) * frame;
        if (cut) Ops{c}.attention(b, {t.grid, 0, cut}, buf, got.data());
        Ops{c}.attention(b, {t.grid, cut, static_cast<size_t>(T) * frame - cut}, buf, got.data() + cut * static_cast<size_t>(b.dim));
        CHECK(near(got, lit::na3d(q, k, v, t.kernel, t.heads).v, 2e-7));
    }
}

static void test_rope() {
    const auto dims = [](int hd) {
        const auto p = ltx25_vae_rope_pairs(hd);
        return std::vector<int>{static_cast<int>(2 * p[0]), static_cast<int>(2 * p[1]), static_cast<int>(2 * p[2])};
    };
    CHECK(dims(64) == (std::vector<int>{16, 24, 24}));
    CHECK(dims(16) == (std::vector<int>{4, 6, 6}));
    CHECK(dims(48) == (std::vector<int>{12, 18, 18}));
    for (int hd = 16; hd <= 256; hd += 16) CHECK(dims(hd) == lit::default_rope_dim_split(hd) && dims(hd)[0] + dims(hd)[1] + dims(hd)[2] == hd);

    // Table entries against the reference's rotation matrices, for a table larger than the grid.
    const std::array<int, 3> positions = {9, 5, 12};
    for (const int hd : {16, 64, 80}) {
        const std::vector<float> table = ltx25_vae_rope_table(hd, positions, 10000.0);
        const Ltx25VaeRope r = ltx25_vae_rope_layout(hd, positions, table.data());
        bool same = true, unit = true;
        std::vector<char> seen(table.size());
        for (int t = 0; t < 9; ++t)
            for (int h = 0; h < 5; ++h)
                for (int w = 0; w < 12; ++w) {
                    const std::vector<double> m = lit::rope_matrices(hd, 10000.0, t, h, w);
                    for (int p = 0; p < hd / 2; ++p) {
                        const size_t at = r.index(static_cast<uint32_t>(p), static_cast<uint32_t>(t), static_cast<uint32_t>(h), static_cast<uint32_t>(w));
                        const float c = table.at(at), s = table.at(at + 1);
                        seen[at] = seen[at + 1] = 1;
                        const double* e = m.data() + p * 4;
                        same = same && e[0] == c && e[1] == -s && e[2] == s && e[3] == c;
                        unit = unit && std::abs(c * c + s * s - 1.0f) < 1e-6f;
                    }
                }
        CHECK(same && unit && std::count(seen.begin(), seen.end(), 0) == 0);
    }

    // Interleaved pairs: at width position 1, pair 0 of the width axis turns by one radian and mixes elements 2i and 2i + 1.
    Ltx25VideoVaeConfig c;
    c.head_dim = 16;
    const std::vector<float> table = ltx25_vae_rope_table(16, {1, 1, 2}, 10000.0);
    Ltx25VaeBlock b;
    b.dim = 16;
    const std::vector<uint16_t> ones(16, f32_to_bf16(1.0f));
    b.q_norm.w = b.k_norm.w = ones.data();
    std::vector<float> raw(2 * 48, 1.0f);
    for (size_t i = 0; i < 48; ++i) raw[48 + i] = i % 2 == 0 ? 1.0f : 0.0f;      // token 1: (1, 0) pairs
    using Ops = Ltx25VideoVaeCpuOps<float>;
    std::vector<Ops::Pair> q(16), k(16), v(16);
    Ops::Buffers buf;
    buf.q = q.data();
    buf.k = k.data();
    buf.v = v.data();
    buf.rope = ltx25_vae_rope_layout(16, {1, 1, 2}, table.data());
    Ops{c}.split_qkv(b, {{1, 1, 2}, 0, 2}, raw.data(), buf);
    const float root2 = std::sqrt(2.0f);
    CHECK(std::abs(k[8 + 5][0] - root2 * std::cos(1.0f)) < 1e-5f && std::abs(k[8 + 5][1] - root2 * std::sin(1.0f)) < 1e-5f);
    CHECK(std::abs(k[8][0] - root2) < 1e-5f && k[8][1] == 0.0f);                    // the time pairs do not turn
    CHECK(std::abs(q[8 + 5][0] - 0.25f * k[8 + 5][0]) < 1e-6f);                     // head_dim^-0.5 is in Q only
    CHECK(v[8][0] == 1.0f && v[8][1] == 0.0f);
}

static void test_patches() {
    // Channel order (c p r q): the pixel column varies slower than the pixel row.
    CHECK(ltx25_vae_patch_channel(0, 1, 0, 4) == 1 && ltx25_vae_patch_channel(0, 0, 1, 4) == 4);
    CHECK(ltx25_vae_patch_channel(2, 3, 1, 4) == (2 * 4 + 1) * 4 + 3);
    for (const Ltx25VideoVaeConfig& c : {small_config(), stepped_config(Ltx25VaeOutput::X0)}) {
        const Ltx25VideoVaeShape s(c, {2, 3, 35}, true, true);         // wide enough for several runs per line
        std::vector<float> video(s.rgb_elems(c)), back(video.size(), NAN);
        for (size_t i = 0; i < video.size(); ++i) video[i] = static_cast<float>(i);
        lit::Video x(c.out_channels, s.frames, s.height, s.width);
        x.v.assign(video.begin(), video.end());
        const lit::Video want = lit::patchify(x, c.patch_size, 1);
        const size_t stride = static_cast<size_t>(c.noised_stride()), row = static_cast<size_t>(s.width / c.patch_size) * stride;
        const size_t rows = static_cast<size_t>(s.frames) * static_cast<size_t>(s.height / c.patch_size);
        std::vector<float> got(rows * row, NAN);
        const auto source = [&](size_t first, std::span<float> dst) { std::copy_n(video.data() + first, dst.size(), dst.data()); };
        for (size_t r = 0; r < rows; r += 3) ltx25_vae_patchify<float>(c, s, r, std::min<size_t>(3, rows - r), source, got.data() + r * row);
        bool same = want.c == c.noised_channels();
        const size_t cells = want.v.size() / static_cast<size_t>(want.c);
        for (size_t i = 0; i < cells; ++i)
            for (size_t k = 0; k < stride; ++k) same = same && got[i * stride + k] == (k < static_cast<size_t>(want.c) ? want.v[k * cells + i] : 0.0);
        CHECK(same);
        for (size_t r = 0; r < rows; r += 5) ltx25_vae_unpatchify<float>(c, s, r, std::min<size_t>(5, rows - r), got.data() + r * row, back);
        CHECK(back == video);
        CHECK(lit::unpatchify(want, c.patch_size, 1).v == x.v);
    }
}

static void test_timestep() {
    const auto embed = [](float t, size_t n) {
        std::vector<float> e(n);
        ltx25_timestep_embedding(t, e);
        return e;
    };
    const std::vector<float> e = embed(1000.0f, 256);
    // What PyTorch 2.11 returns for t = 1000 in FP32. exp() may differ in the last bit, which 1000 multiplies.
    for (const auto& [i, want] : {std::pair{0, 0x1.1ff026p-1f}, std::pair{1, 0x1.9449f2p-1f}, std::pair{2, 0x1.c27c74p-2f}, std::pair{64, -0x1.ad9ac8p-1f},
                                  std::pair{127, 0x1.fd0beep-1f}, std::pair{128, 0x1.a75cc2p-1f}, std::pair{129, 0x1.3a2828p-1f}, std::pair{192, -0x1.1689fp-1f},
                                  std::pair{255, 0x1.b75008p-4f}})
        CHECK(std::abs(e[static_cast<size_t>(i)] - want) <= 1000.0f * 0x1p-24f);
    // FP64 values of cos and sin of 1000 * 10000^(-i / 128).
    CHECK(std::abs(e[0] - 0.5623790762907029) < 1e-7 && std::abs(e[128] - 0.8268795405320025) < 1e-7);
    CHECK(std::abs(e[64] - std::cos(10.0)) < 2e-6 && std::abs(e[192] - std::sin(10.0)) < 2e-6);
    CHECK(near(e, lit::get_timestep_embedding(1000.0, 256, true, 0.0, 1.0), 3e-5));
    CHECK(near(embed(333.25f, 256), lit::get_timestep_embedding(333.25, 256, true, 0.0, 1.0), 1e-5));
    CHECK(embed(0.0f, 4) == (std::vector<float>{1.0f, 1.0f, 0.0f, 0.0f}));
    CHECK_THROWS(std::invalid_argument, "even", embed(1.0f, 7));
    CHECK_THROWS(std::invalid_argument, "even", embed(1.0f, 0));

    CHECK(ltx25_vae_timestep(0, 1) == 1.0f);
    CHECK(ltx25_vae_timestep(0, 4) == 1.0f && ltx25_vae_timestep(1, 4) == 0.75f && ltx25_vae_timestep(2, 4) == 0.5f && ltx25_vae_timestep(3, 4) == 0.25f);
    CHECK(ltx25_vae_timestep(0, 3) == 1.0f && std::abs(ltx25_vae_timestep(1, 3) - 2.0f / 3.0f) < 1e-7f && ltx25_vae_timestep(2, 3) == static_cast<float>(1.0 / 3.0));

    const Synthetic s = synthetic(small_config(), 5);
    const Ltx25VideoVaeCpuRef ref(SingleSafetensorsFile(s.file->path), s.config);
    const std::vector<float> mod = ltx25_vae_modulation<float>(ref.net(), 1.0f);
    lit::Decoder d{s.weights, 4, 16, {}, {}, {}, {}, {}, 1, 1000.0, "x0"};
    const std::vector<std::vector<double>> chunks = d.modulation(1.0);
    const size_t dim = 16;
    CHECK(mod.size() == 2 * 4 * dim);
    std::vector<double> want;
    for (const std::string block : {"0", "1"})
        for (const size_t chunk : {size_t{0}, size_t{1}, size_t{3}, size_t{4}})
            for (size_t i = 0; i < dim; ++i) want.push_back(chunks[chunk][i] + d.w("diff_blocks." + block + ".scale_shift_table")[chunk * dim + i]);
    CHECK(near(mod, want, 1e-4));
}

static void test_stats() {
    const Synthetic s = synthetic(small_config(), 6);
    const Ltx25VideoVaeCpuRef ref(SingleSafetensorsFile(s.file->path), s.config);
    const Ltx25LatentStats& stats = ref.stats();
    const std::vector<float>&mean = s.weights.at("per_channel_statistics.mean-of-means"), &std = s.weights.at("per_channel_statistics.std-of-means");
    CHECK(stats.mean == mean && stats.std == std);
    const std::vector<float> latent = small_latent(s.config, kGrid);
    std::vector<float> raw(latent.size()), back(latent.size());
    stats.un_normalize(latent, raw);
    const size_t cells = kGrid.cells();
    std::vector<double> want(latent.size());
    for (size_t i = 0; i < latent.size(); ++i) want[i] = double{latent[i]} * std[i / cells] + mean[i / cells];
    CHECK(near(raw, want, 1e-7));
    stats.normalize(raw, back);
    CHECK(near(back, latent, 1e-6));
    back = latent;
    stats.un_normalize(back, back);         // in place
    CHECK(back == raw);
    stats.un_normalize<uint16_t>(latent, back);
    bool same = true;
    for (size_t i = 0; i < latent.size(); ++i) same = same && back[i] == round_bf16(round_bf16(round_bf16(latent[i]) * std[i / cells]) + mean[i / cells]);
    CHECK(same && back != raw && near(back, raw, 1e-2));
    CHECK_THROWS(std::invalid_argument, "wrong size", stats.normalize(std::span(raw).first(7), std::span(back).first(7)), 0);
    CHECK_THROWS(std::invalid_argument, "wrong size", stats.normalize(raw, std::span(back).first(8)), 0);
    CHECK_THROWS(std::invalid_argument, "no statistics", Ltx25LatentStats{}.normalize(raw, back), 0);
}

static void test_noise() {
    std::vector<float> all(100001), part(all.size());
    const Ltx25Noise noise(7);
    noise.fill(0, all);
    for (size_t i = 0, n = 1; i < part.size(); i += n, n = n % 13 + 1) noise.fill(i, std::span(part).subspan(i, std::min(n, part.size() - i)));
    CHECK(part == all);
    double mean = 0.0, var = 0.0, lag = 0.0, fourth = 0.0;
    for (size_t i = 0; i < all.size(); ++i) {
        const double e = all[i];
        mean += e;
        var += e * e;
        fourth += e * e * e * e;
        if (i) lag += e * all[i - 1];
    }
    const double n = static_cast<double>(all.size());
    CHECK(std::abs(mean / n) < 0.015 && std::abs(var / n - 1.0) < 0.02 && std::abs(fourth / n - 3.0) < 0.15 && std::abs(lag / n) < 0.015);
    Ltx25Noise(8).fill(0, part);
    CHECK(part != all);
}

// ---------------------------------------------------------------------------------------------------------------------
// Shapes, limits and card memory
// ---------------------------------------------------------------------------------------------------------------------
static void test_shapes() {
    const Ltx25VideoVaeConfig c;
    const auto shape = [&](Ltx25LatentGrid g, bool drop = true, bool pad = true, int chunk = kLtx25VaeChunkTokens) { return Ltx25VideoVaeShape(c, g, drop, pad, chunk); };
    using G = std::array<int, 3>;
    const Ltx25VideoVaeShape s = shape({19, 8, 8});
    CHECK(s.grid[0] == (G{21, 8, 8}) && s.grid[1] == (G{21, 16, 16}) && s.grid[2] == (G{41, 16, 16}) && s.grid[3] == (G{81, 32, 32}) && s.grid[4] == (G{161, 64, 64}));
    CHECK(s.diffusion_grid() == (G{145, 64, 64}) && s.tokens() == 593920 && s.frames == 145 && s.height == 256 && s.width == 256);
    CHECK(s.step[0] == 21 && s.step[2] == 41 && s.step[3] == 16 && s.step[4] == 4);
    CHECK(s.x[0] == 659456ull * 256 && s.x[1] == 593920ull * 256 && s.pairs == 593920ull * 128 && s.pixels == 593920ull * 64);
    CHECK(shape({19, 8, 8}, true, false).frames == 145);                    // the padding is cropped again
    CHECK(shape({19, 8, 8}, false, true).frames == 152 && shape({19, 8, 8}, false, false).frames == 152);
    CHECK(shape({1, 8, 8}).frames == 1 && shape({1, 8, 8}, false).frames == 8);
    // A tile per launch never splits a frame.
    CHECK(shape({2, 40, 64}).step[4] == 1 && shape({19, 8, 8}, true, true, 1).step[0] == 1);

    CHECK_THROWS(std::invalid_argument, "empty", shape({0, 8, 8}));
    CHECK_THROWS(std::invalid_argument, "empty", shape({1, -8, 8}));
    CHECK_THROWS(std::invalid_argument, "too large", shape({std::numeric_limits<int>::max(), 1, 1}));
    CHECK_THROWS(std::invalid_argument, "too large", shape({1, 1 << 14, 1 << 14}));
    CHECK_THROWS(std::invalid_argument, "too large", shape({1 << 16, 1, 1 << 14}));
    CHECK_THROWS(std::invalid_argument, "too large", shape({600, 8, 8}));       // 2^24 tokens would still fit, 2^31 elements do not
    CHECK_THROWS(std::invalid_argument, "chunk_tokens", shape({1, 8, 8}, true, true, 0));
    CHECK_THROWS(std::invalid_argument, "chunk_tokens", shape({1, 8, 8}, true, true, 1 << 17));
    for (const Ltx25LatentGrid& g : {Ltx25LatentGrid{255, 8, 8}, Ltx25LatentGrid{1, 34, 60}, Ltx25LatentGrid{16, 34, 60}}) {
        std::optional<Ltx25VideoVaeShape> big;
        try {
            big.emplace(shape(g));
        } catch (const std::invalid_argument&) {
        }
        if (!big) continue;
        bool ok = true;
        for (size_t i = 0; i <= 4; ++i) {
            const uint64_t tokens = static_cast<uint64_t>(big->grid[i][0]) * static_cast<uint64_t>(big->grid[i][1]) * static_cast<uint64_t>(big->grid[i][2]);
            ok = ok && tokens <= (1u << 24) && tokens * static_cast<uint64_t>(c.stage_channels[i]) < (uint64_t{1} << 31);
        }
        CHECK(ok);
    }

    // The card's buffers hold every smaller latent with any flags, and refuse larger ones.
    const Ltx25VideoVaeShape cap = ltx25_video_vae_capacity(c, {19, 8, 8});
    for (const bool drop : {false, true})
        for (const bool pad : {false, true}) {
            CHECK(shape({19, 8, 8}, drop, pad).fits(cap) && shape({3, 8, 8}, drop, pad).fits(cap) && shape({19, 5, 7}, drop, pad).fits(cap));
            CHECK(!shape({20, 8, 8}, drop, pad).fits(cap) && !shape({1, 8, 80}, drop, pad).fits(cap));
        }
    // Also where a smaller frame packs chunk_tokens better than the largest one.
    bool all_fit = true;
    for (const int chunk : {1, 100, 5000, kLtx25VaeChunkTokens, 1 << 16}) {
        const Ltx25VideoVaeShape room = ltx25_video_vae_capacity(c, {5, 9, 13}, chunk);
        for (int t = 1; t <= 5; ++t)
            for (int h = 1; h <= 9; ++h)
                for (int w = 1; w <= 13; ++w)
                    for (const bool flag : {false, true}) {
                        const Ltx25VideoVaeShape small = shape({t, h, w}, flag, !flag, chunk);
                        all_fit = all_fit && small.fits(room);
                        for (size_t i = 0; i <= 4; ++i) {       // what one launch of the graph really writes
                            const uint64_t dim = static_cast<uint64_t>(c.stage_channels[i]), n = static_cast<uint64_t>(small.step[i] * small.grid[i][1] * small.grid[i][2]);
                            all_fit = all_fit && n * dim * 9 <= small.work && (i == 4 || n * static_cast<uint64_t>(c.upsample_out(static_cast<int>(i))) <= small.work);
                        }
                    }
    }
    CHECK(all_fit);
    const Ltx25VideoVaeMemory exact = plan_ltx25_video_vae(c, s), m = plan_ltx25_video_vae(c, cap);
    CHECK(exact.weights > 832000000 && exact.weights < 836000000);          // the file without the conditioning layers
    CHECK(exact.qkv == 593920ull * 256 * 2 * 3);
    CHECK(exact.total() < m.total() && m.total() < (uint64_t{3} << 30));
    std::printf("[1,128,19,8,8] -> [1,3,145,256,256]: weights %.1f + activations %.1f + QKV %.1f + RoPE %.2f = %.1f MiB; allocated for any frame flags: %.1f MiB\n",
                static_cast<double>(exact.weights) / 1048576.0, static_cast<double>(exact.activations) / 1048576.0, static_cast<double>(exact.qkv) / 1048576.0,
                static_cast<double>(exact.rope) / 1048576.0, static_cast<double>(exact.total()) / 1048576.0, static_cast<double>(m.total()) / 1048576.0);
}

// ---------------------------------------------------------------------------------------------------------------------
// The whole decoder
// ---------------------------------------------------------------------------------------------------------------------
static void test_decoder() {
    const Synthetic s = synthetic(small_config(), 11);
    const SingleSafetensorsFile f(s.file->path);
    const Ltx25VideoVaeConfig read = ltx25_video_vae_config_from_metadata(f);
    CHECK(read.stage_channels == s.config.stage_channels && read.upsamples == s.config.upsamples && read.stage5_kernel == s.config.stage5_kernel && read.t_emb_dim == 24);
    const Ltx25VideoVaeCpuRef ref(f, read);
    CHECK(ref.report().tensors == f.tensors().size() && ref.report().ignored == 0);
    const std::vector<float> latent = small_latent(s.config, kGrid);

    // Every tile of a temporal split: first and last, first, last, middle.
    for (const auto& [drop, pad] : {std::pair{true, true}, std::pair{true, false}, std::pair{false, true}, std::pair{false, false}}) {
        const Ltx25VideoVaeShape shape = ref.shape(kGrid, drop, pad);
        CHECK(shape.frames == (drop ? 5 : 8) && shape.height == 32 && shape.width == 48);
        const std::vector<float> noise = Rng{22}.floats(shape.rgb_elems(s.config), 1.7);
        std::vector<float> fp32(noise.size(), NAN), bf16(noise.size(), NAN);
        ref.forward_with_noise<float>(latent, noise, fp32, kGrid, drop, pad);
        CHECK(near(fp32, literal(s, latent, noise, kGrid, drop, pad, false), 2e-5));
        ref.forward_with_noise(latent, noise, bf16, kGrid, drop, pad);
        const std::vector<double> want = literal(s, latent, noise, kGrid, drop, pad, true);
        // FP32 and FP64 sums round a few values to different BF16 neighbors, which the random weights amplify. The rounding as a
        // whole is several times larger. (PyTorch with contiguous inputs and an FP32 softmax agrees to 5e-4 or bit for bit.)
        const double noise_level = rel_l2(bf16, fp32);
        CHECK(near(bf16, want, 1e-2) && rel_l2(bf16, want) < 0.25 * noise_level);
        CHECK(noise_level > 1e-3 && noise_level < 0.1);                      // the BF16 graph really rounds
        CHECK(std::all_of(bf16.begin(), bf16.end(), [](float v) { return round_bf16(v) == v; }));
        // The size of a launch changes nothing.
        for (const int chunk : {1, 100, 1 << 16}) {
            std::vector<float> again(noise.size());
            Ltx25VideoVaeCpuRef(f, read, chunk).forward_with_noise(latent, noise, again, kGrid, drop, pad);
            CHECK(again == bf16);
        }
    }

    // forward() is forward_with_noise() on the seed's noise.
    const Ltx25VideoVaeShape shape = ref.shape(kGrid);
    std::vector<float> noise(shape.rgb_elems(s.config)), a(noise.size()), b(noise.size());
    Ltx25Noise(1234).fill(0, noise);
    Ltx25VideoVaeTimings timings;
    ref.forward_with_noise(latent, noise, a, kGrid);
    ref.forward(latent, 1234, b, kGrid, true, true, &timings);
    CHECK(a == b);
    CHECK(timings.total_ms > 0.0 && timings.context_ms > 0.0 && timings.diffusion_ms > 0.0 &&
          std::abs(timings.upload_ms + timings.context_ms + timings.diffusion_ms + timings.download_ms - timings.total_ms) < 1e-3 * timings.total_ms + 1e-3);
    ref.forward(latent, 1235, b, kGrid);
    CHECK(a != b);

    CHECK_THROWS(std::invalid_argument, "latent has the wrong size", ref.forward(std::span(latent).first(5), 1, b, kGrid), 0);
    CHECK_THROWS(std::invalid_argument, "noise or the video has the wrong size", ref.forward(latent, 1, std::span(b).first(9), kGrid), 0);
    CHECK_THROWS(std::invalid_argument, "noise or the video has the wrong size", ref.forward_with_noise(latent, std::span(noise).first(9), b, kGrid), 0);
    CHECK_THROWS(std::invalid_argument, "noise or the video has the wrong size", ref.forward(latent, 1, b, kGrid, false), 0);
    CHECK_THROWS(std::invalid_argument, "empty", ref.forward(latent, 1, b, {0, 2, 3}), 0);
    // Metadata-defaulting constructor parses config from file metadata; explicit default config rejects mismatch.
    {
        const Ltx25VideoVaeCpuRef auto_ref(f);
        CHECK(auto_ref.config().stage_channels == read.stage_channels && auto_ref.config().t_emb_dim == read.t_emb_dim);
    }
    CHECK_THROWS(std::runtime_error, "not the expected LTX 2.5 video VAE decoder", Ltx25VideoVaeCpuRef(f, Ltx25VideoVaeConfig{}));
}

static void test_euler() {
    const Ltx25LatentGrid g{3, 2, 2};
    std::vector<float> results[2];
    for (const Ltx25VaeOutput output : {Ltx25VaeOutput::X0, Ltx25VaeOutput::V}) {
        const Synthetic s = synthetic(stepped_config(output), 12);
        const SingleSafetensorsFile f(s.file->path);
        const Ltx25VideoVaeConfig read = ltx25_video_vae_config_from_metadata(f);
        CHECK(read.output == output && read.inference_steps == 3 && read.patch_size == 3 && read.trailing_frames() == 0);
        const Ltx25VideoVaeCpuRef ref(f, read);
        const Ltx25VideoVaeShape shape = ref.shape(g);
        CHECK(shape.frames == 5 && shape.height == 6 && shape.width == 12);
        const std::vector<float> latent = small_latent(read, g), noise = Rng{23}.floats(shape.rgb_elems(read), 1.7);
        std::vector<float> fp32(noise.size()), bf16(noise.size());
        ref.forward_with_noise<float>(latent, noise, fp32, g);
        CHECK(near(fp32, literal(s, latent, noise, g, true, true, false), 3e-5));
        ref.forward_with_noise(latent, noise, bf16, g);
        CHECK(near(bf16, literal(s, latent, noise, g, true, true, true), 1e-2));
        results[output == Ltx25VaeOutput::V] = fp32;

        // One step differs from three, so the loop is really exercised.
        Ltx25VideoVaeConfig one = read;
        one.inference_steps = 1;
        std::vector<float> single(noise.size());
        Ltx25VideoVaeCpuRef(f, one).forward_with_noise<float>(latent, noise, single, g);
        CHECK(rel_l2(single, fp32) > 1e-2);
    }
    CHECK(rel_l2(results[0], results[1]) > 1e-2);
}

// Heads of 64, 128 and 256: the published size and the wide kernel's.
static void test_head_dims() {
    for (const int hd : {64, 128, 256}) {
        Ltx25VideoVaeConfig c;
        c.in_channels = 4;
        c.out_channels = 1;
        c.patch_size = 1;
        c.head_dim = hd;
        c.stage_channels = {hd, hd};
        c.stage_depths = {1, 1};
        c.stage_kernels = {{3, 3, 3}, {3, 3, 3}};
        c.upsamples = {{{2, 1, 1}, 2}};
        c.upsamples[0].reduction = 1;
        c.stage5_kernel = {2, 3, 3};
        c.t_emb_dim = 8;
        const Synthetic s = synthetic(c, 13);
        const Ltx25VideoVaeCpuRef ref(SingleSafetensorsFile(s.file->path), c);
        const Ltx25LatentGrid g{1, 2, 3};
        const std::vector<float> latent = small_latent(c, g), noise = Rng{24}.floats(ref.shape(g).rgb_elems(c), 1.7);
        std::vector<float> got(noise.size());
        ref.forward_with_noise<float>(latent, noise, got, g);
        CHECK(near(got, literal(s, latent, noise, g, true, true, false), 3e-5));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The layers as the card gets them
// ---------------------------------------------------------------------------------------------------------------------
static void test_packed_layers() {
    const Synthetic s = synthetic(small_config(), 14);
    const SingleSafetensorsFile f(s.file->path);
    const Ltx25VideoVaeCpuRef ref(f, s.config);
    const uint64_t bytes = ltx25_video_vae_weight_bytes(s.config, Ltx25ConvLayout::Packed);
    std::vector<uint16_t> arena(static_cast<size_t>(bytes / 2) + 32);
    uint16_t* const base = arena.data() + (64 - reinterpret_cast<uintptr_t>(arena.data()) % 64) % 64 / 2;
    Ltx25VideoVaeNet packed(s.config);
    detail::HostWriter out(base, bytes);
    detail::load_vae_decoder(f, packed, Ltx25ConvLayout::Packed, out);
    CHECK(out.used() == bytes);
    detail::HostWriter tight(base, bytes - 64);
    Ltx25VideoVaeNet other(s.config);
    CHECK_THROWS(std::logic_error, "do not fit", detail::load_vae_decoder(f, other, Ltx25ConvLayout::Packed, tight), 0);
    detail::HostWriter again(base, bytes);
    detail::load_vae_decoder(f, packed, Ltx25ConvLayout::Packed, again);

    std::vector<const Ltx25Conv*> plain;
    std::vector<const Ltx25VaeVector*> vectors;
    Ltx25VideoVaeNet reference = ref.net();
    reference.visit([&](Ltx25Conv& l) { plain.push_back(&l); }, [&](Ltx25VaeVector& v) { vectors.push_back(&v); });
    CHECK(plain.size() == 1 + 4 * 5 + 3 + 1 + 2 * 6 + 1 && vectors.size() == 6 * 4 + 1);
    size_t l = 0, v = 0;
    Rng rng{31};
    packed.visit(
        [&](Ltx25Conv& p) {
            const Ltx25Conv& r = *plain[l++];
            const int rows = 5, K = p.gemm_k(), N = p.gemm_n();
            std::vector<uint16_t> x(static_cast<size_t>(rows * K));
            std::vector<float> xf(x.size()), want(static_cast<size_t>(rows * N)), got(want.size());
            for (size_t i = 0; i < x.size(); ++i) {     // the padding holds garbage: its weights must be zero
                x[i] = f32_to_bf16(static_cast<float>(rng.uniform()));
                xf[i] = bf16_to_f32(x[i]);
            }
            ltx25_cpu_conv<float>(r, ltx25_conv_map(r, {1, 1, rows}), xf.data(), want.data());
            vid::cpu_bf16_gemm(x.data(), {p.w, vid::WeightLayout::Vnni16}, p.b, got.data(), rows, N, K);
            CHECK(near(got, want, 1e-6));
            CHECK(reinterpret_cast<uintptr_t>(p.w) % 64 == 0 && reinterpret_cast<uintptr_t>(p.b) % 64 == 0);
        },
        [&](Ltx25VaeVector& p) { CHECK(p.w && std::equal(p.w, p.w + p.size, vectors[v++]->w)); });

    // The pixel layers are padded to whole cache lines, and every layer of the published decoder can take the XMX kernel.
    CHECK(packed.conv_in_x_t.gemm_k() == 64 && packed.conv_out.gemm_n() == 64 && packed.conv_out.out == 48);
    Ltx25VideoVaeNet net;
    bool all_xmx = true;
    net.visit(
        [&](Ltx25Conv& c) {
            all_xmx = all_xmx && c.gemm_k() % 32 == 0 && c.gemm_n() % 32 == 0 &&
                      vid::choose_gemm_route(64, 64, 64, 64, vid::WeightLayout::Vnni16, kLtx25VaeChunkTokens, c.gemm_n(), c.gemm_k()) == vid::GemmRoute::Xmx;
        },
        [](Ltx25VaeVector&) {});
    CHECK(all_xmx);

    // A Reference layer wider than the 16 MiB chunk loads in pieces.
    Ltx25Conv wide = Ltx25VideoVaeNet::linear("w", 4096, 2304, false);
    const auto temp = sparse_checkpoint({"w.weight 2304x4096"});
    std::vector<uint16_t> big(static_cast<size_t>(ltx25_conv_bytes(wide, Ltx25ConvLayout::Reference) / 2), 1);
    detail::HostWriter big_out(big.data(), big.size() * 2);
    detail::load_vae_linear(SingleSafetensorsFile(temp->path), wide, Ltx25ConvLayout::Reference, big_out);
    CHECK(big.size() * 2 > kLtx25UploadChunk && big_out.used() == big.size() * 2 && std::count(big.begin(), big.end(), 0) == static_cast<std::ptrdiff_t>(big.size()));
}

static void test_shuffle() {
    for (const auto& [stride, drop] : {std::pair{std::array<int, 3>{1, 2, 2}, 0}, std::pair{std::array<int, 3>{2, 1, 1}, 1}, std::pair{std::array<int, 3>{2, 2, 2}, 1},
                                       std::pair{std::array<int, 3>{2, 3, 2}, 0}}) {
        const auto [p1, p2, p3] = stride;
        const int T = 3, H = 2, W = 4, C = 5, wide = C * p1 * p2 * p3;
        std::vector<float> in(static_cast<size_t>(T * H * W * wide)), out(static_cast<size_t>((T * p1 - drop) * H * p2 * W * p3 * C), NAN), want(out.size(), NAN);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i);
        size_t i = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                    for (int c = 0; c < C; ++c)
                        for (int a = 0; a < p1; ++a)
                            for (int b = 0; b < p2; ++b)
                                for (int d = 0; d < p3; ++d, ++i) {
                                    const int f = t * p1 + a - drop;
                                    if (f >= 0) want[static_cast<size_t>((((f * H * p2) + h * p2 + b) * W * p3 + w * p3 + d) * C + c)] = in[i];
                                }
        const Ltx25VaeShuffle m{static_cast<uint32_t>(p1), static_cast<uint32_t>(p2), static_cast<uint32_t>(p3), H, W, C, static_cast<uint32_t>(drop)};
        const Ltx25VideoVaeConfig c;
        Ltx25VideoVaeCpuOps<float>{c}.shuffle(m, in.data(), out.data(), out.size());
        CHECK(out == want);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Optional modes
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<std::string> published_encoders() {
    return {
        "encoder.conv_in.conv.bias 128",
        "encoder.conv_in.conv.weight 128x48x3x3x3",
        "encoder.conv_out.conv.bias 129",
        "encoder.conv_out.conv.weight 129x1024x3x3x3",
        "encoder.down_blocks.0.res_blocks.0.conv1.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.0.conv1.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.0.conv2.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.0.conv2.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.1.conv1.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.1.conv1.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.1.conv2.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.1.conv2.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.2.conv1.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.2.conv1.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.2.conv2.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.2.conv2.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.3.conv1.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.3.conv1.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.0.res_blocks.3.conv2.conv.bias 128",
        "encoder.down_blocks.0.res_blocks.3.conv2.conv.weight 128x128x3x3x3",
        "encoder.down_blocks.1.conv.conv.bias 64",
        "encoder.down_blocks.1.conv.conv.weight 64x128x3x3x3",
        "encoder.down_blocks.2.res_blocks.0.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.0.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.0.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.0.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.1.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.1.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.1.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.1.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.2.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.2.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.2.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.2.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.3.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.3.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.3.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.3.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.4.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.4.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.4.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.4.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.5.conv1.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.5.conv1.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.2.res_blocks.5.conv2.conv.bias 256",
        "encoder.down_blocks.2.res_blocks.5.conv2.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.3.conv.conv.bias 256",
        "encoder.down_blocks.3.conv.conv.weight 256x256x3x3x3",
        "encoder.down_blocks.4.res_blocks.0.conv1.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.0.conv1.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.0.conv2.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.0.conv2.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.1.conv1.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.1.conv1.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.1.conv2.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.1.conv2.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.2.conv1.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.2.conv1.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.2.conv2.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.2.conv2.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.3.conv1.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.3.conv1.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.4.res_blocks.3.conv2.conv.bias 512",
        "encoder.down_blocks.4.res_blocks.3.conv2.conv.weight 512x512x3x3x3",
        "encoder.down_blocks.5.conv.conv.bias 128",
        "encoder.down_blocks.5.conv.conv.weight 128x512x3x3x3",
        "encoder.down_blocks.6.res_blocks.0.conv1.conv.bias 1024",
        "encoder.down_blocks.6.res_blocks.0.conv1.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.6.res_blocks.0.conv2.conv.bias 1024",
        "encoder.down_blocks.6.res_blocks.0.conv2.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.6.res_blocks.1.conv1.conv.bias 1024",
        "encoder.down_blocks.6.res_blocks.1.conv1.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.6.res_blocks.1.conv2.conv.bias 1024",
        "encoder.down_blocks.6.res_blocks.1.conv2.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.7.conv.conv.bias 128",
        "encoder.down_blocks.7.conv.conv.weight 128x1024x3x3x3",
        "encoder.down_blocks.8.res_blocks.0.conv1.conv.bias 1024",
        "encoder.down_blocks.8.res_blocks.0.conv1.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.8.res_blocks.0.conv2.conv.bias 1024",
        "encoder.down_blocks.8.res_blocks.0.conv2.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.8.res_blocks.1.conv1.conv.bias 1024",
        "encoder.down_blocks.8.res_blocks.1.conv1.conv.weight 1024x1024x3x3x3",
        "encoder.down_blocks.8.res_blocks.1.conv2.conv.bias 1024",
        "encoder.down_blocks.8.res_blocks.1.conv2.conv.weight 1024x1024x3x3x3",
    };
}

static void check_real_header(const std::string& path) {
    std::unique_ptr<TempFile> rebuilt;
    if (path.ends_with(".json")) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        using Kind = JsonVal::Kind;
        const auto need = [&](const JsonVal& obj, const char* key, Kind kind) -> const JsonVal& {
            const JsonVal* v = obj.kind == Kind::Object ? obj.find(key) : nullptr;
            if (!v || v->kind != kind) throw std::runtime_error(path + ": " + key + " is missing or has the wrong type");
            return *v;
        };
        const JsonVal root = parse_json(text);
        Writer w;
        w.metadata(need(need(root, "metadata", Kind::Object), "config", Kind::String).s);
        std::vector<std::pair<int64_t, int64_t>> offsets;
        for (const JsonVal& t : need(root, "tensors", Kind::Array).arr) {
            const std::string& dtype = need(t, "dtype", Kind::String).s;
            uint64_t elem_bytes = dtype == "F32" ? 4 : dtype == "BF16" || dtype == "F16" ? 2 : 0;
            if (elem_bytes == 0) throw std::runtime_error(path + ": unsupported tensor dtype " + dtype);
            std::vector<int64_t> shape;
            uint64_t expected_bytes = elem_bytes;
            for (const JsonVal& d : need(t, "shape", Kind::Array).arr) {
                if (d.kind != Kind::Int || d.i < 0 || d.i > (1 << 20) || shape.size() == 8) throw std::runtime_error(path + ": invalid tensor dimension");
                shape.push_back(d.i);
                expected_bytes *= static_cast<uint64_t>(d.i);
            }
            const JsonVal& off = need(t, "data_offsets", Kind::Array);
            if (off.arr.size() != 2 || off.arr[0].kind != Kind::Int || off.arr[1].kind != Kind::Int || off.arr[0].i < 0 || off.arr[1].i < off.arr[0].i)
                throw std::runtime_error(path + ": invalid data_offsets");
            if (static_cast<uint64_t>(off.arr[1].i - off.arr[0].i) != expected_bytes)
                throw std::runtime_error(path + ": data_offsets length mismatch for " + need(t, "name", Kind::String).s);
            offsets.push_back({off.arr[0].i, off.arr[1].i});
            w.add(need(t, "name", Kind::String).s, dtype, shape);
        }
        std::sort(offsets.begin(), offsets.end());
        int64_t cursor = 0;
        for (const auto& [lo, hi] : offsets) {
            if (lo != cursor) throw std::runtime_error(path + ": non-contiguous data_offsets");
            cursor = hi;
        }
        rebuilt = w.finish();
    }
    const SingleSafetensorsFile f(rebuilt ? rebuilt->path : path);
    const Ltx25VideoVaeConfig c = ltx25_video_vae_config_from_metadata(f), d;
    const Ltx25FileReport r = check_ltx25_video_vae_schema(f, c);
    CHECK(r.tensors == 312 && r.ignored == 84);
    CHECK(c.in_channels == d.in_channels && c.out_channels == d.out_channels && c.patch_size == d.patch_size && c.head_dim == d.head_dim &&
          c.stage_channels == d.stage_channels && c.stage_depths == d.stage_depths && c.stage_kernels == d.stage_kernels && c.upsamples == d.upsamples &&
          c.stage5_kernel == d.stage5_kernel && c.t_emb_dim == d.t_emb_dim && c.inference_steps == d.inference_steps &&
          c.timestep_scale == d.timestep_scale && c.output == d.output && c.norm_eps == d.norm_eps && c.rope_base == d.rope_base);
    // The decoder and encoder lists in this test must match the published file exactly.
    std::vector<std::string> listed, real, enc_listed = published_encoders(), enc_real;
    for (const std::string& l : published())
        if (!l.starts_with("encoder.")) listed.push_back(l);
    for (const StTensor& t : f.tensors()) {
        std::string dims;
        for (const int64_t n : t.shape) dims += (dims.empty() ? "" : "x") + std::to_string(n);
        if (t.name.starts_with("encoder.")) enc_real.push_back(t.name + " " + dims);
        else real.push_back(t.name + " " + dims);
    }
    std::sort(listed.begin(), listed.end());
    std::sort(real.begin(), real.end());
    std::sort(enc_listed.begin(), enc_listed.end());
    std::sort(enc_real.begin(), enc_real.end());
    CHECK(listed == real);
    CHECK(enc_listed == enc_real);
    std::printf("schema: %zu tensors checked, %zu ignored, %llu bytes\n", r.tensors, r.ignored, static_cast<unsigned long long>(r.bytes));
}

static void write_synthetic(const std::string& dir) {
    const auto floats = [&](const std::string& name, const std::vector<float>& v) { export_file(dir, name, v.data(), v.size() * 4); };
    const auto one = [&](const std::string& name, const Ltx25VideoVaeConfig& c, const Ltx25LatentGrid& g) {
        const Synthetic s = synthetic(c, 17);
        const Ltx25VideoVaeCpuRef ref(SingleSafetensorsFile(s.file->path), c);
        export_file(dir, name + ".safetensors", s.bytes.data(), s.bytes.size());
        const std::vector<float> latent = small_latent(c, g);
        floats(name + ".latent.f32", latent);
        for (const auto& [drop, pad] : {std::pair{true, true}, std::pair{false, false}}) {
            const std::string p = name + (drop ? ".whole" : ".middle");
            const std::vector<float> noise = Rng{25}.floats(ref.shape(g, drop, pad).rgb_elems(c), 1.7);
            std::vector<float> out(noise.size());
            floats(p + ".noise.f32", noise);
            ref.forward_with_noise(latent, noise, out, g, drop, pad);
            floats(p + ".bf16.arcane.f32", out);
            ref.forward_with_noise<float>(latent, noise, out, g, drop, pad);
            floats(p + ".fp32.arcane.f32", out);
        }
        std::printf("%s: latent [%d, %d, %d, %d]\n", name.c_str(), c.in_channels, g.frames, g.height, g.width);
    };
    one("small", small_config(), kGrid);
    one("steps_x0", stepped_config(Ltx25VaeOutput::X0), {3, 2, 2});
    one("steps_v", stepped_config(Ltx25VaeOutput::V), {3, 2, 2});
}

static std::vector<float> read_raw(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(in)), {});
    if (!in || s.empty() || s.size() % 4 != 0) throw std::runtime_error("cannot read non-empty float32 file " + path);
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
            const std::vector<float> a = read_raw(args[1]), b = read_raw(args[2]);
            if (a.size() != b.size()) {
                std::fprintf(stderr, "FAIL: --compare size mismatch (%zu vs %zu)\n", a.size(), b.size());
                return 1;
            }
            const double r = rel_l2(a, b);
            std::printf("relL2 %.4g\n", r);
            return std::isfinite(r) ? 0 : 1;
        }
        for (size_t i = 0; i < args.size(); i += 2)
            if (args[i] != "--schema" || i + 1 == args.size()) {
                std::fprintf(stderr, "unknown argument %s\n", args[i].c_str());
                return 2;
            }
        test_schema();
        test_metadata();
        test_windows();
        test_rope();
        test_patches();
        test_shuffle();
        test_timestep();
        test_stats();
        test_noise();
        test_shapes();
        test_decoder();
        test_euler();
        test_head_dims();
        test_packed_layers();
        for (size_t i = 1; i < args.size(); i += 2) check_real_header(args[i]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
