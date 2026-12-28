#pragma once
// models/ltx25_upscaler.hpp — the LTX 2.5 latent x2 spatial upscaler (LatentUpsampler, 72 BF16 tensors), and the
// convolution layer it shares with ltx25_audio_vae.hpp.
//
// Follows comfy/ldm/lightricks/latent_upsampler.py for the published config (dims 3, spatial x2, no rational resampler):
//   initial_conv, GroupNorm(32), SiLU, 4 ResBlocks, a per-frame 3x3 Conv2d to 4x the channels, PixelShuffle x2, 4 ResBlocks,
//   final_conv. ResBlock: conv1, norm1, SiLU, conv2, norm2, then SiLU(x + residual). GroupNorm epsilon 1e-5, zero padding.
//
// The model works on UN-NORMALIZED latents. ComfyUI's LTXVLatentUpsampler node multiplies by the video VAE's
// per_channel_statistics before this model and normalizes again after it; those statistics are not in the upscaler's file, so
// the caller does both.
//
// Precision: BF16 activations, rounded where an eager PyTorch BF16 graph writes a tensor. Sums are FP32 on the GPU and FP64
// in the CPU reference.
//
// One description of the graph (run_ltx25_upscaler) drives the CPU reference and the GPU runner. Activations are channels
// last: [frames][height][width][channels].

#include "kernels/video/xe2_video_ops.hpp"
#include "ltx25_loader.hpp"

#include <unordered_set>

namespace b70::ltx25 {

namespace vid = b70::kernels::video;

// ---------------------------------------------------------------------------------------------------------------------
// Exact file schemas
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25NamedTensor {
    std::string name;
    std::vector<int64_t> shape;     // the dtype is always BF16
};

struct Ltx25FileReport {
    size_t tensors = 0;             // checked
    size_t ignored = 0;             // skipped because of ignored_prefix
    uint64_t bytes = 0;             // of the checked tensors
};

// The file must hold exactly `want`, all BF16, plus any tensors below ignored_prefix. Reads only the header.
inline Ltx25FileReport check_ltx25_named_tensors(const SingleSafetensorsFile& file, const std::vector<Ltx25NamedTensor>& want,
                                                 const std::string& what, const std::string& ignored_prefix = {}) {
    Ltx25FileReport r;
    std::string problems;
    size_t count = 0;
    const auto report = [&](const std::string& text) {
        if (++count <= 5) problems += "\n  " + text;
    };
    const auto dims = [](const std::vector<int64_t>& shape) {
        std::string s = "[";
        for (const int64_t d : shape) s += (s.size() > 1 ? ", " : "") + std::to_string(d);
        return s + "]";
    };
    std::unordered_set<std::string> known;
    for (const Ltx25NamedTensor& e : want) {
        if (!known.insert(e.name).second) throw std::logic_error(what + ": duplicate schema entry " + e.name);
        const StTensor* t = file.find(e.name);
        if (!t) {
            report("missing tensor " + e.name);
            continue;
        }
        if (t->shape != e.shape) report(e.name + " has shape " + dims(t->shape) + ", expected " + dims(e.shape));
        if (t->dtype != StDtype::BF16) report(e.name + " has dtype " + dtype_name(t->dtype) + ", expected BF16");
        ++r.tensors;
        r.bytes = detail::checked_add(r.bytes, t->bytes);
    }
    for (const StTensor& t : file.tensors()) {
        if (known.contains(t.name)) continue;
        if (!ignored_prefix.empty() && t.name.starts_with(ignored_prefix)) ++r.ignored;
        else report("unexpected tensor " + t.name);
    }
    if (count) throw std::runtime_error(file.path() + ": not the expected " + what + ", " + std::to_string(count) + " problem(s):" + problems);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolution layers
// ---------------------------------------------------------------------------------------------------------------------
// One convolution on channels-last rows. in_stride and out_stride are the row widths, >= the channel counts; the extra
// channels are zero. Axes are (depth, height, width); a 1D layer uses the width.
struct Ltx25Conv {
    std::string name;                       // of the tensors, without ".weight"
    int in = 0, out = 0;
    int in_stride = 0, out_stride = 0;
    int rank = 3;                           // spatial axes in the stored shape
    std::array<int, 3> kernel = {1, 1, 1};
    std::array<int, 3> dilation = {1, 1, 1};
    std::array<int, 3> lead = {0, 0, 0};    // zero padding before the first element of each axis
    int transpose_stride = 0;               // > 0: ConvTranspose1d with this stride, and lead[2] is its padding argument
    bool bias = true;

    const uint16_t* w = nullptr;            // see Ltx25ConvLayout
    const uint16_t* b = nullptr;            // [out_stride]

    int taps() const { return kernel[0] * kernel[1] * kernel[2]; }
    bool transposed() const { return transpose_stride > 0; }
    std::vector<int64_t> shape() const {
        std::vector<int64_t> s = transposed() ? std::vector<int64_t>{in, out} : std::vector<int64_t>{out, in};
        for (int a = 3 - rank; a < 3; ++a) s.push_back(kernel[static_cast<size_t>(a)]);
        return s;
    }
    // The GEMM that computes the layer: a convolution multiplies [rows][taps * in_stride] patches, a transposed one its input
    // rows and yields [rows][taps * out_stride] pieces to be overlap-added.
    int gemm_k() const { return transposed() ? in_stride : taps() * in_stride; }
    int gemm_n() const { return transposed() ? taps() * out_stride : out_stride; }
    // Index of a weight in the file.
    size_t file_index(int o, int i, int t) const {
        const size_t row = transposed() ? static_cast<size_t>(i) * static_cast<size_t>(out) + static_cast<size_t>(o)
                                        : static_cast<size_t>(o) * static_cast<size_t>(in) + static_cast<size_t>(i);
        return row * static_cast<size_t>(taps()) + static_cast<size_t>(t);
    }
};

enum class Ltx25ConvLayout {
    Reference,      // [tap][in][out]
    Packed,         // the GEMM's [gemm_n][gemm_k] in vid::WeightLayout::Vnni16
};

// Which input row a tap of an output row reads. With up = 1 the input is first doubled in height and width (nearest). The
// output starts at row skip_h of the full-size result. Usable in device code.
struct Ltx25ConvMap {
    std::array<int, 3> src = {1, 1, 1}, dst = {1, 1, 1};
    std::array<int, 3> kernel = {1, 1, 1}, dilation = {1, 1, 1}, lead = {0, 0, 0};
    int up = 0, skip_h = 0;

    constexpr size_t rows() const {
        return static_cast<size_t>(dst[0]) * static_cast<size_t>(dst[1]) * static_cast<size_t>(dst[2]);
    }
    // -1: the tap reads padding. row < 2^31: 64-bit divisions are slow on the GPU.
    constexpr int64_t source(size_t row, int tap) const {
        const uint32_t r = static_cast<uint32_t>(row), wide = static_cast<uint32_t>(dst[2]), high = static_cast<uint32_t>(dst[1]);
        const uint32_t line = r / wide;
        const int w = static_cast<int>(r % wide), d = static_cast<int>(line / high), h = static_cast<int>(line % high) + skip_h;
        const int sd = d + tap / (kernel[1] * kernel[2]) * dilation[0] - lead[0];
        const int sh = h + tap / kernel[2] % kernel[1] * dilation[1] - lead[1];
        const int sw = w + tap % kernel[2] * dilation[2] - lead[2];
        if (sd < 0 || sh < 0 || sw < 0 || sd >= src[0] || sh >= src[1] << up || sw >= src[2] << up) return -1;
        return (static_cast<int64_t>(sd) * src[1] + (sh >> up)) * src[2] + (sw >> up);
    }
};

inline Ltx25ConvMap ltx25_conv_map(const Ltx25Conv& c, const std::array<int, 3>& src, int up = 0, int skip_h = 0) {
    return {src, {src[0], (src[1] << up) - skip_h, src[2] << up}, c.kernel, c.dilation, c.lead, up, skip_h};
}

inline uint64_t ltx25_align64(uint64_t bytes) { return detail::checked_add(bytes, 63) / 64 * 64; }

inline uint64_t ltx25_conv_weight_bytes(const Ltx25Conv& c, Ltx25ConvLayout layout) {
    return 2 * (layout == Ltx25ConvLayout::Packed
                    ? uint64_t{vid::weight_elements(vid::WeightLayout::Vnni16, c.gemm_n(), c.gemm_k())}
                    : detail::checked_mul(detail::checked_mul(detail::to_u64(c.in), detail::to_u64(c.out)), detail::to_u64(c.taps())));
}

// Storage of a layer: weights, then the bias, each padded to 64 bytes.
inline uint64_t ltx25_conv_bytes(const Ltx25Conv& c, Ltx25ConvLayout layout) {
    return ltx25_align64(ltx25_conv_weight_bytes(c, layout)) + (c.bias ? ltx25_align64(2 * detail::to_u64(c.out_stride)) : 0);
}

inline void ltx25_conv_tensors(const Ltx25Conv& c, std::vector<Ltx25NamedTensor>& out) {
    out.push_back({c.name + ".weight", c.shape()});
    if (c.bias) out.push_back({c.name + ".bias", {c.out}});
}

namespace detail {

inline uint16_t load_u16(const std::byte* p, size_t i) {
    uint16_t v;
    std::memcpy(&v, p + 2 * i, 2);
    return v;
}

// Rows [first, first + rows) of the layer's GEMM matrix as Vnni16 tiles. src is the start of the whole stored tensor. first
// is a multiple of 16, and rows too except at the end. dst starts at the tile of row `first`.
inline void pack_conv_rows(const Ltx25Conv& c, const std::byte* src, int first, int rows, uint16_t* dst) {
    const int K = c.gemm_k(), taps = c.taps();
    std::fill_n(dst, vid::weight_elements(vid::WeightLayout::Vnni16, rows, K), uint16_t{0});
    const auto put = [&](int row, int k, int o, int i, int t) {
        dst[vid::weight_index(vid::WeightLayout::Vnni16, row, k, K)] = load_u16(src, c.file_index(o, i, t));
    };
    for (int r = 0; r < rows; ++r) {
        const int n = first + r, o = n % c.out_stride;
        if (o >= c.out) continue;
        for (int i = 0; i < c.in; ++i) {
            if (c.transposed()) {
                put(r, i, o, i, n / c.out_stride);
                continue;
            }
            for (int t = 0; t < taps; ++t) put(r, t * c.in_stride + i, o, i, t);
        }
    }
}

// Hands out separate typed BF16 and FP32 host arenas front to back in 64-byte steps.
class HostWriter {
public:
    HostWriter(uint16_t* u16, uint64_t u16_cap_bytes, float* f32 = nullptr, uint64_t f32_cap_bytes = 0)
        : u16_(u16), u16_cap_(u16_cap_bytes), f32_(f32), f32_cap_(f32_cap_bytes) {}
    uint16_t* begin_u16(size_t elems) {
        const uint64_t bytes = checked_mul(elems, 2);
        if (bytes > u16_cap_ - u16_at_) throw std::logic_error("LTX 2.5: the weights do not fit their plan");
        return u16_ + u16_at_ / 2;
    }
    void commit_u16(size_t elems) { u16_at_ += checked_mul(elems, 2); }
    void align_u16() { u16_at_ = std::min(ltx25_align64(u16_at_), u16_cap_); }
    const uint16_t* address_u16() const { return u16_ + u16_at_ / 2; }

    float* begin_f32(size_t elems) {
        const uint64_t bytes = checked_mul(elems, 4);
        if (bytes > f32_cap_ - f32_at_) throw std::logic_error("LTX 2.5: the weights do not fit their plan");
        return f32_ + f32_at_ / 4;
    }
    void commit_f32(size_t elems) { f32_at_ += checked_mul(elems, 4); }
    void align_f32() { f32_at_ = std::min(ltx25_align64(f32_at_), f32_cap_); }
    const float* address_f32() const { return f32_ + f32_at_ / 4; }

    uint64_t chunk() const { return kLtx25UploadChunk; }
    uint64_t used() const { return checked_add(u16_at_, f32_at_); }

private:
    uint16_t* u16_;
    uint64_t u16_cap_, u16_at_ = 0;
    float* f32_;
    uint64_t f32_cap_, f32_at_ = 0;
};

inline void drop_pages(const SingleSafetensorsFile& file, const StTensor& t, uint64_t off, uint64_t n) {
    if (!file.release(t, off, n))
        throw std::runtime_error(file.path() + ": cannot drop the file pages of " + t.name + ": " + std::strerror(errno));
}

// A BF16 vector, zero-padded to `padded` elements.
template <class Writer>
const uint16_t* load_vector(const SingleSafetensorsFile& file, const std::string& name, uint64_t padded, Writer& out) {
    const StTensor& t = file.require(name);
    const uint16_t* at = out.address_u16();
    if (t.dtype != StDtype::BF16 || padded < t.elems || checked_mul(padded, 2) > out.chunk())
        throw std::runtime_error(t.name + ": unexpected size");
    const size_t n = static_cast<size_t>(padded);
    uint16_t* dst = out.begin_u16(n);
    std::fill_n(dst, n, uint16_t{0});
    if (t.bytes) std::memcpy(dst, file.bytes(t), static_cast<size_t>(t.bytes));
    out.commit_u16(n);
    out.align_u16();
    drop_pages(file, t, 0, t.bytes);
    return at;
}

// Loads a layer whose tensors were checked against c.shape(), and points c at it.
template <class Writer>
void load_conv(const SingleSafetensorsFile& file, Ltx25Conv& c, Ltx25ConvLayout layout, Writer& out) {
    const StTensor& t = file.require(c.name + ".weight");
    if (t.dtype != StDtype::BF16 || t.shape != c.shape()) throw std::runtime_error(t.name + ": unexpected dtype or shape");
    const std::byte* src = file.bytes(t);
    c.w = out.address_u16();
    if (layout == Ltx25ConvLayout::Packed) {
        const int N = c.gemm_n();
        const uint64_t group = checked_mul(32, vid::round_up16(c.gemm_k())), groups = out.chunk() / group;      // 16 rows
        if (groups == 0) throw std::invalid_argument(t.name + ": the upload chunk is smaller than 16 rows");
        const int step = static_cast<int>(std::min<uint64_t>(groups * 16, 1 << 24));
        // The stored rows of a plain convolution are the GEMM's rows, so their pages can go as soon as they are packed.
        const uint64_t row_bytes = c.transposed() ? 0 : t.bytes / to_u64(c.out);
        for (int first = 0; first < N; first += step) {
            const int rows = std::min(step, N - first);
            const size_t elems = static_cast<size_t>(vid::weight_elements(vid::WeightLayout::Vnni16, rows, c.gemm_k()));
            pack_conv_rows(c, src, first, rows, out.begin_u16(elems));
            out.commit_u16(elems);
            const uint64_t from = std::min<uint64_t>(to_u64(first), to_u64(c.out)), to = std::min<uint64_t>(to_u64(first + rows), to_u64(c.out));
            if (row_bytes) drop_pages(file, t, from * row_bytes, (to - from) * row_bytes);
        }
    } else {
        // One tap at a time.
        const size_t per_tap = static_cast<size_t>(c.in) * static_cast<size_t>(c.out);
        if (checked_mul(per_tap, 2) > out.chunk()) throw std::invalid_argument(t.name + ": a tap is larger than the chunk");
        for (int tap = 0; tap < c.taps(); ++tap) {
            uint16_t* dst = out.begin_u16(per_tap);
            for (int i = 0; i < c.in; ++i)
                for (int o = 0; o < c.out; ++o) *dst++ = load_u16(src, c.file_index(o, i, tap));
            out.commit_u16(per_tap);
        }
    }
    out.align_u16();
    drop_pages(file, t, 0, t.bytes);
    if (c.bias) c.b = load_vector(file, c.name + ".bias", to_u64(c.out_stride), out);
}

} // namespace detail

// CPU reference of a plain convolution with Reference weights: y = conv(x) + bias, then + add when given. Rows are written
// whole, padding included. y may equal add but not x.
template <vid::Element T>
void ltx25_cpu_conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const T* x, T* y, const T* add = nullptr) {
    if (!c.w || !x || !y || (c.bias && !c.b) || c.transposed() || static_cast<const void*>(x) == y)
        throw std::invalid_argument("ltx25_cpu_conv: bad arguments");
    const size_t in = static_cast<size_t>(c.in), out = static_cast<size_t>(c.out), wide = static_cast<size_t>(c.out_stride);
    std::vector<double> acc(out);
    for (size_t row = 0; row < m.rows(); ++row) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int t = 0; t < c.taps(); ++t) {
            const int64_t from = m.source(row, t);
            if (from < 0) continue;
            const T* xr = x + static_cast<size_t>(from) * static_cast<size_t>(c.in_stride);
            for (size_t i = 0; i < in; ++i) {
                const double a = vid::load_as_f32(xr[i]);
                const uint16_t* wr = c.w + (static_cast<size_t>(t) * in + i) * out;
                for (size_t o = 0; o < out; ++o) acc[o] += a * bf16_to_f32(wr[o]);
            }
        }
        for (size_t o = 0; o < wide; ++o) {
            float v = o < out ? vid::round_as<T>(static_cast<float>(acc[o] + (c.bias ? bf16_to_f32(c.b[o]) : 0.0f))) : 0.0f;
            if (add) v += vid::load_as_f32(add[row * wide + o]);
            y[row * wide + o] = vid::store_from_f32<T>(v);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Upscaler config, layers and schema
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25UpscalerConfig {
    int in_channels = 128;
    int mid_channels = 1024;
    int blocks_per_stage = 4;
    int groups = 32;            // fixed in the reference
    float norm_eps = 1e-5f;     // torch's GroupNorm default

    void validate() const {
        if (in_channels <= 0 || mid_channels <= 0 || blocks_per_stage <= 0 || groups <= 0)
            throw std::invalid_argument("Ltx25UpscalerConfig: sizes must be positive");
        if (in_channels > 4096 || mid_channels > 4096 || blocks_per_stage > 64)
            throw std::invalid_argument("Ltx25UpscalerConfig: sizes are too large");
        if (in_channels % 2 != 0 || mid_channels % 2 != 0) throw std::invalid_argument("Ltx25UpscalerConfig: channel counts must be even");
        if (mid_channels % groups != 0) throw std::invalid_argument("Ltx25UpscalerConfig: mid_channels must be a multiple of the groups");
        if (!(std::isfinite(norm_eps) && norm_eps > 0.0f)) throw std::invalid_argument("Ltx25UpscalerConfig: norm_eps must be positive");
    }
};

namespace detail {
// The members of a JSON object, with the type errors reported against the file.
struct ConfigReader {
    const SingleSafetensorsFile& file;
    const JsonVal& obj;
    std::string where;

    std::runtime_error fail(const std::string& what) const { return std::runtime_error(file.path() + ": " + where + " config: " + what); }
    const JsonVal& need(const char* key, JsonVal::Kind kind) const {
        const JsonVal* v = obj.kind == JsonVal::Kind::Object ? obj.find(key) : nullptr;
        if (!v || v->kind != kind) throw fail(std::string(key) + " is missing or has the wrong type");
        return *v;
    }
    int integer(const char* key) const {
        const int64_t v = need(key, JsonVal::Kind::Int).i;
        if (v <= 0 || v > (1 << 20)) throw fail(std::string(key) + " is out of range");
        return static_cast<int>(v);
    }
    std::vector<int> integers(const char* key) const { return integers(need(key, JsonVal::Kind::Array), key); }
    std::vector<int> integers(const JsonVal& list, const char* key) const {
        std::vector<int> out;
        for (const JsonVal& v : list.arr) {
            if (v.kind != JsonVal::Kind::Int || v.i < 0 || v.i > (1 << 20)) throw fail(std::string(key) + " is not a list of small integers");
            out.push_back(static_cast<int>(v.i));
        }
        return out;
    }
    void expect(const char* key, bool value) const {
        if (need(key, JsonVal::Kind::Bool).b != value) throw fail(std::string(key) + " has an unsupported value");
    }
    void expect(const char* key, const char* value) const {
        if (need(key, JsonVal::Kind::String).s != value) throw fail(std::string(key) + " has an unsupported value");
    }
    ConfigReader child(const char* key) const { return {file, need(key, JsonVal::Kind::Object), where + "." + key}; }
};

inline JsonVal config_metadata(const SingleSafetensorsFile& file) {
    const auto entry = file.metadata().find("config");
    if (entry == file.metadata().end()) throw std::runtime_error(file.path() + ": the file has no config metadata");
    return parse_json(entry->second);
}
} // namespace detail

// Reads the file's "config" metadata. Throws when it describes a variant this header does not implement.
inline Ltx25UpscalerConfig ltx25_upscaler_config_from_metadata(const SingleSafetensorsFile& file) {
    const JsonVal root = detail::config_metadata(file);
    const detail::ConfigReader r{file, root, "upscaler"};
    r.expect("_class_name", "LatentUpsampler");
    if (r.integer("dims") != 3) throw r.fail("only dims 3 is supported");
    r.expect("spatial_upsample", true);
    r.expect("temporal_upsample", false);
    r.expect("rational_resampler", false);
    const JsonVal* scale = root.find("spatial_scale");
    if (scale && !((scale->kind == JsonVal::Kind::Double && scale->d == 2.0) || (scale->kind == JsonVal::Kind::Int && scale->i == 2)))
        throw r.fail("only spatial_scale 2 is supported");
    Ltx25UpscalerConfig c;
    c.in_channels = r.integer("in_channels");
    c.mid_channels = r.integer("mid_channels");
    c.blocks_per_stage = r.integer("num_blocks_per_stage");
    c.validate();
    return c;
}

struct Ltx25GroupNorm {
    std::string name;
    const uint16_t* w = nullptr;    // [mid_channels]
    const uint16_t* b = nullptr;
};

struct Ltx25UpscalerBlock {
    Ltx25Conv conv1, conv2;
    Ltx25GroupNorm norm1, norm2;
};

// The layers with their names and shapes; the weight pointers are set when a file is loaded.
struct Ltx25UpscalerNet {
    Ltx25UpscalerConfig cfg;
    Ltx25Conv initial_conv, upsampler, final_conv;
    Ltx25GroupNorm initial_norm;
    std::vector<Ltx25UpscalerBlock> pre, post;

    explicit Ltx25UpscalerNet(const Ltx25UpscalerConfig& c = {}) : cfg(c) {
        c.validate();
        const auto conv = [](const std::string& name, int in, int out) {
            Ltx25Conv l;
            l.name = name;
            l.in = l.in_stride = in;
            l.out = l.out_stride = out;
            l.kernel = {3, 3, 3};
            l.lead = {1, 1, 1};
            return l;
        };
        const int mid = c.mid_channels;
        initial_conv = conv("initial_conv", c.in_channels, mid);
        initial_norm.name = "initial_norm";
        for (auto* stage : {&pre, &post})
            for (int i = 0; i < c.blocks_per_stage; ++i) {
                const std::string p = (stage == &pre ? "res_blocks." : "post_upsample_res_blocks.") + std::to_string(i) + ".";
                stage->push_back({conv(p + "conv1", mid, mid), conv(p + "conv2", mid, mid), {p + "norm1"}, {p + "norm2"}});
            }
        upsampler = conv("upsampler.0", mid, 4 * mid);
        upsampler.rank = 2;
        upsampler.kernel = {1, 3, 3};
        upsampler.lead = {0, 1, 1};
        final_conv = conv("final_conv", mid, c.in_channels);
    }

    template <class ConvFn, class NormFn>
    void visit(ConvFn&& on_conv, NormFn&& on_norm) {
        on_conv(initial_conv);
        on_norm(initial_norm);
        for (auto* stage : {&pre, &post}) {
            for (Ltx25UpscalerBlock& b : *stage) {
                on_conv(b.conv1);
                on_norm(b.norm1);
                on_conv(b.conv2);
                on_norm(b.norm2);
            }
            if (stage == &pre) on_conv(upsampler);
        }
        on_conv(final_conv);
    }
};

inline std::vector<Ltx25NamedTensor> ltx25_upscaler_tensors(const Ltx25UpscalerConfig& c = {}) {
    std::vector<Ltx25NamedTensor> out;
    Ltx25UpscalerNet net(c);
    net.visit([&](Ltx25Conv& l) { ltx25_conv_tensors(l, out); },
              [&](Ltx25GroupNorm& n) {
                  out.push_back({n.name + ".weight", {c.mid_channels}});
                  out.push_back({n.name + ".bias", {c.mid_channels}});
              });
    return out;
}

// Exactly the upscaler's tensors (72 for the published config), nothing else.
inline Ltx25FileReport check_ltx25_upscaler_schema(const SingleSafetensorsFile& file, const Ltx25UpscalerConfig& c = {}) {
    return check_ltx25_named_tensors(file, ltx25_upscaler_tensors(c), "LTX 2.5 latent upscaler");
}

inline uint64_t ltx25_upscaler_weight_bytes(const Ltx25UpscalerConfig& c, Ltx25ConvLayout layout) {
    Ltx25UpscalerNet net(c);
    uint64_t total = 0;
    net.visit([&](Ltx25Conv& l) { total = detail::checked_add(total, ltx25_conv_bytes(l, layout)); },
              [&](Ltx25GroupNorm&) { total = detail::checked_add(total, 2 * ltx25_align64(2 * detail::to_u64(c.mid_channels))); });
    return total;
}

namespace detail {
template <class Writer>
void load_upscaler(const SingleSafetensorsFile& file, Ltx25UpscalerNet& net, Ltx25ConvLayout layout, Writer& out) {
    const uint64_t mid = to_u64(net.cfg.mid_channels);
    net.visit([&](Ltx25Conv& l) { load_conv(file, l, layout, out); },
              [&](Ltx25GroupNorm& n) {
                  n.w = load_vector(file, n.name + ".weight", mid, out);
                  n.b = load_vector(file, n.name + ".bias", mid, out);
              });
}
} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------------------------------------
// Size of the INPUT latent in cells. The output has the same frames and twice the height and width.
struct Ltx25LatentGrid {
    int frames = 0, height = 0, width = 0;

    size_t cells() const { return static_cast<size_t>(frames) * static_cast<size_t>(height) * static_cast<size_t>(width); }
};

inline void check_ltx25_upscaler_grid(const Ltx25UpscalerConfig& c, const Ltx25LatentGrid& g) {
    if (g.frames <= 0 || g.height <= 0 || g.width <= 0) throw std::invalid_argument("LTX 2.5 upscaler: the latent is empty");
    if (g.frames > kLtx25MaxFrames || g.height > kLtx25MaxPixels || g.width > kLtx25MaxPixels)
        throw std::invalid_argument("LTX 2.5 upscaler: the latent is too large");
    // The kernels index an activation with 32 bits, and a 2D load takes at most 2^24 rows.
    const uint64_t cells = 4 * detail::checked_mul(detail::checked_mul(detail::to_u64(g.frames), detail::to_u64(g.height)), detail::to_u64(g.width));
    if (cells > (1u << 24) ||
        detail::checked_mul(cells, detail::to_u64(c.mid_channels)) >= (uint64_t{1} << 31) ||
        detail::checked_mul(cells, detail::to_u64(c.in_channels)) >= (uint64_t{1} << 31))
        throw std::invalid_argument("LTX 2.5 upscaler: the latent is too large");
}

inline uint64_t ltx25_upscaler_scratch_elems(const Ltx25UpscalerConfig& c, const Ltx25LatentGrid& g) {    // of each buffer
    return 4 * detail::checked_mul(g.cells(), detail::to_u64(c.mid_channels));
}

// in [cells][in_channels], out [4 * cells][in_channels]; x, t and u are scratch. Ops::norm(n, y, residual, out, rows) is
// GroupNorm, + residual when given, SiLU.
template <class Ops, class T>
void run_ltx25_upscaler(Ops& ops, const Ltx25UpscalerNet& net, const Ltx25LatentGrid& g, const T* in, T* out, T* x, T* t, T* u) {
    const std::array<int, 3> small = {g.frames, g.height, g.width}, large = {g.frames, 2 * g.height, 2 * g.width};
    const T* const none = nullptr;
    const auto blocks = [&](const std::vector<Ltx25UpscalerBlock>& stage, const std::array<int, 3>& grid, size_t rows) {
        for (const Ltx25UpscalerBlock& b : stage) {
            ops.conv(b.conv1, ltx25_conv_map(b.conv1, grid), x, t);
            ops.norm(b.norm1, t, none, t, rows);
            ops.conv(b.conv2, ltx25_conv_map(b.conv2, grid), t, u);
            ops.norm(b.norm2, u, x, x, rows);
        }
    };
    ops.conv(net.initial_conv, ltx25_conv_map(net.initial_conv, small), in, x);
    ops.norm(net.initial_norm, x, none, x, g.cells());
    blocks(net.pre, small, g.cells());
    ops.conv(net.upsampler, ltx25_conv_map(net.upsampler, small), x, u);
    ops.pixel_shuffle(u, x, g);
    blocks(net.post, large, 4 * g.cells());
    ops.conv(net.final_conv, ltx25_conv_map(net.final_conv, large), x, out);
}

// Where PixelShuffle x2 reads output element c of cell (d, h, w) of the doubled grid: "b (c p1 p2) h w -> b c (h p1) (w p2)".
constexpr size_t ltx25_pixel_shuffle_source(int d, int h, int w, int c, int height, int width, int channels) {
    const size_t cell = (static_cast<size_t>(d) * static_cast<size_t>(height) + static_cast<size_t>(h / 2)) * static_cast<size_t>(width) +
                        static_cast<size_t>(w / 2);
    return cell * 4 * static_cast<size_t>(channels) + static_cast<size_t>(c * 4 + h % 2 * 2 + w % 2);
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------------------------------
// Weights in host memory. Move-only: the layers point into the storage.
struct Ltx25UpscalerHost {
    std::vector<uint16_t> storage;
    Ltx25UpscalerNet net;
    Ltx25FileReport report;

    Ltx25UpscalerHost() = default;
    Ltx25UpscalerHost(Ltx25UpscalerHost&&) = default;
    Ltx25UpscalerHost& operator=(Ltx25UpscalerHost&&) = default;
};

inline Ltx25UpscalerHost load_ltx25_upscaler_host(const SingleSafetensorsFile& file, const Ltx25UpscalerConfig& c = {}) {
    Ltx25UpscalerHost h;
    h.net = Ltx25UpscalerNet(c);
    h.report = check_ltx25_upscaler_schema(file, c);
    const uint64_t bytes = ltx25_upscaler_weight_bytes(c, Ltx25ConvLayout::Reference);
    h.storage.resize(static_cast<size_t>(bytes / 2));
    detail::HostWriter out(h.storage.data(), bytes);
    detail::load_upscaler(file, h.net, Ltx25ConvLayout::Reference, out);
    return h;
}

template <vid::Element T>
struct Ltx25UpscalerCpuOps {
    const Ltx25UpscalerConfig& cfg;

    void conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const T* x, T* y) { ltx25_cpu_conv<T>(c, m, x, y); }

    void norm(const Ltx25GroupNorm& n, const T* y, const T* residual, T* out, size_t rows) {
        const size_t C = static_cast<size_t>(cfg.mid_channels), G = static_cast<size_t>(cfg.groups), per = C / G;
        for (size_t g = 0; g < G; ++g) {
            double sum = 0.0, square = 0.0;
            const double count = static_cast<double>(rows * per);
            const auto each = [&](auto&& fn) {
                for (size_t r = 0; r < rows; ++r)
                    for (size_t c = g * per; c < (g + 1) * per; ++c) fn(r * C + c, c);
            };
            each([&](size_t i, size_t) { sum += vid::load_as_f32(y[i]); });
            const double mean = sum / count;
            each([&](size_t i, size_t) { square += (vid::load_as_f32(y[i]) - mean) * (vid::load_as_f32(y[i]) - mean); });
            const double inv = 1.0 / std::sqrt(square / count + static_cast<double>(cfg.norm_eps));
            each([&](size_t i, size_t c) {
                float v = vid::round_as<T>(static_cast<float>((vid::load_as_f32(y[i]) - mean) * inv * bf16_to_f32(n.w[c]) + bf16_to_f32(n.b[c])));
                if (residual) v = vid::round_as<T>(v + vid::load_as_f32(residual[i]));
                out[i] = vid::store_from_f32<T>(v / (1.0f + std::exp(-v)));
            });
        }
    }

    void pixel_shuffle(const T* in, T* out, const Ltx25LatentGrid& g) {
        for (int d = 0; d < g.frames; ++d)
            for (int h = 0; h < 2 * g.height; ++h)
                for (int w = 0; w < 2 * g.width; ++w)
                    for (int c = 0; c < cfg.mid_channels; ++c)
                        *out++ = in[ltx25_pixel_shuffle_source(d, h, w, c, g.height, g.width, cfg.mid_channels)];
    }
};

// latent is [in_channels][frames][height][width], un-normalized; the result is [in_channels][frames][2 * height][2 * width].
// T = uint16_t is the model as published (BF16); T = float is the same graph without the BF16 rounding.
template <vid::Element T = uint16_t>
std::vector<float> run_ltx25_upscaler_cpu_ref(const Ltx25UpscalerHost& host, std::span<const float> latent, const Ltx25LatentGrid& g) {
    const Ltx25UpscalerConfig& c = host.net.cfg;
    check_ltx25_upscaler_grid(c, g);
    if (host.storage.empty()) throw std::invalid_argument("LTX 2.5 upscaler: no weights are loaded");
    const size_t channels = static_cast<size_t>(c.in_channels), cells = g.cells();
    if (latent.size() != cells * channels) throw std::invalid_argument("LTX 2.5 upscaler: the latent has the wrong size");
    std::vector<T> in(cells * channels), out(4 * cells * channels);
    for (size_t i = 0; i < cells; ++i)
        for (size_t k = 0; k < channels; ++k) in[i * channels + k] = vid::store_from_f32<T>(latent[k * cells + i]);
    const size_t scratch = static_cast<size_t>(ltx25_upscaler_scratch_elems(c, g));
    std::vector<T> x(scratch), t(scratch), u(scratch);
    Ltx25UpscalerCpuOps<T> ops{c};
    run_ltx25_upscaler(ops, host.net, g, in.data(), out.data(), x.data(), t.data(), u.data());
    std::vector<float> planar(out.size());
    for (size_t i = 0; i < 4 * cells; ++i)
        for (size_t k = 0; k < channels; ++k) planar[k * 4 * cells + i] = vid::load_as_f32(out[i * channels + k]);
    return planar;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels: 5 new ones. The convolutions run on the BF16 XMX GEMM of xe2_video_ops.hpp.
// ---------------------------------------------------------------------------------------------------------------------
namespace conv_gpu {

using vid::gpu::kWg;

constexpr size_t round_up(size_t n, size_t to) { return (n + to - 1) / to * to; }

// Gathers the taps of rows [first, first + count) into [count][taps * stride] typed elements. Taps on the padding are zero.
template <class T>
struct PatchKernel : vid::gpu::SpmdKernel {
    const T* x;
    T* out;
    Ltx25ConvMap map;
    size_t first, count;
    uint32_t taps, stride;

    void operator()(sycl::nd_item<2> it) const {
        const size_t row = it.get_global_id(0), k = it.get_global_id(1);
        const uint32_t width = taps * stride;
        if (row >= count || k >= width) return;
        const uint32_t tap = static_cast<uint32_t>(k) / stride;
        const int64_t from = map.source(first + row, static_cast<int>(tap));
        out[row * width + k] = from < 0 ? T{0} : x[static_cast<size_t>(from) * stride + (static_cast<uint32_t>(k) - tap * stride)];
    }
};

template <class T>
inline void launch_patches(sycl::queue& q, const T* x, T* out, const Ltx25ConvMap& map, size_t first, size_t count, int taps, int stride) {
    const size_t width = static_cast<size_t>(taps) * static_cast<size_t>(stride);
    q.parallel_for(sycl::nd_range<2>({round_up(count, 4), round_up(width, 16)}, {4, 16}),
                   PatchKernel<T>{{}, x, out, map, first, count, static_cast<uint32_t>(taps), static_cast<uint32_t>(stride)});
}

inline constexpr uint32_t kNormRows = 128;      // rows per partial statistic

// Mean and centered square sum of kNormRows rows of one group. One work-group per (row chunk, group).
struct GroupStatsKernel : vid::gpu::SpmdKernel {
    const uint16_t* x;
    float* part;                // [chunks][groups][2]
    size_t rows;
    uint32_t channels, groups;

    void operator()(sycl::nd_item<2> it) const {
        const size_t chunk = it.get_group(0), g = it.get_group(1), start = chunk * kNormRows;
        const uint32_t per = channels / groups, live = static_cast<uint32_t>(sycl::min<size_t>(kNormRows, rows - start)), n = live * per;
        const uint32_t lane = static_cast<uint32_t>(it.get_local_linear_id());
        const uint16_t* base = x + start * channels + g * per;
        float sum = 0.0f, square = 0.0f;
        for (uint32_t e = lane; e < n; e += kWg) sum += bf16_to_f32(base[static_cast<size_t>(e / per) * channels + e % per]);
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(n);
        for (uint32_t e = lane; e < n; e += kWg) {
            const float v = bf16_to_f32(base[static_cast<size_t>(e / per) * channels + e % per]) - mean;
            square = sycl::fma(v, v, square);
        }
        square = sycl::reduce_over_group(it.get_group(), square, sycl::plus<float>());
        if (lane != 0) return;
        part[(chunk * groups + g) * 2] = mean;
        part[(chunk * groups + g) * 2 + 1] = square;
    }
};

// Joins the partial statistics of a group into its mean and 1 / sqrt(variance + eps). One work-group per group.
struct GroupJoinKernel : vid::gpu::SpmdKernel {
    const float* part;
    float* stats;               // [groups][2]
    size_t rows;
    uint32_t groups;
    float eps;
    float inverse_group;        // 1 / channels per group

    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_group(0), chunks = (rows + kNormRows - 1) / kNormRows, lane = it.get_local_linear_id();
        const auto weight = [&](size_t chunk) { return static_cast<float>(sycl::min<size_t>(kNormRows, rows - chunk * kNormRows)) / static_cast<float>(rows); };
        float sum = 0.0f, square = 0.0f;
        for (size_t c = lane; c < chunks; c += kWg) sum = sycl::fma(part[(c * groups + g) * 2], weight(c), sum);
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float per_row = 1.0f / static_cast<float>(rows);
        for (size_t c = lane; c < chunks; c += kWg) {
            const float d = part[(c * groups + g) * 2] - mean;
            // The partial square sums run over every channel of the group.
            square += part[(c * groups + g) * 2 + 1] * per_row * inverse_group + d * d * weight(c);
        }
        square = sycl::reduce_over_group(it.get_group(), square, sycl::plus<float>());
        if (lane != 0) return;
        stats[g * 2] = mean;
        stats[g * 2 + 1] = 1.0f / sycl::sqrt(square + eps);
    }
};

// out = silu(norm(x) + residual), rounded to BF16 after each step.
struct GroupNormSiluKernel : vid::gpu::SpmdKernel {
    const uint16_t* x;
    const uint16_t* residual;
    const uint16_t* w;
    const uint16_t* b;
    const float* stats;
    uint16_t* out;
    uint32_t total, channels, per_group;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id());
        if (i >= total) return;
        const uint32_t c = i % channels, g = c / per_group;
        float v = round_bf16((bf16_to_f32(x[i]) - stats[g * 2]) * stats[g * 2 + 1] * bf16_to_f32(w[c]) + bf16_to_f32(b[c]));
        if (residual) v = round_bf16(v + bf16_to_f32(residual[i]));
        out[i] = f32_to_bf16(v / (1.0f + sycl::exp(-v)));
    }
};

struct PixelShuffleKernel : vid::gpu::SpmdKernel {
    const uint16_t* in;
    uint16_t* out;
    uint32_t total, height, width, channels;        // of the small grid

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = static_cast<uint32_t>(it.get_global_linear_id());
        if (i >= total) return;
        const uint32_t cell = i / channels, c = i % channels, line = cell / (2 * width), w = cell % (2 * width);
        const uint32_t h = line % (2 * height), d = line / (2 * height);
        out[i] = in[ltx25_pixel_shuffle_source(static_cast<int>(d), static_cast<int>(h), static_cast<int>(w), static_cast<int>(c),
                                               static_cast<int>(height), static_cast<int>(width), static_cast<int>(channels))];
    }
};

// Owns anonymous pageable host staging used by H2D/D2H copies. Drains the queue before freeing; if draining fails,
// leaks the allocation intentionally so an active GPU transfer can never reference freed host memory.
template <class T>
class HostStaging {
public:
    HostStaging() = default;
    HostStaging(const sycl::queue& q, size_t n) : q_(q), n_(n) {
        if (n == 0) throw std::invalid_argument("HostStaging: zero elements");
        if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("HostStaging: byte count overflows");
        void* raw = ::operator new(n * sizeof(T), std::align_val_t{64});
        p_ = ::new (raw) T[n]();
    }
    ~HostStaging() { reset(); }
    HostStaging(const HostStaging&) = delete;
    HostStaging& operator=(const HostStaging&) = delete;
    HostStaging(HostStaging&& o) noexcept
        : q_(std::move(o.q_)), p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    HostStaging& operator=(HostStaging&& o) noexcept {
        if (this != &o) {
            reset();
            q_ = std::move(o.q_);
            p_ = std::exchange(o.p_, nullptr);
            n_ = std::exchange(o.n_, 0);
        }
        return *this;
    }
    T* data() noexcept { return p_; }
    const T* data() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
    size_t size_bytes() const noexcept { return n_ * sizeof(T); }
    T& operator[](size_t i) noexcept { return p_[i]; }
    const T& operator[](size_t i) const noexcept { return p_[i]; }

private:
    void reset() noexcept {
        if (p_ && q_ && QueueDrain::drain(*q_)) {
            ::operator delete(p_, std::align_val_t{64});
        }
        p_ = nullptr;
        n_ = 0;
    }
    std::optional<sycl::queue> q_;
    T* p_ = nullptr;
    size_t n_ = 0;
};

// Writes weights to the card through one heap buffer of at most 16 MiB. Every copy is waited for, so the buffer can be reused
// and the file pages behind it dropped.
class DeviceWriter {
public:
    DeviceWriter(const sycl::queue& q, std::byte* base, uint64_t capacity, size_t chunk)
        : q_(q), base_(base), capacity_(capacity), stage_(q, chunk) {}

    uint16_t* begin_u16(size_t elems) {
        const uint64_t bytes = detail::checked_mul(elems, 2);
        if (bytes > capacity_ - at_ || bytes > stage_.size_bytes())
            throw std::logic_error("LTX 2.5: the weights do not fit their plan");
        return ::new (stage_.data()) uint16_t[elems];
    }
    void commit_u16(size_t elems) { commit_bytes(detail::checked_mul(elems, 2)); }
    void align_u16() { at_ = std::min(ltx25_align64(at_), capacity_); }
    const uint16_t* address_u16() const { return reinterpret_cast<const uint16_t*>(base_ + at_); }

    float* begin_f32(size_t elems) {
        const uint64_t bytes = detail::checked_mul(elems, 4);
        if (bytes > capacity_ - at_ || bytes > stage_.size_bytes())
            throw std::logic_error("LTX 2.5: the weights do not fit their plan");
        return ::new (stage_.data()) float[elems];
    }
    void commit_f32(size_t elems) { commit_bytes(detail::checked_mul(elems, 4)); }
    void align_f32() { at_ = std::min(ltx25_align64(at_), capacity_); }
    const float* address_f32() const { return reinterpret_cast<const float*>(base_ + at_); }

    uint64_t chunk() const { return stage_.size_bytes(); }
    uint64_t used() const { return at_; }

private:
    void commit_bytes(uint64_t bytes) {
        q_.memcpy(base_ + at_, stage_.data(), static_cast<size_t>(bytes));
        q_.wait_and_throw();
        at_ += bytes;
    }

    sycl::queue q_;
    std::byte* base_;
    uint64_t capacity_, at_ = 0;
    HostStaging<std::byte> stage_;
};

inline void check_upload_chunk(size_t chunk) {
    if (chunk == 0 || chunk % 64 != 0 || chunk > kLtx25UploadChunk)
        throw std::invalid_argument("LTX 2.5: upload_chunk must be a multiple of 64 bytes, at most 16 MiB");
}

} // namespace conv_gpu

struct Ltx25UpscalerOptions {
    size_t upload_chunk = kLtx25UploadChunk;            // heap staging per copy, at most 16 MiB
    int conv_rows = 2048;                               // cells per convolution launch, a multiple of 32
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
};

// The upscaler on one card. The constructor allocates everything for latents up to `limits` cells; forward() allocates
// nothing. The queue must be in-order. Not thread-safe.
class Ltx25UpscalerRunner {
public:
    Ltx25UpscalerRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25LatentGrid& limits,
                        const Ltx25UpscalerConfig& config = {}, const Ltx25UpscalerOptions& options = {})
        : q_(queue), net_(config), max_cells_(0), conv_rows_(0) {
        // Everything that can be refused is checked before the first allocation.
        if (!q_.is_in_order()) throw std::invalid_argument("Ltx25UpscalerRunner: the queue must be in-order");
        conv_gpu::check_upload_chunk(options.upload_chunk);
        if (options.conv_rows <= 0 || options.conv_rows % 32 != 0 || options.conv_rows > (1 << 20))
            throw std::invalid_argument("Ltx25UpscalerRunner: conv_rows must be a positive multiple of 32");
        check_ltx25_upscaler_grid(config, limits);
        if (options.upload_chunk < 2 * static_cast<size_t>(config.in_channels))
            throw std::invalid_argument("Ltx25UpscalerRunner: upload_chunk is smaller than one latent cell");
        report_ = check_ltx25_upscaler_schema(file, config);

        max_cells_ = limits.cells();
        const size_t channels = static_cast<size_t>(config.in_channels), groups = static_cast<size_t>(config.groups);
        conv_rows_ = std::min(static_cast<size_t>(options.conv_rows), conv_gpu::round_up(4 * max_cells_, 32));
        uint64_t patch_elems = 0;
        net_.visit([&](Ltx25Conv& c) { patch_elems = std::max(patch_elems, detail::checked_mul(conv_rows_, detail::to_u64(c.gemm_k()))); },
                   [](Ltx25GroupNorm&) {});
        const uint64_t weight_bytes = ltx25_upscaler_weight_bytes(config, Ltx25ConvLayout::Packed);
        const uint64_t scratch = align_elems(ltx25_upscaler_scratch_elems(config, limits));
        const uint64_t part_floats = ((4 * max_cells_ + conv_gpu::kNormRows - 1) / conv_gpu::kNormRows + 1) * groups * 2;
        const uint64_t bf16_elems = detail::checked_sum(3 * scratch, align_elems(patch_elems), align_elems(5 * max_cells_ * channels) + 32);
        device_bytes_ = detail::checked_sum(weight_bytes, detail::checked_mul(bf16_elems, 2), part_floats * 4);
        require_free_vram(q_, device_bytes_, options.vram_reserve_bytes);

        const uint64_t max_stage_elems = (options.upload_chunk / (2 * channels)) * channels;
        const uint64_t host_elems = std::min<uint64_t>(4 * max_cells_ * channels, max_stage_elems);
        host_ = conv_gpu::HostStaging<uint16_t>(q_, static_cast<size_t>(host_elems));
        post_free_.armed = true;
        weights_ = {q_, static_cast<size_t>(weight_bytes)};
        activations_ = {q_, static_cast<size_t>(bf16_elems)};
        parts_ = {q_, static_cast<size_t>(part_floats)};
        x_ = activations_.get();
        t_ = x_ + scratch;
        u_ = t_ + scratch;
        patches_ = u_ + scratch;
        in_ = patches_ + align_elems(patch_elems);
        out_ = in_ + align_elems(max_cells_ * channels);

        conv_gpu::DeviceWriter writer(q_, weights_.get(), weight_bytes, options.upload_chunk);
        detail::load_upscaler(file, net_, Ltx25ConvLayout::Packed, writer);
    }

    Ltx25UpscalerRunner(const Ltx25UpscalerRunner&) = delete;
    Ltx25UpscalerRunner& operator=(const Ltx25UpscalerRunner&) = delete;

    const Ltx25UpscalerConfig& config() const { return net_.cfg; }
    const Ltx25FileReport& report() const { return report_; }
    uint64_t device_bytes() const { return device_bytes_; }

    // Host arrays, channels first, as run_ltx25_upscaler_cpu_ref(). Waits.
    void forward(std::span<const float> latent, std::span<float> out, const Ltx25LatentGrid& g) {
        check_grid(g);
        const size_t channels = static_cast<size_t>(net_.cfg.in_channels), cells = g.cells();
        if (latent.size() != cells * channels || out.size() != 4 * cells * channels)
            throw std::invalid_argument("Ltx25UpscalerRunner: the latent or the output has the wrong size");
        const size_t chunk_cells = host_.size() / channels;
        const QueueDrain drain(q_);
        for (size_t c0 = 0; c0 < cells; c0 += chunk_cells) {
            const size_t n = std::min(chunk_cells, cells - c0);
            for (size_t i = 0; i < n; ++i)
                for (size_t k = 0; k < channels; ++k) host_[i * channels + k] = f32_to_bf16(latent[k * cells + c0 + i]);
            q_.memcpy(in_ + c0 * channels, host_.data(), n * channels * 2);
            q_.wait_and_throw();
        }
        run(in_, out_, g);
        q_.wait_and_throw();
        const size_t out_cells = 4 * cells;
        for (size_t c0 = 0; c0 < out_cells; c0 += chunk_cells) {
            const size_t n = std::min(chunk_cells, out_cells - c0);
            q_.memcpy(host_.data(), out_ + c0 * channels, n * channels * 2);
            q_.wait_and_throw();
            for (size_t i = 0; i < n; ++i)
                for (size_t k = 0; k < channels; ++k) out[k * out_cells + c0 + i] = bf16_to_f32(host_[i * channels + k]);
        }
    }

    // Device arrays, BF16, channels last: in [cells][in_channels], out [4 * cells][in_channels], 64-byte aligned and not
    // overlapping. Waits.
    void forward_device(const uint16_t* in, uint16_t* out, const Ltx25LatentGrid& g) {
        check_grid(g);
        const size_t bytes = g.cells() * static_cast<size_t>(net_.cfg.in_channels) * 2;
        if (!in || !out || (reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) % 64 != 0 ||
            vid::detail::ranges_overlap(in, bytes, out, 4 * bytes))
            throw std::invalid_argument("Ltx25UpscalerRunner: the device arrays must be 64-byte aligned and must not overlap");
        const QueueDrain drain(q_);
        run(in, out, g);
        q_.wait_and_throw();
    }

private:
    static uint64_t align_elems(uint64_t elems) { return ltx25_align64(detail::checked_mul(elems, 2)) / 2; }

    void check_grid(const Ltx25LatentGrid& g) const {
        check_ltx25_upscaler_grid(net_.cfg, g);
        if (g.cells() > max_cells_) throw std::invalid_argument("Ltx25UpscalerRunner: the latent exceeds the limits");
    }

    struct Ops {
        Ltx25UpscalerRunner& r;

        void conv(const Ltx25Conv& c, const Ltx25ConvMap& m, const uint16_t* x, uint16_t* y) {
            const size_t rows = m.rows();
            for (size_t first = 0; first < rows; first += r.conv_rows_) {
                const size_t count = std::min(r.conv_rows_, rows - first);
                conv_gpu::launch_patches<uint16_t>(r.q_, x, r.patches_, m, first, count, c.taps(), c.in);
                vid::launch_bf16_xmx_gemm<uint16_t>(r.q_, r.patches_, {c.w, vid::WeightLayout::Vnni16}, c.b,
                                                    y + first * static_cast<size_t>(c.out), static_cast<int>(count), c.gemm_n(), c.gemm_k());
            }
        }
        void norm(const Ltx25GroupNorm& n, const uint16_t* y, const uint16_t* residual, uint16_t* out, size_t rows) {
            const Ltx25UpscalerConfig& cfg = r.net_.cfg;
            const size_t groups = static_cast<size_t>(cfg.groups), chunks = (rows + conv_gpu::kNormRows - 1) / conv_gpu::kNormRows;
            const uint32_t C = static_cast<uint32_t>(cfg.mid_channels), G = static_cast<uint32_t>(cfg.groups);
            const uint32_t total = static_cast<uint32_t>(rows * C);
            float* const stats = r.parts_.get();
            float* const part = stats + groups * 2;
            constexpr size_t wg = conv_gpu::kWg;
            r.q_.parallel_for(sycl::nd_range<2>({chunks, groups * wg}, {1, wg}), conv_gpu::GroupStatsKernel{{}, y, part, rows, C, G});
            r.q_.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                              conv_gpu::GroupJoinKernel{{}, part, stats, rows, G, cfg.norm_eps, 1.0f / static_cast<float>(C / G)});
            r.q_.parallel_for(sycl::nd_range<1>(conv_gpu::round_up(total, wg), wg),
                              conv_gpu::GroupNormSiluKernel{{}, y, residual, n.w, n.b, stats, out, total, C, C / G});
        }
        void pixel_shuffle(const uint16_t* in, uint16_t* out, const Ltx25LatentGrid& g) {
            const uint32_t C = static_cast<uint32_t>(r.net_.cfg.mid_channels), total = static_cast<uint32_t>(4 * g.cells() * C);
            r.q_.parallel_for(sycl::nd_range<1>(conv_gpu::round_up(total, conv_gpu::kWg), conv_gpu::kWg),
                              conv_gpu::PixelShuffleKernel{{}, in, out, total, static_cast<uint32_t>(g.height), static_cast<uint32_t>(g.width), C});
        }
    };

    void run(const uint16_t* in, uint16_t* out, const Ltx25LatentGrid& g) {
        Ops ops{*this};
        run_ltx25_upscaler(ops, net_, g, in, out, x_, t_, u_);
    }

    sycl::queue q_;
    Ltx25UpscalerNet net_;
    Ltx25FileReport report_;
    size_t max_cells_, conv_rows_;
    uint64_t device_bytes_ = 0;
    uint16_t *x_ = nullptr, *t_ = nullptr, *u_ = nullptr, *patches_ = nullptr, *in_ = nullptr, *out_ = nullptr;
    conv_gpu::HostStaging<uint16_t> host_;      // bounded <=16 MiB staging quarantined on drain failure
    PostFreeDrain post_free_;                   // before the allocations: runs after they are freed
    DevAlloc<std::byte> weights_;
    DevAlloc<uint16_t> activations_;
    DevAlloc<float> parts_;                     // [groups][2] joined statistics, then the partial ones
    QueueDrain drain_{q_};                      // last member: destroyed first
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
