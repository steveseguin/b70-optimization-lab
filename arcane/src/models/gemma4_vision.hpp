#pragma once
// Gemma 4 12B unified vision embedder. The layout and operations follow the
// gemma4uv graph, dynamic image processor and position inputs in llama.cpp's mtmd.
#include "device.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <array>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace b70::gemma4_vision {

inline constexpr int patch = 48;  // the spatial merge factor of 3 is folded into the 16-pixel patch convolution
inline constexpr int patch_width = 3 * patch * patch, hidden = 3840;
inline constexpr int min_patches = 70, max_patches = 1120;

struct Geometry {
    int width, height, cols, rows_high, rows;
    size_t rgb_bytes;
};

inline Geometry plan_geometry(int w, int h) {
    if (w < 1 || h < 1 || w > 16384 || h > 16384)
        throw std::invalid_argument("gemma4 vision: RGB width and height must be 1..16384");
    auto grid = [](int size) { return std::max(1, int(std::round(float(size) / patch))); };
    int nx = grid(w), ny = grid(h);
    if (nx * ny > max_patches) {
        const float beta = std::sqrt(float(h) * w / (max_patches * patch * patch));
        nx = std::max(1, int(std::floor((w / beta) / patch)));
        ny = std::max(1, int(std::floor((h / beta) / patch)));
    } else if (nx * ny < min_patches) {
        const float beta = std::sqrt(float(min_patches * patch * patch) / (float(h) * w));
        nx = int(std::ceil((w * beta) / patch));
        ny = int(std::ceil((h * beta) / patch));
    }
    if (nx < 1 || ny < 1 || nx * ny > max_patches)
        throw std::invalid_argument("gemma4 vision: resized picture exceeds the position table");
    return {nx * patch, ny * patch, nx, ny, nx * ny, size_t(w) * h * 3};
}

inline std::vector<uint8_t> read_rgb(const std::string& path, size_t bytes) {
    struct Input {
        int fd;
        ~Input() { if (fd >= 0) ::close(fd); }
    } file{::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    struct stat st{};
    if (file.fd < 0 || ::fstat(file.fd, &st) || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || uint64_t(st.st_size) != bytes)
        throw std::invalid_argument("gemma4 vision: expected a regular RGB file of " + std::to_string(bytes) + " bytes: " + path);
    std::vector<uint8_t> data(bytes);
    for (size_t off = 0; off < bytes;) {
        const ssize_t n = ::read(file.fd, data.data() + off, bytes - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::invalid_argument("gemma4 vision: incomplete RGB file: " + path);
        off += size_t(n);
    }
    return data;
}

namespace detail {

// GGUFFile validates the header but skips floating-point arrays. Walk just the
// mapped header to check the RGB transform pack_rgb implements.
inline void validate_normalization(const GGUFFile& model) {
    const uint8_t* next = model.file.data;
    const uint8_t* end = next + std::min<uint64_t>(model.data_offset, model.file.size);
    auto take = [&](uint64_t bytes) {
        if (bytes > uint64_t(end - next))
            throw std::invalid_argument("gemma4 vision: truncated GGUF metadata");
        const auto* start = next;
        next += bytes;
        return start;
    };
    auto read = [&](auto value) {
        std::memcpy(&value, take(sizeof(value)), sizeof(value));
        return value;
    };
    auto string_value = [&] {
        const auto size = read(uint64_t{});
        return std::string_view(reinterpret_cast<const char*>(take(size)), size);
    };
    take(16);  // magic, version, tensor count
    const auto fields = read(uint64_t{});
    for (uint64_t i = 0; i < fields; ++i) {
        const auto key = string_value();
        const auto type = read(uint32_t{});
        const bool array = type == 9;
        const auto element = array ? read(uint32_t{}) : type;
        const auto count = array ? read(uint64_t{}) : 1;
        if (key == "clip.vision.image_mean" || key == "clip.vision.image_std") {
            const auto fail = [&] {
                throw std::invalid_argument("gemma4 vision: incompatible " + std::string(key));
            };
            if (!array || (element != 6 && element != 12) || count != 3) fail();
            const double expected = key == "clip.vision.image_mean" ? 0.0 : 1.0;
            for (int channel = 0; channel < 3; ++channel) {
                const double actual = element == 6 ? read(float{}) : read(double{});
                if (actual != expected) fail();
            }
        } else if (element == 8) {
            for (uint64_t j = 0; j < count; ++j) string_value();
        } else {
            constexpr std::array<unsigned, 13> widths{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (element >= widths.size() || !widths[element] || count > uint64_t(end - next) / widths[element])
                throw std::invalid_argument("gemma4 vision: invalid GGUF metadata");
            take(count * widths[element]);
        }
    }
}

// Pillow RGB8 bicubic. Normalize a clipped Keys filter at each half-pixel
// centre, widen for downsampling and round to RGB8 after each separable pass.
struct Filter {
    int first;
    std::vector<int32_t> taps;
};

inline std::vector<Filter> filters(int src, int dst) {
    const double scale = double(src) / dst, radius = std::max(scale, 1.0), inv = 1.0 / radius;
    std::vector<Filter> out(static_cast<size_t>(dst));
    std::vector<double> weights;
    for (int i = 0; i < dst; ++i) {
        auto& f = out[i];
        const double centre = (i + 0.5) * scale;
        f.first = std::max(0, int(centre - 2.0 * radius + 0.5));
        const int end = std::min(src, int(centre + 2.0 * radius + 0.5));
        double total = 0.0;
        weights.clear();
        for (int j = f.first; j < end; ++j) {
            const double x = std::abs((j - centre + 0.5) * inv);
            const double v = x < 1.0 ? ((1.5 * x - 2.5) * x) * x + 1.0 :
                             x < 2.0 ? -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0) : 0.0;
            weights.push_back(v);
            total += v;
        }
        f.taps.reserve(weights.size());
        for (double v : weights) f.taps.push_back(int32_t(std::round((v / total) * (1 << 22))));
    }
    return out;
}

inline std::array<uint8_t, 3> sample(const uint8_t* base, size_t stride, const Filter& f) {
    int sum[3] = {1 << 21, 1 << 21, 1 << 21};
    const uint8_t* start = base + size_t(f.first) * stride;
    for (size_t i = 0; i < f.taps.size(); ++i)
        for (int c = 0; c < 3; ++c) sum[c] += start[i * stride + c] * f.taps[i];
    std::array<uint8_t, 3> pixel{};
    for (int c = 0; c < 3; ++c) pixel[c] = uint8_t(std::clamp(sum[c] >> 22, 0, 255));
    return pixel;
}

inline std::vector<float> pack_rgb(const uint8_t* src, int w, int h, const Geometry& g) {
    // The 12B unified projector declares RGB mean [0,0,0] and std [1,1,1].
    // Precompute u8 / 255 in FP32, including when host reciprocal math is enabled.
    static constexpr auto normalized = [] {
        std::array<float, 256> values{};
        for (size_t i = 0; i < values.size(); ++i) values[i] = float(i) / 255.0f;
        return values;
    }();
    std::vector<uint8_t> horizontal;
    const size_t stride = size_t(g.width) * 3;
    if (w != g.width) {
        horizontal.resize(stride * h);
        const auto fx = filters(w, g.width);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < g.width; ++x) {
                const auto pixel = sample(src + size_t(y) * w * 3, 3, fx[x]);
                std::copy(pixel.begin(), pixel.end(), horizontal.data() + size_t(y) * stride + x * 3);
            }
        src = horizontal.data();
    }
    const auto fy = h == g.height ? std::vector<Filter>{} : filters(h, g.height);
    std::vector<float> packed(size_t(g.rows) * patch_width);
    for (int y = 0; y < g.height; ++y) {
        for (int x = 0; x < g.width; ++x) {
            const uint8_t* base = src + x * 3;
            std::array<uint8_t, 3> pixel;
            if (fy.empty()) std::copy_n(base + size_t(y) * stride, 3, pixel.begin());
            else pixel = sample(base, stride, fy[y]);
            // im2col order: row-major patch grid and [channel][ky][kx] within each patch.
            const int row = (y / patch) * g.cols + x / patch;
            const int offset = (y % patch) * patch + x % patch;
            for (int c = 0; c < 3; ++c)
                packed[size_t(row) * patch_width + c * patch * patch + offset] = normalized[pixel[c]];
        }
    }
    return packed;
}

struct KernelProperties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

// One subgroup per row. All reads contributing to the reduction finish before
// the same subgroup writes the normalized row back in place.
template<bool RMS, bool Position>
struct Normalize : KernelProperties {
    float* values;
    const float *weight, *bias, *positions;
    int width, grid_cols;
    float eps;

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row = int(it.get_group(0)), lane = int(sg.get_local_linear_id());
        float* x = values + size_t(row) * width;
        auto value = [&](int i) {
            if constexpr (Position) {
                const size_t col = row % grid_cols, y = row / grid_cols;
                return (x[i] + positions[col * hidden + i]) + positions[(max_patches + y) * hidden + i];
            } else {
                return x[i];
            }
        };
        float mean = 0;
        if constexpr (!RMS) {
            // Centre the mean accumulation so a constant-color row has exactly zero variance.
            const float anchor = value(0);
            for (int i = lane; i < width; i += 16) mean += value(i) - anchor;
            mean = anchor + sycl::reduce_over_group(sg, mean, sycl::plus<float>{}) / width;
        }
        float variance = 0;
        for (int i = lane; i < width; i += 16) {
            const float d = value(i) - mean;
            variance = sycl::fma(d, d, variance);
        }
        const float scale = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, variance, sycl::plus<float>{}) / width + eps);
        for (int i = lane; i < width; i += 16) {
            const float v = (value(i) - mean) * scale;
            if constexpr (RMS) x[i] = v;
            else x[i] = v * weight[i] + bias[i];
        }
    }
};

// One subgroup computes one output channel for four consecutive patches.
// Keep the Q8_0 block's FP16 scale and 32 signed bytes intact on device.
template<GGMLType WT, bool Patch>
struct Project : KernelProperties {
    const uint8_t* weight;
    const float *x, *bias;
    float* y;
    int rows;
#ifdef B70_XE_LPG
    // Keep the 432-iteration patch dot product a runtime loop. The Windows
    // driver can spend minutes compiling the fully specialized projection.
    int cols = Patch ? patch_width : hidden;
#endif

    void operator()(sycl::nd_item<1> it) const {
#ifndef B70_XE_LPG
        constexpr int cols = Patch ? patch_width : hidden;
#endif
        auto sg = it.get_sub_group();
        const int job = int(it.get_global_linear_id() / 16);
        const int lane = int(sg.get_local_linear_id());
        const int channel = job % hidden, first = job / hidden * 4;
        float acc[4] = {};
        for (int i = lane; i < cols; i += 16) {
            float v;
            if constexpr (WT == GGML_Q8_0) {
                const uint8_t* block = weight + (size_t(channel) * (cols / 32) + i / 32) * 34;
                const float scale = float(*reinterpret_cast<const sycl::half*>(block));
                v = scale * float(reinterpret_cast<const int8_t*>(block + 2)[i % 32]);
            } else if constexpr (WT == GGML_F16) {
                v = float(reinterpret_cast<const sycl::half*>(weight)[size_t(channel) * cols + i]);
            } else if constexpr (WT == GGML_BF16) {
                v = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(weight)[size_t(channel) * cols + i]);
            } else {
                static_assert(WT == GGML_F32);
                v = reinterpret_cast<const float*>(weight)[size_t(channel) * cols + i];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (first + j < rows) acc[j] = sycl::fma(v, x[size_t(first + j) * cols + i], acc[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>{});
            if constexpr (Patch) sum += bias[channel];
            if (lane == 0 && first + j < rows) y[size_t(first + j) * hidden + channel] = sum;
        }
    }
};

template<bool Patch>
inline void project(sycl::queue& q, sycl::nd_range<1> range, const DevWeight& w,
                    const float* x, const float* bias, float* y, int rows) {
    auto launch = [&]<GGMLType WT>() {
        q.parallel_for(range, Project<WT, Patch>{{}, w.ptr, x, bias, y, rows});
    };
    switch (w.type) {
        case GGML_F32:  return launch.template operator()<GGML_F32>();
        case GGML_F16:  return launch.template operator()<GGML_F16>();
        case GGML_BF16: return launch.template operator()<GGML_BF16>();
        case GGML_Q8_0: return launch.template operator()<GGML_Q8_0>();
        default: throw std::invalid_argument("gemma4 vision: unsupported projector weight type");
    }
}

inline void validate_matrix(const TensorInfo& t, int cols) {
    if ((t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_BF16 && t.type != GGML_Q8_0) ||
        t.n_dims != 2 || t.ne[0] != uint64_t(cols) || t.ne[1] != hidden ||
        t.nbytes != ggml_row_bytes(t.type, cols) * hidden)
        throw std::invalid_argument("gemma4 vision: incompatible tensor " + t.name);
}

}  // namespace detail

class Encoder {
public:
    Encoder(const std::string& path, DeviceContext& dc, int n_embd) : q(dc.q) {
        if (!q.is_in_order()) throw std::invalid_argument("gemma4 vision: queue must be in-order");
        const size_t bytes_before = dc.total_vram_bytes;
        GGUFFile model(path, GGUFFile::SingleFileOnly{});
        auto type = model.meta_s.find("clip.vision.projector_type");
        if (type == model.meta_s.end()) type = model.meta_s.find("clip.projector_type");
        const auto arch = model.meta_s.find("general.architecture");
        if (arch == model.meta_s.end() || arch->second != "clip" ||
            type == model.meta_s.end() || type->second != "gemma4uv")
            throw std::invalid_argument("gemma4 vision: expected a gemma4uv image projector");
        auto require = [&](const char* k, int expected) {
            const auto it = model.meta_i.find(k);
            if (it == model.meta_i.end() || it->second != expected)
                throw std::invalid_argument(std::string("gemma4 vision: incompatible ") + k);
        };
        require("clip.has_vision_encoder", 1);
        require("clip.vision.block_count", 0);
        require("clip.vision.patch_size", 16);
        require("clip.vision.embedding_length", hidden);
        require("clip.vision.projection_dim", hidden);
        detail::validate_normalization(model);
        if (model.meta_i.count("clip.vision.projector.scale_factor")) require("clip.vision.projector.scale_factor", 3);
        if (n_embd != hidden) throw std::invalid_argument("gemma4 vision: text embedding width must be 3840");
        if (auto it = model.meta_f.find("clip.vision.attention.layer_norm_epsilon"); it != model.meta_f.end())
            rms_eps = static_cast<float>(it->second);
        if (!std::isfinite(rms_eps) || rms_eps <= 0) throw std::invalid_argument("gemma4 vision: invalid RMS epsilon");

        const auto& patch_matrix = model.require("v.patch_embd.weight");
        const auto& output_matrix = model.require("mm.input_projection.weight");
        detail::validate_matrix(patch_matrix, patch_width);
        detail::validate_matrix(output_matrix, hidden);
        std::vector<uint8_t> stage(size_t(8) << 20);
        // Register every allocation with the caller's rollback checkpoint without a realloc after malloc_device.
        dc.allocs.reserve(dc.allocs.size() + 12);
        auto upload = [&](const std::string& name, uint32_t dtype, std::initializer_list<uint64_t> dims) {
            const auto& t = model.require(name);
            if (t.type != dtype || t.n_dims != dims.size() || !std::equal(dims.begin(), dims.end(), t.ne))
                throw std::invalid_argument("gemma4 vision: incompatible tensor " + name);
            return dc.upload_weight(t, stage, t.file_ptr).ptr;
        };
        for (int layer = 0; layer < 3; ++layer) {
            const std::string base = "v.patch_norm." + std::to_string(layer + 1);
            const auto width = uint64_t(layer ? hidden : patch_width);
            norm_weights[layer] = reinterpret_cast<const float*>(upload(base + ".weight", GGML_F32, {width}));
            norm_biases[layer] = reinterpret_cast<const float*>(upload(base + ".bias", GGML_F32, {width}));
        }
        patch_weight = dc.upload_weight(patch_matrix, stage, patch_matrix.file_ptr);
        patch_bias = reinterpret_cast<const float*>(upload("v.patch_embd.bias", GGML_F32, {hidden}));
        positions = reinterpret_cast<const float*>(upload("v.position_embd.weight", GGML_F32, {hidden, max_patches, 2}));
        output_weight = dc.upload_weight(output_matrix, stage, output_matrix.file_ptr);
        patches = dc.alloc_dev<float>(size_t(max_patches) * patch_width);
        features = dc.alloc_dev<float>(size_t(max_patches) * hidden);
        bytes_used = dc.total_vram_bytes - bytes_before;
        identity = std::hash<std::string>{}(path) ^ model.file.size;
    }

    Geometry geometry(int w, int h) const { return plan_geometry(w, h); }
    int max_picture_rows() const { return max_patches; }
    size_t device_bytes() const { return bytes_used; }
    uint64_t projector_identity() const { return identity; }
    double last_seconds() const { return seconds; }

    int encode(const uint8_t* rgb, size_t len, int w, int h, std::vector<float>& out) {
        const auto start = std::chrono::steady_clock::now();
        const Geometry g = geometry(w, h);
        if (!rgb || len != g.rgb_bytes) throw std::invalid_argument("gemma4 vision: incorrect RGB buffer size");
        const auto pixels = detail::pack_rgb(rgb, w, h, g);
        std::vector<float> result(size_t(g.rows) * hidden);
        q.memcpy(patches, pixels.data(), pixels.size() * sizeof(float)).wait_and_throw();

        const sycl::nd_range<1> norm(size_t(g.rows) * 16, 16);
        const sycl::nd_range<1> mat(size_t((g.rows + 3) / 4) * hidden * 16, 128);
        q.parallel_for(norm, detail::Normalize<false, false>{{}, patches, norm_weights[0], norm_biases[0], nullptr,
                                                            patch_width, g.cols, 1e-5f});
        detail::project<true>(q, mat, patch_weight, patches, patch_bias, features, g.rows);
        q.parallel_for(norm, detail::Normalize<false, false>{{}, features, norm_weights[1], norm_biases[1], nullptr,
                                                            hidden, g.cols, 1e-5f});
        q.parallel_for(norm, detail::Normalize<false, true>{{}, features, norm_weights[2], norm_biases[2], positions,
                                                           hidden, g.cols, 1e-5f});
        q.parallel_for(norm, detail::Normalize<true, false>{{}, features, nullptr, nullptr, nullptr, hidden, g.cols, rms_eps});
        // Reuse the larger patch buffer for the projected rows.
        detail::project<false>(q, mat, output_weight, features, nullptr, patches, g.rows);
        q.memcpy(result.data(), patches, result.size() * sizeof(float)).wait_and_throw();
        out.swap(result);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return g.rows;
    }

private:
    sycl::queue& q;
    std::array<const float*, 3> norm_weights{}, norm_biases{};
    DevWeight patch_weight, output_weight;
    const float *patch_bias = nullptr, *positions = nullptr;
    float *patches = nullptr, *features = nullptr;
    float rms_eps = 1e-6f;
    size_t bytes_used = 0;
    uint64_t identity = 0;
    double seconds = 0;
};

}  // namespace b70::gemma4_vision
