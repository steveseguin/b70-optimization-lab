#pragma once
// Muse Glimmer 1.5 INT4 projector, CPU reference. Geometry and arithmetic
// follow llama.cpp 7d7f0287530b tools/mtmd and ggml/src/ggml-cpu/ops.cpp.
// All tensor shapes below use GGML order (first dimension contiguous).
#include "gguf.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::muse::vision {

struct MuseVisionConfig {
    std::string_view projector_type = "muse-glimmer-1.5";
    int block_count = 50, embedding_length = 1536, feed_forward_length = 8960;
    int head_count = 16, head_dim = 96, patch_size = 14, image_size = 896;
    int merge = 2, projection_dim = 6656;
    float layer_norm_epsilon = 1e-5f;
    std::array<float, 3> image_mean{.5f, .5f, .5f}, image_std{.5f, .5f, .5f};
    // Graph constants or inferred from shapes, not separate GGUF keys.
    int sparse_factor = 4, patch_temporal = 2, pgrid = 32, max_tokens = 4096;
    float rope_theta = 10000.f;
};

namespace detail {
[[noreturn]] inline void fail(std::string_view what) {
    throw std::invalid_argument("Muse vision: invalid " + std::string(what));
}

inline int area(int w, int h) {
    if (w <= 0 || h <= 0 || w > std::numeric_limits<int>::max() / h) fail("dimensions");
    return w * h;
}

// GGUFFile skips float arrays and the vocabulary. Walk only the already
// mapped header, with no tensor reads and no vocabulary-sized allocations.
struct Cursor {
    std::span<const uint8_t> bytes;
    void skip(uint64_t n) {
        if (n > bytes.size()) fail("metadata length");
        bytes = bytes.subspan(n);
    }
    template<class T> T read() {
        T value;
        const auto* p = bytes.data();
        skip(sizeof(T));
        std::memcpy(&value, p, sizeof(T));
        return value;
    }
    std::string_view str(size_t limit = std::numeric_limits<size_t>::max()) {
        const auto len = read<uint64_t>();
        if (len > limit) fail("metadata string size");
        const auto* p = bytes.data();
        skip(len);
        return {reinterpret_cast<const char*>(p), size_t(len)};
    }
};

// Wire types in the 20-key publisher header. The shared loader coalesces
// integer types and skips both float arrays, so also check the raw tags.
inline uint32_t field_type(std::string_view key) {
    if (key == "clip.has_vision_encoder" || key == "clip.use_gelu") return 7; // bool
    if (key == "clip.vision.image_mean" || key == "clip.vision.image_std") return 9; // array
    if (key == "clip.vision.attention.layer_norm_epsilon") return 6; // float32
    if (key == "general.architecture" || key == "general.type" || key == "general.name" ||
        key == "general.size_label" || key == "clip.vision.projector_type") return 8; // string
    return 4; // uint32
}

// GGML Q4_1 has two fp16 parameters followed by 16 packed bytes per 32
// values (ggml-common.h block_q4_1). Arcane currently defines type 3 but
// its ggml_row_bytes rejects it, so keep this exception projector-local.
inline size_t row_bytes(uint32_t type, uint64_t width) {
    if (type != GGML_Q4_1) return ggml_row_bytes(type, width);
    if (width % 32) fail("Q4_1 row");
    return width / 32 * 20;
}
} // namespace detail

// Own the read-only mapping so the TensorInfo views remain usable by the
// next stage. This path works before the shared loader gains Q4_1 support.
struct MuseProjectorHeader {
    MappedFile file;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    std::unordered_map<std::string, std::array<float,3>> rgb;
    std::unordered_map<std::string, TensorInfo> tensors;

    explicit MuseProjectorHeader(const std::string& path) : file(path) {
        using detail::fail;
        detail::Cursor cur{{file.data, file.size}};
        if (cur.read<uint32_t>() != 0x46554747 || cur.read<uint32_t>() != 3 ||
            cur.read<uint64_t>() != 810 || cur.read<uint64_t>() != 20) fail("projector header");
        for (int i = 0; i < 20; ++i) {
            std::string key(cur.str(128));
            const auto type = cur.read<uint32_t>();
            if (type != detail::field_type(key)) fail(key);
            switch (type) {
                case 4: meta_i[key] = cur.read<uint32_t>(); break;
                case 6: meta_f[key] = cur.read<float>(); break;
                case 7: meta_i[key] = cur.read<uint8_t>(); break;
                case 8: meta_s[key] = cur.str(128); break;
                case 9:
                    if (cur.read<uint32_t>() != 6 || cur.read<uint64_t>() != 3) fail(key);
                    for (float& x : rgb[key]) x = cur.read<float>();
                    break;
                default: fail(key);
            }
        }
        for (int i = 0; i < 810; ++i) {
            std::string key(cur.str(128));
            auto [it, inserted] = tensors.try_emplace(key);
            if (!inserted) fail(key);
            auto& t = it->second;
            t.name = key;
            t.n_dims = cur.read<uint32_t>();
            if (!t.n_dims || t.n_dims > 4) fail(key);
            for (unsigned d = 0; d < t.n_dims; ++d) {
                t.ne[d] = cur.read<uint64_t>();
                if (!t.ne[d] || t.ne[d] > 8960) fail(key);
            }
            t.type = cur.read<uint32_t>();
            t.offset = cur.read<uint64_t>();
            t.nbytes = detail::row_bytes(t.type, t.ne[0]);
            for (unsigned d = 1; d < t.n_dims; ++d) {
                if (t.nbytes > file.size / t.ne[d]) fail(key);
                t.nbytes *= t.ne[d];
            }
        }
        const size_t start = (file.size - cur.bytes.size() + 31) & ~size_t(31);
        std::vector<std::pair<size_t,size_t>> ranges;
        for (auto& [name,t] : tensors) {
            if (start > file.size || t.offset % 32 || t.offset > file.size - start ||
                t.nbytes > file.size - start - t.offset) fail(name);
            ranges.emplace_back(t.offset, t.offset + t.nbytes);
            t.file_ptr = &file;
            t.host_ptr = file.data + start + t.offset;
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i-1].second) fail("overlapping tensors");
    }
};

namespace detail {
template<class Header>
inline MuseVisionConfig validate_header(const Header& gg, const std::unordered_map<std::string, std::array<float,3>>& rgb) {
    const MuseVisionConfig cfg;
    // mtmd-impl.h in the reference checkout registers "muse-glimmer".
    // The publisher's actual 1.5 file uses the versioned vision key below.
    auto check = [](const auto& map, const char* key, auto expected) {
        auto it = map.find(key);
        if (it == map.end() || it->second != expected) detail::fail(key);
    };
    check(gg.meta_s, "general.architecture", "clip");
    check(gg.meta_s, "general.type", "mmproj");
    check(gg.meta_s, "general.name", "Muse Glimmer 1.5 30B vision projector (for INT4)");
    check(gg.meta_s, "general.size_label", "1.9B");
    check(gg.meta_s, "clip.vision.projector_type", cfg.projector_type);
    check(gg.meta_i, "general.file_type", 3);
    check(gg.meta_i, "general.quantization_version", 2);
    check(gg.meta_i, "clip.has_vision_encoder", 1);
    check(gg.meta_i, "clip.use_gelu", 1);
    check(gg.meta_i, "clip.vision.projection_dim", cfg.projection_dim);
    check(gg.meta_i, "clip.vision.image_size", cfg.image_size);
    check(gg.meta_i, "clip.vision.patch_size", cfg.patch_size);
    check(gg.meta_i, "clip.vision.embedding_length", cfg.embedding_length);
    check(gg.meta_i, "clip.vision.feed_forward_length", cfg.feed_forward_length);
    check(gg.meta_i, "clip.vision.block_count", cfg.block_count);
    check(gg.meta_i, "clip.vision.attention.head_count", cfg.head_count);
    check(gg.meta_i, "clip.vision.spatial_merge_size", cfg.merge);
    check(gg.meta_f, "clip.vision.attention.layer_norm_epsilon", cfg.layer_norm_epsilon);
    if (gg.meta_i.size() != 12 || gg.meta_s.size() != 5 || gg.meta_f.size() != 1 || rgb.size() != 2)
        fail("projector metadata");
    check(rgb, "clip.vision.image_mean", cfg.image_mean);
    check(rgb, "clip.vision.image_std", cfg.image_std);

    auto tensor = [&](const std::string& name, uint32_t type, std::initializer_list<uint64_t> dims) {
        auto it = gg.tensors.find(name);
        if (it == gg.tensors.end()) fail(name);
        const auto& t = it->second;
        if (t.name != name || t.n_dims != dims.size() || t.type != type || !std::equal(dims.begin(), dims.end(), t.ne))
            fail(name);
        size_t bytes = row_bytes(type, t.ne[0]);
        for (unsigned i = 1; i < t.n_dims; ++i) bytes *= t.ne[i];
        if (t.nbytes != bytes) fail(name);
    };
    if (gg.tensors.size() != 810) fail("tensor count");
    tensor("v.patch_embd.weight", GGML_F32, {14,14,3,1536});
    tensor("v.patch_embd.weight.1", GGML_F32, {14,14,3,1536});
    tensor("v.position_embd.weight", GGML_F32, {1536,1024});
    auto norm = [&](const std::string& name) {
        tensor(name + ".weight", GGML_F32, {1536});
        tensor(name + ".bias", GGML_F32, {1536});
    };
    norm("v.pre_ln");
    norm("v.post_ln");
    for (int i = 0; i < cfg.block_count; ++i) {
        const auto prefix = "v.blk." + std::to_string(i) + ".";
        norm(prefix + "ln1");
        norm(prefix + "ln2");
        auto linear = [&](const std::string& name, uint32_t type, uint64_t in, uint64_t out) {
            tensor(prefix + name + ".weight", type, {in,out});
            tensor(prefix + name + ".bias", GGML_F32, {out});
        };
        for (auto key : {"attn_q","attn_k","attn_out"}) linear(key, GGML_Q4_1, 1536, 1536);
        linear("attn_v", GGML_Q8_0, 1536, 1536);
        linear("ffn_up", GGML_Q4_1, 1536, 8960);
        linear("ffn_down", GGML_Q8_0, 8960, 1536);
    }
    tensor("mm.0.weight", GGML_BF16, {6144,4096});
    tensor("mm.1.weight", GGML_BF16, {4096,4096});
    tensor("mm.2.weight", GGML_BF16, {4096,6656});
    return cfg;
}

// Read a filtered subset of metadata skipped by GGUFFile, without
// copying strings or stepping past the beginning of the tensor data.
template<class Visit>
inline uint64_t metadata(const GGUFFile& gg, Visit visit) {
    if (gg.data_offset > gg.file.size) fail("header size");
    Cursor cur{{gg.file.data, size_t(gg.data_offset)}};
    cur.skip(16);
    const auto count = cur.read<uint64_t>();
    constexpr int widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    for (uint64_t i = 0; i < count; ++i) {
        const auto key = cur.str();
        const auto type = cur.read<uint32_t>();
        const auto elem = type == 9 ? cur.read<uint32_t>() : type;
        const auto n = type == 9 ? cur.read<uint64_t>() : 1;
        visit(key, type, elem, n, cur);
        if (elem == 8) {
            for (uint64_t j = 0; j < n; ++j) cur.str();
        } else {
            if (elem >= std::size(widths) || !widths[elem] || n > cur.bytes.size() / widths[elem])
                fail(key);
            cur.skip(n * widths[elem]);
        }
    }
    return count;
}
} // namespace detail

inline MuseVisionConfig validate_mmproj(const MuseProjectorHeader& gg) {
    return detail::validate_header(gg, gg.rgb);
}

inline MuseVisionConfig validate_mmproj(const GGUFFile& gg) {
    std::unordered_map<std::string, std::array<float,3>> rgb;
    const auto count = detail::metadata(gg, [&](std::string_view key, uint32_t type, uint32_t elem,
                                                uint64_t n, detail::Cursor cur) {
        if (type != detail::field_type(key)) detail::fail(key);
        if (type != 9) return;
        if (elem != 6 || n != 3 || rgb.contains(std::string(key))) detail::fail(key);
        for (float& x : rgb[std::string(key)]) x = cur.read<float>();
    });
    if (count != 20) detail::fail("projector metadata count");
    return detail::validate_header(gg, rgb);
}

struct VisionTokenIds { int32_t image_start = -1, patch = -1, image_end = -1; };

inline VisionTokenIds resolve_vision_token_ids(const GGUFFile& text_model) {
    VisionTokenIds ids;
    detail::metadata(text_model, [&](std::string_view key, uint32_t type, uint32_t elem, uint64_t n, detail::Cursor cur) {
        if (key != "tokenizer.ggml.tokens") return;
        if (type != 9 || elem != 8 || n > std::numeric_limits<int32_t>::max()) detail::fail(key);
        for (uint64_t i = 0; i < n; ++i) {
            auto token = cur.str();
            auto set = [&](int32_t& id) {
                if (id != -1) detail::fail(token);
                id = int32_t(i);
            };
            if (token == "<|image_start|>") set(ids.image_start);
            if (token == "<|patch|>") set(ids.patch);
            if (token == "<|image_end|>") set(ids.image_end);
        }
    });
    if (ids.image_start < 0 || ids.patch < 0 || ids.image_end < 0) detail::fail("vision tokens");
    return ids;
}

struct ImageSize {
    int width, height;
    bool operator==(const ImageSize&) const = default;
};

// Return pixels. mtmd-image.cpp uses patch_hw * merge pixels per output
// token on each axis. Divide the result by patch_hw for build_grid_plan.
inline ImageSize grid_size(int img_w, int img_h, int patch_hw = 14, int merge = 2, int max_tokens = 4096) {
    if (img_w <= 0 || img_h <= 0 || max_tokens <= 0) detail::fail("image geometry");
    const int step = detail::area(patch_hw, merge);
    double h = double(img_h) / step, w = double(img_w) / step;
    const double ratio = w / h;
    if (h * w > max_tokens) {
        h = std::sqrt(double(max_tokens) / ratio);
        w = h * ratio;
    }
    const double target = double(img_h) / img_w;
    int64_t bh = 0, bw = 0;
    double best = 0;
    for (int64_t y : {int64_t(std::floor(h)), int64_t(std::ceil(h))}) {
        for (int64_t x : {int64_t(std::floor(w)), int64_t(std::ceil(w))}) {
            if (!x || !y || x * y > max_tokens) continue;
            const double error = std::abs(double(y) / x - target);
            if (!bh || error < best || (error == best && x * y > bw * bh)) {
                best = error;
                bh = y;
                bw = x;
            }
        }
    }
    // Preserve mtmd's fallback even for extreme aspect ratios where
    // rounding the short edge up to one can exceed the nominal budget.
    if (!bh) {
        bh = std::max(1LL, std::llround(h));
        bw = std::max(1LL, std::llround(w));
    }
    if (bw * step > std::numeric_limits<int>::max() || bh * step > std::numeric_limits<int>::max())
        detail::fail("target size");
    return {int(bw * step), int(bh * step)};
}

struct GridPlan {
    int n_tok = 0, n_out = 0;
    std::vector<int32_t> sp_perm, sp_window_offsets, sp_window_lens, inv_perm, pos_w, pos_h, ds_perm;
};

inline GridPlan build_grid_plan(int grid_w, int grid_h, int pgrid = 32, int merge = 2) {
    GridPlan p;
    p.n_tok = detail::area(grid_w, grid_h);
    if (pgrid <= 0 || merge <= 0 || grid_w % merge || grid_h % merge) detail::fail("patch grid");
    p.n_out = p.n_tok / (merge * merge);
    p.sp_perm.reserve(p.n_tok);
    p.inv_perm.resize(p.n_tok);
    p.pos_w.reserve(p.n_tok);
    p.pos_h.reserve(p.n_tok);
    for (int64_t y = 0; y < grid_h; y += pgrid) {
        for (int64_t x = 0; x < grid_w; x += pgrid) {
            const int start = int(p.sp_perm.size());
            p.sp_window_offsets.push_back(start);
            for (int gy = int(y); gy < grid_h && gy < y + pgrid; ++gy) {
                for (int gx = int(x); gx < grid_w && gx < x + pgrid; ++gx) {
                    const int orig = gy * grid_w + gx;
                    p.inv_perm[orig] = int(p.sp_perm.size());
                    p.sp_perm.push_back(orig);
                    p.pos_w.push_back(gx + 1);
                    p.pos_h.push_back(gy + 1);
                }
            }
            p.sp_window_lens.push_back(int(p.sp_perm.size()) - start);
        }
    }
    p.ds_perm.reserve(p.n_tok);
    for (int y = 0; y < grid_h; y += merge)
        for (int x = 0; x < grid_w; x += merge)
            for (int dy = 0; dy < merge; ++dy)
                for (int dx = 0; dx < merge; ++dx)
                    p.ds_perm.push_back((y + dy) * grid_w + x + dx);
    return p;
}

constexpr bool is_global_layer(int il, int n_layers = 50, int sf = 4) {
    return il >= 0 && il < n_layers && sf > 0 && (il == n_layers - 1 || (il + 1) % sf == 0);
}

namespace detail {
// mtmd-image.cpp resize_pillow (Pillow Resample.c): separable filter,
// widening on reduction, 22-bit coefficients, round to bytes after EACH pass.
struct Filter {
    int first;
    std::vector<int32_t> weights;
};
inline std::vector<Filter> filters(int src, int dst, bool lanczos) {
    const double scale = double(src) / dst, width = std::max(1., scale);
    const double radius = (lanczos ? 3. : 1.) * width;
    auto sinc = [](double x) {
        const double t = x * 3.14159265358979323846;
        return t == 0 ? 1. : std::sin(t) / t;
    };
    std::vector<Filter> bank(dst);
    std::vector<double> tmp;
    for (int i = 0; i < dst; ++i) {
        const double center = (i + .5) * scale;
        auto& f = bank[i];
        f.first = int(std::max(0., center - radius + .5));
        const int end = int(std::min(double(src), center + radius + .5));
        double sum = 0;
        tmp.clear();
        for (int j = f.first; j < end; ++j) {
            const double d = (j - center + .5) * (1. / width);
            const double coeff = lanczos ? (d >= -3 && d < 3 ? sinc(d) * sinc(d / 3.) : 0.)
                                         : std::max(0., 1. - std::abs(d));
            tmp.push_back(coeff);
            sum += coeff;
        }
        for (double w : tmp)
            f.weights.push_back(int32_t((w / sum) * (1 << 22) + (w < 0 ? -.5 : .5)));
    }
    return bank;
}
inline uint8_t sample(const uint8_t* line, size_t stride, const Filter& f) {
    int64_t value = 1 << 21;
    for (size_t i = 0; i < f.weights.size(); ++i)
        value += int64_t(line[(f.first + i) * stride]) * f.weights[i];
    return uint8_t(std::clamp<int64_t>(value >> 22, 0, 255));
}
inline std::vector<float> resize_rgb(std::span<const uint8_t> rgb, int w, int h, int tw, int th,
                                     const MuseVisionConfig& cfg, bool lanczos) {
    if (rgb.size() != 3ull * area(w, h)) fail("RGB byte count");
    const size_t pixels = area(tw, th);
    const size_t row = size_t(tw) * 3;
    std::vector<uint8_t> intermediate(3ull * area(tw, h));
    const auto fx = filters(w, tw, lanczos), fy = filters(h, th, lanczos);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < tw; ++x)
            for (int c = 0; c < 3; ++c)
                intermediate[y * row + size_t(x) * 3 + c] = sample(rgb.data() + size_t(y) * w * 3 + c, 3, fx[x]);
    std::vector<float> out(pixels * 3);
    for (int y = 0; y < th; ++y) {
        for (size_t i = 0; i < row; ++i) {
            const float px = sample(intermediate.data() + i, row, fy[y]);
            out[y * row + i] = (px / 255.f - cfg.image_mean[i % 3]) / cfg.image_std[i % 3];
        }
    }
    return out;
}
} // namespace detail

// Interleaved RGB in and out, before the graph input's planar packing.
inline std::vector<float> preprocess_rgb_stretch_bilinear(std::span<const uint8_t> rgb, int w, int h,
                                                         int tw, int th, const MuseVisionConfig& cfg = {}) {
    return detail::resize_rgb(rgb, w, h, tw, th, cfg, false);
}
// The reference Muse branch actually selects LANCZOS for RGB. Only the
// learned position embedding uses GGML's floating-point bilinear operation.
inline std::vector<float> preprocess_rgb_stretch_lanczos(std::span<const uint8_t> rgb, int w, int h,
                                                        int tw, int th, const MuseVisionConfig& cfg = {}) {
    return detail::resize_rgb(rgb, w, h, tw, th, cfg, true);
}

inline std::vector<float> interpolate_pos_embd(std::span<const float> src, int grid_w, int grid_h,
                                              int channels = 1536, int pgrid = 32) {
    if (channels <= 0 || src.size() != size_t(channels) * detail::area(pgrid, pgrid))
        detail::fail("position table");
    if (grid_w == pgrid && grid_h == pgrid) return {src.begin(), src.end()};
    std::vector<float> out(size_t(channels) * detail::area(grid_w, grid_h));
    struct Axis { int lo, hi; float frac; };
    auto axis = [pgrid](int i, int extent) -> Axis {
        const float scale = float(extent) / pgrid;
        const float u = (float(i) + .5f) / scale - .5f;
        const int base = int(std::floor(u));
        const int lo = std::clamp(base, 0, pgrid - 1);
        return {lo, std::clamp(base + 1, 0, pgrid - 1), std::clamp(u - lo, 0.f, 1.f)};
    };
    auto at = [&](int x, int y) { return src.data() + size_t(y * pgrid + x) * channels; };
    for (int y = 0; y < grid_h; ++y) {
        const auto [y0,y1,dy] = axis(y, grid_h);
        for (int x = 0; x < grid_w; ++x) {
            const auto [x0,x1,dx] = axis(x, grid_w);
            const float *a = at(x0,y0), *b = at(x1,y0), *c = at(x0,y1), *d = at(x1,y1);
            float* dst = out.data() + size_t(y * grid_w + x) * channels;
            // Preserve ggml_compute_forward_upscale_f32's operation order.
            for (int k = 0; k < channels; ++k)
                dst[k] = a[k]*(1-dx)*(1-dy) + b[k]*dx*(1-dy) + c[k]*(1-dx)*dy + d[k]*dx*dy;
        }
    }
    return out;
}

// Elementwise fold of the two static-frame kernels, not the single-kernel
// build_inp() in the reference checkout. No convolution or reassociation here.
inline std::vector<float> sum_temporal_patch_conv(std::span<const float> first, std::span<const float> second) {
    if (first.empty() || first.size() != second.size()) detail::fail("temporal weights");
    std::vector<float> out(first.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = first[i] + second[i];
    return out;
}

// Input must already be restored from sparse to original raster order.
inline std::vector<float> pixel_shuffle_ref(std::span<const float> src, const GridPlan& plan, int channels = 1536) {
    if (plan.n_out <= 0 || plan.n_tok <= 0 || plan.n_tok % plan.n_out || channels <= 0 ||
        plan.ds_perm.size() != size_t(plan.n_tok) || src.size() != size_t(plan.n_tok) * channels)
        detail::fail("pixel shuffle");
    const int group = plan.n_tok / plan.n_out;
    std::vector<float> out(src.size());
    for (int o = 0; o < plan.n_out; ++o) {
        for (int s = 0; s < group; ++s) {
            const int orig = plan.ds_perm[o * group + s];
            if (orig < 0 || orig >= plan.n_tok) detail::fail("pixel shuffle index");
            for (int c = 0; c < channels; ++c)
                out[(size_t(o) * channels + c) * group + s] = src[size_t(orig) * channels + c];
        }
    }
    return out;
}

// In-place [head_dim, heads, n_tok]. build_rope_2d(..., false) uses
// NORMAL adjacent pairs and restarts the same frequency sequence at HD/2.
inline void apply_rope_2d_ref(std::span<float> data, std::span<const int32_t> pos_w,
                              std::span<const int32_t> pos_h, int heads = 16, int head_dim = 96,
                              float base = 10000.f) {
    const size_t row = detail::area(heads, head_dim);
    if (head_dim % 4 || !(base > 0) || !std::isfinite(base) || data.size() % row ||
        data.size() / row != pos_w.size() || pos_h.size() != pos_w.size()) detail::fail("RoPE geometry");
    const int half = head_dim / 2;
    const float scale = std::pow(base, -2.f / half);
    for (size_t t = 0; t < pos_w.size(); ++t) {
        for (int axis = 0; axis < 2; ++axis) {
            float theta = float(axis ? pos_h[t] : pos_w[t]);
            for (int i = 0; i < half; i += 2, theta *= scale) {
                const float cs = std::cos(theta), sn = std::sin(theta);
                for (int h = 0; h < heads; ++h) {
                    float* p = data.data() + t * row + h * head_dim + axis * half + i;
                    const float a = p[0], b = p[1];
                    p[0] = a * cs - b * sn;
                    p[1] = a * sn + b * cs;
                }
            }
        }
    }
}

} // namespace b70::muse::vision
