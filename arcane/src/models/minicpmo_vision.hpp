#pragma once
// models/minicpmo_vision.hpp — Wave-75M4A1: the MiniCPM-o 5.5 image encoder (GGUF clip.projector_type "minicpmo5").
// An 8-bit RGB picture -> an overview chunk plus up to nine slices, each -> n_tokens rows of proj_dim floats.
//
// Clean-room. The math follows the published MiniCPM-V 4.6 / o 5 vision tower and llama.cpp-omni tools/omni/vision.cpp
// (build_minicpm_o_5, llava_uhd). P = patches of a chunk, C = 1152:
//   - slicing: LLaVA-UHD grid search, every chunk side a multiple of 56 = patch 14 x merge 4, Pillow BICUBIC (22-bit
//     fixed point, horizontal then vertical, uint8 in between), (v / 255 - mean) / std;
//   - patches in raster order. GGUF ne (14, 14, 3, 1152) is row-major [out][channel][ky][kx], so a patch row is
//     channel-major, then ky, then kx (ggml im2col order). Weights and pixels are zero-padded from 588 to 592 columns,
//     because the XMX GEMM reads K in tiles of 16;
//   - + learned 70 x 70 position table, bucket floor(70 i / grid_h) * 70 + floor(70 j / grid_w), no interpolation;
//   - blocks 0..6 on P tokens: LayerNorm -> Q/K/V (+bias) -> full attention -> O (+bias) + residual; LayerNorm -> up ->
//     GELU (tanh) -> down + residual;
//   - vit_merger: LayerNorm -> reorder to 2 x 2 windows -> Q/K/V -> attention inside each window of 4 -> O -> inverse
//     reorder + residual; then concat of 2 x 2 tokens [P / 4][4608] -> LayerNorm -> 17216 -> GELU (tanh) -> 1152 + the
//     mean of the four tokens;
//   - blocks 7..26 on P / 4 tokens, post LayerNorm;
//   - mm: concat of 2 x 2 tokens [P / 16][4608] -> LayerNorm -> 4608 -> GELU (erf) -> proj_dim.
//
// Wave-75M5H: chunks of one picture with the same size run as one batch of rows. Row-local work (LayerNorm, GEMMs,
// gathers, merges) is launched once for all of them; full attention runs inside each chunk, so no chunk ever attends to
// another and every row keeps the bits of a chunk encoded alone.
//
// Wave-75M5I: encode_rgb uploads the 8-bit picture once and resizes, slices, normalizes and patchifies it on the card,
// with the bits of the host code (slice_and_preprocess_rgb + patchify_hwc), which stays as the reference.
//
// The part before B70_MINICPMO_CPU_ONLY needs the C++ standard library only. This header reads no process environment:
// the caller passes fast_fp16. Every kernel requests 128 GRFs. Host staging uses ordinary pageable vectors.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace b70::minicpmo_vision {

inline constexpr int PATCH = 14;               // pixels per patch side
inline constexpr int MERGE = 4;                // patches per output token side (two 2 x 2 merges)
inline constexpr int ALIGN = PATCH * MERGE;    // 56 pixels per output token side
inline constexpr int POS_GRID = 70;            // the learned position table is 70 x 70
inline constexpr int IMAGE_SIZE = 448;
inline constexpr int MIN_SLICES = 1;
inline constexpr int MAX_SLICES = 9;
inline constexpr int KP = 3 * PATCH * PATCH;   // 588 values per patch
inline constexpr int KP_PAD = 592;             // the same, rounded up to the GEMM's 16-column tiles
inline constexpr int MAX_IMAGE_SIDE = 65536;
// Device scratch is allocated for RESERVED_PATCHES and grows up to MAX_BATCH_PATCHES (6144). The planner keeps ordinary
// pictures near 1024 patches; a very elongated single chunk (one side rounded up to 56) is capped at MAX_CHUNK_PATCHES (4096).
inline constexpr int RESERVED_PATCHES = 2048;
inline constexpr int MAX_CHUNK_PATCHES = 4096;
// Limits of one batch of equally sized chunks: chosen from BMG-G31 timing where B=8 regresses +19.7 ms vs B=4 on 1080p
// Balanced while balanced splits (1080p: 4+4, 720p: 6, 896: 5) hit peak throughput with ~93 MiB less scratch (~280 MiB at 6144p).
inline constexpr int MAX_BATCH_PATCHES = 6144;
inline constexpr int MAX_BATCH_CHUNKS = 6;
static_assert(MAX_BATCH_PATCHES >= MAX_CHUNK_PATCHES);

struct SliceBox { int x, y, w, h; };

// overview: the whole picture resized. refined: the resize the slices are cut from (0 x 0 when there are none).
// grid_x x grid_y slices in raster order (0 x 0 when there are none).
struct SlicePlan {
    int overview_w = 0, overview_h = 0, refined_w = 0, refined_h = 0, grid_x = 0, grid_y = 0;
    std::vector<SliceBox> slices;
};

// nx x ny pixels, normalized, [ny][nx][3].
struct PreprocChunk {
    int nx = 0, ny = 0;
    bool is_slice = false;
    std::vector<float> rgb_hwc;
};

// nx x ny pixels; grid_x x grid_y = n_tokens output tokens in raster order; embd [n_tokens][proj_dim].
struct EncodedChunk {
    int nx = 0, ny = 0, grid_x = 0, grid_y = 0, n_tokens = 0;
    bool is_slice = false;
    std::vector<float> preproc_rgb;   // filled only when the caller keeps it
    std::vector<float> embd;
};

// grid_x x grid_y is the slice grid (0 x 0 without slices). chunks[0] is the overview, then the slices in raster order.
struct EncodedImage {
    int grid_x = 0, grid_y = 0;
    std::vector<EncodedChunk> chunks;
};

// Token counts of a picture before it is encoded: chunk_counts as EncodedImage::chunks, total_tokens their sum.
struct PlannedLayout {
    int grid_x = 0, grid_y = 0, total_tokens = 0;
    std::vector<int> chunk_counts;
};

struct MergerIndices {
    std::vector<int32_t> window_idx, inv_window_idx;       // [P]
    std::array<std::vector<int32_t>, 4> vit_ds_idx;        // [P / 4] each, into the P tokens
    std::array<std::vector<int32_t>, 4> final_ds_idx;      // [P / 16] each, into the P / 4 tokens
};

namespace detail {

struct Size { int w = 0, h = 0; };

// Python round(): halves go to the even neighbour. x >= 0.
inline int py_round(double x) {
    const double lower = std::floor(x), rest = x - lower;
    const int i = int(lower);
    if (rest != 0.5) return rest > 0.5 ? i + 1 : i;
    return i % 2 == 0 ? i : i + 1;
}

inline int round_to_multiple(double length, int unit) {
    return std::max(py_round(length / double(unit)) * unit, unit);
}

// find_best_resize of the reference image processor. The truncations to int are part of its result.
inline Size best_resize(double width, double height, int resolution, int divisor, bool allow_upscale) {
    if (allow_upscale || width * height > double(resolution) * resolution) {
        const double ratio = width / height;
        height = int(double(resolution) / std::sqrt(ratio));
        width = int(height * ratio);
    }
    return {round_to_multiple(width, divisor), round_to_multiple(height, divisor)};
}

// The slice grid whose aspect ratio is closest to the picture's; {0, 0} when the picture is not sliced.
inline Size best_grid(int width, int height, int resolution, int max_slices) {
    const double log_ratio = std::log(double(width) / height);
    const double area = double(width) * height / (double(resolution) * resolution);
    const int wanted = int(std::min(std::ceil(area), double(max_slices)));
    if (wanted <= 1) return {0, 0};
    Size best{1, 1};
    double best_error = std::numeric_limits<double>::infinity();
    for (int count = wanted - 1; count <= wanted + 1; ++count) {
        if (count == 1 || count > max_slices) continue;
        for (int columns = 1; columns <= count; ++columns) {
            if (count % columns) continue;
            const int rows = count / columns;
            const double error = std::abs(log_ratio - std::log(double(columns) / rows));
            if (error < best_error) {   // strict: the first of equal candidates wins
                best = {columns, rows};
                best_error = error;
            }
        }
    }
    return best;
}

// Pillow's precomputed BICUBIC (Keys a = -0.5) coefficients for one axis, 22-bit fixed point. The support widens when
// shrinking. The floating-point expressions keep Pillow's evaluation order, so the integers match it exactly.
struct ResizeAxis {
    static constexpr int BITS = 32 - 8 - 2;
    struct Span { int first, count; };
    int stride = 0;                  // weights per output position
    std::vector<Span> spans;
    std::vector<int32_t> weights;

    ResizeAxis(int input, int output) {
        const double scale = double(input) / output;
        const double filter_scale = std::max(scale, 1.0), support = 2.0 * filter_scale;
        const double inv_scale = 1.0 / filter_scale;
        stride = int(std::ceil(support)) * 2 + 1;
        spans.resize(size_t(output));
        weights.assign(size_t(output) * size_t(stride), 0);
        std::vector<double> raw(static_cast<size_t>(stride));
        for (int i = 0; i < output; ++i) {
            const double center = (i + 0.5) * scale;
            const int first = std::max(int(center - support + 0.5), 0);
            const int count = std::min(int(center + support + 0.5), input) - first;
            double total = 0.0;
            for (int j = 0; j < count; ++j) {
                raw[size_t(j)] = cubic((j + first - center + 0.5) * inv_scale);
                total += raw[size_t(j)];
            }
            int32_t* out = weights.data() + size_t(i) * size_t(stride);
            for (int j = 0; j < count; ++j) {
                const double v = total != 0.0 ? raw[size_t(j)] / total : raw[size_t(j)];
                out[j] = v < 0 ? int32_t(-0.5 + v * (1 << BITS)) : int32_t(0.5 + v * (1 << BITS));
            }
            spans[size_t(i)] = {first, count};
        }
    }

    // The weighted sum of one output position for three interleaved channels; `step` bytes between input positions.
    void apply(const uint8_t* line, size_t step, int position, int origin, uint8_t* out) const {
        const Span span = spans[size_t(position)];
        const int32_t* w = weights.data() + size_t(position) * size_t(stride);
        const uint8_t* p = line + size_t(span.first - origin) * step;
        int32_t sum[3] = {1 << (BITS - 1), 1 << (BITS - 1), 1 << (BITS - 1)};
        for (int k = 0; k < span.count; ++k) {
            const uint8_t* pk = p + size_t(k) * step;
            for (int c = 0; c < 3; ++c) sum[c] += pk[c] * w[k];
        }
        for (int c = 0; c < 3; ++c) out[c] = uint8_t(std::clamp(sum[c] >> BITS, 0, 255));
    }

private:
    static double cubic(double x) {
        constexpr double a = -0.5;
        x = std::abs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    }
};

// Pillow Image.resize(..., BICUBIC) on RGB8. An axis whose size does not change is not filtered.
inline std::vector<uint8_t> pil_bicubic_resize(const uint8_t* rgb, int w, int h, int out_w, int out_h) {
    if (w == out_w && h == out_h) return std::vector<uint8_t>(rgb, rgb + size_t(w) * size_t(h) * 3);
    const size_t out_stride = size_t(out_w) * 3;
    const uint8_t* rows = rgb;
    int first_row = 0;
    std::vector<uint8_t> horizontal;
    if (out_h == h) {
        const ResizeAxis x_axis(w, out_w);
        horizontal.resize(size_t(h) * out_stride);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < out_w; ++x)
                x_axis.apply(rgb + size_t(y) * size_t(w) * 3, 3, x, 0,
                             horizontal.data() + size_t(y) * out_stride + size_t(x) * 3);
        return horizontal;
    }
    const ResizeAxis y_axis(h, out_h);
    if (w != out_w) {
        // Only the source rows that the vertical pass reads.
        first_row = y_axis.spans.front().first;
        const int last_row = y_axis.spans.back().first + y_axis.spans.back().count;
        const ResizeAxis x_axis(w, out_w);
        horizontal.resize(size_t(last_row - first_row) * out_stride);
        for (int y = first_row; y < last_row; ++y)
            for (int x = 0; x < out_w; ++x)
                x_axis.apply(rgb + size_t(y) * size_t(w) * 3, 3, x, 0,
                             horizontal.data() + size_t(y - first_row) * out_stride + size_t(x) * 3);
        rows = horizontal.data();
    }
    std::vector<uint8_t> out(size_t(out_h) * out_stride);
    for (int y = 0; y < out_h; ++y)
        for (int x = 0; x < out_w; ++x)
            y_axis.apply(rows + size_t(x) * 3, out_stride, y, first_row,
                         out.data() + size_t(y) * out_stride + size_t(x) * 3);
    return out;
}

// Patches of a chunk of nx x ny pixels, or std::invalid_argument when the encoder cannot take it.
inline int checked_patches(int nx, int ny) {
    if (nx <= 0 || ny <= 0 || nx % ALIGN || ny % ALIGN)
        throw std::invalid_argument("minicpmo vision: chunk " + std::to_string(nx) + " x " + std::to_string(ny) +
                                    " is not a positive multiple of " + std::to_string(ALIGN) + " pixels");
    const int64_t patches = int64_t(nx / PATCH) * int64_t(ny / PATCH);
    if (patches > MAX_CHUNK_PATCHES)
        throw std::invalid_argument("minicpmo vision: chunk " + std::to_string(nx) + " x " + std::to_string(ny) +
                                    " has " + std::to_string(patches) + " patches, more than " +
                                    std::to_string(MAX_CHUNK_PATCHES) + " (picture too elongated)");
    return int(patches);
}

// [ny][nx][3] -> [patches][stride]: raster patches, each [channel][ky][kx]. Columns past KP are not written.
inline void patchify_hwc_into(const float* hwc, int nx, int ny, int stride, float* out) {
    if (!hwc || !out || stride < KP) throw std::invalid_argument("minicpmo vision: bad patch arguments");
    checked_patches(nx, ny);
    const int gw = nx / PATCH;
    for (int y = 0; y < ny; ++y) {
        const float* row = hwc + size_t(y) * size_t(nx) * 3;
        for (int x = 0; x < nx; ++x) {
            float* dst = out + (size_t(y / PATCH) * size_t(gw) + size_t(x / PATCH)) * size_t(stride) +
                         size_t(y % PATCH) * PATCH + size_t(x % PATCH);
            for (int c = 0; c < 3; ++c) dst[c * PATCH * PATCH] = row[size_t(x) * 3 + size_t(c)];
        }
    }
}

// The same into a new buffer, zero-filled past KP.
inline std::vector<float> patchify_hwc(const float* hwc, int nx, int ny, int stride = KP_PAD) {
    if (!hwc || stride < KP) throw std::invalid_argument("minicpmo vision: bad patch arguments");
    std::vector<float> out(size_t(checked_patches(nx, ny)) * size_t(stride), 0.0f);
    patchify_hwc_into(hwc, nx, ny, stride, out.data());
    return out;
}

// The chunks still to encode that share chunk `first`'s size, balanced evenly so large counts split as 4+4 / 5+4
// instead of leaving a short tail. first is not done.
template <class Chunk>
std::vector<size_t> next_batch(const std::vector<Chunk>& chunks, const std::vector<bool>& done, size_t first) {
    const int nx = chunks[first].nx, ny = chunks[first].ny;
    const size_t cap = size_t(std::min(MAX_BATCH_CHUNKS, MAX_BATCH_PATCHES / checked_patches(nx, ny)));
    std::vector<size_t> same;
    for (size_t i = first; i < chunks.size(); ++i)
        if (!done[i] && chunks[i].nx == nx && chunks[i].ny == ny) same.push_back(i);
    if (same.empty()) return {};
    const size_t n_batches = (same.size() + cap - 1) / cap;
    const size_t bsz = (same.size() + n_batches - 1) / n_batches;
    if (same.size() > bsz) same.resize(bsz);
    return same;
}

}  // namespace detail

// Sizes of the overview and of the slices for a w x h picture. Chunk sides are multiples of 4 * patch_size.
inline SlicePlan plan_slices(int w, int h, int scale_resolution = IMAGE_SIZE, int patch_size = PATCH,
                             int max_slice_nums = MAX_SLICES) {
    if (w < 1 || h < 1 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE)
        throw std::invalid_argument("minicpmo vision: bad picture size " + std::to_string(w) + " x " + std::to_string(h));
    if (scale_resolution < 1 || scale_resolution > 4096 || patch_size < 1 || patch_size > 1024 || max_slice_nums < 0 ||
        max_slice_nums > 256)
        throw std::invalid_argument("minicpmo vision: bad slicing settings");
    const int divisor = patch_size * MERGE;
    const detail::Size grid = detail::best_grid(w, h, scale_resolution, max_slice_nums);
    const bool sliced = grid.w > 0;
    // A picture that is not sliced is scaled up to the full resolution; the overview of a sliced one is not.
    const detail::Size overview = detail::best_resize(w, h, scale_resolution, divisor, !sliced);
    SlicePlan plan;
    plan.overview_w = overview.w;
    plan.overview_h = overview.h;
    if (!sliced) return plan;
    const detail::Size cell = detail::best_resize(double(detail::round_to_multiple(w, grid.w)) / grid.w,
                                                  double(detail::round_to_multiple(h, grid.h)) / grid.h,
                                                  scale_resolution, divisor, true);
    plan.grid_x = grid.w;
    plan.grid_y = grid.h;
    plan.refined_w = cell.w * grid.w;
    plan.refined_h = cell.h * grid.h;
    plan.slices.reserve(size_t(grid.w) * size_t(grid.h));
    for (int row = 0; row < grid.h; ++row)
        for (int column = 0; column < grid.w; ++column)
            plan.slices.push_back({column * cell.w, row * cell.h, cell.w, cell.h});
    return plan;
}

// The overview, then the slices: resized, cropped and normalized. rgb is [h][w][3].
inline std::vector<PreprocChunk> slice_and_preprocess_rgb(const uint8_t* rgb, int w, int h, const SlicePlan& plan,
                                                          const float mean[3], const float std_v[3]) {
    if (!rgb || !mean || !std_v || w < 1 || h < 1 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE)
        throw std::invalid_argument("minicpmo vision: bad picture");
    if (plan.overview_w < 1 || plan.overview_h < 1 || (!plan.slices.empty() && (plan.refined_w < 1 || plan.refined_h < 1)))
        throw std::invalid_argument("minicpmo vision: bad slice plan");
    for (const SliceBox& s : plan.slices)
        if (s.x < 0 || s.y < 0 || s.w < 1 || s.h < 1 || s.w > plan.refined_w - s.x || s.h > plan.refined_h - s.y)
            throw std::invalid_argument("minicpmo vision: slice outside the refined picture");
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(mean[c]) || !std::isfinite(std_v[c]) || std_v[c] <= 0.0f)
            throw std::invalid_argument("minicpmo vision: bad normalization");

    std::array<std::array<float, 256>, 3> table;
    for (int c = 0; c < 3; ++c)
        for (int v = 0; v < 256; ++v) {
            const float val = (float(v) / 255.0f - mean[c]) / std_v[c];
            if (!std::isfinite(val)) throw std::invalid_argument("minicpmo vision: non-finite normalized value");
            table[size_t(c)][size_t(v)] = val;
        }
    auto crop = [&](const std::vector<uint8_t>& image, int image_w, const SliceBox& box, bool is_slice) {
        PreprocChunk chunk;
        chunk.nx = box.w;
        chunk.ny = box.h;
        chunk.is_slice = is_slice;
        chunk.rgb_hwc.resize(size_t(box.w) * size_t(box.h) * 3);
        float* dst = chunk.rgb_hwc.data();
        for (int y = 0; y < box.h; ++y) {
            const uint8_t* src = image.data() + (size_t(box.y + y) * size_t(image_w) + size_t(box.x)) * 3;
            for (int x = 0; x < box.w; ++x)
                for (int c = 0; c < 3; ++c) *dst++ = table[size_t(c)][*src++];
        }
        return chunk;
    };

    std::vector<PreprocChunk> chunks;
    chunks.reserve(1 + plan.slices.size());
    {
        const auto overview = detail::pil_bicubic_resize(rgb, w, h, plan.overview_w, plan.overview_h);
        chunks.push_back(crop(overview, plan.overview_w, {0, 0, plan.overview_w, plan.overview_h}, false));
    }
    if (!plan.slices.empty()) {
        const auto refined = detail::pil_bicubic_resize(rgb, w, h, plan.refined_w, plan.refined_h);
        for (const SliceBox& s : plan.slices) chunks.push_back(crop(refined, plan.refined_w, s, true));
    }
    return chunks;
}

// The position-table row of every patch in raster order.
inline std::vector<int32_t> build_pos_indices(int grid_w, int grid_h, int pos_grid = POS_GRID) {
    if (grid_w < 1 || grid_h < 1 || pos_grid < 1 || pos_grid > 32768 ||
        int64_t(grid_w) * grid_h > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("minicpmo vision: bad position grid");
    auto bucket = [pos_grid](int i, int extent) { return int32_t(std::floor(double(pos_grid) * i / extent)); };
    std::vector<int32_t> columns(static_cast<size_t>(grid_w)), out;
    for (int j = 0; j < grid_w; ++j) columns[size_t(j)] = bucket(j, grid_w);
    out.reserve(size_t(grid_w) * size_t(grid_h));
    for (int i = 0; i < grid_h; ++i) {
        const int32_t row = bucket(i, grid_h) * pos_grid;
        for (int32_t column : columns) out.push_back(row + column);
    }
    return out;
}

// Gather indices of both merges for a pos_w x pos_h patch grid (both multiples of 4). Inside a 2 x 2 cell the order is
// top-left, top-right, bottom-left, bottom-right.
inline MergerIndices build_window_and_ds_indices(int pos_w, int pos_h) {
    if (pos_w < 1 || pos_h < 1 || pos_w % MERGE || pos_h % MERGE ||
        int64_t(pos_w) * pos_h > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("minicpmo vision: patch grid must be a positive multiple of 4 on each side");
    auto cells = [](int width, int height) {
        std::array<std::vector<int32_t>, 4> idx;
        for (int p = 0; p < 4; ++p) {
            idx[size_t(p)].reserve(size_t(width / 2) * size_t(height / 2));
            for (int i = 0; i < height / 2; ++i)
                for (int j = 0; j < width / 2; ++j)
                    idx[size_t(p)].push_back((2 * i + p / 2) * width + 2 * j + p % 2);
        }
        return idx;
    };
    MergerIndices out;
    out.vit_ds_idx = cells(pos_w, pos_h);
    out.final_ds_idx = cells(pos_w / 2, pos_h / 2);
    const size_t n = size_t(pos_w) * size_t(pos_h);
    out.window_idx.resize(n);
    out.inv_window_idx.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t token = out.vit_ds_idx[i % 4][i / 4];   // window-major order: the four cells interleaved
        out.window_idx[i] = token;
        out.inv_window_idx[size_t(token)] = int32_t(i);
    }
    return out;
}

// Strict validator for opt-in max_slice_nums (1..9, default 9 full-detail lossless).
inline int validate_max_slice_nums(int max_slice_nums) {
    if (max_slice_nums < MIN_SLICES || max_slice_nums > MAX_SLICES)
        throw std::invalid_argument("minicpmo vision: max_slice_nums must be in 1..9 (got " +
                                    std::to_string(max_slice_nums) + ")");
    return max_slice_nums;
}

// Parsed serve `I <key> <w> <h> <rgb_file>[ max_slices=<1..9>]` command.
struct ParsedICommand {
    int key = 0;
    int w = 0;
    int h = 0;
    std::string path;
    int max_slice_nums = MAX_SLICES;
    bool has_explicit_max_slices = false;
};

inline bool parse_strict_nonneg_int(std::string_view sv, int& out) noexcept {
    if (sv.empty() || sv.size() > 10) return false;
    int64_t v = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > std::numeric_limits<int>::max()) return false;
    }
    out = int(v);
    return true;
}

inline bool parse_i_command_fields(const std::vector<std::string_view>& fields, ParsedICommand& out,
                                   std::string& err) {
    out = ParsedICommand{};
    err.clear();
    if (fields.size() != 5 && fields.size() != 6) {
        err = "I <key> <width> <height> <rgb file>[ max_slices=1..9]";
        return false;
    }
    if (fields[0] != "I") {
        err = "expected I command";
        return false;
    }
    int key = 0, w = 0, h = 0;
    if (!parse_strict_nonneg_int(fields[1], key) || !parse_strict_nonneg_int(fields[2], w) ||
        !parse_strict_nonneg_int(fields[3], h) || w < 1 || h < 1 || fields[4].empty()) {
        err = "I <key> <width> <height> <rgb file>[ max_slices=1..9]";
        return false;
    }
    int max_slices = MAX_SLICES;
    bool has_ms = false;
    if (fields.size() == 6) {
        constexpr std::string_view kPrefix = "max_slices=";
        const std::string_view tok = fields[5];
        if (tok.size() <= kPrefix.size() || tok.substr(0, kPrefix.size()) != kPrefix) {
            err = "invalid 6th field in I command; expected max_slices=1..9";
            return false;
        }
        int parsed = 0;
        if (!parse_strict_nonneg_int(tok.substr(kPrefix.size()), parsed) ||
            parsed < MIN_SLICES || parsed > MAX_SLICES) {
            err = "max_slices must be an integer in 1..9";
            return false;
        }
        max_slices = parsed;
        has_ms = true;
    }
    out.key = key;
    out.w = w;
    out.h = h;
    out.path = std::string(fields[4]);
    out.max_slice_nums = max_slices;
    out.has_explicit_max_slices = has_ms;
    return true;
}

// Environment-free stage-timer bundle matching bench_vision.py 12-stage parser keys.
struct StageTimers {
    double sha256_rgb_ms = 0.0;
    double pil_bicubic_resize_slice_norm_ms = 0.0;
    double patchify_hwc_ms = 0.0;
    double index_upload_ms = 0.0;
    double vit_gpu_ms = 0.0;
    double d2h_h2d_handoff_ms = 0.0;
    int chunks = 0;
    int max_slice_nums = MAX_SLICES;
};

inline std::string format_b70_prof_line(const StageTimers& t) {
    char buf[384];
    std::snprintf(
        buf, sizeof(buf),
        "[B70_PROF:minicpmo_vision] sha256_rgb_ms=%.3f pil_bicubic_resize_slice_norm_ms=%.3f "
        "patchify_hwc_ms=%.3f index_upload_ms=%.3f vit_gpu_ms=%.3f d2h_h2d_handoff_ms=%.3f "
        "chunks=%d max_slice_nums=%d",
        t.sha256_rgb_ms, t.pil_bicubic_resize_slice_norm_ms,
        t.patchify_hwc_ms, t.index_upload_ms, t.vit_gpu_ms, t.d2h_h2d_handoff_ms,
        t.chunks, t.max_slice_nums);
    return std::string(buf);
}

// Exact 22-bit fixed-point ResizeAxis table export for Wave 3 (W75M5I) GPU preprocessing memcmp parity.
struct ResizeAxisTable {
    int input = 0;
    int output = 0;
    int stride = 0;
    bool identity = false;
    std::vector<detail::ResizeAxis::Span> spans;
    std::vector<int32_t> weights;
};

inline ResizeAxisTable extract_resize_axis_table(int input, int output) {
    if (input < 1 || output < 1 || input > MAX_IMAGE_SIDE || output > MAX_IMAGE_SIDE)
        throw std::invalid_argument("minicpmo vision: invalid ResizeAxisTable dimensions");
    ResizeAxisTable tab;
    tab.input = input;
    tab.output = output;
    if (input == output) {
        tab.identity = true;
        tab.stride = 1;
        tab.spans.resize(size_t(output));
        tab.weights.assign(size_t(output), 1 << detail::ResizeAxis::BITS);
        for (int i = 0; i < output; ++i) tab.spans[size_t(i)] = {i, 1};
        return tab;
    }
    const detail::ResizeAxis axis(input, output);
    tab.identity = false;
    tab.stride = axis.stride;
    tab.spans = axis.spans;
    tab.weights = axis.weights;
    return tab;
}

inline std::array<std::array<float, 256>, 3> build_norm_lut(const float mean[3], const float std_v[3]) {
    if (!mean || !std_v) throw std::invalid_argument("minicpmo vision: bad normalization");
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(mean[c]) || !std::isfinite(std_v[c]) || std_v[c] <= 0.0f)
            throw std::invalid_argument("minicpmo vision: bad normalization");
    std::array<std::array<float, 256>, 3> table{};
    for (int c = 0; c < 3; ++c)
        for (int v = 0; v < 256; ++v) {
            const float val = (float(v) / 255.0f - mean[c]) / std_v[c];
            if (!std::isfinite(val)) throw std::invalid_argument("minicpmo vision: non-finite normalized value");
            table[size_t(c)][size_t(v)] = val;
            // The slice cache knows a chunk by its normalized values, so two byte values must never share one.
            if (v > 0 && !(val > table[size_t(c)][size_t(v - 1)]))
                throw std::runtime_error("minicpmo vision: non-injective norm_lut");
        }
    return table;
}

// Reference 22-bit fixed-point separable bicubic resize driven explicitly from extracted ResizeAxisTables
// (with exact 1<<21 rounding, uint8 intermediate clamp between H & V passes, and identity-axis bypass).
inline std::vector<uint8_t> resize_rgb_from_tables(const uint8_t* rgb, int w, int h,
                                                   const ResizeAxisTable& x_tab,
                                                   const ResizeAxisTable& y_tab) {
    if (!rgb || w < 1 || h < 1 || x_tab.input != w || y_tab.input != h)
        throw std::invalid_argument("minicpmo vision: resize_rgb_from_tables argument mismatch");
    const int out_w = x_tab.output, out_h = y_tab.output;
    if (x_tab.identity && y_tab.identity)
        return std::vector<uint8_t>(rgb, rgb + size_t(w) * size_t(h) * 3);
    constexpr int kBits = detail::ResizeAxis::BITS;
    constexpr int32_t kRound = 1 << (kBits - 1);
    auto apply_tab = [](const ResizeAxisTable& tab, const uint8_t* line, size_t step,
                        int pos, int origin, uint8_t* out) {
        const auto sp = tab.spans[size_t(pos)];
        const int32_t* wt = tab.weights.data() + size_t(pos) * size_t(tab.stride);
        const uint8_t* p = line + size_t(sp.first - origin) * step;
        int32_t sum[3] = {kRound, kRound, kRound};
        for (int k = 0; k < sp.count; ++k) {
            const uint8_t* pk = p + size_t(k) * step;
            for (int c = 0; c < 3; ++c) sum[c] += pk[c] * wt[k];
        }
        for (int c = 0; c < 3; ++c) out[c] = uint8_t(std::clamp(sum[c] >> kBits, 0, 255));
    };
    const size_t out_stride = size_t(out_w) * 3;
    const uint8_t* rows = rgb;
    int first_row = 0;
    std::vector<uint8_t> horiz;
    if (y_tab.identity) {
        horiz.resize(size_t(h) * out_stride);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < out_w; ++x)
                apply_tab(x_tab, rgb + size_t(y) * size_t(w) * 3, 3, x, 0,
                          horiz.data() + size_t(y) * out_stride + size_t(x) * 3);
        return horiz;
    }
    if (!x_tab.identity) {
        first_row = y_tab.spans.front().first;
        const int last_row = y_tab.spans.back().first + y_tab.spans.back().count;
        horiz.resize(size_t(last_row - first_row) * out_stride);
        for (int y = first_row; y < last_row; ++y)
            for (int x = 0; x < out_w; ++x)
                apply_tab(x_tab, rgb + size_t(y) * size_t(w) * 3, 3, x, 0,
                          horiz.data() + size_t(y - first_row) * out_stride + size_t(x) * 3);
        rows = horiz.data();
    }
    std::vector<uint8_t> out(size_t(out_h) * out_stride);
    for (int y = 0; y < out_h; ++y)
        for (int x = 0; x < out_w; ++x)
            apply_tab(y_tab, rows + size_t(x) * 3, out_stride, y, first_row,
                      out.data() + size_t(y) * out_stride + size_t(x) * 3);
    return out;
}

struct PreprocOracleChunk {
    int nx = 0, ny = 0, gw = 0, gh = 0, patches = 0;
    bool is_slice = false;
    std::vector<float> rgb_hwc;         // [ny][nx][3]
    std::vector<float> patches_padded;  // [patches][KP_PAD] (588->592 +0.0f pad, channel-major 14x14)
};

struct PreprocOracleResult {
    SlicePlan plan;
    ResizeAxisTable overview_x, overview_y;
    ResizeAxisTable refined_x, refined_y;
    std::vector<PreprocOracleChunk> chunks;
};

// Complete deterministic host memcmp golden oracle for Wave 3 (W75M5I) GPU preprocessing.
inline PreprocOracleResult run_preproc_patchify_oracle(const uint8_t* rgb, int w, int h,
                                                       const float mean[3], const float std_v[3],
                                                       int max_slice_nums = MAX_SLICES) {
    if (!rgb) throw std::invalid_argument("minicpmo vision: null rgb pointer");
    validate_max_slice_nums(max_slice_nums);
    PreprocOracleResult res;
    res.plan = plan_slices(w, h, IMAGE_SIZE, PATCH, max_slice_nums);
    detail::checked_patches(res.plan.overview_w, res.plan.overview_h);
    for (const SliceBox& s : res.plan.slices) detail::checked_patches(s.w, s.h);
    res.overview_x = extract_resize_axis_table(w, res.plan.overview_w);
    res.overview_y = extract_resize_axis_table(h, res.plan.overview_h);
    const auto lut = build_norm_lut(mean, std_v);
    auto make_chunk = [&](const std::vector<uint8_t>& img, int img_w, const SliceBox& box, bool is_slice) {
        PreprocOracleChunk c;
        c.nx = box.w;
        c.ny = box.h;
        c.gw = box.w / PATCH;
        c.gh = box.h / PATCH;
        c.patches = detail::checked_patches(box.w, box.h);
        c.is_slice = is_slice;
        c.rgb_hwc.resize(size_t(box.w) * size_t(box.h) * 3);
        float* dst = c.rgb_hwc.data();
        for (int y = 0; y < box.h; ++y) {
            const uint8_t* src = img.data() + (size_t(box.y + y) * size_t(img_w) + size_t(box.x)) * 3;
            for (int x = 0; x < box.w; ++x)
                for (int ch = 0; ch < 3; ++ch) *dst++ = lut[size_t(ch)][*src++];
        }
        c.patches_padded = detail::patchify_hwc(c.rgb_hwc.data(), c.nx, c.ny, KP_PAD);
        return c;
    };
    res.chunks.reserve(1 + res.plan.slices.size());
    {
        const auto ov = resize_rgb_from_tables(rgb, w, h, res.overview_x, res.overview_y);
        res.chunks.push_back(make_chunk(ov, res.plan.overview_w, {0, 0, res.plan.overview_w, res.plan.overview_h}, false));
    }
    if (!res.plan.slices.empty()) {
        res.refined_x = extract_resize_axis_table(w, res.plan.refined_w);
        res.refined_y = extract_resize_axis_table(h, res.plan.refined_h);
        const auto ref = resize_rgb_from_tables(rgb, w, h, res.refined_x, res.refined_y);
        for (const SliceBox& s : res.plan.slices) res.chunks.push_back(make_chunk(ref, res.plan.refined_w, s, true));
    }
    return res;
}

}  // namespace b70::minicpmo_vision

#ifndef B70_MINICPMO_CPU_ONLY

#include "device.hpp"
#include "gguf.hpp"
#include "minicpmo_slice_cache.hpp"
#include "qwen35_tap.hpp"
#include "kernels/dpas/xe2_vit_ops.hpp"
#include "kernels/dpas/xe2_vit_preproc.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include <cstring>
#include <exception>
#include <functional>

namespace b70::minicpmo_vision {

inline constexpr int C = 1152, NH = 16, HD = 72, FF = 4304, NL = 27;
inline constexpr int MERGER_LAYER = 6;      // the vit_merger follows this block
inline constexpr int WIN = 4;               // tokens per attention window and per 2 x 2 merge
inline constexpr int CAT = C * WIN;         // 4608: four concatenated tokens
inline constexpr int DS_FF = 17216;
inline constexpr float EPS = 1.0e-6f;
static_assert(NH * HD == C && FF % 16 == 0 && DS_FF % 16 == 0 && KP_PAD % 16 == 0);

namespace detail {

using hf = sycl::half;
namespace es = sycl::ext::intel::esimd;
inline constexpr int SG = 16, NORM_WG = 256, GATHER_WG = 128;
static_assert(C % GATHER_WG == 0);

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
};

// Gather indices of a grid of n patches: position [n], window [n], inverse window [n], first merge [4][n / 4], second
// merge [4][n / 16].
inline constexpr size_t index_count(size_t n) { return 4 * n + n / 4; }
inline constexpr size_t INDEX_SLOT_BYTES = index_count(MAX_CHUNK_PATCHES) * sizeof(int32_t);   // 69632

inline float wg_sum(sycl::nd_item<1> it, float v, float* slm) {
    const auto sg = it.get_sub_group();
    for (int o = SG / 2; o > 0; o >>= 1) v = v + sycl::permute_group_by_xor(sg, v, o);
    if (sg.get_local_linear_id() == 0) slm[sg.get_group_linear_id()] = v;
    sycl::group_barrier(it.get_group());
    float total = 0.0f;
    for (int i = 0; i < NORM_WG / SG; ++i) total = total + slm[i];
    sycl::group_barrier(it.get_group());   // the next sum reuses slm
    return total;
}

// LayerNorm of rows of `cols` floats, one work-group per row. y may be x: each item writes only what it read, after
// the row's mean and variance are known.
struct LayerNormKernel : Props {
    const float *x, *w, *b;
    float* y;
    int cols;
    sycl::local_accessor<float, 1> slm;
    void operator()(sycl::nd_item<1> it) const {
        const int l = int(it.get_local_id(0));
        const size_t row = size_t(it.get_group(0)) * size_t(cols);
        const float* xr = x + row;
        float* yr = y + row;
        float s = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) s = s + xr[i];
        const float mean = wg_sum(it, s, &slm[0]) / float(cols);
        float s2 = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) {
            const float d = xr[i] - mean;
            s2 = sycl::fma(d, d, s2);
        }
        const float scale = 1.0f / sycl::sqrt(wg_sum(it, s2, &slm[0]) / float(cols) + EPS);
        for (int i = l; i < cols; i += NORM_WG) yr[i] = ((xr[i] - mean) * scale) * w[i] + b[i];
    }
};

// LayerNormKernel with the result clamped to the FP16 range and rounded once. y must not overlap x: its rows are half as
// long, so a row would land on input rows that other work-groups still read.
struct LayerNormF16Kernel : Props {
    const float *x, *w, *b;
    hf* y;
    int cols;
    sycl::local_accessor<float, 1> slm;
    void operator()(sycl::nd_item<1> it) const {
        const int l = int(it.get_local_id(0));
        const size_t row = size_t(it.get_group(0)) * size_t(cols);
        const float* xr = x + row;
        hf* yr = y + row;
        float s = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) s = s + xr[i];
        const float mean = wg_sum(it, s, &slm[0]) / float(cols);
        float s2 = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) {
            const float d = xr[i] - mean;
            s2 = sycl::fma(d, d, s2);
        }
        const float scale = 1.0f / sycl::sqrt(wg_sum(it, s2, &slm[0]) / float(cols) + EPS);
        for (int i = l; i < cols; i += NORM_WG) {
            const float v = sycl::clamp(((xr[i] - mean) * scale) * w[i] + b[i], -65504.0f, 65504.0f);
            yr[i] = hf(v);
        }
    }
};

// Balanced ESIMD LayerNormF16 for cols == C (1152 = 18 x 64): one work-item per row, zero SLM, zero barriers.
// Lossless uses FP32 LayerNormKernel and never calls this kernel.
struct LayerNormF16EsimdKernel : ::b70::vit_xe2::EsimdProps {
    static_assert(C % 64 == 0);
    const float *x, *w, *b;
    hf* y;
    int rows;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t r = it.get_global_id(0);
        if (r >= size_t(rows)) return;
        const float* xr = x + r * size_t(C);
        hf* yr = y + r * size_t(C);
        es::simd<float, 64> acc = 0.0f;
        for (int i = 0; i < C; i += 64) acc += es::block_load<float, 64>(xr + i);
        const float mean = es::reduce<float>(acc, std::plus<>{}) / float(C);
        es::simd<float, 64> acc2 = 0.0f;
        for (int i = 0; i < C; i += 64) {
            const es::simd<float, 64> d = es::block_load<float, 64>(xr + i) - mean;
            acc2 += d * d;
        }
        const float scale = 1.0f / es::sqrt_ieee(es::simd<float, 1>(es::reduce<float>(acc2, std::plus<>{}) / float(C) + EPS))[0];
        for (int i = 0; i < C; i += 64) {
            es::simd<float, 64> v = (es::block_load<float, 64>(xr + i) - mean) * scale;
            v = v * es::block_load<float, 64>(w + i) + es::block_load<float, 64>(b + i);
            es::block_store(yr + i, es::convert<hf>(::b70::vit_xe2::clamp_f16<64>(v)));
        }
    }
};

// Local Balanced FP16-input XMX GEMM dispatch tuned for MiniCPM-o 5.5 on BMG-G31 (cold-L2 sweep):
//   - narrow (MT=2, wg=2x4, PF=2) for n <= 264 && rows <= 1152 (catches 264-row overview o/down/ds_down);
//   - PF_DIST=0 for non-narrow cols <= 1152 (b.o, b.up, ds_up) and > 4304 (ds_down/mm_down);
//   - PF_DIST=2 for non-narrow 1152 < cols <= 4304 && rows <= 4304 (b.down).
// Reuses existing ::b70::vit_xe2::GemmRaw1P with zero edits to shared xe2_vit_ops.hpp (strictly 1-TU qwen35_tu.o).
template <class YT>
inline sycl::event matmul_raw_f16_in_minicpmo(sycl::queue& q, const hf* w, const hf* x, YT* y, const float* bias,
                                              int rows, int cols, int n, bool add_to_y, ::b70::vit_xe2::Activation activation) {
    namespace vit = ::b70::vit_xe2;
    constexpr bool out16 = std::is_same_v<YT, hf>;
    static_assert(out16 || std::is_same_v<YT, float>);
    vit::check_raw_gemm(q, w, x, sizeof(hf), y, bias, rows, cols, n);
    if (add_to_y && (out16 || activation != vit::Activation::none))
        throw std::invalid_argument("ViT GEMM adds only to an FP32 output without activation");
    const bool narrow = (n <= 264 && rows <= 1152);
    const bool prefetch = narrow ? true : (cols > 1152 && rows <= 4304 && cols <= 4304);
    const auto range = narrow ? vit::raw_gemm_range<2, 2, 2, 4>(rows, n) : vit::raw_gemm_range<4, 2>(rows, n);
    const auto launch = [&]<bool Add, vit::Activation Act>() {
        const auto submit = [&]<int MT, int PF>() {
            return q.parallel_for(range, vit::GemmRaw1P<MT, 2, true, out16, Add, Act, PF>{{}, w, x, y, bias, n, cols, rows});
        };
        if (narrow) return submit.template operator()<2, 2>();
        return prefetch ? submit.template operator()<4, 2>() : submit.template operator()<4, 0>();
    };
    if constexpr (!out16) {
        if (add_to_y) return launch.template operator()<true, vit::Activation::none>();
    }
    switch (activation) {
        case vit::Activation::gelu_tanh: return launch.template operator()<false, vit::Activation::gelu_tanh>();
        case vit::Activation::gelu_erf: return launch.template operator()<false, vit::Activation::gelu_erf>();
        default: return launch.template operator()<false, vit::Activation::none>();
    }
}

// y[t] = x[idx[t]], or y[t] += x[idx[t]], on rows of C floats. All chunks of a batch share idx [rows]: chunk b writes
// y rows b * rows + t and reads x rows b * x_rows + idx[t] (x_rows = 0: every chunk reads the same table).
template <bool Add>
struct GatherRowsKernel : Props {
    const float* x;
    const int32_t* idx;
    float* y;
    int rows, x_rows;
    void operator()(sycl::nd_item<3> it) const {
        const size_t b = it.get_global_id(0), t = it.get_global_id(1), c = it.get_global_id(2);
        const float v = x[(b * size_t(x_rows) + size_t(idx[t])) * C + c];
        float* out = y + (b * size_t(rows) + t) * C + c;
        if constexpr (Add) *out = *out + v;
        else *out = v;
    }
};

// cat[t] = the four rows x[idx[p][t]] side by side; mean[t] = their average when Mean. idx is [4][rows] and shared by
// all chunks of a batch: chunk b reads x rows from b * rows * WIN and writes rows from b * rows.
template <bool Mean>
struct Concat4Kernel : Props {
    const float* x;
    const int32_t* idx;
    float *cat, *mean;
    int rows;
    void operator()(sycl::nd_item<3> it) const {
        const size_t b = it.get_global_id(0), t = it.get_global_id(1), c = it.get_global_id(2);
        const size_t x0 = b * size_t(rows) * WIN, out = b * size_t(rows) + t;
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < WIN; ++p) {
            const float v = x[(x0 + size_t(idx[size_t(p) * rows + t])) * C + c];
            cat[(out * WIN + p) * C + c] = v;
            sum = p == 0 ? v : sum + v;
        }
        if constexpr (Mean) mean[out * C + c] = sum * 0.25f;
    }
};

// Attention inside each window of 4 consecutive tokens; one work-item per (window, head). Everything stays FP32: Q, K
// and V are 18 registers each, scores and softmax are 4 x 4. qkv is [n][3 C] (Q, K, V side by side), out is [n][C].
struct WindowAttentionKernel : ::b70::vit_xe2::EsimdProps {
    const float* qkv;
    float* out;
    float scale;

    static ESIMD_INLINE es::simd<float, HD> load_head(const float* p) SYCL_ESIMD_FUNCTION {
        es::simd<float, HD> v;
#pragma unroll
        for (int d = 0; d < HD / 16; ++d) v.template select<16, 1>(d * 16) = es::block_load<float, 16>(p + d * 16);
        v.template select<8, 1>(64) = es::block_load<float, 8>(p + 64);
        return v;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        static_assert(HD == 72 && WIN == 4);
        const size_t token0 = size_t(it.get_global_id(0)) * WIN, head = size_t(it.get_global_id(1)) * HD;
        es::simd<float, WIN * HD> query, key, value;
#pragma unroll
        for (int r = 0; r < WIN; ++r) {
            const float* row = qkv + (token0 + r) * (3 * C) + head;
            query.template select<HD, 1>(r * HD) = load_head(row);
            key.template select<HD, 1>(r * HD) = load_head(row + C);
            value.template select<HD, 1>(r * HD) = load_head(row + 2 * C);
        }
#pragma unroll
        for (int r = 0; r < WIN; ++r) {
            es::simd<float, WIN> score;
#pragma unroll
            for (int k = 0; k < WIN; ++k) {
                es::simd<float, 8> dot = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; d += 8)
                    dot += query.template select<8, 1>(r * HD + d).read() * key.template select<8, 1>(k * HD + d).read();
                score[k] = es::reduce<float>(dot, std::plus<>{}) * scale;
            }
            const float top = es::hmax<float>(score);
            es::simd<float, WIN> prob = es::exp(score - top);
            const float inv = 1.0f / es::reduce<float>(prob, std::plus<>{});
            prob *= inv;
            es::simd<float, HD> sum = 0.0f;
#pragma unroll
            for (int k = 0; k < WIN; ++k) {
                const float p = prob[k];
                sum += value.template select<HD, 1>(k * HD).read() * p;
            }
            float* dst = out + (token0 + r) * C + head;
#pragma unroll
            for (int d = 0; d < HD / 16; ++d) es::block_store(dst + d * 16, sum.template select<16, 1>(d * 16).read());
            es::block_store(dst + 64, sum.template select<8, 1>(64).read());
        }
    }
};

// Balanced Q/K/V projection into the packed tiles of FullAttentionPrepacked<72>: the bytes of
// vit_xe2::GemmPrepackedQkv<72, 4, 2, true, false, 2> with 108 channel slots instead of 144. A 72-wide head is not a
// multiple of 32, so that kernel spends a whole thread on the last 8 channels of every head. Here a thread owns 32
// contiguous output channels (1152 = 36 x 32: never two of Q, K and V) x 32 rows of one chunk, and heads are split only
// when storing. 72 = 9 x 8, so each of its four 8-channel pieces lies in one head and in one half of a 16-channel tile.
// Every channel keeps its inputs, its K order and its DPAS chain, so only the lane that computes it changes (0 ULP).
// Two threads may write different halves of one cache line: the stores keep the default cache hints.
struct QkvPrepack72Kernel : ::b70::vit_xe2::EsimdProps {
    static constexpr int MT = 4, NT = 2, PF_DIST = 0;
    static constexpr int N = 3 * C, SLOT = 16 * NT, SLOTS = N / SLOT, KB_PER_THREAD = MT / 2, TILES = (HD + 15) / 16;
    static_assert(HD == 72 && C % SLOT == 0 && SLOTS == 108 && TILES == 5);
    const hf *w, *x;             // [3 C][C], [batch * n_chunk][C]
    hf *pq, *pk, *pv;
    const float* bias;
    size_t chunk_stride_hf;      // from a chunk's tiles to the next chunk's, in each of pq, pk and pv
    int n_chunk, q_blocks, k_blocks;

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace vit = ::b70::vit_xe2;
        const int c0 = int(it.get_global_id(0)) * SLOT, kb0 = int(it.get_global_id(1)) * KB_PER_THREAD;
        const size_t chunk = it.get_global_id(2);
        if (c0 >= N || kb0 >= k_blocks) return;
        const hf* xc = x + chunk * size_t(n_chunk) * size_t(C);   // rows past the chunk read as zero, not as its neighbour
        es::simd<float, 128> acc[MT][NT];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < NT; ++r) acc[m][r] = 0.0f;
        for (int k = 0; k < C; k += 16) {
            vit::prefetch_weight_tiles<NT, PF_DIST>(w, N, C, k, c0);
            es::simd<hf, 128> a[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) a[m] = vit::load_activation_tile<hf>(xc, n_chunk, C, k, kb0 * 16 + 8 * m);
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                es::simd<hf, 256> b = vit::load_weight_tile(w, N, C, k, c0 + 16 * r);
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][r] = vit::xmx::dpas<8, 8, float>(acc[m][r], b, a[m]);
            }
        }

        const size_t base = chunk * chunk_stride_hf;
        const int part = c0 / C;
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            const int c = c0 + 16 * r;
            es::simd<float, 16> biasv = 0.0f;
            if (bias) biasv = es::block_load<float, 16>(bias + c);
#pragma unroll
            for (int off = 0; off < KB_PER_THREAD; ++off) {
                const int kb = kb0 + off;
                if (kb < k_blocks) {
                    es::simd<hf, 128> left = hf(0.0f), right = hf(0.0f);   // channels c.. and c + 8.. of 16 rows
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (kb * 16 + i < n_chunk) {
                            es::simd<float, 16> v = acc[off * 2 + i / 8][r].template select<16, 1>(i % 8 * 16).read();
                            v = vit::clamp_f16<16>(v + biasv);
                            es::simd<hf, 16> row = es::convert<hf>(v);
                            left.template select<8, 1>(i * 8) = row.template select<8, 1>(0);
                            right.template select<8, 1>(i * 8) = row.template select<8, 1>(8);
                        }
                    }
                    store_piece(left, base, part, c % C, kb);
                    store_piece(right, base, part, c % C + 8, kb);
                }
            }
        }
    }

    // rows: [16 rows from 16 kb][channels pc .. pc + 7] of Q, K or V (part 0, 1, 2). d == 64 is the last, half empty tile
    // of a head: no other piece writes its upper 8 channels, so this one stores the whole tile with zeros there.
    ESIMD_INLINE void store_piece(es::simd<hf, 128> rows, size_t base, int part, int pc, int kb) const SYCL_ESIMD_FUNCTION {
        const int head = pc / HD, d = pc % HD, dt = d / 16, h = d % 16 / 8;
        const bool last = d == 64;
        const size_t kv_tile = base + ((size_t(head) * k_blocks + kb) * TILES + dt) * 256;
        if (part == 0) {          // Q: [query][channel], 8 queries per tile
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qb = kb * 2 + half;
                if (qb < q_blocks) {
                    hf* tile = pq + base + ((size_t(head) * q_blocks + qb) * TILES + dt) * 128;
                    es::simd<hf, 64> q8 = rows.template select<64, 1>(half * 64).read();
                    if (last) {
                        es::simd<hf, 128> full = hf(0.0f);
#pragma unroll
                        for (int i = 0; i < 8; ++i) full.template select<8, 1>(i * 16) = q8.template select<8, 1>(i * 8);
                        es::block_store(tile, full);
                    } else {      // scatter takes [dword][row]
                        es::simd<uint32_t, 32> in = q8.template bit_cast_view<uint32_t>().read(), out;
#pragma unroll
                        for (int e = 0; e < 4; ++e) out.template select<8, 1>(e * 8) = in.template select<8, 4>(e);
                        const es::simd<uint32_t, 8> at(uint32_t(h * 16), 32u);
                        es::scatter<uint32_t, 32, 4>(reinterpret_cast<uint32_t*>(tile), at, out);
                    }
                }
            }
        } else if (part == 1) {   // K: [channel pair][key][2], a piece is 4 whole channel pairs
            es::simd<uint32_t, 64> in = rows.template bit_cast_view<uint32_t>().read(), out;
#pragma unroll
            for (int p = 0; p < 4; ++p) out.template select<16, 1>(p * 16) = in.template select<16, 4>(p);
            if (last) {
                es::simd<uint32_t, 128> full = 0u;
                full.template select<64, 1>(0) = out;
                es::block_store(pk + kv_tile, full.template bit_cast_view<hf>().read());
            } else {
                es::block_store(pk + kv_tile + h * 128, out.template bit_cast_view<hf>().read());
            }
        } else {                  // V: [key pair][channel][2]
            if (last) {
                es::simd<hf, 256> full = hf(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    full.template select<8, 2>(i / 2 * 32 + i % 2) = rows.template select<8, 1>(i * 8);
                es::block_store(pv + kv_tile, full);
            } else {              // scatter takes [dword = channel][key pair]
                es::simd<hf, 128> out;
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int t = 0; t < 2; ++t) out.template select<8, 2>(e * 16 + t) = rows.template select<8, 16>(t * 8 + e);
                const es::simd<uint32_t, 8> at(uint32_t(h * 32), 64u);
                es::scatter<uint32_t, 64, 8>(reinterpret_cast<uint32_t*>(pv + kv_tile), at,
                                             out.template bit_cast_view<uint32_t>().read());
            }
        }
    }
};

// Launches QkvPrepack72Kernel for `batch` chunks of n_chunk rows, with the argument checks of matmul_prepacked_qkv<72>.
inline sycl::event launch_qkv_prepack72(sycl::queue& q, const hf* w, const hf* x, hf* pq, hf* pk, hf* pv,
                                        const float* bias, size_t chunk_stride_hf, int n_chunk, int batch) {
    using Kernel = QkvPrepack72Kernel;
    if (batch <= 0) throw std::invalid_argument("invalid ViT attention dimensions");
    ::b70::vit_xe2::check_raw_gemm(q, w, x, sizeof(hf), pq, bias, Kernel::N, C, n_chunk);
    const int qb = 1 + (n_chunk - 1) / 8, kb = 1 + (n_chunk - 1) / 16;
    const size_t min_stride = size_t(NH) * Kernel::TILES * (size_t(qb) * 128 + 2 * size_t(kb) * 256);
    static_assert(C * sizeof(hf) % 64 == 0, "every chunk's rows start on a 64-byte boundary");
    if ((batch > 1 && (chunk_stride_hf % 8 || chunk_stride_hf < min_stride)) ||
        ((reinterpret_cast<uintptr_t>(pk) | reinterpret_cast<uintptr_t>(pv)) & 15u) != 0)
        throw std::invalid_argument("invalid ViT packed Q/K/V layout");
    const size_t items = (size_t(kb) + Kernel::KB_PER_THREAD - 1) / Kernel::KB_PER_THREAD;
    return q.parallel_for(sycl::nd_range<3>({size_t(Kernel::SLOTS), (items + 1) / 2 * 2, size_t(batch)}, {4, 2, 1}),
                          Kernel{{}, w, x, pq, pk, pv, bias, chunk_stride_hf, n_chunk, qb, kb});
}

// Lays the weights out in one allocation. The same load code runs twice: without a base it only adds up sizes, with a
// base it uploads. Offsets are therefore identical in both passes.
class Arena {
public:
    Arena(DeviceContext& context, uint8_t* device_base) : dc(context), base(device_base) {}
    bool uploading() const { return base != nullptr; }
    size_t bytes() const { return used; }
    size_t take(size_t n) {
        const size_t off = (used + 255) & ~size_t(255);
        used = off + n;
        return off;
    }
    void upload(size_t off, const void* src, size_t n, const MappedFile* file) {
        if (!base) return;
        if (stage.empty()) stage.resize(size_t(8) << 20);
        dc.upload_bytes_staged(base + off, static_cast<const uint8_t*>(src), n, stage, file);
    }
    template <class T>
    const T* at(size_t off) const { return base ? reinterpret_cast<const T*>(base + off) : nullptr; }

private:
    DeviceContext& dc;
    uint8_t* base;
    size_t used = 0;
    std::vector<uint8_t> stage;   // allocated lazily on upload pass; ordinary pageable memory
};

// Finishes queued work before unwinding, so no kernel still uses the scratch when it is reallocated or freed.
class DrainOnThrow {
public:
    explicit DrainOnThrow(sycl::queue& queue) : q(queue) {}
    DrainOnThrow(const DrainOnThrow&) = delete;
    DrainOnThrow& operator=(const DrainOnThrow&) = delete;
    ~DrainOnThrow() {
        if (std::uncaught_exceptions() > pending) {
            try { q.wait(); } catch (...) {}
        }
    }

private:
    sycl::queue& q;
    int pending = std::uncaught_exceptions();
};

}  // namespace detail

// Owns its device memory (one weight and one scratch allocation, charged to dc). dc must outlive the encoder and must
// not be moved. Not thread-safe: one encode at a time.
class MiniCpmOVisionEncoder {
public:
    MiniCpmOVisionEncoder(DeviceContext& dc, const std::string& gguf_path) : device(dc), q(dc.q) {
        if (!q.is_in_order()) throw std::invalid_argument("minicpmo vision: queue must be in-order");
        const GGUFFile g(gguf_path, GGUFFile::SingleFileOnly{});
        check_metadata(g);
        vision_weights_sha256_ = ::b70::minicpmo_slice_cache::compute_slice_pixel_sha256(g.file.data, g.file.size);
        detail::Arena sizes(device, nullptr);
        load(g, sizes);
        detail::Arena upload(device, weights.reserve(device, sizes.bytes()));
        load(g, upload);
        if (upload.bytes() != sizes.bytes()) throw std::logic_error("minicpmo vision: weight layout changed");
        reserve_scratch(RESERVED_PATCHES);
    }
    MiniCpmOVisionEncoder(const MiniCpmOVisionEncoder&) = delete;
    MiniCpmOVisionEncoder& operator=(const MiniCpmOVisionEncoder&) = delete;
    ~MiniCpmOVisionEncoder() {
        try { q.wait(); } catch (...) {}   // the allocations are freed after this
    }

    size_t vram_bytes() const {
        return weights.capacity_bytes() + scratch.capacity_bytes() + raw_rgb_dev.capacity_bytes() +
               horiz_tmp_dev.capacity_bytes() + taps_overview.capacity_bytes() + taps_refined.capacity_bytes();
    }
    int proj_dim() const { return proj; }
    int patch_size() const { return PATCH; }
    int image_size() const { return IMAGE_SIZE; }
    std::array<float, 3> image_mean() const { return {mean[0], mean[1], mean[2]}; }
    std::array<float, 3> image_std() const { return {stdv[0], stdv[1], stdv[2]}; }

    // rgb is [h][w][3]. fast_fp16: single-pass GEMMs with activations rounded to FP16; otherwise two-pass ones.
    // max_slice_nums: 0 uses scoped host request setting (default 9 full-detail lossless); explicit 1..9 overrides.
    // timers: optional environment-free stage-timer sink (falls back to scoped host request sink when null; 0 overhead if both null).
    //   d2h_h2d_handoff_ms: RGB8 upload and embedding download; pil_bicubic_resize_slice_norm_ms: filter tables and
    //   horizontal passes; patchify_hwc_ms: vertical pass, crop, normalization and patches (one kernel).
    // keep_preproc also fills preproc_rgb with the host code, untimed; embd still comes from the GPU path.
    EncodedImage encode_rgb(const uint8_t* rgb, int w, int h, bool fast_fp16 = false, bool keep_preproc = false,
                            int max_slice_nums = 0, StageTimers* timers = nullptr) {
        if (!rgb) throw std::invalid_argument("minicpmo vision: no picture");
        const int eff_max_slices = (max_slice_nums == 0)
                                       ? validate_max_slice_nums(::b70::minicpmo_vision_active_max_slices())
                                       : validate_max_slice_nums(max_slice_nums);
        ::b70::MiniCpmOVisionStageTimers* host_timers =
            timers ? nullptr : ::b70::minicpmo_vision_active_stage_timers();
        const bool timing = (timers != nullptr) || (host_timers != nullptr);
        StageTimers local_t{};
        local_t.max_slice_nums = eff_max_slices;

        const SlicePlan plan = plan_slices(w, h, IMAGE_SIZE, PATCH, eff_max_slices);
        // Refuse a chunk the encoder cannot take before resizing anything.
        detail::checked_patches(plan.overview_w, plan.overview_h);
        for (const SliceBox& s : plan.slices) detail::checked_patches(s.w, s.h);
        EncodedImage image;
        image.grid_x = plan.grid_x;
        image.grid_y = plan.grid_y;
        image.chunks.resize(1 + plan.slices.size());
        for (size_t i = 0; i < image.chunks.size(); ++i) {
            const SliceBox box = chunk_box(plan, i);
            EncodedChunk& out = image.chunks[i];
            out.nx = box.w;
            out.ny = box.h;
            out.grid_x = out.nx / ALIGN;
            out.grid_y = out.ny / ALIGN;
            out.n_tokens = out.grid_x * out.grid_y;
            out.is_slice = i > 0;
        }
        if (keep_preproc) {
            auto host = slice_and_preprocess_rgb(rgb, w, h, plan, mean, stdv);
            for (size_t i = 0; i < host.size(); ++i) image.chunks[i].preproc_rgb = std::move(host[i].rgb_hwc);
        }
        StageTimers* stages = timing ? &local_t : nullptr;
        // Declared after the host buffers: on an exception they drain the queue before rgb and embd can go away.
        const ::b70::vit_preproc::DrainOnThrow drain_overview(q, taps_overview), drain_refined(q, taps_refined);
        RgbPass pass = begin_rgb(rgb, w, h, plan, stages);
        for_each_batch(image.chunks, [&](const std::vector<size_t>& members, int nx, int ny) {
            std::vector<std::vector<float>*> rows;
            for (size_t i : members) rows.push_back(&image.chunks[i].embd);
            encode_pixels(nx, ny, fast_fp16, rows, stages, [&] { write_patches(pass, members, stages); });
        });
        local_t.chunks = int(image.chunks.size());
        if (timers) {
            timers->pil_bicubic_resize_slice_norm_ms += local_t.pil_bicubic_resize_slice_norm_ms;
            timers->patchify_hwc_ms += local_t.patchify_hwc_ms;
            timers->index_upload_ms += local_t.index_upload_ms;
            timers->vit_gpu_ms += local_t.vit_gpu_ms;
            timers->d2h_h2d_handoff_ms += local_t.d2h_h2d_handoff_ms;
            timers->chunks = local_t.chunks;
            timers->max_slice_nums = eff_max_slices;
        } else if (host_timers) {
            host_timers->pil_bicubic_resize_slice_norm_ms += local_t.pil_bicubic_resize_slice_norm_ms;
            host_timers->patchify_hwc_ms += local_t.patchify_hwc_ms;
            host_timers->index_upload_ms += local_t.index_upload_ms;
            host_timers->vit_gpu_ms += local_t.vit_gpu_ms;
            host_timers->d2h_h2d_handoff_ms += local_t.d2h_h2d_handoff_ms;
            host_timers->chunks = local_t.chunks;
            host_timers->max_slice_nums = eff_max_slices;
        }
        return image;
    }

    // The layout encode_rgb and encode_rgb_to_device give a w x h picture. Host arithmetic only.
    PlannedLayout plan_rgb_layout(int w, int h, int max_slice_nums = MAX_SLICES) const {
        const SlicePlan plan = plan_slices(w, h, IMAGE_SIZE, PATCH, validate_max_slice_nums(max_slice_nums));
        PlannedLayout layout;
        layout.grid_x = plan.grid_x;
        layout.grid_y = plan.grid_y;
        layout.chunk_counts.reserve(1 + plan.slices.size());
        for (size_t i = 0; i <= plan.slices.size(); ++i) {
            const SliceBox box = chunk_box(plan, i);
            layout.chunk_counts.push_back(detail::checked_patches(box.w, box.h) / (MERGE * MERGE));
            layout.total_tokens += layout.chunk_counts.back();
        }
        return layout;
    }

    // encode_rgb with the rows left on the card: chunk after chunk in dst_dev, a device allocation of this queue's context
    // that holds dst_floats floats and is not part of the encoder's scratch. The chunks come back without embd. The queue is
    // idle on return and after a throw, which leaves dst_dev undefined. check_finite reads the rows back to check them.
    // Stage times go to the scoped host request sink; d2h_h2d_handoff_ms is then the RGB8 upload and the device copy.
    EncodedImage encode_rgb_to_device(const uint8_t* rgb, int w, int h, float* dst_dev, size_t dst_floats,
                                      bool fast_fp16 = false, bool check_finite = false,
                                      int max_slice_nums = MAX_SLICES) {
        if (!rgb) throw std::invalid_argument("minicpmo vision: no picture");
        if (!dst_dev) throw std::invalid_argument("minicpmo vision: no device output");
        const int eff_max_slices = validate_max_slice_nums(max_slice_nums);
        const SlicePlan plan = plan_slices(w, h, IMAGE_SIZE, PATCH, eff_max_slices);
        EncodedImage image;
        image.grid_x = plan.grid_x;
        image.grid_y = plan.grid_y;
        image.chunks.resize(1 + plan.slices.size());
        std::vector<size_t> chunk_off(image.chunks.size());
        size_t total_floats = 0;
        for (size_t i = 0; i < image.chunks.size(); ++i) {
            const SliceBox box = chunk_box(plan, i);
            detail::checked_patches(box.w, box.h);
            EncodedChunk& out = image.chunks[i];
            out.nx = box.w;
            out.ny = box.h;
            out.grid_x = out.nx / ALIGN;
            out.grid_y = out.ny / ALIGN;
            out.n_tokens = out.grid_x * out.grid_y;
            out.is_slice = i > 0;
            chunk_off[i] = total_floats;
            total_floats += size_t(out.n_tokens) * size_t(proj);
        }
        if (total_floats > dst_floats)
            throw std::length_error("minicpmo vision: the picture needs " + std::to_string(total_floats) +
                                    " floats, the device output holds " + std::to_string(dst_floats));

        ::b70::MiniCpmOVisionStageTimers* host_timers = ::b70::minicpmo_vision_active_stage_timers();
        StageTimers local_t{};
        StageTimers* stages = host_timers ? &local_t : nullptr;
        std::vector<float> probe;   // check_finite only; declared before the drains, so it outlives every copy
        const ::b70::vit_preproc::DrainOnThrow drain_overview(q, taps_overview), drain_refined(q, taps_refined);
        const detail::DrainOnThrow drain(q);
        RgbPass pass = begin_rgb(rgb, w, h, plan, stages);
        for_each_batch(image.chunks, [&](const std::vector<size_t>& members, int nx, int ny) {
            const int n_chunk = detail::checked_patches(nx, ny), batch = int(members.size());
            const size_t out_floats = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
            reserve_scratch(batch * n_chunk);
            stage(stages, &StageTimers::index_upload_ms, [&] { prepare_indices(nx / PATCH, ny / PATCH); });
            write_patches(pass, members, stages);
            stage(stages, &StageTimers::vit_gpu_ms, [&] { forward_batch(n_chunk, batch, fast_fp16); });
            // The next batch overwrites d_out, and may even free it: every row leaves the scratch here.
            stage(stages, &StageTimers::d2h_h2d_handoff_ms, [&] {
                for (size_t b = 0; b < members.size(); ++b)
                    q.memcpy(dst_dev + chunk_off[members[b]], d_out + b * out_floats, out_floats * sizeof(float));
                q.wait_and_throw();
            });
            if (check_finite) {
                probe.resize(members.size() * out_floats);
                q.memcpy(probe.data(), d_out, probe.size() * sizeof(float));
                q.wait_and_throw();
                if (!std::all_of(probe.begin(), probe.end(), [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("minicpmo vision: non-finite rows");
            }
        });
        if (host_timers) {
            host_timers->pil_bicubic_resize_slice_norm_ms += local_t.pil_bicubic_resize_slice_norm_ms;
            host_timers->patchify_hwc_ms += local_t.patchify_hwc_ms;
            host_timers->index_upload_ms += local_t.index_upload_ms;
            host_timers->vit_gpu_ms += local_t.vit_gpu_ms;
            host_timers->d2h_h2d_handoff_ms += local_t.d2h_h2d_handoff_ms;
            host_timers->chunks = int(image.chunks.size());
            host_timers->max_slice_nums = eff_max_slices;
        }
        return image;
    }

    // The model file's identity, for the slice cache keys.
    void set_model_weights_sha256(const ::b70::minicpmo_slice_cache::Digest& d) noexcept { model_weights_sha256_ = d; }
    size_t clear_slice_cache() { return slice_cache_.clear(); }
    size_t invalidate_slice_cache_session(uint64_t session_id) { return slice_cache_.invalidate_session(session_id); }
    ::b70::minicpmo_slice_cache::SliceCacheStats slice_cache_stats() const { return slice_cache_.stats(); }

    // Wave 7 (W75M5M), opt-in per request: encode_rgb (dst_dev null, rows in embd) or encode_rgb_to_device (dst_dev set, no
    // embd) that encodes only the chunks this session has not encoded before. A chunk is known by the SHA-256 of its padded
    // patches, exactly what the tower reads, so a hit has the bits a new encode would give. The patches are read back and
    // hashed on the host. Session 0 never touches the cache. The queue is idle on return and after a throw.
    EncodedImage encode_rgb_cached(const uint8_t* rgb, int w, int h, float* dst_dev, size_t dst_floats, bool fast_fp16,
                                   ::b70::minicpmo_slice_cache::PrecisionMode pmode, uint64_t session_id,
                                   int max_slice_nums, ::b70::MiniCpmOSliceCacheTelemetry* telemetry,
                                   bool check_finite = false) {
        namespace sc = ::b70::minicpmo_slice_cache;
        if (telemetry) *telemetry = {};
        if (!rgb) throw std::invalid_argument("minicpmo vision: no picture");
        const int eff_max_slices = validate_max_slice_nums(max_slice_nums);
        const auto require_finite = [](const std::vector<float>& rows) {
            if (!std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("minicpmo vision: non-finite rows");
        };
        if (session_id == 0 || !slice_cache_.enabled()) {
            if (dst_dev)
                return encode_rgb_to_device(rgb, w, h, dst_dev, dst_floats, fast_fp16, check_finite, eff_max_slices);
            EncodedImage image = encode_rgb(rgb, w, h, fast_fp16, false, eff_max_slices);
            if (check_finite)
                for (const EncodedChunk& c : image.chunks) require_finite(c.embd);
            return image;
        }

        const SlicePlan plan = plan_slices(w, h, IMAGE_SIZE, PATCH, eff_max_slices);
        EncodedImage image;
        image.grid_x = plan.grid_x;
        image.grid_y = plan.grid_y;
        image.chunks.resize(1 + plan.slices.size());
        std::vector<size_t> chunk_off(image.chunks.size());
        size_t total_floats = 0;
        for (size_t i = 0; i < image.chunks.size(); ++i) {
            const SliceBox box = chunk_box(plan, i);
            detail::checked_patches(box.w, box.h);
            EncodedChunk& out = image.chunks[i];
            out.nx = box.w;
            out.ny = box.h;
            out.grid_x = out.nx / ALIGN;
            out.grid_y = out.ny / ALIGN;
            out.n_tokens = out.grid_x * out.grid_y;
            out.is_slice = i > 0;
            chunk_off[i] = total_floats;
            total_floats += size_t(out.n_tokens) * size_t(proj);
        }
        if (dst_dev && total_floats > dst_floats)
            throw std::length_error("minicpmo vision: the picture needs " + std::to_string(total_floats) +
                                    " floats, the device output holds " + std::to_string(dst_floats));

        ::b70::MiniCpmOVisionStageTimers* host_timers = ::b70::minicpmo_vision_active_stage_timers();
        StageTimers local_t{};
        StageTimers* stages = host_timers ? &local_t : nullptr;
        int hits = 0, misses = 0;
        double cache_ms = 0.0;
        const auto cache_work = [&cache_ms](auto&& work) {
            const auto t0 = std::chrono::steady_clock::now();
            work();
            cache_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        // Every host buffer of a queued copy is declared before the drains, so it outlives the copy on an exception too.
        std::vector<float> host_pix, host_out;
        std::vector<sc::SliceCachePayload> hit_payloads;   // dst_dev only
        const ::b70::vit_preproc::DrainOnThrow drain_overview(q, taps_overview), drain_refined(q, taps_refined);
        const detail::DrainOnThrow drain(q);
        RgbPass pass = begin_rgb(rgb, w, h, plan, stages);
        for_each_batch(image.chunks, [&](const std::vector<size_t>& members, int nx, int ny) {
            const int n_chunk = detail::checked_patches(nx, ny), batch = int(members.size());
            const size_t in_floats = size_t(n_chunk) * KP_PAD;
            const size_t out_floats = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
            reserve_scratch(batch * n_chunk);
            write_patches(pass, members, stages);
            host_pix.resize(members.size() * in_floats);
            stage(stages, &StageTimers::d2h_h2d_handoff_ms, [&] {
                q.memcpy(host_pix.data(), d_pix, host_pix.size() * sizeof(float));
                q.wait_and_throw();   // before the host reads them
            });

            std::vector<size_t> hit_chunks, miss_local, miss_chunks;
            std::vector<sc::SliceCacheKey> miss_keys;
            hit_payloads.reserve(members.size());
            cache_work([&] {
                for (size_t b = 0; b < members.size(); ++b) {
                    const size_t ci = members[b];
                    EncodedChunk& chunk = image.chunks[ci];
                    sc::SliceCacheKey key;
                    key.pixel_sha256 = sc::compute_slice_pixel_sha256(host_pix.data() + b * in_floats, in_floats * sizeof(float));
                    key.width = uint32_t(chunk.nx);
                    key.height = uint32_t(chunk.ny);
                    key.slice_kind = ci == 0 ? sc::SliceKind::Overview : sc::SliceKind::Refined;
                    key.model_weights_sha256 = model_weights_sha256_;
                    key.vision_weights_sha256 = vision_weights_sha256_;
                    key.precision_mode = pmode;
                    key.fast_fp16 = fast_fp16;
                    key.proj_dim = uint32_t(proj);
                    key.session_id = session_id;
                    sc::SliceCachePayload found;
                    const bool hit = slice_cache_.lookup(key, found) == sc::CacheStatus::Hit &&
                                     found.grid_x == chunk.grid_x && found.grid_y == chunk.grid_y &&
                                     found.n_tokens == chunk.n_tokens && found.embd.size() == out_floats;
                    if (hit && check_finite) require_finite(found.embd);
                    if (!hit) {
                        miss_local.push_back(b);
                        miss_chunks.push_back(ci);
                        miss_keys.push_back(key);
                    } else if (dst_dev) {
                        hit_chunks.push_back(ci);
                        hit_payloads.push_back(std::move(found));
                    } else {
                        chunk.embd = std::move(found.embd);
                    }
                }
            });
            const size_t n_miss = miss_local.size();
            hits += int(members.size() - n_miss);
            misses += int(n_miss);

            if (n_miss) {
                // Moves the missed chunks to the front. miss_local ascends, so on the in-order queue no copy overwrites a
                // chunk that a later one still reads.
                for (size_t m = 0; m < n_miss; ++m)
                    if (miss_local[m] != m)
                        q.memcpy(d_pix + m * in_floats, d_pix + miss_local[m] * in_floats, in_floats * sizeof(float));
                stage(stages, &StageTimers::index_upload_ms, [&] { prepare_indices(nx / PATCH, ny / PATCH); });
                stage(stages, &StageTimers::vit_gpu_ms, [&] { forward_batch(n_chunk, int(n_miss), fast_fp16); });
            }
            host_out.resize(n_miss * out_floats);
            stage(stages, &StageTimers::d2h_h2d_handoff_ms, [&] {
                for (size_t i = 0; i < hit_payloads.size(); ++i)
                    q.memcpy(dst_dev + chunk_off[hit_chunks[i]], hit_payloads[i].embd.data(), out_floats * sizeof(float));
                if (dst_dev)
                    for (size_t m = 0; m < n_miss; ++m)
                        q.memcpy(dst_dev + chunk_off[miss_chunks[m]], d_out + m * out_floats, out_floats * sizeof(float));
                if (n_miss) q.memcpy(host_out.data(), d_out, host_out.size() * sizeof(float));
                // The next batch overwrites d_out and the host buffers.
                q.wait_and_throw();
            });
            hit_payloads.clear();
            if (check_finite) require_finite(host_out);
            cache_work([&] {
                for (size_t m = 0; m < n_miss; ++m) {
                    EncodedChunk& chunk = image.chunks[miss_chunks[m]];
                    sc::SliceCachePayload payload;
                    payload.grid_x = chunk.grid_x;
                    payload.grid_y = chunk.grid_y;
                    payload.n_tokens = chunk.n_tokens;
                    payload.embd.resize(out_floats);
                    std::memcpy(payload.embd.data(), host_out.data() + m * out_floats, out_floats * sizeof(float));
                    if (!dst_dev) chunk.embd = payload.embd;
                    slice_cache_.put(miss_keys[m], std::move(payload));
                }
            });
        });
        if (host_timers) {
            host_timers->pil_bicubic_resize_slice_norm_ms += local_t.pil_bicubic_resize_slice_norm_ms;
            host_timers->patchify_hwc_ms += local_t.patchify_hwc_ms;
            host_timers->index_upload_ms += local_t.index_upload_ms;
            host_timers->vit_gpu_ms += local_t.vit_gpu_ms;
            host_timers->d2h_h2d_handoff_ms += local_t.d2h_h2d_handoff_ms;
            host_timers->chunks = int(image.chunks.size());
            host_timers->max_slice_nums = eff_max_slices;
        }
        if (telemetry) *telemetry = {hits, misses, hits + misses, cache_ms, true};
        return image;
    }

    struct GpuPreprocChunk {
        int nx = 0, ny = 0, gw = 0, gh = 0, patches = 0;
        bool is_slice = false;
        std::vector<float> patches_padded;  // [patches][KP_PAD] (+0.0f pad in cols 588..591)
    };
    struct GpuPreprocResult {
        SlicePlan plan;
        std::vector<GpuPreprocChunk> chunks;
    };
    // For tests: the patches encode_rgb feeds to the tower, in the same batches, read back instead of encoded.
    GpuPreprocResult preproc_rgb_gpu(const uint8_t* rgb, int w, int h, int max_slice_nums = MAX_SLICES) {
        if (!rgb) throw std::invalid_argument("minicpmo vision: no picture");
        GpuPreprocResult result;
        result.plan = plan_slices(w, h, IMAGE_SIZE, PATCH, validate_max_slice_nums(max_slice_nums));
        result.chunks.resize(1 + result.plan.slices.size());
        for (size_t i = 0; i < result.chunks.size(); ++i) {
            const SliceBox box = chunk_box(result.plan, i);
            GpuPreprocChunk& c = result.chunks[i];
            c.patches = detail::checked_patches(box.w, box.h);
            c.nx = box.w;
            c.ny = box.h;
            c.gw = box.w / PATCH;
            c.gh = box.h / PATCH;
            c.is_slice = i > 0;
        }
        const ::b70::vit_preproc::DrainOnThrow drain_overview(q, taps_overview), drain_refined(q, taps_refined);
        RgbPass pass = begin_rgb(rgb, w, h, result.plan, nullptr);
        for_each_batch(result.chunks, [&](const std::vector<size_t>& members, int nx, int ny) {
            const size_t in_floats = size_t(detail::checked_patches(nx, ny)) * KP_PAD;
            write_patches(pass, members, nullptr);
            for (size_t b = 0; b < members.size(); ++b) {
                std::vector<float>& out = result.chunks[members[b]].patches_padded;
                out.resize(in_floats);
                q.memcpy(out.data(), d_pix + b * in_floats, in_floats * sizeof(float));
            }
            q.wait_and_throw();
        });
        return result;
    }

    // One normalized chunk [ny][nx][3] -> [(nx / 56) * (ny / 56)][proj_dim].
    std::vector<float> encode_preproc_chunk(const float* preproc_hwc, int nx, int ny, bool fast_fp16 = false,
                                            StageTimers* timers = nullptr) {
        if (!preproc_hwc) throw std::invalid_argument("minicpmo vision: no chunk");
        std::vector<float> out;
        encode_batch({preproc_hwc}, nx, ny, fast_fp16, {&out}, timers);
        return out;
    }

    // Batch of equally sized normalized chunks, each [ny][nx][3] -> [(nx / 56) * (ny / 56)][proj_dim].
    std::vector<std::vector<float>> encode_preproc_batch(const std::vector<const float*>& chunks_hwc, int nx, int ny,
                                                         bool fast_fp16 = false, StageTimers* timers = nullptr) {
        if (chunks_hwc.empty()) throw std::invalid_argument("minicpmo vision: empty batch");
        const int n_chunk = detail::checked_patches(nx, ny);
        if (chunks_hwc.size() > size_t(MAX_BATCH_CHUNKS) || int64_t(chunks_hwc.size()) * n_chunk > MAX_BATCH_PATCHES)
            throw std::invalid_argument("minicpmo vision: batch exceeds MAX_BATCH limits");
        for (const float* p : chunks_hwc)
            if (!p) throw std::invalid_argument("minicpmo vision: null chunk in batch");
        std::vector<std::vector<float>> outs(chunks_hwc.size());
        std::vector<std::vector<float>*> ptrs;
        ptrs.reserve(outs.size());
        for (auto& o : outs) ptrs.push_back(&o);
        encode_batch(chunks_hwc, nx, ny, fast_fp16, ptrs, timers);
        return outs;
    }

private:
    using hf = sycl::half;
    using Activation = ::b70::vit_xe2::Activation;
    struct Norm { const float *w = nullptr, *b = nullptr; };
    struct Linear { const hf* w = nullptr; const float* b = nullptr; int rows = 0, cols = 0; };
    struct Block { Norm ln1, ln2; Linear qkv, o, up, down; };

    DeviceContext& device;
    sycl::queue& q;
    ::b70::vit_preproc::DeviceBytes weights, scratch;
    // The 8-bit picture and one horizontal pass over it. Both keep the size of the largest picture so far.
    ::b70::vit_preproc::DeviceBytes raw_rgb_dev, horiz_tmp_dev;
    ::b70::vit_preproc::TapCache taps_overview, taps_refined;
    float mean[3] = {}, stdv[3] = {};
    int proj = 0;
    // Host memory only. The object is enabled; a request must still ask for it (encode_rgb_cached), which is off by default.
    mutable ::b70::minicpmo_slice_cache::MiniCpmOSliceCache slice_cache_{
        ::b70::minicpmo_slice_cache::SliceCacheConfig{true, 64u * 1024u * 1024u, 512u}};
    ::b70::minicpmo_slice_cache::Digest vision_weights_sha256_{};
    ::b70::minicpmo_slice_cache::Digest model_weights_sha256_{};

    Linear patch;
    const float* pos_table = nullptr;
    const float* d_norm_lut = nullptr;   // [3][256], build_norm_lut
    std::array<Block, NL> blocks{};
    Norm merger_ln, ds_ln, post_ln, input_norm;
    Linear merger_qkv, merger_o, ds_up, ds_down, mm_up, mm_down;

    // The packed gather indices of one patch grid. Two slots, because a sliced picture alternates between its overview's
    // and its slices' grid.
    struct IndexSlot { int gw = 0, gh = 0; int32_t* data = nullptr; };
    std::array<IndexSlot, 2> index_slots{};
    size_t index_slot = 0;   // the slot used last; a miss replaces the other one

    int scratch_patches = 0;
    size_t ff_bytes = 0, qkv_cap_bytes = 0;   // sizes of d_ff and d_qkv
    float *d_pix = nullptr, *d_x = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_att = nullptr, *d_ff = nullptr;
    float* d_out = nullptr;
    const int32_t *d_pos_idx = nullptr, *d_win_idx = nullptr, *d_inv_idx = nullptr, *d_ds_idx = nullptr;
    const int32_t* d_final_idx = nullptr;   // the five point into the slot used last

    // ---- loading ----

    [[noreturn]] static void bad_file(const std::string& what) { throw std::runtime_error("minicpmo vision: " + what); }

    // Bounded, typed GGUF KV walk (GGUFFile skips FP32 arrays). Requires unique F32[3].
    static void read_float3(const GGUFFile& g, const std::string& want_key, float out[3]) {
        const uint8_t* data = g.file.data;
        const size_t size = g.file.size;
        if (!data || size < 24 || std::memcmp(data, "GGUF", 4) != 0) bad_file("invalid GGUF header");
        size_t pos = 4;
        auto pod = [&](auto& v) {
            if (sizeof(v) > size - pos) bad_file("truncated GGUF metadata");
            std::memcpy(&v, data + pos, sizeof(v));
            pos += sizeof(v);
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = 0;
            pod(len);
            if (len > size - pos) bad_file("truncated GGUF string");
            std::string s(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return s;
        };
        auto scalar_w = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: bad_file("unknown GGUF scalar type");
            }
        };
        auto skip_val = [&](uint32_t t) {
            if (t == 8) { (void)read_str(); return; }
            if (t != 9) {
                const size_t w = scalar_w(t);
                if (w > size - pos) bad_file("truncated GGUF scalar");
                pos += w;
                return;
            }
            uint32_t et = 0; uint64_t cnt = 0;
            pod(et); pod(cnt);
            if (et == 8) {
                for (uint64_t j = 0; j < cnt; ++j) (void)read_str();
                return;
            }
            const size_t w = scalar_w(et);
            if (cnt > (size - pos) / w) bad_file("truncated GGUF array");
            pos += static_cast<size_t>(cnt) * w;
        };
        uint32_t ver = 0; uint64_t n_t = 0, n_kv = 0;
        pod(ver); pod(n_t); pod(n_kv);
        if (ver < 2 || ver > 3) bad_file("unsupported GGUF version");
        bool found = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str();
            uint32_t vtype = 0;
            pod(vtype);
            if (key != want_key) { skip_val(vtype); continue; }
            if (found) bad_file("duplicate " + want_key);
            if (vtype != 9) bad_file(want_key + " is not an array");
            uint32_t et = 0; uint64_t cnt = 0;
            pod(et); pod(cnt);
            if (et != 6 || cnt != 3) bad_file(want_key + " is not an F32[3] array");
            if (3 * sizeof(float) > size - pos) bad_file("truncated " + want_key);
            std::memcpy(out, data + pos, 3 * sizeof(float));
            pos += 3 * sizeof(float);
            found = true;
        }
        if (!found) bad_file("missing " + want_key);
        for (int c = 0; c < 3; ++c)
            if (!std::isfinite(out[c])) bad_file("bad " + want_key);
    }

    // The tower's shape is fixed at compile time; anything else in the file is refused.
    void check_metadata(const GGUFFile& g) {
        auto text = [&](const char* key, const char* want) {
            const auto it = g.meta_s.find(key);
            if (it == g.meta_s.end() || it->second != want) bad_file(std::string(key) + " is not " + want);
        };
        auto number = [&](const char* key, int64_t want) {
            const auto it = g.meta_i.find(key);
            if (it == g.meta_i.end() || it->second != want)
                bad_file(std::string(key) + " is not " + std::to_string(want));
        };
        text("general.architecture", "clip");
        text("clip.projector_type", "minicpmo5");
        number("clip.vision.image_size", IMAGE_SIZE);
        number("clip.vision.patch_size", PATCH);
        number("clip.vision.embedding_length", C);
        number("clip.vision.feed_forward_length", FF);
        number("clip.vision.attention.head_count", NH);
        number("clip.vision.block_count", NL);
        number("clip.vision.projector.scale_factor", MERGE);
        const auto eps = g.meta_f.find("clip.vision.attention.layer_norm_epsilon");
        if (eps == g.meta_f.end() || float(eps->second) != EPS) bad_file("layer_norm_epsilon is not 1e-6");
        const auto wa = g.meta_ia.find("clip.vision.wa_layer_indexes");
        if (wa == g.meta_ia.end() || wa->second != std::vector<int64_t>{MERGER_LAYER})
            bad_file("clip.vision.wa_layer_indexes is not [6]");
        read_float3(g, "clip.vision.image_mean", mean);
        read_float3(g, "clip.vision.image_std", stdv);
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(stdv[c]) || stdv[c] <= 0.0f) bad_file("clip.vision.image_std must be finite and positive");
            if (!std::isfinite((0.0f - mean[c]) / stdv[c]) || !std::isfinite((1.0f - mean[c]) / stdv[c]))
                bad_file("clip.vision normalization overflows float");
        }
        if (const auto it = g.meta_i.find("clip.use_gelu"); it != g.meta_i.end() && it->second != 1)
            bad_file("clip.use_gelu must be true");
        if (const auto it = g.meta_i.find("clip.use_silu"); it != g.meta_i.end() && it->second != 0)
            bad_file("clip.use_silu is unsupported");
        if (g.find("v.pre_ln.weight")) bad_file("unsupported tensor v.pre_ln.weight");
        for (int l = 0; l < NL; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            for (const char* suffix : {"ls1.weight", "ls2.weight", "ffn_gate.weight"})
                if (g.find(p + suffix)) bad_file("unsupported tensor " + p + suffix);
        }
        // projection_dim is 0 in the released file, so the last matrix decides.
        const TensorInfo& down = g.require("mm.down.weight");
        if (down.n_dims != 2 || down.ne[1] < 16 || down.ne[1] > 65536 || down.ne[1] % 16)
            bad_file("mm.down.weight has an unexpected shape");
        proj = int(down.ne[1]);
        const auto pd = g.meta_i.find("clip.vision.projection_dim");
        if (pd != g.meta_i.end() && pd->second != 0 && pd->second != proj)
            bad_file("clip.vision.projection_dim does not match mm.down.weight");
    }

    static const TensorInfo& tensor(const GGUFFile& g, const std::string& name, uint32_t type,
                                    std::initializer_list<uint64_t> shape) {
        const TensorInfo& t = g.require(name);
        size_t bytes = type == GGML_F16 ? 2 : 4, i = 0;
        bool ok = t.type == type && t.n_dims == shape.size();
        for (uint64_t ne : shape) {
            ok = ok && t.ne[i++] == ne;
            bytes *= size_t(ne);
        }
        if (!ok || t.nbytes != bytes || !t.host_ptr) bad_file(name + " has an unexpected type or shape");
        return t;
    }

    static const float* load_vector(const GGUFFile& g, detail::Arena& a, const std::string& name, int n) {
        const TensorInfo& t = tensor(g, name, GGML_F32, {uint64_t(n)});
        const size_t off = a.take(t.nbytes);
        a.upload(off, t.host_ptr, t.nbytes, t.file_ptr);
        return a.at<float>(off);
    }
    static Norm load_norm(const GGUFFile& g, detail::Arena& a, const std::string& name, int n) {
        return {load_vector(g, a, name + ".weight", n), load_vector(g, a, name + ".bias", n)};
    }
    static Linear load_linear(const GGUFFile& g, detail::Arena& a, const std::string& name, int cols, int rows) {
        const TensorInfo& t = tensor(g, name + ".weight", GGML_F16, {uint64_t(cols), uint64_t(rows)});
        const size_t off = a.take(t.nbytes);
        a.upload(off, t.host_ptr, t.nbytes, t.file_ptr);
        return {a.at<hf>(off), load_vector(g, a, name + ".bias", rows), rows, cols};
    }
    // Q, K and V stacked into one [3 C][C] matrix: one GEMM writes them side by side, with the same bits as three.
    static Linear load_qkv(const GGUFFile& g, detail::Arena& a, const std::string& prefix) {
        const size_t matrix = size_t(C) * C * sizeof(hf), vector = size_t(C) * sizeof(float);
        const size_t w = a.take(3 * matrix), b = a.take(3 * vector);
        size_t part = 0;
        for (const char* name : {"attn_q", "attn_k", "attn_v"}) {
            const TensorInfo& tw = tensor(g, prefix + name + ".weight", GGML_F16, {uint64_t(C), uint64_t(C)});
            const TensorInfo& tb = tensor(g, prefix + name + ".bias", GGML_F32, {uint64_t(C)});
            a.upload(w + part * matrix, tw.host_ptr, matrix, tw.file_ptr);
            a.upload(b + part * vector, tb.host_ptr, vector, tb.file_ptr);
            ++part;
        }
        return {a.at<hf>(w), a.at<float>(b), 3 * C, C};
    }

    void load(const GGUFFile& g, detail::Arena& a) {
        {
            const TensorInfo& t = tensor(g, "v.patch_embd.weight", GGML_F16,
                                         {uint64_t(PATCH), uint64_t(PATCH), 3, uint64_t(C)});
            const size_t bytes = size_t(C) * KP_PAD * sizeof(uint16_t), off = a.take(bytes);
            if (a.uploading()) {
                std::vector<uint16_t> padded(size_t(C) * KP_PAD, 0);
                for (size_t r = 0; r < size_t(C); ++r)
                    std::memcpy(padded.data() + r * KP_PAD, t.host_ptr + r * KP * sizeof(uint16_t), KP * sizeof(uint16_t));
                a.upload(off, padded.data(), bytes, nullptr);
            }
            patch = {a.at<hf>(off), load_vector(g, a, "v.patch_embd.bias", C), C, KP_PAD};
        }
        {
            constexpr int count = POS_GRID * POS_GRID * C;
            const TensorInfo& t = tensor(g, "v.position_embd.weight", GGML_F16,
                                         {uint64_t(C), uint64_t(POS_GRID) * POS_GRID});
            const size_t off = a.take(size_t(count) * sizeof(float));
            if (a.uploading()) {
                std::vector<float> values(static_cast<size_t>(count));
                dequant_row(t.type, t.host_ptr, values.data(), count);
                a.upload(off, values.data(), values.size() * sizeof(float), nullptr);
            }
            pos_table = a.at<float>(off);
        }
        for (int l = 0; l < NL; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Block& b = blocks[size_t(l)];
            b.ln1 = load_norm(g, a, p + "ln1", C);
            b.qkv = load_qkv(g, a, p);
            b.o = load_linear(g, a, p + "attn_out", C, C);
            b.ln2 = load_norm(g, a, p + "ln2", C);
            // The released file has the two FFN names swapped (ffn_down widens). The input width decides which is
            // which; load_linear then checks both full shapes and bias lengths.
            const bool swapped = g.require(p + "ffn_down.weight").ne[0] == uint64_t(C);
            b.up = load_linear(g, a, p + (swapped ? "ffn_down" : "ffn_up"), C, FF);
            b.down = load_linear(g, a, p + (swapped ? "ffn_up" : "ffn_down"), FF, C);
        }
        merger_ln = load_norm(g, a, "v.vit_merger.ln1", C);
        merger_qkv = load_qkv(g, a, "v.vit_merger.");
        merger_o = load_linear(g, a, "v.vit_merger.attn_out", C, C);
        ds_ln = load_norm(g, a, "v.vit_merger.ds_ln", CAT);
        ds_up = load_linear(g, a, "v.vit_merger.ds_ffn_up", CAT, DS_FF);   // these two names are not swapped
        ds_down = load_linear(g, a, "v.vit_merger.ds_ffn_down", DS_FF, C);
        post_ln = load_norm(g, a, "v.post_ln", C);
        input_norm = load_norm(g, a, "mm.input_norm", CAT);
        mm_up = load_linear(g, a, "mm.up", CAT, CAT);
        mm_down = load_linear(g, a, "mm.down", CAT, proj);
        {
            const auto lut = build_norm_lut(mean, stdv);
            static_assert(sizeof(lut) == 3 * 256 * sizeof(float));
            const size_t off = a.take(sizeof(lut));
            a.upload(off, lut.data(), sizeof(lut), nullptr);
            d_norm_lut = a.at<float>(off);
        }
    }

    // ---- scratch ----

    // Scratch for a batch of `count` chunks of n_chunk patches. When the card cannot hold it, the batch is halved until
    // it fits; only a single chunk that does not fit is an error. Returns the batch size. No queued work uses the scratch.
    int reserve_batch(int n_chunk, int count) {
        for (;; count /= 2) {
            try {
                reserve_scratch(n_chunk * count);
                return count;
            } catch (const std::bad_alloc&) {
                if (count <= 1) throw;
            } catch (const sycl::exception& e) {
                if (count <= 1 || e.code() != sycl::errc::memory_allocation) throw;
            } catch (const std::runtime_error& e) {
                const std::string_view msg(e.what());
                const bool oom = msg.find("VRAM") != std::string_view::npos || msg.find("OOM") != std::string_view::npos;
                if (count <= 1 || !oom) throw;
            }
        }
    }

    // Only called while no queued work uses the scratch. After a failed growth the encoder has no scratch and the next call retries.
    // `patches` counts all chunks of a batch. 6144 patches take 47232 + proj / 4 bytes each: ~280 MiB at proj = 2048.
    void reserve_scratch(int patches) {
        if (patches <= scratch_patches) return;
        if (patches > MAX_BATCH_PATCHES) throw std::logic_error("minicpmo vision: batch too large");
        scratch_patches = 0;
        index_slots = {};
        index_slot = 0;
        d_pix = d_x = d_xn = d_att = d_qkv = d_ff = d_out = nullptr;
        d_pos_idx = d_win_idx = d_inv_idx = d_ds_idx = d_final_idx = nullptr;
        ff_bytes = qkv_cap_bytes = 0;
        const size_t p = size_t(patches);
        size_t used = 0;
        auto take = [&](size_t bytes) {
            const size_t off = used;
            used += (bytes + 255) & ~size_t(255);
            return off;
        };
        const size_t row = p * C * sizeof(float);
        // [P][FF] also holds [P / 4][DS_FF], [P / 16][CAT] and the packed Q/K/V tiles of launch_attention. [P][3 C] also
        // holds the packed tiles of launch_qkv_prepack72 and the normalized [P / 4][CAT] and [P / 16][CAT] rows.
        static_assert(FF * WIN >= DS_FF && FF * MERGE * MERGE >= CAT);
        const size_t hidden = p * FF * sizeof(float);
        const size_t pix = take(p * KP_PAD * sizeof(float)), x = take(row), xn = take(row), att = take(row);
        const size_t qkv = take(3 * row), ff = take(hidden);
        const size_t out = take((p + 15) / 16 * size_t(proj) * sizeof(float));
        const std::array<size_t, 2> idx{take(detail::INDEX_SLOT_BYTES), take(detail::INDEX_SLOT_BYTES)};
        uint8_t* base = scratch.reserve(device, used);
        auto f32 = [&](size_t off) { return reinterpret_cast<float*>(base + off); };
        d_pix = f32(pix); d_x = f32(x); d_xn = f32(xn); d_att = f32(att); d_qkv = f32(qkv); d_ff = f32(ff);
        d_out = f32(out);
        for (size_t i = 0; i < idx.size(); ++i) index_slots[i].data = reinterpret_cast<int32_t*>(base + idx[i]);
        ff_bytes = hidden;
        qkv_cap_bytes = 3 * row;
        scratch_patches = patches;
    }

    // Points d_*_idx at the indices of a gw x gh patch grid; one upload when neither slot holds them.
    void prepare_indices(int gw, int gh) {
        const size_t n = size_t(gw) * size_t(gh);
        size_t at = index_slot;
        if (index_slots[at].gw != gw || index_slots[at].gh != gh) at ^= 1;
        IndexSlot& slot = index_slots[at];
        if (slot.gw != gw || slot.gh != gh) {
            slot.gw = slot.gh = 0;   // stays empty when the upload fails
            std::vector<int32_t> packed;
            packed.reserve(detail::index_count(n));
            auto put = [&](const std::vector<int32_t>& v) { packed.insert(packed.end(), v.begin(), v.end()); };
            put(build_pos_indices(gw, gh, POS_GRID));
            const MergerIndices m = build_window_and_ds_indices(gw, gh);
            put(m.window_idx);
            put(m.inv_window_idx);
            for (const auto& v : m.vit_ds_idx) put(v);
            for (const auto& v : m.final_ds_idx) put(v);
            if (packed.size() != detail::index_count(n) || packed.size() * sizeof(int32_t) > detail::INDEX_SLOT_BYTES)
                throw std::logic_error("minicpmo vision: bad index layout");
            q.memcpy(slot.data, packed.data(), packed.size() * sizeof(int32_t));
            q.wait_and_throw();
            slot.gw = gw;
            slot.gh = gh;
        }
        index_slot = at;
        d_pos_idx = slot.data;
        d_win_idx = d_pos_idx + n;
        d_inv_idx = d_win_idx + n;
        d_ds_idx = d_inv_idx + n;
        d_final_idx = d_ds_idx + n;
    }

    // ---- picture to patches ----

    // Runs work. With timers it ends with a wait, so the stage's time includes the device work.
    template <class Work>
    void stage(StageTimers* timers, double StageTimers::*ms, Work&& work) {
        if (!timers) { work(); return; }
        const auto t0 = std::chrono::steady_clock::now();
        work();
        q.wait_and_throw();
        timers->*ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Chunk 0 is the overview, chunk i > 0 is slice i - 1.
    static SliceBox chunk_box(const SlicePlan& plan, size_t i) {
        return i == 0 ? SliceBox{0, 0, plan.overview_w, plan.overview_h} : plan.slices[i - 1];
    }

    // Equally sized chunks share a pass. run(members, nx, ny) gets their positions in `chunks`, with scratch reserved
    // for all of them, and must leave no queued work on the scratch.
    template <class Chunk, class Run>
    void for_each_batch(const std::vector<Chunk>& chunks, Run&& run) {
        std::vector<bool> done(chunks.size(), false);
        for (size_t first = 0; first < chunks.size(); ++first) {
            if (done[first]) continue;
            std::vector<size_t> members = detail::next_batch(chunks, done, first);
            const int nx = chunks[first].nx, ny = chunks[first].ny;
            members.resize(size_t(reserve_batch(detail::checked_patches(nx, ny), int(members.size()))));
            run(std::as_const(members), nx, ny);
            for (size_t i : members) done[i] = true;
        }
    }

    // One picture on the card. The overview's and the slices' horizontal passes take turns in horiz_tmp_dev.
    struct RgbPass {
        const SlicePlan& plan;
        int w, h;
        const uint8_t* raw;
        uint8_t* horiz;
        bool refined_h_ready = false;   // horiz holds the slices' pass
    };

    // Uploads the picture and prepares both filter tables. rgb must stay valid until the queue has been waited on.
    RgbPass begin_rgb(const uint8_t* rgb, int w, int h, const SlicePlan& plan, StageTimers* timers) {
        const size_t bytes = size_t(w) * size_t(h) * 3;   // at most 12 GiB: plan_slices bounds both sides
        uint8_t* raw = raw_rgb_dev.reserve(device, bytes);
        stage(timers, &StageTimers::d2h_h2d_handoff_ms, [&] { q.memcpy(raw, rgb, bytes); });
        uint8_t* horiz = nullptr;
        stage(timers, &StageTimers::pil_bicubic_resize_slice_norm_ms, [&] {
            size_t horiz_bytes = 0;
            auto prepare = [&](::b70::vit_preproc::TapCache& taps, int rw, int rh) {
                taps.prepare(device, q, w, h, rw, rh, ::b70::vit_preproc::Filter::PilBicubic);
                if (w != rw) horiz_bytes = std::max(horiz_bytes, size_t(rw) * size_t(taps.src_row_count()) * 3);
            };
            prepare(taps_overview, plan.overview_w, plan.overview_h);
            if (!plan.slices.empty()) prepare(taps_refined, plan.refined_w, plan.refined_h);
            // Sized for both passes now: growing between them would free rows that a queued kernel still reads.
            if (horiz_bytes) horiz = horiz_tmp_dev.reserve(device, horiz_bytes);
        });
        return {plan, w, h, raw, horiz};
    }

    // Queues the patches of chunk members[b] into d_pix + b * [patches][KP_PAD]. The in-order queue lets a batch hold
    // the overview and slices: the overview's patches are written before the slices' pass overwrites horiz.
    void write_patches(RgbPass& pass, const std::vector<size_t>& members, StageTimers* timers) {
        for (size_t b = 0; b < members.size(); ++b) {
            const bool is_slice = members[b] > 0;
            const SliceBox box = chunk_box(pass.plan, members[b]);
            const ::b70::vit_preproc::TapCache& taps = is_slice ? taps_refined : taps_overview;
            const int rw = is_slice ? pass.plan.refined_w : pass.plan.overview_w;
            const int rh = is_slice ? pass.plan.refined_h : pass.plan.overview_h;
            const bool horizontal = pass.w != rw, vertical = pass.h != rh;
            if (horizontal && !(is_slice && pass.refined_h_ready)) {
                stage(timers, &StageTimers::pil_bicubic_resize_slice_norm_ms, [&] {
                    ::b70::vit_preproc::resize_h(q, pass.raw, pass.horiz, pass.w, pass.h, rw, taps.horizontal(),
                                                 taps.first_src_row(), taps.src_row_count());
                });
                pass.refined_h_ready = is_slice;
            }
            ::b70::vit_preproc::PatchSpec spec{PATCH, 1, KP_PAD, 0};
            spec.crop_x = box.x;
            spec.crop_y = box.y;
            spec.out_w = box.w;
            spec.out_h = box.h;
            spec.src_row_origin = horizontal ? taps.first_src_row() : 0;
            spec.norm_lut = d_norm_lut;
            spec.zero_pad_tail = true;
            float* dst = d_pix + b * size_t(detail::checked_patches(box.w, box.h)) * KP_PAD;
            stage(timers, &StageTimers::patchify_hwc_ms, [&] {
                ::b70::vit_preproc::patchify_crop(q, horizontal ? pass.horiz : pass.raw, dst, rw,
                                                  horizontal ? taps.src_row_count() : pass.h, spec, taps.vertical(),
                                                  vertical);
            });
        }
    }

    // ---- patches to embeddings ----

    // Normalized chunks of one size, each [ny][nx][3] -> (*out[b]) [(nx / 56) * (ny / 56)][proj_dim].
    void encode_batch(const std::vector<const float*>& chunks, int nx, int ny, bool fast,
                      const std::vector<std::vector<float>*>& out, StageTimers* timers) {
        const size_t in_floats = size_t(detail::checked_patches(nx, ny)) * KP_PAD;
        std::vector<float> pixels;
        stage(timers, &StageTimers::patchify_hwc_ms, [&] {
            pixels.assign(chunks.size() * in_floats, 0.0f);
            for (size_t b = 0; b < chunks.size(); ++b)
                detail::patchify_hwc_into(chunks[b], nx, ny, KP_PAD, pixels.data() + b * in_floats);
        });
        encode_pixels(nx, ny, fast, out, timers, [&] {
            stage(timers, &StageTimers::d2h_h2d_handoff_ms, [&] {
                q.memcpy(d_pix, pixels.data(), pixels.size() * sizeof(float));
                q.wait_and_throw();
            });
        });
    }

    // fill() writes or queues the patches of out.size() chunks of nx x ny pixels into d_pix. Ends with the queue idle.
    template <class Fill>
    void encode_pixels(int nx, int ny, bool fast, const std::vector<std::vector<float>*>& out, StageTimers* timers,
                       Fill&& fill) {
        const int n_chunk = detail::checked_patches(nx, ny), batch = int(out.size());
        const size_t out_floats = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
        for (std::vector<float>* rows : out) rows->resize(out_floats);
        const detail::DrainOnThrow drain(q);   // the caller's host buffers outlive it
        reserve_scratch(batch * n_chunk);
        stage(timers, &StageTimers::index_upload_ms, [&] { prepare_indices(nx / PATCH, ny / PATCH); });
        fill();
        stage(timers, &StageTimers::vit_gpu_ms, [&] { forward_batch(n_chunk, batch, fast); });
        stage(timers, &StageTimers::d2h_h2d_handoff_ms, [&] {
            for (size_t b = 0; b < out.size(); ++b)
                q.memcpy(out[b]->data(), d_out + b * out_floats, out_floats * sizeof(float));
            q.wait_and_throw();
        });
    }

    // ---- graph ----

    void norm(const float* x, const Norm& w, float* y, int n, int cols) {
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(detail::NORM_WG / detail::SG), hd);
            hd.parallel_for(sycl::nd_range<1>(size_t(n) * detail::NORM_WG, detail::NORM_WG),
                            detail::LayerNormKernel{{}, x, w.w, w.b, y, cols, slm});
        });
    }
    // The same in FP16, for the single-pass GEMMs.
    void norm_f16(const float* x, const Norm& w, hf* y, int n, int cols) {
        const uintptr_t xa = reinterpret_cast<uintptr_t>(x), ya = reinterpret_cast<uintptr_t>(y);
        const size_t x_bytes = size_t(n) * size_t(cols) * sizeof(float);
        const size_t y_bytes = size_t(n) * size_t(cols) * sizeof(hf);
        if (xa < ya + y_bytes && ya < xa + x_bytes)
            throw std::logic_error("minicpmo vision: FP16 LayerNorm cannot overlap input and output");
        const uintptr_t align = xa | ya | reinterpret_cast<uintptr_t>(w.w) | reinterpret_cast<uintptr_t>(w.b);
        if (cols == C && n > 0 && (align & 15u) == 0) {
            const size_t g = (size_t(n) + 7u) / 8u * 8u;
            q.parallel_for(sycl::nd_range<1>(g, 8), detail::LayerNormF16EsimdKernel{{}, x, w.w, w.b, y, n});
            return;
        }
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(detail::NORM_WG / detail::SG), hd);
            hd.parallel_for(sycl::nd_range<1>(size_t(n) * detail::NORM_WG, detail::NORM_WG),
                            detail::LayerNormF16Kernel{{}, x, w.w, w.b, y, cols, slm});
        });
    }
    // y = W x + b, or y += W x + b. FP32 in and out: single-pass raw XMX when fast; Lossless stays on the untouched
    // legacy two-pass matmul for bit-exact parity.
    void linear(const Linear& w, const float* x, float* y, int n, bool fast, bool add = false) {
        if (fast) ::b70::vit_xe2::matmul_raw_f32_in(q, w.w, x, y, w.b, w.rows, w.cols, n, add, Activation::none);
        else ::b70::vit_xe2::matmul<hf>(q, w.w, x, y, w.b, nullptr, w.rows, w.cols, n, add, Activation::none, false);
    }
    // LayerNorm -> up -> GELU -> down: y = or y +=. normed is a [n][up.cols] temporary other than x; d_ff holds the hidden
    // rows. fast keeps both in FP16 with fused GELU (tanh or erf); Lossless stays on the untouched legacy two-pass matmul
    // and exact Gelu kernel for bit-exact parity.
    void mlp(const Norm& ln, const Linear& up, const Linear& down, const float* x, float* normed, float* y, int n,
             bool fast, bool add, Activation act) {
        if (fast) {
            hf *xn = reinterpret_cast<hf*>(normed), *hidden = reinterpret_cast<hf*>(d_ff);
            norm_f16(x, ln, xn, n, up.cols);
            detail::matmul_raw_f16_in_minicpmo(q, up.w, xn, hidden, up.b, up.rows, up.cols, n, false, act);
            detail::matmul_raw_f16_in_minicpmo(q, down.w, hidden, y, down.b, down.rows, down.cols, n, add,
                                               Activation::none);
        } else {
            norm(x, ln, normed, n, up.cols);
            ::b70::vit_xe2::matmul<hf>(q, up.w, normed, d_ff, up.b, nullptr, up.rows, up.cols, n, false, act, false);
            linear(down, d_ff, y, n, false, add);
        }
    }
    // [batch][rows][C]
    static sycl::nd_range<3> row_range(int batch, int rows) {
        return {{size_t(batch), size_t(rows), size_t(C)}, {1, 1, size_t(detail::GATHER_WG)}};
    }
    template <bool Add>
    void gather(const float* x, const int32_t* idx, float* y, int batch, int rows, int x_rows) {
        q.parallel_for(row_range(batch, rows), detail::GatherRowsKernel<Add>{{}, x, idx, y, rows, x_rows});
    }

    // One pre-LN transformer block, in place on x: `batch` chunks of n_chunk rows. att is a [batch * n_chunk][C] temporary.
    void block(const Block& b, float* x, float* att, int n_chunk, int batch, bool fast) {
        const int n = batch * n_chunk;
        hf* xn16 = reinterpret_cast<hf*>(d_xn);
        if (fast) norm_f16(x, b.ln1, xn16, n, C);
        else norm(x, b.ln1, d_xn, n, C);

        // Balanced writes Q/K/V straight into packed FP16 attention tiles ([Q | K | V] per chunk) and runs batched FP16
        // attention into b.o. Lossless keeps untouched legacy matmul(..., fast=false) -> FP32 d_qkv + launch_attention<HD>
        // for bit-exact parity (and avoids the 0.528 ms/block slowdown of two-pass prepacked Q/K/V vs raw_2p + legacy att).
        const size_t q_blocks = size_t(1 + (n_chunk - 1) / 8), k_blocks = size_t(1 + (n_chunk - 1) / 16);
        constexpr size_t tiles = (HD + 15) / 16;
        const size_t chunk_q = NH * q_blocks * tiles * 128, chunk_kv = NH * k_blocks * tiles * 256;
        const size_t chunk_stride = chunk_q + 2 * chunk_kv;
        if (fast && size_t(batch) * chunk_stride * sizeof(hf) <= qkv_cap_bytes) {
            hf* pq = reinterpret_cast<hf*>(d_qkv);
            hf *pk = pq + chunk_q, *pv = pk + chunk_kv;
            hf* att16 = reinterpret_cast<hf*>(att);   // att holds FP16 rows here
            detail::launch_qkv_prepack72(q, b.qkv.w, xn16, pq, pk, pv, b.qkv.b, chunk_stride, n_chunk, batch);
            ::b70::vit_xe2::launch_attention_prepacked_batched<HD>(q, pq, pk, pv, att16, chunk_stride, n_chunk, batch,
                                                                   NH, attention_scale());
            detail::matmul_raw_f16_in_minicpmo(q, b.o.w, att16, x, b.o.b, b.o.rows, b.o.cols, n, /*add_to_y=*/true,
                                               Activation::none);
        } else {
            if (fast)
                ::b70::vit_xe2::matmul_raw_f16_in(q, b.qkv.w, xn16, d_qkv, b.qkv.b, b.qkv.rows, b.qkv.cols, n, false,
                                                  Activation::none);
            else
                linear(b.qkv, d_xn, d_qkv, n, false);
            // The in-order queue lets the chunks take turns with the packed tiles in d_ff.
            const size_t chunk_out = size_t(n_chunk) * C;
            for (int c = 0; c < batch; ++c) {
                const float* qkv = d_qkv + size_t(c) * chunk_out * 3;
                ::b70::vit_xe2::launch_attention<HD>(q, qkv, qkv + C, qkv + 2 * C, att + size_t(c) * chunk_out, n_chunk,
                                                     NH, 3 * C, attention_scale(), d_ff, ff_bytes);
            }
            linear(b.o, att, x, n, fast, true);
        }
        mlp(b.ln2, b.up, b.down, x, d_xn, x, n, fast, true, Activation::gelu_tanh);
    }
    static float attention_scale() { return 1.0f / std::sqrt(float(HD)); }

    void forward(int n, bool fast) { forward_batch(n, 1, fast); }

    // d_pix [batch * n_chunk][KP_PAD] -> d_out [batch * n_chunk / 16][proj], chunk after chunk.
    void forward_batch(int n_chunk, int batch, bool fast) {
        if (batch < 1 || n_chunk < 1 || n_chunk % (WIN * WIN) || int64_t(batch) * n_chunk > scratch_patches)
            throw std::logic_error("minicpmo vision: bad batch");
        const int n_ds_c = n_chunk / WIN, n_out_c = n_ds_c / WIN;
        const int n = batch * n_chunk, n_ds = batch * n_ds_c, n_out = batch * n_out_c;
        float *x = d_x, *tmp = d_att;
        gather<false>(pos_table, d_pos_idx, x, batch, n_chunk, 0);
        linear(patch, d_pix, x, n, fast, true);   // (conv + bias) + position
        for (int l = 0; l <= MERGER_LAYER; ++l) block(blocks[size_t(l)], x, tmp, n_chunk, batch, fast);

        // Window attention: tokens in window order between the two gathers. Each window lies inside one chunk.
        norm(x, merger_ln, d_xn, n, C);
        gather<false>(d_xn, d_win_idx, tmp, batch, n_chunk, n_chunk);
        linear(merger_qkv, tmp, d_qkv, n, fast);
        q.parallel_for(sycl::nd_range<2>({size_t(n_ds), size_t(NH)}, {1, size_t(NH)}),
                       detail::WindowAttentionKernel{{}, d_qkv, d_xn, attention_scale()});
        linear(merger_o, d_xn, tmp, n, fast);
        gather<true>(tmp, d_inv_idx, x, batch, n_chunk, n_chunk);

        // 2 x 2 merge. The mean goes to tmp, which becomes the token buffer; [n_ds][CAT] fills d_xn exactly.
        q.parallel_for(row_range(batch, n_ds_c), detail::Concat4Kernel<true>{{}, x, d_ds_idx, d_xn, tmp, n_ds_c});
        mlp(ds_ln, ds_up, ds_down, d_xn, d_qkv, tmp, n_ds, fast, true, Activation::gelu_tanh);
        std::swap(x, tmp);

        for (int l = MERGER_LAYER + 1; l < NL; ++l) block(blocks[size_t(l)], x, tmp, n_ds_c, batch, fast);
        norm(x, post_ln, x, n_ds, C);

        // Second 2 x 2 merge and projection. This GELU is the erf form.
        q.parallel_for(row_range(batch, n_out_c), detail::Concat4Kernel<false>{{}, x, d_final_idx, d_xn, nullptr, n_out_c});
        mlp(input_norm, mm_up, mm_down, d_xn, d_qkv, d_out, n_out, fast, false, Activation::gelu_erf);
    }
};

}  // namespace b70::minicpmo_vision

#endif  // B70_MINICPMO_CPU_ONLY
