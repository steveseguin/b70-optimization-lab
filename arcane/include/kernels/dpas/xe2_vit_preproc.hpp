#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace b70::vit_preproc {

// Grow only between completed encodes. Account through the same DeviceContext
// as activations, but let the encoder release this allocation when it grows.
class DeviceBytes {
    const sycl::context* ctx = nullptr;
    size_t* charged = nullptr;
    uint8_t* data = nullptr;
    size_t capacity = 0;

    void release() {
        if (data) {
            sycl::free(data, *ctx);
            *charged -= capacity;
            data = nullptr;
            capacity = 0;
        }
    }
public:
    DeviceBytes() = default;
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    ~DeviceBytes() { release(); }
    size_t capacity_bytes() const { return capacity; }
    template<class DeviceContext>
    uint8_t* reserve(DeviceContext& owner, size_t bytes) {
        if (bytes > capacity) {
            release();
            data = owner.template alloc_dev<uint8_t>(bytes);
            owner.allocs.pop_back(); // transfer ownership, retaining the reserve charge
            ctx = &owner.ctx;
            charged = &owner.total_vram_bytes;
            capacity = bytes;
        }
        return data;
    }
};

// PilBicubic is Pillow's BICUBIC with Pillow's own evaluation order and rounding, so its integers equal those of
// minicpmo_vision's ResizeAxis. Bicubic groups the same polynomial differently and rounds with std::round.
enum class Filter { Bicubic, Bilinear, PilBicubic };
struct TapRow { int32_t first, count, w_off; };
struct TapAxis { const TapRow* rows; const int32_t* weights; };

// Both axes share one coefficient array. An identity pass has no rows and
// needs neither a kernel nor a device upload.
struct TapTable {
    std::vector<TapRow> rows;
    std::vector<int32_t> weights;
    size_t n_horizontal = 0;

    TapTable() = default;
    TapTable(int w, int h, int rw, int rh, Filter filter) {
        if (w != rw) append(w, rw, filter);
        n_horizontal = rows.size();
        if (h != rh) append(h, rh, filter);
        src_rows = h;
        if (rows.size() > n_horizontal) {
            int lo = h, hi = 0;
            for (size_t i = n_horizontal; i < rows.size(); ++i) {
                lo = std::min(lo, int(rows[i].first));
                hi = std::max(hi, int(rows[i].first + rows[i].count));
            }
            src_first = lo;
            src_rows = hi - lo;
        }
    }
    // The source rows [first_src_row(), first_src_row() + src_row_count()) that the vertical pass reads; all rows
    // when there is no vertical pass. A horizontal pass needs to produce only these.
    int first_src_row() const { return src_first; }
    int src_row_count() const { return src_rows; }
    TapAxis horizontal() const { return {rows.data(), weights.data()}; }
    TapAxis vertical() const { return {rows.empty() ? nullptr : rows.data() + n_horizontal, weights.data()}; }

private:
    int src_first = 0, src_rows = 0;

    static double pil_cubic(double x) {
        constexpr double a = -0.5;
        x = std::abs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    }
    // Keep every floating-point expression as it is: the evaluation order decides the last bit.
    void append_pil_bicubic(int input, int output) {
        const double scale = double(input) / output;
        const double filter_scale = std::max(scale, 1.0), support = 2.0 * filter_scale;
        const double inv_scale = 1.0 / filter_scale;
        std::vector<double> raw;
        for (int i = 0; i < output; ++i) {
            const double center = (i + 0.5) * scale;
            const int first = std::max(int(center - support + 0.5), 0);
            const int count = std::min(int(center + support + 0.5), input) - first;
            rows.push_back({first, count, int32_t(weights.size())});
            raw.clear();
            double total = 0.0;
            for (int j = 0; j < count; ++j) {
                raw.push_back(pil_cubic((j + first - center + 0.5) * inv_scale));
                total += raw.back();
            }
            for (double r : raw) {
                const double v = total != 0.0 ? r / total : r;
                weights.push_back(v < 0 ? int32_t(-0.5 + v * (1 << 22)) : int32_t(0.5 + v * (1 << 22)));
            }
        }
    }
    void append(int input, int output, Filter filter) {
        if (filter == Filter::PilBicubic) return append_pil_bicubic(input, output);
        constexpr int unit = 1 << 22;
        const double scale = double(input) / output;
        const double radius = std::max(1.0, scale), inv = 1.0 / radius;
        const double support = filter == Filter::Bicubic ? 2.0 * radius : radius;
        std::vector<double> raw;
        for (int i = 0; i < output; ++i) {
            const double center = (i + 0.5) * scale;
            const int first = std::max(0, int(center - support + 0.5));
            const int end = std::min(input, int(center + support + 0.5));
            rows.push_back({first, end - first, int32_t(weights.size())});
            raw.clear();
            double total = 0.0;
            for (int j = first; j < end; ++j) {
                double v = 0.0;
                if (filter == Filter::Bicubic) {
                    const double x = std::abs((j + 0.5 - center) * inv);
                    if (x < 1.0) v = ((1.5 * x - 2.5) * x) * x + 1.0;
                    else if (x < 2.0) v = -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0);
                } else {
                    const double x = std::abs((j - center + 0.5) * inv);
                    if (x < 1.0) v = 1.0 - x;
                }
                raw.push_back(v);
                total += v;
            }
            for (double v : raw) {
                const double scaled = (v / total) * unit;
                weights.push_back(filter == Filter::Bicubic ? int32_t(std::round(scaled)) : int32_t(scaled + 0.5));
            }
        }
    }
};

class TapCache {
    DeviceBytes device;
    // Upload source. prepare() waits for its own upload, so a later miss never
    // overwrites it in flight. Every pair in a video has the same geometry.
    TapTable host;
    std::array<int, 4> shape{};
    Filter kind = Filter::Bicubic;
    TapAxis x{}, y{};
public:
    void invalidate() { shape = {}; }
    size_t capacity_bytes() const { return device.capacity_bytes(); }
    TapAxis horizontal() const { return x; }
    TapAxis vertical() const { return y; }
    // Of the prepared geometry; see TapTable.
    int first_src_row() const { return host.first_src_row(); }
    int src_row_count() const { return host.src_row_count(); }

    // A hit queues nothing. A miss uploads and waits; no queued kernel may still use the previous tables. If it
    // throws, the cache stays invalid and the caller's DrainOnThrow finishes the queue.
    template<class DeviceContext>
    void prepare(DeviceContext& dc, sycl::queue& q, int w, int h, int rw, int rh, Filter filter) {
        const std::array<int, 4> next{w, h, rw, rh};
        if (next == shape && filter == kind) return;
        shape = {};
        host = TapTable(w, h, rw, rh, filter);
        x = y = {};
        if (!host.rows.empty()) {
            const size_t rb = host.rows.size() * sizeof(TapRow), wb = host.weights.size() * sizeof(int32_t);
            auto* base = device.reserve(dc, std::max<size_t>(256u << 10, rb + wb));
            auto* rows = reinterpret_cast<TapRow*>(base);
            auto* weights = reinterpret_cast<int32_t*>(base + rb);
            q.memcpy(rows, host.rows.data(), rb);
            q.memcpy(weights, host.weights.data(), wb);
            q.wait_and_throw();
            x = {rows, weights};
            y = {rows + host.n_horizontal, weights};
        }
        shape = next;
        kind = filter;
    }
};

// Queued RGB and table transfers borrow pageable memory. Finish those reads
// before unwinding and retry the coefficient upload after an asynchronous error.
// With two caches, declare one guard per cache.
class DrainOnThrow {
    sycl::queue& q;
    TapCache& taps;
    int pending = std::uncaught_exceptions();
public:
    DrainOnThrow(sycl::queue& queue, TapCache& cache) : q(queue), taps(cache) {}
    DrainOnThrow(const DrainOnThrow&) = delete;
    ~DrainOnThrow() {
        if (std::uncaught_exceptions() > pending) {
            taps.invalidate();
            try { q.wait(); } catch (...) {}
        }
    }
};

// One work-item per output pixel. Neighboring lanes load packed RGB and
// write adjacent columns in each of the three patch-channel planes.
struct PatchSpec {
    int ps, merge, row_stride, frame_offset;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    // Only patchify_crop() reads the fields below. "Resized" is the picture after both passes.
    int crop_x = 0, crop_y = 0;        // the chunk's origin in the resized picture
    int out_w = 0, out_h = 0;          // the chunk's size (0: the resized picture's)
    int src_row_origin = 0;            // the row that src starts with (a trimmed horizontal pass)
    const float* norm_lut = nullptr;   // device [3][256]: normalized value of every byte, replaces mean and stdv
    bool zero_pad_tail = false;        // write +0.0f to columns [3 * ps * ps, row_stride) of every patch
};
struct RGB { uint8_t v[3]; };

// base points at input position `origin`; every tap must be at or after it.
inline RGB filtered(const uint8_t* base, size_t stride, TapRow row, const int32_t* weights, int origin = 0) {
    int32_t a = 1 << 21, b = 1 << 21, c = 1 << 21;
    for (int k = 0; k < row.count; ++k) {
        const uint8_t* p = base + size_t(row.first - origin + k) * stride;
        const int32_t wt = weights[row.w_off + k];
        a += p[0] * wt;
        b += p[1] * wt;
        c += p[2] * wt;
    }
    return {{uint8_t(sycl::clamp(a >> 22, 0, 255)), uint8_t(sycl::clamp(b >> 22, 0, 255)),
             uint8_t(sycl::clamp(c >> 22, 0, 255))}};
}

inline void horizontal_pixel(const uint8_t* src, uint8_t* tmp, int w, int rw, TapAxis taps, int x, int y) {
    const RGB p = filtered(src + size_t(y) * w * 3, 3, taps.rows[x], taps.weights);
    uint8_t* out = tmp + (size_t(y) * rw + x) * 3;
    for (int c = 0; c < 3; ++c) out[c] = p.v[c];
}

template<bool Ink, bool Vertical>
inline void patch_pixel(const uint8_t* src, float* dst, int w, int h, int rw, PatchSpec spec,
                        TapAxis taps, int x, int y) {
    RGB p{};
    const bool valid = !Ink || (x < w && y < h);
    if constexpr (Vertical) {
        p = filtered(src + size_t(x) * 3, size_t(w) * 3, taps.rows[y], taps.weights);
    } else if (valid) {
        const uint8_t* in = src + (size_t(y) * w + x) * 3;
        p = {{in[0], in[1], in[2]}};
    }
    const int py = y / spec.ps, px = x / spec.ps;
    const int gw = rw / spec.ps;
    const int patch = ((py / spec.merge * (gw / spec.merge) + px / spec.merge) * spec.merge
                       + py % spec.merge) * spec.merge + px % spec.merge;
    float* out = dst + size_t(patch) * spec.row_stride + spec.frame_offset + (y % spec.ps) * spec.ps + x % spec.ps;
    for (int c = 0; c < 3; ++c) {
        float value;
        if constexpr (Ink)
            value = float(sycl::half(((valid ? float(p.v[c]) : -1.0f) - 127.5f) / 127.5f));
        else
            value = (float(p.v[c]) / 255.0f - spec.mean[c]) / spec.stdv[c];
        out[c * spec.ps * spec.ps] = value;
    }
}

// One pixel of a chunk cut from the resized picture. src is src_w pixels wide and starts at row spec.src_row_origin.
template<bool Vertical>
inline void crop_pixel(const uint8_t* src, float* dst, int src_w, int out_w, const PatchSpec& spec, TapAxis taps,
                       int x, int y) {
    const int sx = spec.crop_x + x, sy = spec.crop_y + y;
    RGB p{};
    if constexpr (Vertical) {
        p = filtered(src + size_t(sx) * 3, size_t(src_w) * 3, taps.rows[sy], taps.weights, spec.src_row_origin);
    } else {
        const uint8_t* in = src + (size_t(sy - spec.src_row_origin) * src_w + sx) * 3;
        p = {{in[0], in[1], in[2]}};
    }
    const int py = y / spec.ps, px = x / spec.ps, gw = out_w / spec.ps, plane = spec.ps * spec.ps;
    const int patch = ((py / spec.merge * (gw / spec.merge) + px / spec.merge) * spec.merge
                       + py % spec.merge) * spec.merge + px % spec.merge;
    const int at = (y % spec.ps) * spec.ps + x % spec.ps;
    float* row = dst + size_t(patch) * spec.row_stride;
    for (int c = 0; c < 3; ++c)
        row[spec.frame_offset + c * plane + at] = spec.norm_lut
            ? spec.norm_lut[c * 256 + p.v[c]]
            : (float(p.v[c]) / 255.0f - spec.mean[c]) / spec.stdv[c];
    if (spec.zero_pad_tail)
        for (int k = 3 * plane + at; k < spec.row_stride; k += plane) row[k] = 0.0f;
}

// icpx diagnoses [[sycl::reqd_sub_group_size(16)]] on kernels with a GRF
// property. Specify its identical compile-time property in the same list.
struct KernelProperties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
inline sycl::nd_range<2> pixel_range(int w, int h) {
    return {{size_t(h), (size_t(w) + 63) / 64 * 64}, {1, 64}};
}
struct ResizeHKernel : KernelProperties {
    const uint8_t* src;
    uint8_t* tmp;
    int w, rw;
    TapAxis taps;
    void operator()(sycl::nd_item<2> it) const {
        const int x = int(it.get_global_id(1));
        if (x < rw) horizontal_pixel(src, tmp, w, rw, taps, x, int(it.get_global_id(0)));
    }
};
template<bool Ink>
struct DirectPatchifyKernel : KernelProperties {
    const uint8_t* src;
    float* dst;
    int w, h, rw;
    PatchSpec spec;
    void operator()(sycl::nd_item<2> it) const {
        const int x = int(it.get_global_id(1));
        if (x < rw) patch_pixel<Ink, false>(src, dst, w, h, rw, spec, {}, x, int(it.get_global_id(0)));
    }
};
struct ResizeVAndPatchifyKernel : KernelProperties {
    const uint8_t* src;
    float* dst;
    int w, h;
    PatchSpec spec;
    TapAxis taps;
    void operator()(sycl::nd_item<2> it) const {
        const int x = int(it.get_global_id(1));
        if (x < w) patch_pixel<false, true>(src, dst, w, h, w, spec, taps, x, int(it.get_global_id(0)));
    }
};
template<bool Vertical>
struct CropPatchifyKernel : KernelProperties {
    const uint8_t* src;
    float* dst;
    int src_w, out_w;
    PatchSpec spec;
    TapAxis taps;
    void operator()(sycl::nd_item<2> it) const {
        const int x = int(it.get_global_id(1));
        if (x < out_w) crop_pixel<Vertical>(src, dst, src_w, out_w, spec, taps, x, int(it.get_global_id(0)));
    }
};

// The horizontal pass alone: src [h][w][3] rows [first_row, first_row + row_count) -> tmp [row_count][rw][3].
// row_count < 0 means every row from first_row on.
inline void resize_h(sycl::queue& q, const uint8_t* src, uint8_t* tmp, int w, int h, int rw, TapAxis taps_h,
                     int first_row = 0, int row_count = -1) {
    if (row_count < 0) row_count = h - first_row;
    if (!src || !tmp || !taps_h.rows || w < 1 || rw < 1 || first_row < 0 || row_count < 1 || row_count > h - first_row)
        throw std::invalid_argument("vit preproc: bad horizontal pass");
    q.parallel_for(pixel_range(rw, row_count),
                   ResizeHKernel{{}, src + size_t(first_row) * size_t(w) * 3, tmp, w, rw, taps_h});
}

// Cuts the chunk (crop_x, crop_y, out_w, out_h) of the resized picture into patches. src [src_h][src_w][3] already
// has the resized width and starts at row spec.src_row_origin. vertical: its rows are source rows and taps_v resizes
// them, so out_h must be given. Otherwise its rows are resized rows and taps_v is unused.
inline void patchify_crop(sycl::queue& q, const uint8_t* src, float* dst, int src_w, int src_h, PatchSpec spec,
                          TapAxis taps_v, bool vertical) {
    const int out_w = spec.out_w ? spec.out_w : src_w, out_h = spec.out_h || vertical ? spec.out_h : src_h;
    const int unit = spec.ps * spec.merge;
    if (!src || !dst || (vertical && !taps_v.rows) || spec.ps < 1 || spec.merge < 1 || out_w < 1 || out_h < 1 ||
        out_w % unit || out_h % unit || spec.crop_x < 0 || spec.crop_y < 0 || spec.src_row_origin < 0 ||
        out_w > src_w - spec.crop_x || spec.frame_offset < 0 ||
        spec.row_stride < spec.frame_offset + 3 * spec.ps * spec.ps || (spec.zero_pad_tail && spec.frame_offset))
        throw std::invalid_argument("vit preproc: bad chunk");
    if (!vertical && (spec.crop_y < spec.src_row_origin || out_h > src_h - (spec.crop_y - spec.src_row_origin)))
        throw std::invalid_argument("vit preproc: chunk outside the picture");
    if (vertical)
        q.parallel_for(pixel_range(out_w, out_h), CropPatchifyKernel<true>{{}, src, dst, src_w, out_w, spec, taps_v});
    else
        q.parallel_for(pixel_range(out_w, out_h), CropPatchifyKernel<false>{{}, src, dst, src_w, out_w, spec, {}});
}

inline void patchify(sycl::queue& q, const uint8_t* src, uint8_t* tmp, float* dst, int w, int h,
                     int rw, int rh, PatchSpec spec, const TapCache& taps) {
    if (w != rw) {
        q.parallel_for(pixel_range(rw, h), ResizeHKernel{{}, src, tmp, w, rw, taps.horizontal()});
        src = tmp;
    }
    if (h != rh)
        q.parallel_for(pixel_range(rw, rh), ResizeVAndPatchifyKernel{{}, src, dst, rw, h, spec, taps.vertical()});
    else
        q.parallel_for(pixel_range(rw, rh), DirectPatchifyKernel<false>{{}, src, dst, rw, h, rw, spec});
}

inline void ink_patchify(sycl::queue& q, const uint8_t* src, float* dst, int w, int h, int rw, int rh, int ps) {
    const PatchSpec spec{ps, 1, 3 * ps * ps, 0};
    q.parallel_for(pixel_range(rw, rh), DirectPatchifyKernel<true>{{}, src, dst, w, h, rw, spec});
}

} // namespace b70::vit_preproc
