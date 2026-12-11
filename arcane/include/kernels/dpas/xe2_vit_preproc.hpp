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
#include <vector>

namespace b70::vit_preproc {

inline bool enabled() {
    const char* value = std::getenv("B70_VIT_GPU_PREPROC");
    return !value || std::strcmp(value, "0") != 0;
}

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

enum class Filter { Bicubic, Bilinear };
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
    }
    TapAxis horizontal() const { return {rows.data(), weights.data()}; }
    TapAxis vertical() const { return {rows.empty() ? nullptr : rows.data() + n_horizontal, weights.data()}; }

private:
    void append(int input, int output, Filter filter) {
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
    // Pageable upload sources stay alive until encode returns or its guard
    // drains the queue. Every pair in a video has the same geometry.
    TapTable host;
    std::array<int, 4> shape{};
    Filter kind = Filter::Bicubic;
    TapAxis x{}, y{};
public:
    void invalidate() { shape = {}; }
    size_t capacity_bytes() const { return device.capacity_bytes(); }
    TapAxis horizontal() const { return x; }
    TapAxis vertical() const { return y; }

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
            x = {rows, weights};
            y = {rows + host.n_horizontal, weights};
        }
        shape = next;
        kind = filter;
    }
};

// Queued RGB and table transfers borrow pageable memory. Finish those reads
// before unwinding and retry the coefficient upload after an asynchronous error.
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
};
struct RGB { uint8_t v[3]; };

inline RGB filtered(const uint8_t* base, size_t stride, TapRow row, const int32_t* weights) {
    int32_t a = 1 << 21, b = 1 << 21, c = 1 << 21;
    for (int k = 0; k < row.count; ++k) {
        const uint8_t* p = base + size_t(row.first + k) * stride;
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
