#pragma once
// models/minicpmo_canvas.hpp — MiniCPM-o 5.5 Canvas M-RoPE stream positions.
//
// Pure host code. The image layout is the O5 omni.cpp canvas_emit_image layout:
// image halo, thumbnail, thumbnail terminator, then optional raster-ordered
// slices with their markers and row separators. Packed output is section-major
// [4, N]: temporal, height, width, and an all-zero fourth M-RoPE section.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b70::minicpmo_canvas {

struct CanvasImageSpec {
    bool valid = false;
    int thumb_tokens = 0, thumb_h = 0, thumb_w = 0;
    int rows = 0, cols = 0, num_slices = 0;
    int slice_tokens = 0, slice_h = 0, slice_w = 0;
    int row_sep_len = 1;
    int num_tokens_rows = 0;

    int calculated_num_slices() const noexcept {
        if (rows < 0 || cols < 0) return -1;
        const int64_t s = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
        return s > std::numeric_limits<int>::max() ? -1 : static_cast<int>(s);
    }
    int calculated_num_tokens_rows() const noexcept {
        if (thumb_tokens < 0 || slice_tokens < 0 || rows < 0 || cols < 0 || row_sep_len < 0) return -1;
        if ((rows == 0) != (cols == 0)) return -1;
        const int64_t max_i = std::numeric_limits<int>::max();
        const int64_t slices = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
        int64_t n = 2 + static_cast<int64_t>(thumb_tokens);
        if (slices > 0) {
            const int64_t per_slice = static_cast<int64_t>(slice_tokens) + 2;
            if (slices > (max_i - n) / per_slice) return -1;
            n += slices * per_slice;
            const int64_t gap = static_cast<int64_t>(rows - 1);
            if (row_sep_len > 0 && gap > (max_i - n) / row_sep_len) return -1;
            n += gap * static_cast<int64_t>(row_sep_len);
        }
        return n > max_i ? -1 : static_cast<int>(n);
    }
};

// Exact omni.cpp omni_llm_grid geometry reduction.
inline std::pair<int, int> omni_llm_grid(int tokens_out, int grid_h_patches,
                                         int grid_w_patches) {
    const int n_tokens = tokens_out;
    const int grid_h = grid_h_patches;
    const int grid_w = grid_w_patches;
    if (n_tokens <= 0 || grid_h <= 0 || grid_w <= 0) return {0, 0};
    const int64_t total = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
    if (total == n_tokens) return {grid_h, grid_w};
    if (total < n_tokens) return {0, 0};
    const int factor = static_cast<int>(std::lround(std::sqrt(static_cast<double>(total) / n_tokens)));
    if (factor > 0 && grid_h % factor == 0 && grid_w % factor == 0) {
        const int h = grid_h / factor, w = grid_w / factor;
        if (static_cast<int64_t>(h) * static_cast<int64_t>(w) == n_tokens) return {h, w};
    }
    const double ratio = static_cast<double>(grid_h) / grid_w;
    const int w = std::max(1, static_cast<int>(std::lround(std::sqrt(n_tokens / ratio))));
    const int hh = n_tokens / w;
    if (static_cast<int64_t>(hh) * static_cast<int64_t>(w) == n_tokens && hh > 0) return {hh, w};
    return {0, 0};
}

class CanvasMropePlanner {
public:
    explicit CanvasMropePlanner(int initial_stream_pos = 0) { reset(initial_stream_pos); }

    void reset(int initial_stream_pos = 0) {
        if (initial_stream_pos < 0)
            throw std::invalid_argument("MiniCPM-o Canvas: negative initial stream_pos");
        stream_pos_ = initial_stream_pos;
    }
    int stream_pos() const noexcept { return stream_pos_; }

    // Append n ordinary text/audio rows. Every ordinary row advances all three
    // used position axes together; the fourth section remains zero.
    void emit_linear(int n_tokens, std::vector<int32_t>& out_section_major_4xN) {
        check_count(n_tokens);
        if (out_section_major_4xN.size() % 4 != 0)
            throw std::invalid_argument("MiniCPM-o Canvas: packed output is not [4,N]");
        const int64_t next_pos = check_linear_pos(n_tokens);
        std::vector<int32_t> t(static_cast<size_t>(n_tokens));
        std::vector<int32_t> h(static_cast<size_t>(n_tokens));
        std::vector<int32_t> w(static_cast<size_t>(n_tokens));
        std::vector<int32_t> pad(static_cast<size_t>(n_tokens), 0);
        fill_linear(n_tokens, t.data(), h.data(), w.data());
        append_packed(out_section_major_4xN, t, h, w, pad);
        stream_pos_ = static_cast<int>(next_pos);
    }

    std::vector<int32_t> emit_linear(int n_tokens) {
        std::vector<int32_t> out;
        emit_linear(n_tokens, out);
        return out;
    }

    void emit_linear(int n_tokens, std::vector<int32_t>& out_t,
                     std::vector<int32_t>& out_h, std::vector<int32_t>& out_w,
                     std::vector<int32_t>& out_pad) {
        check_count(n_tokens);
        check_distinct_sections(out_t, out_h, out_w, out_pad);
        check_feed_sizes(out_t, out_h, out_w, out_pad);
        const int64_t next_pos = check_linear_pos(n_tokens);
        const size_t count = static_cast<size_t>(n_tokens);
        const size_t old_rows = out_t.size();
        out_t.reserve(old_rows + count);
        out_h.reserve(old_rows + count);
        out_w.reserve(old_rows + count);
        out_pad.reserve(old_rows + count);
        std::vector<int32_t> t(count), h(count), w(count);
        fill_linear(n_tokens, t.data(), h.data(), w.data());
        out_t.insert(out_t.end(), t.begin(), t.end());
        out_h.insert(out_h.end(), h.begin(), h.end());
        out_w.insert(out_w.end(), w.begin(), w.end());
        out_pad.insert(out_pad.end(), count, 0);
        stream_pos_ = static_cast<int>(next_pos);
    }

    // Append an image group with the same marker and stretch arithmetic as
    // omni.cpp. In particular, nearbyint (not floor/ceil) stretches thumbnails.
    void emit_image(const CanvasImageSpec& spec, std::vector<int32_t>& out_section_major_4xN) {
        const int total = validate_image(spec);
        if (out_section_major_4xN.size() % 4 != 0)
            throw std::invalid_argument("MiniCPM-o Canvas: packed output is not [4,N]");
        std::vector<int32_t> t(static_cast<size_t>(total));
        std::vector<int32_t> h(static_cast<size_t>(total));
        std::vector<int32_t> w(static_cast<size_t>(total));
        std::vector<int32_t> pad(static_cast<size_t>(total), 0);
        const int next_pos = fill_image(spec, total, t.data(), h.data(), w.data());
        append_packed(out_section_major_4xN, t, h, w, pad);
        stream_pos_ = next_pos;
    }

    std::vector<int32_t> emit_image(const CanvasImageSpec& spec) {
        std::vector<int32_t> out;
        emit_image(spec, out);
        return out;
    }

    void emit_image(const CanvasImageSpec& spec, std::vector<int32_t>& out_t,
                    std::vector<int32_t>& out_h, std::vector<int32_t>& out_w,
                    std::vector<int32_t>& out_pad) {
        const int total = validate_image(spec);
        check_distinct_sections(out_t, out_h, out_w, out_pad);
        check_feed_sizes(out_t, out_h, out_w, out_pad);
        const size_t old_rows = out_t.size();
        const size_t count = static_cast<size_t>(total);
        out_t.reserve(old_rows + count);
        out_h.reserve(old_rows + count);
        out_w.reserve(old_rows + count);
        out_pad.reserve(old_rows + count);
        std::vector<int32_t> t(count), h(count), w(count);
        const int next_pos = fill_image(spec, total, t.data(), h.data(), w.data());
        out_t.insert(out_t.end(), t.begin(), t.end());
        out_h.insert(out_h.end(), h.begin(), h.end());
        out_w.insert(out_w.end(), w.begin(), w.end());
        out_pad.insert(out_pad.end(), count, 0);
        stream_pos_ = next_pos;
    }

private:
    int stream_pos_ = 0;

    static void check_count(int n_tokens) {
        if (n_tokens < 0) throw std::invalid_argument("MiniCPM-o Canvas: negative token count");
    }

    int64_t check_linear_pos(int n_tokens) const {
        if (static_cast<int64_t>(stream_pos_) + static_cast<int64_t>(n_tokens) >
            std::numeric_limits<int>::max())
            throw std::overflow_error("MiniCPM-o Canvas: stream_pos overflow");
        return static_cast<int64_t>(stream_pos_) + static_cast<int64_t>(n_tokens);
    }

    static void check_distinct_sections(const std::vector<int32_t>& t,
                                        const std::vector<int32_t>& h,
                                        const std::vector<int32_t>& w,
                                        const std::vector<int32_t>& pad) {
        if (&t == &h || &t == &w || &t == &pad || &h == &w || &h == &pad || &w == &pad)
            throw std::invalid_argument("MiniCPM-o Canvas: aliased position section vectors");
    }

    static void check_feed_sizes(const std::vector<int32_t>& t,
                                 const std::vector<int32_t>& h,
                                 const std::vector<int32_t>& w,
                                 const std::vector<int32_t>& pad) {
        if (t.size() != h.size() || t.size() != w.size() || t.size() != pad.size())
            throw std::invalid_argument("MiniCPM-o Canvas: position section lengths differ");
    }

    static int validate_image(const CanvasImageSpec& spec) {
        if (!spec.valid) throw std::invalid_argument("MiniCPM-o Canvas: invalid image spec");
        if (spec.thumb_tokens < 0 || spec.thumb_h < 0 || spec.thumb_w < 0 ||
            spec.slice_tokens < 0 || spec.slice_h < 0 || spec.slice_w < 0 ||
            spec.rows < 0 || spec.cols < 0 || spec.num_slices < 0 ||
            spec.row_sep_len < 0 || spec.num_tokens_rows < 0)
            throw std::invalid_argument("MiniCPM-o Canvas: negative image geometry");
        if ((spec.rows == 0) != (spec.cols == 0))
            throw std::invalid_argument("MiniCPM-o Canvas: incomplete slice grid");

        constexpr int64_t max_i = std::numeric_limits<int>::max();
        const int64_t slices = static_cast<int64_t>(spec.rows) * static_cast<int64_t>(spec.cols);
        if (slices > max_i)
            throw std::overflow_error("MiniCPM-o Canvas: slice count overflow");
        if (spec.num_slices != 0 && spec.num_slices != slices)
            throw std::invalid_argument("MiniCPM-o Canvas: inconsistent num_slices");
        int64_t total = 2 + static_cast<int64_t>(spec.thumb_tokens);
        if (slices > 0) {
            const int64_t per_slice = static_cast<int64_t>(spec.slice_tokens) + 2;
            if (slices > (max_i - total) / per_slice)
                throw std::overflow_error("MiniCPM-o Canvas: image token extent overflow");
            total += slices * per_slice;
            const int64_t gap = static_cast<int64_t>(spec.rows - 1);
            if (spec.row_sep_len > 0 && gap > (max_i - total) / spec.row_sep_len)
                throw std::overflow_error("MiniCPM-o Canvas: image token extent overflow");
            total += gap * static_cast<int64_t>(spec.row_sep_len);
        }
        if (total > max_i)
            throw std::overflow_error("MiniCPM-o Canvas: image token extent overflow");
        if (spec.num_tokens_rows != 0 && spec.num_tokens_rows != total)
            throw std::invalid_argument("MiniCPM-o Canvas: inconsistent num_tokens_rows");
        return static_cast<int>(total);
    }

    void fill_linear(int n_tokens, int32_t* t, int32_t* h, int32_t* w) const {
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t p = stream_pos_ + i;
            t[i] = p;
            h[i] = p;
            w[i] = p;
        }
    }

    int fill_image(const CanvasImageSpec& spec, int total,
                   int32_t* t, int32_t* h, int32_t* w) const {
        constexpr int64_t max_i = std::numeric_limits<int>::max();
        const int64_t base64 = stream_pos_;
        const int32_t base = static_cast<int32_t>(base64);
        const int32_t halo = static_cast<int32_t>(std::max<int64_t>(base64 - 1, 0));
        const int64_t slices64 = static_cast<int64_t>(spec.rows) * static_cast<int64_t>(spec.cols);
        const bool sliced = slices64 > 0;
        const int64_t sh = spec.slice_h, sw = spec.slice_w;
        const int64_t canvas_h64 = sliced ? static_cast<int64_t>(spec.rows) * sh : std::max<int64_t>(spec.thumb_h, 1);
        const int64_t canvas_w64 = sliced ? static_cast<int64_t>(spec.cols) * sw : std::max<int64_t>(spec.thumb_w, 1);
        const int64_t max_canvas = std::max(canvas_h64, canvas_w64);
        if (canvas_h64 > max_i || canvas_w64 > max_i || base64 + max_canvas + 1 > max_i)
            throw std::overflow_error("MiniCPM-o Canvas: canvas coordinate overflow");
        const int canvas_h = static_cast<int>(canvas_h64);
        const int canvas_w = static_cast<int>(canvas_w64);

        auto stretch = [&](int i, int n, int cv) -> int {
            if (!sliced) return i;
            if (n <= 1 || cv <= 1) return 0;
            return static_cast<int>(std::nearbyint(static_cast<double>(i) * (cv - 1) / (n - 1)));
        };

        int cur = 0;
        t[cur] = base; h[cur] = halo; w[cur] = halo; ++cur;

        const int n_thumb = spec.thumb_tokens;
        const bool thumb_2d = spec.thumb_h > 0 && spec.thumb_w > 0 &&
                              static_cast<int64_t>(spec.thumb_h) * static_cast<int64_t>(spec.thumb_w) == n_thumb;
        if (thumb_2d) {
            for (int k = 0; k < n_thumb; ++k) {
                t[cur + k] = base;
                h[cur + k] = base + stretch(k / spec.thumb_w, spec.thumb_h, canvas_h);
                w[cur + k] = base + stretch(k % spec.thumb_w, spec.thumb_w, canvas_w);
            }
        } else {
            if (base64 + n_thumb > max_i)
                throw std::overflow_error("MiniCPM-o Canvas: thumbnail fallback coordinate overflow");
            for (int k = 0; k < n_thumb; ++k) {
                const int p = base + k;
                t[cur + k] = h[cur + k] = w[cur + k] = p;
            }
        }
        cur += n_thumb;

        t[cur] = base; h[cur] = base + canvas_h; w[cur] = base + canvas_w; ++cur;

        if (sliced) {
            const int n_s = spec.slice_tokens;
            const int n_slices = static_cast<int>(slices64);
            const bool slice_2d = sh > 0 && sw > 0 && sh * sw == n_s;
            if (!slice_2d && base64 + n_s > max_i)
                throw std::overflow_error("MiniCPM-o Canvas: slice fallback coordinate overflow");
            for (int k = 0; k < n_slices; ++k) {
                const int gr = k / spec.cols, gc = k % spec.cols;
                const int ho = static_cast<int>(static_cast<int64_t>(gr) * sh);
                const int wo = static_cast<int>(static_cast<int64_t>(gc) * sw);
                t[cur] = base; h[cur] = base + ho; w[cur] = base + wo; ++cur;
                if (slice_2d) {
                    for (int j = 0; j < n_s; ++j) {
                        t[cur + j] = base;
                        h[cur + j] = base + ho + j / static_cast<int>(sw);
                        w[cur + j] = base + wo + j % static_cast<int>(sw);
                    }
                } else {
                    for (int j = 0; j < n_s; ++j) {
                        const int p = base + j;
                        t[cur + j] = h[cur + j] = w[cur + j] = p;
                    }
                }
                cur += n_s;
                if (sh > 0 && sw > 0) {
                    t[cur] = base;
                    h[cur] = base + ho + static_cast<int>(sh) - 1;
                    w[cur] = base + wo + static_cast<int>(sw) - 1;
                } else {
                    t[cur] = base; h[cur] = base + ho; w[cur] = base + wo;
                }
                ++cur;
                if (gc == spec.cols - 1 && gr < spec.rows - 1 && spec.row_sep_len > 0) {
                    const int sep_h_off = sh > 0 ? static_cast<int>(static_cast<int64_t>(gr + 1) * sh - 1) : 0;
                    const int sep_w_off = static_cast<int>(static_cast<int64_t>(spec.cols) * sw);
                    for (int r = 0; r < spec.row_sep_len; ++r) {
                        t[cur + r] = base;
                        h[cur + r] = base + sep_h_off;
                        w[cur + r] = base + sep_w_off;
                    }
                    cur += spec.row_sep_len;
                }
            }
        }

        if (cur != total) throw std::logic_error("MiniCPM-o Canvas: internal image row count mismatch");
        return static_cast<int>(base64 + max_canvas + 1);
    }

    static void append_packed(std::vector<int32_t>& out,
                              const std::vector<int32_t>& t,
                              const std::vector<int32_t>& h,
                              const std::vector<int32_t>& w,
                              const std::vector<int32_t>& pad) {
        check_feed_sizes(t, h, w, pad);
        if (out.size() % 4 != 0)
            throw std::invalid_argument("MiniCPM-o Canvas: packed output is not [4,N]");
        const size_t old_rows = out.size() / 4;
        const size_t n = t.size();
        if (n > (out.max_size() - out.size()) / 4)
            throw std::length_error("MiniCPM-o Canvas: packed output extent overflow");
        const size_t new_rows = old_rows + n;
        std::vector<int32_t> merged(4 * new_rows);
        for (size_t s = 0; s < 4; ++s) {
            const int32_t* src_old = out.data() + s * old_rows;
            int32_t* dst = merged.data() + s * new_rows;
            if (old_rows > 0) std::copy_n(src_old, old_rows, dst);
            const std::vector<int32_t>& add = (s == 0 ? t : (s == 1 ? h : (s == 2 ? w : pad)));
            if (n > 0) std::copy_n(add.data(), n, dst + old_rows);
        }
        out.swap(merged);
    }
};

}  // namespace b70::minicpmo_canvas
