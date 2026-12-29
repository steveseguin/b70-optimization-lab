#pragma once
// @status: experimental (pending real-weight PyTorch parity; consumers: ltx25, minimax_h3)
//
// kernels/video/xe2_video_ops.hpp — BF16 building blocks for video diffusion transformers on Xe2 (BMG-G31).
//
// No model includes and no environment reads. With B70_SHARED_HOST_ONLY only the CPU references are compiled.
//
// Rounding. Activations and weights are BF16 bit patterns (uint16_t). Every op computes in FP32. When the output type is
// uint16_t the result is rounded to BF16 (nearest even) at each boundary where an eager PyTorch BF16 graph would write a
// tensor; when it is float nothing is rounded in between. The CPU references and the GPU kernels follow the same rule, so
// they differ only by summation order and by the accuracy of exp and tanh.
//
// The launchers submit to an in-order queue, do not wait, and throw std::invalid_argument for arguments no kernel accepts.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#include <functional>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::kernels::video {

// ---------------------------------------------------------------------------------------------------------------------
// BF16 and rounding. Usable in device code.
// ---------------------------------------------------------------------------------------------------------------------
constexpr float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

constexpr uint16_t f32_to_bf16(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

template <class T>
concept Element = std::is_same_v<T, uint16_t> || std::is_same_v<T, float>;

template <Element T>
constexpr float load_as_f32(T v) {
    if constexpr (std::is_same_v<T, uint16_t>) return bf16_to_f32(v);
    else return v;
}
template <Element T>
constexpr T store_from_f32(float v) {
    if constexpr (std::is_same_v<T, uint16_t>) return f32_to_bf16(v);
    else return v;
}
// The value `v` has after it was written to a tensor of type T.
template <Element T>
constexpr float round_as(float v) { return load_as_f32<T>(store_from_f32<T>(v)); }

// norm * (1 + scale) + shift
template <Element T>
constexpr float modulate(float norm, float scale, float shift) {
    return round_as<T>(round_as<T>(norm * round_as<T>(1.0f + scale)) + shift);
}

inline constexpr float kSqrt2OverPi = 0.7978845608028654f;
inline constexpr float kGeluCubic = 0.044715f;

// ---------------------------------------------------------------------------------------------------------------------
// Weight layouts
// ---------------------------------------------------------------------------------------------------------------------
enum class WeightLayout {
    RowMajor,   // [N][K]
    Vnni16,     // [ceil(N/16)][ceil(K/16)][8][16][2]: DPAS operand B, one 512-byte tile per 16 outputs x 16 inputs. Tiles
                // past N or K are zero-filled.
};

struct Bf16Weights {
    const uint16_t* data = nullptr;
    WeightLayout layout = WeightLayout::RowMajor;
};

constexpr size_t round_up16(int v) { return (static_cast<size_t>(v) + 15) / 16 * 16; }

constexpr size_t weight_elements(WeightLayout layout, int N, int K) {
    return layout == WeightLayout::Vnni16 ? round_up16(N) * round_up16(K) : static_cast<size_t>(N) * static_cast<size_t>(K);
}

constexpr size_t weight_index(WeightLayout layout, int n, int k, int K) {
    if (layout == WeightLayout::RowMajor) return static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k);
    const size_t tile = static_cast<size_t>(n / 16) * (round_up16(K) / 16) + static_cast<size_t>(k / 16);
    return tile * 256 + static_cast<size_t>(k % 16 / 2 * 32 + n % 16 * 2 + k % 2);
}

// ---------------------------------------------------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------------------------------------------------
enum class Activation { None, GeluTanh };

// One modulation vector per group of consecutive tokens (ComfyUI's CompressedTimestep): token t reads row
// t / tokens_per_row. One row per token is tokens_per_row = 1; one row for everything is rows = 1. `values` already points
// at the parameter inside the row; `stride` is the distance between rows. A learned `table` vector is added to every row,
// and the sum rounded to BF16.
struct FrameParam {
    const uint16_t* values = nullptr;
    const uint16_t* table = nullptr;
    size_t stride = 0;
    int rows = 0;
    int tokens_per_row = 1;

    float at(size_t row, int d) const {
        const float v = bf16_to_f32(values[row * stride + static_cast<size_t>(d)]);
        return table ? round_as<uint16_t>(bf16_to_f32(table[d]) + v) : v;
    }
};

namespace detail {
inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("video ops: ") + what);
}
inline size_t checked_mul_sz(size_t a, size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) require(false, what);
    return a * b;
}
inline size_t checked_add_sz(size_t a, size_t b, const char* what) {
    if (b > std::numeric_limits<size_t>::max() - a) require(false, what);
    return a + b;
}
inline bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    const uintptr_t ea = (a_bytes > std::numeric_limits<uintptr_t>::max() - pa) ? std::numeric_limits<uintptr_t>::max() : pa + a_bytes;
    const uintptr_t eb = (b_bytes > std::numeric_limits<uintptr_t>::max() - pb) ? std::numeric_limits<uintptr_t>::max() : pb + b_bytes;
    return pa < eb && pb < ea;
}
inline void check_param(const FrameParam& p, int tokens, int dim) {
    require(p.values != nullptr && p.rows > 0 && p.tokens_per_row > 0, "empty modulation parameter");
    require(static_cast<int64_t>(p.rows) * p.tokens_per_row == tokens, "modulation rows do not cover the tokens");
    require(p.rows == 1 || p.stride >= static_cast<size_t>(dim), "modulation rows overlap");
    const size_t span_elems = checked_add_sz(checked_mul_sz(static_cast<size_t>(p.rows - 1), p.stride, "modulation stride overflow"),
                                             static_cast<size_t>(dim), "modulation extent overflow");
    (void)checked_mul_sz(span_elems, sizeof(uint16_t), "modulation byte extent overflow");
}
inline void check_eps(float eps) {
    require(std::isfinite(eps) && eps >= 0.0f, "epsilon must be finite and non-negative");
}
inline void check_extent(int tokens, int dim) {
    // The kernels round some loops up by less than a work-group.
    constexpr int kMax = std::numeric_limits<int>::max() - 1024;
    require(tokens > 0 && dim > 0 && tokens <= kMax && dim <= kMax, "sizes must be positive and fit in an int");
}
inline void check_heads(int tokens, int heads, int head_dim) {
    check_extent(tokens, heads);
    require(head_dim > 0 && head_dim % 2 == 0, "the head dimension must be even");
    require(static_cast<int64_t>(heads) * head_dim <= (1 << 24), "too many heads");
}
inline void check_param_no_overlap(const FrameParam& p, int /*tokens*/, int dim, const void* out, size_t out_bytes) {
    const size_t span_bytes = checked_mul_sz(
        checked_add_sz(checked_mul_sz(static_cast<size_t>(p.rows - 1), p.stride, "modulation stride overflow"),
                       static_cast<size_t>(dim), "modulation extent overflow"),
        sizeof(uint16_t), "modulation byte extent overflow");
    require(!ranges_overlap(p.values, span_bytes, out, out_bytes), "modulation values overlap output");
    if (p.table)
        require(!ranges_overlap(p.table, static_cast<size_t>(dim) * sizeof(uint16_t), out, out_bytes),
                "modulation table overlaps output");
}
} // namespace detail

// y = act(x + bias) for one value, rounded as T at both boundaries.
template <Element T>
inline float cpu_activate(float v, Activation act) {
    const float x = round_as<T>(v);
    if (act == Activation::None) return x;
    return round_as<T>(0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kGeluCubic * x * x * x))));
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------------------------------------------------
// dst has weight_elements(Vnni16, N, K) elements.
inline void cpu_pack_bf16_vnni(const uint16_t* src, uint16_t* dst, int N, int K) {
    detail::check_extent(N, K);
    detail::require(src && dst, "null pack matrix");
    const size_t src_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(N), static_cast<size_t>(K), "pack extent overflow"),
                                                    sizeof(uint16_t), "pack byte extent overflow");
    const size_t dst_elems = weight_elements(WeightLayout::Vnni16, N, K);
    const size_t dst_bytes = detail::checked_mul_sz(dst_elems, sizeof(uint16_t), "pack dst byte extent overflow");
    detail::require(!detail::ranges_overlap(src, src_bytes, dst, dst_bytes), "pack source and destination overlap");
    std::fill_n(dst, dst_elems, uint16_t{0});
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            dst[weight_index(WeightLayout::Vnni16, n, k, K)] = src[weight_index(WeightLayout::RowMajor, n, k, K)];
}

// out[M][N] = act(a[M][K] * w[N][K]^T + bias)
template <Element Out>
void cpu_bf16_gemm(const uint16_t* a, Bf16Weights w, const uint16_t* bias, Out* out, int M, int N, int K,
                   Activation act = Activation::None) {
    detail::check_extent(M, N);
    detail::check_extent(M, K);
    detail::require(a && w.data && out, "null matrix");
    const size_t a_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(K), "gemm extent overflow"),
                                                  sizeof(uint16_t), "gemm byte extent overflow");
    const size_t w_bytes = detail::checked_mul_sz(weight_elements(w.layout, N, K), sizeof(uint16_t), "gemm weight extent overflow");
    const size_t out_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N), "gemm extent overflow"),
                                                    sizeof(Out), "gemm byte extent overflow");
    detail::require(!detail::ranges_overlap(a, a_bytes, out, out_bytes), "gemm output overlaps input A");
    detail::require(!detail::ranges_overlap(w.data, w_bytes, out, out_bytes), "gemm output overlaps weights");
    if (bias)
        detail::require(!detail::ranges_overlap(bias, static_cast<size_t>(N) * sizeof(uint16_t), out, out_bytes),
                        "gemm output overlaps bias");
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const uint16_t* row = a + static_cast<size_t>(m) * static_cast<size_t>(K);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += bf16_to_f32(row[k]) * bf16_to_f32(w.data[weight_index(w.layout, n, k, K)]);
            if (bias) s += bf16_to_f32(bias[n]);
            out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                store_from_f32<Out>(cpu_activate<Out>(s, act));
        }
}

// Bidirectional attention without a mask: softmax(q k^T / sqrt(HD)) v. q and out are [M_q][heads][HD], k and v
// [M_k][heads][HD]. gate_logits [M_q][heads] is optional; each head's output is multiplied by gate_scale * sigmoid(logit).
// Supported domain: finite BF16 inputs whose FP32 Q*K dot products and weighted V sums do not overflow (e.g. |Q|,|K| <= 1e16, |V| <= 1e30).
template <Element Out>
void cpu_bidir_attn(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate_logits, Out* out, int M_q,
                    int M_k, int heads, int head_dim, float gate_scale = 1.0f) {
    detail::check_heads(M_q, heads, head_dim);
    detail::check_heads(M_k, heads, head_dim);
    detail::require(q && k && v && out, "null attention buffer");
    detail::require(std::isfinite(gate_scale), "attention gate_scale must be finite");
    const size_t hd = static_cast<size_t>(head_dim), inner = hd * static_cast<size_t>(heads);
    const size_t q_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), inner, "attn q overflow"), sizeof(uint16_t), "attn q bytes overflow");
    const size_t kv_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_k), inner, "attn kv overflow"), sizeof(uint16_t), "attn kv bytes overflow");
    const size_t out_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), inner, "attn out overflow"), sizeof(Out), "attn out bytes overflow");
    detail::require(!detail::ranges_overlap(out, out_bytes, q, q_bytes) &&
                    !detail::ranges_overlap(out, out_bytes, k, kv_bytes) &&
                    !detail::ranges_overlap(out, out_bytes, v, kv_bytes),
                    "attention output overlaps Q, K, or V");
    if (gate_logits)
        detail::require(!detail::ranges_overlap(out, out_bytes, gate_logits,
                                                detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), static_cast<size_t>(heads), "attn gate overflow"), sizeof(uint16_t), "attn gate bytes overflow")),
                        "attention output overlaps gate logits");
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> p(static_cast<size_t>(M_k)), acc(hd);
    for (size_t m = 0; m < static_cast<size_t>(M_q); ++m)
        for (size_t h = 0; h < static_cast<size_t>(heads); ++h) {
            const uint16_t* qh = q + m * inner + h * hd;
            float top = -std::numeric_limits<float>::infinity(), sum = 0.0f;
            for (size_t j = 0; j < p.size(); ++j) {
                float s = 0.0f;
                for (size_t d = 0; d < hd; ++d) s += bf16_to_f32(qh[d]) * bf16_to_f32(k[j * inner + h * hd + d]);
                const float sc = s * scale;
                detail::require(std::isfinite(sc), "attention score overflow/NaN");
                p[j] = sc;
                top = std::max(top, p[j]);
            }
            for (float& e : p) sum += e = std::exp(e - top);
            detail::require(sum > 0.0f && std::isfinite(sum), "attention softmax denominator invalid");
            const float inv = 1.0f / sum;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (size_t j = 0; j < p.size(); ++j)
                for (size_t d = 0; d < hd; ++d) acc[d] += p[j] * bf16_to_f32(v[j * inner + h * hd + d]);
            for (size_t d = 0; d < hd; ++d) {
                detail::require(std::isfinite(acc[d]), "attention weighted V sum overflow/NaN");
                float r = round_as<Out>(acc[d] * inv);
                if (gate_logits) {
                    const float g = bf16_to_f32(gate_logits[m * static_cast<size_t>(heads) + h]);
                    r *= round_as<Out>(gate_scale * round_as<Out>(1.0f / (1.0f + std::exp(-g))));
                }
                out[m * inner + h * hd + d] = store_from_f32<Out>(r);
            }
        }
}

// RoPE tables, [tokens][heads * head_dim / 2]. Entry (h, i) of a row rotates the pair (i, i + head_dim / 2) of head h, so
// the heads use different frequencies.
template <Element T = float>
struct RopeTable {
    int tokens = 0;
    int half = 0;
    std::vector<T> cos, sin;
};

enum class RopeGridPrecision { Fp32, Fp64 };    // of the frequency grid; the angles are always FP32

struct RopeSpec {
    int heads = 0;
    int head_dim = 0;
    double theta = 10000.0;
    RopeGridPrecision grid = RopeGridPrecision::Fp32;
};

// theta^linspace(0, 1, n) * pi / 2, as torch.linspace (Fp32) or numpy.linspace (Fp64) evaluates it.
inline std::vector<float> rope_frequencies(double theta, int n, RopeGridPrecision precision) {
    std::vector<float> f(static_cast<size_t>(n));
    if (precision == RopeGridPrecision::Fp64) {
        const double step = n > 1 ? 1.0 / static_cast<double>(n - 1) : 0.0;
        for (int i = 0; i < n; ++i)
            f[static_cast<size_t>(i)] =
                static_cast<float>(std::pow(theta, n > 1 && i == n - 1 ? 1.0 : i * step) * std::numbers::pi / 2.0);
        return f;
    }
    const float step = n > 1 ? 1.0f / static_cast<float>(n - 1) : 0.0f;
    for (int i = 0; i < n; ++i) {
        const float x = i < n / 2 || n == 1 ? step * static_cast<float>(i) : 1.0f - step * static_cast<float>(n - 1 - i);
        f[static_cast<size_t>(i)] = std::pow(static_cast<float>(theta), x) * std::numbers::pi_v<float> / 2.0f;
    }
    return f;
}

// coords is [tokens][axes]. For frequency f and axis a the angle is freq[f] * (2 * coords[a] / max_pos[a] - 1); a varies
// fastest. The pairs left over when 2 * axes does not divide heads * head_dim come FIRST and do not rotate.
template <Element T = float>
RopeTable<T> cpu_build_rope(std::span<const float> coords, std::span<const double> max_pos, const RopeSpec& s) {
    const size_t axes = max_pos.size();
    detail::require(axes > 0 && !coords.empty() && coords.size() % axes == 0, "RoPE coordinates do not match the axes");
    detail::require(coords.size() / axes < (size_t{1} << 30), "too many RoPE tokens");
    const int tokens = static_cast<int>(coords.size() / axes);
    detail::check_heads(tokens, s.heads, s.head_dim);
    const int half = s.heads * s.head_dim / 2, n_freq = half / static_cast<int>(axes);
    detail::require(n_freq > 0 && s.theta > 1.0, "too few RoPE pairs, or theta <= 1");
    for (const double m : max_pos) detail::require(std::isfinite(m) && m > 0.0, "RoPE max_pos must be finite and positive");
    const std::vector<float> freq = rope_frequencies(s.theta, n_freq, s.grid);

    RopeTable<T> t{tokens, half, {}, {}};
    const size_t row = static_cast<size_t>(half), pad = row - freq.size() * axes;
    t.cos.assign(static_cast<size_t>(tokens) * row, store_from_f32<T>(1.0f));
    t.sin.assign(static_cast<size_t>(tokens) * row, store_from_f32<T>(0.0f));
    for (size_t i = 0; i < static_cast<size_t>(tokens); ++i)
        for (size_t f = 0; f < freq.size(); ++f)
            for (size_t a = 0; a < axes; ++a) {
                const float frac = coords[i * axes + a] / static_cast<float>(max_pos[a]);
                const float angle = freq[f] * (frac * 2.0f - 1.0f);
                t.cos[i * row + pad + f * axes + a] = store_from_f32<T>(std::cos(angle));
                t.sin[i * row + pad + f * axes + a] = store_from_f32<T>(std::sin(angle));
            }
    return t;
}

template <Element T = float>
RopeTable<T> cpu_build_rope_1d(std::span<const float> positions, double max_pos, const RopeSpec& s) {
    return cpu_build_rope<T>(positions, std::span<const double>(&max_pos, 1), s);
}

// A latent video grid. A token covers [i, i + 1) latent cells on each axis; time is in seconds, height and width in pixels.
struct VideoGrid {
    int frames = 0, height = 0, width = 0;          // latent cells; tokens run over width fastest, then height, then frames
    std::array<int, 3> cell = {8, 32, 32};          // pixels per latent cell: time, height, width
    double fps = 24.0;
    bool causal_first_frame = false;                // the first latent frame holds one pixel frame instead of cell[0]
    bool middle = false;                            // use the middle of the cell instead of its start

    int patches_per_frame() const { return height * width; }
};

// [tokens][3]: time, height, width.
inline std::vector<float> cpu_video_coords(const VideoGrid& g) {
    detail::require(g.frames > 0 && g.height > 0 && g.width > 0, "the video grid is empty");
    detail::require(std::isfinite(g.fps) && g.fps > 0.0, "fps must be positive");
    for (const int c : g.cell) detail::require(c > 0 && c <= 4096, "bad latent cell size");
    const int64_t per_frame = static_cast<int64_t>(g.height) * g.width;
    detail::require(per_frame < (1 << 30) && per_frame * g.frames < (1 << 30), "the video grid is too large");
    const float seconds = static_cast<float>(1.0 / g.fps);
    const auto time = [&](int f) {
        int64_t v = static_cast<int64_t>(f) * g.cell[0];
        if (g.causal_first_frame) v = std::max<int64_t>(v + 1 - g.cell[0], 0);
        return static_cast<float>(v) * seconds;
    };
    const auto place = [&](float start, float end) { return g.middle ? (start + end) / 2.0f : start; };
    const auto pixel = [&](int i, int cell) {
        return place(static_cast<float>(static_cast<int64_t>(i) * cell), static_cast<float>((static_cast<int64_t>(i) + 1) * cell));
    };
    std::vector<float> out;
    out.reserve(static_cast<size_t>(per_frame * g.frames) * 3);
    for (int f = 0; f < g.frames; ++f)
        for (int h = 0; h < g.height; ++h)
            for (int w = 0; w < g.width; ++w) {
                out.push_back(place(time(f), time(f + 1)));
                out.push_back(pixel(h, g.cell[1]));
                out.push_back(pixel(w, g.cell[2]));
            }
    return out;
}

template <Element T = float>
RopeTable<T> cpu_build_rope_3d_video(const VideoGrid& g, const std::array<double, 3>& max_pos, const RopeSpec& s) {
    return cpu_build_rope<T>(cpu_video_coords(g), max_pos, s);
}

// Rotates x [tokens][heads][head_dim] in place: a' = c a - s b, b' = s a + c b for each pair (i, i + head_dim / 2).
template <Element T, Element Table>
void cpu_apply_rope_split_half(T* x, const Table* cos, const Table* sin, int tokens, int heads, int head_dim) {
    detail::check_heads(tokens, heads, head_dim);
    detail::require(x && cos && sin, "null RoPE buffer");
    const size_t half = static_cast<size_t>(head_dim / 2), vectors = static_cast<size_t>(tokens) * static_cast<size_t>(heads);
    const size_t x_bytes = detail::checked_mul_sz(detail::checked_mul_sz(vectors, static_cast<size_t>(head_dim), "rope x overflow"), sizeof(T), "rope x bytes overflow");
    const size_t t_bytes = detail::checked_mul_sz(detail::checked_mul_sz(vectors, half, "rope table overflow"), sizeof(Table), "rope table bytes overflow");
    detail::require(!detail::ranges_overlap(x, x_bytes, cos, t_bytes) && !detail::ranges_overlap(x, x_bytes, sin, t_bytes),
                    "RoPE output overlaps cos/sin table");
    for (size_t v = 0; v < vectors; ++v)
        for (size_t i = 0; i < half; ++i) {
            T& lo = x[v * 2 * half + i];
            T& hi = x[v * 2 * half + half + i];
            const float a = load_as_f32(lo), b = load_as_f32(hi);
            const float c = load_as_f32(cos[v * half + i]), s = load_as_f32(sin[v * half + i]);
            lo = store_from_f32<T>(round_as<Table>(c * a) - round_as<Table>(s * b));
            hi = store_from_f32<T>(round_as<Table>(s * a) + round_as<Table>(c * b));
        }
}

namespace detail {
template <Element In>
float cpu_inverse_rms(const In* x, int dim, float eps) {
    float s = 0.0f;
    for (int d = 0; d < dim; ++d) s += load_as_f32(x[d]) * load_as_f32(x[d]);
    return 1.0f / std::sqrt(s * (1.0f / static_cast<float>(dim)) + eps);
}
} // namespace detail

// out = x / rms(x) * weight, the RMS over the whole vector. weight may be null, and out may equal x.
template <Element T>
void cpu_rms_norm(const T* x, const uint16_t* weight, T* out, int tokens, int dim, float eps) {
    detail::check_extent(tokens, dim);
    detail::check_eps(eps);
    detail::require(x && out, "null RMSNorm buffer");
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "rmsnorm overflow"), sizeof(T), "rmsnorm bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "RMSNorm buffers partially overlap");
    if (weight) detail::require(!detail::ranges_overlap(weight, static_cast<size_t>(dim) * sizeof(uint16_t), out, bytes), "RMSNorm weight overlaps output");
    for (int t = 0; t < tokens; ++t, x += dim, out += dim) {
        const float inv = detail::cpu_inverse_rms(x, dim, eps);
        for (int d = 0; d < dim; ++d)
            out[d] = store_from_f32<T>(load_as_f32(x[d]) * inv * (weight ? bf16_to_f32(weight[d]) : 1.0f));
    }
}

// out = rms_norm(x) * (1 + scale) + shift. With normalize = false: out = x * (1 + scale) + shift.
template <Element T>
void cpu_adaln_rms_modulate(const T* x, T* out, const FrameParam& scale, const FrameParam& shift, int tokens, int dim,
                            float eps = 1e-6f, bool normalize = true) {
    detail::check_extent(tokens, dim);
    detail::check_eps(eps);
    detail::require(x && out, "null AdaLN buffer");
    detail::check_param(scale, tokens, dim);
    detail::check_param(shift, tokens, dim);
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "adaln overflow"), sizeof(T), "adaln bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "AdaLN buffers partially overlap");
    detail::check_param_no_overlap(scale, tokens, dim, out, bytes);
    detail::check_param_no_overlap(shift, tokens, dim, out, bytes);
    for (int t = 0; t < tokens; ++t, x += dim, out += dim) {
        const float inv = normalize ? detail::cpu_inverse_rms(x, dim, eps) : 1.0f;
        const size_t sc = static_cast<size_t>(t / scale.tokens_per_row), sh = static_cast<size_t>(t / shift.tokens_per_row);
        for (int d = 0; d < dim; ++d)
            out[d] = store_from_f32<T>(modulate<T>(round_as<T>(load_as_f32(x[d]) * inv), scale.at(sc, d), shift.at(sh, d)));
    }
}

// x += y * gate. round_product rounds the product before the addition, as a separate multiply and add do; without it the
// sum is rounded once, as torch.addcmul does.
template <Element T>
void cpu_gated_residual_add(T* x, const T* y, const FrameParam& gate, int tokens, int dim, bool round_product = false) {
    detail::check_extent(tokens, dim);
    detail::require(x && y, "null residual buffer");
    detail::check_param(gate, tokens, dim);
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "residual overflow"), sizeof(T), "residual bytes overflow");
    detail::require(!detail::ranges_overlap(x, bytes, y, bytes), "residual input overlaps output");
    detail::check_param_no_overlap(gate, tokens, dim, x, bytes);
    for (int t = 0; t < tokens; ++t, x += dim, y += dim)
        for (int d = 0; d < dim; ++d) {
            const float p = load_as_f32(y[d]) * gate.at(static_cast<size_t>(t / gate.tokens_per_row), d);
            x[d] = store_from_f32<T>(load_as_f32(x[d]) + (round_product ? round_as<T>(p) : p));
        }
}

// out[rows][dim] = gelu_tanh(x + bias). bias may be null, and out may equal x.
template <Element T>
void cpu_gelu_tanh(const T* x, T* out, const uint16_t* bias, int rows, int dim) {
    detail::check_extent(rows, dim);
    detail::require(x && out, "null GELU buffer");
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(rows), static_cast<size_t>(dim), "gelu overflow"), sizeof(T), "gelu bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "GELU buffers partially overlap");
    if (bias) detail::require(!detail::ranges_overlap(bias, static_cast<size_t>(dim) * sizeof(uint16_t), out, bytes), "GELU bias overlaps output");
    for (int r = 0; r < rows; ++r, x += dim, out += dim)
        for (int d = 0; d < dim; ++d)
            out[d] = store_from_f32<T>(
                cpu_activate<T>(load_as_f32(x[d]) + (bias ? bf16_to_f32(bias[d]) : 0.0f), Activation::GeluTanh));
}

// out[rows][dim] = x * sigmoid(x) for finite x. out may equal x.
template <Element T>
void cpu_silu(const T* x, T* out, int rows, int dim) {
    detail::check_extent(rows, dim);
    detail::require(x && out, "null SiLU buffer");
    const size_t total = detail::checked_mul_sz(static_cast<size_t>(rows), static_cast<size_t>(dim), "silu overflow");
    const size_t bytes = detail::checked_mul_sz(total, sizeof(T), "silu bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "SiLU buffers partially overlap");
    for (size_t i = 0; i < total; ++i) {
        const float v = load_as_f32(x[i]);
        out[i] = store_from_f32<T>(v / (1.0f + std::exp(-v)));
    }
}

// out = (x - mean(x)) / sqrt(var(x) + eps) over each token, without learned weights. out may equal x.
template <Element T>
void cpu_layer_norm(const T* x, T* out, int tokens, int dim, float eps) {
    detail::check_extent(tokens, dim);
    detail::require(std::isfinite(eps) && eps > 0.0f, "LayerNorm epsilon must be finite and positive");
    detail::require(x && out, "null LayerNorm buffer");
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "layernorm overflow"), sizeof(T), "layernorm bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "LayerNorm buffers partially overlap");
    const float per_dim = 1.0f / static_cast<float>(dim);
    for (int t = 0; t < tokens; ++t, x += dim, out += dim) {
        float sum = 0.0f, square = 0.0f;
        for (int d = 0; d < dim; ++d) sum += load_as_f32(x[d]);
        const float mean = sum * per_dim;
        for (int d = 0; d < dim; ++d) square += (load_as_f32(x[d]) - mean) * (load_as_f32(x[d]) - mean);
        const float inv = 1.0f / std::sqrt(square * per_dim + eps);
        for (int d = 0; d < dim; ++d) out[d] = store_from_f32<T>((load_as_f32(x[d]) - mean) * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Dispatch rules, host-only so that they can be tested without a GPU
// ---------------------------------------------------------------------------------------------------------------------
enum class GemmRoute { Xmx, Fallback };

// The XMX kernel reads A (and row-major weights) with 2D block loads: 64-byte aligned bases, rows of at least 64 bytes and
// a multiple of 16 bytes for Xe2 lsc_load_2d (K % 8 == 0 for BF16), at most 2^24 bytes and rows. A thread computes 32
// outputs, so N must be a multiple of 32. The bias load requires 4-byte alignment, and ESIMD block_store defaults to OWORD
// (16-byte) alignment, so out must be 16-byte aligned. Any M works, and a K that is not a multiple of 16 reads zeros past
// the row end.
constexpr GemmRoute choose_gemm_route(uintptr_t a, uintptr_t w, uintptr_t bias, uintptr_t out, WeightLayout layout, int M,
                                      int N, int K) {
    constexpr int kMax = 1 << 24;
    const bool rows_ok = K >= 32 && K % 8 == 0 && K <= kMax / 2 && M <= kMax && (layout == WeightLayout::Vnni16 || N <= kMax);
    const bool aligned = a % 64 == 0 && w % 64 == 0 && bias % 4 == 0 && out % 16 == 0;
    return rows_ok && N % 32 == 0 && aligned ? GemmRoute::Xmx : GemmRoute::Fallback;
}

// The largest power of two up to `cap` that divides n: a local size that needs no idle work-items.
constexpr size_t local_size(size_t n, size_t cap) {
    size_t s = 1;
    while (s < cap && n % (s * 2) == 0) s *= 2;
    return s;
}

// The largest power of two up to `cap` whose padding leaves at most one work-item in eight idle.
constexpr size_t padded_local_size(size_t n, size_t cap) {
    size_t s = cap;
    while (s > 1 && (n + s - 1) / s * s - n > n / 8) s /= 2;
    return s;
}

// Thread grid of the XMX kernel: for wide outputs (col_tiles > 128, i.e. N > 4096), dim 0 walks output tiles and dim 1
// walks row tiles so every row of A passes over one band of up to 8 output tiles before moving on (avoids re-reading
// 128 MiB weights from DRAM, +43-60% on N=16384). For N <= 4096 (col_tiles <= 128), Wave-54's row-outer layout keeps
// all column WGs resident across BMG-G31's 32 Xe-cores (~76-85 TF/s).
struct GemmGrid {
    std::array<size_t, 2> global, local;
    bool col_outer = false;
};
constexpr GemmGrid gemm_grid(size_t row_tiles, size_t col_tiles) {
    if (col_tiles > 128) {
        const std::array<size_t, 2> local = {padded_local_size(col_tiles, 8), padded_local_size(row_tiles, 8)};
        return {{(col_tiles + local[0] - 1) / local[0] * local[0], (row_tiles + local[1] - 1) / local[1] * local[1]}, local, true};
    }
    const std::array<size_t, 2> local = {local_size(row_tiles, 8), local_size(col_tiles, 8)};
    return {{row_tiles, col_tiles}, local, false};
}

// 32 x 32 tiles give a small product few threads, each waiting for one load after another: N = 32 with M = 304 is 10 threads
// for the 2048 hardware threads of BMG-G31. Up to a quarter of the GPU, 16 x 16 tiles that hold several input tiles in
// flight are used instead. Both compute every output with the same chain of DPAS steps, so the results are bit-identical.
inline constexpr size_t kNarrowGemmMaxThreads = 512;
constexpr bool narrow_gemm(int M, int N) {
    return (static_cast<size_t>(M) + 31) / 32 * (static_cast<size_t>(N) / 32) <= kNarrowGemmMaxThreads;
}

// Grid of the elementwise kernels: one work-item per unit (8 elements or 1) of each row, so that an index never has to be
// divided. Short rows share a work-group. Only the units are padded.
struct RowGrid {
    std::array<size_t, 2> global, local;
};
constexpr RowGrid row_grid(size_t rows, size_t units, size_t cap = 64) {
    const size_t across = units <= cap ? units : padded_local_size(units, cap);
    return {{rows, (units + across - 1) / across * across}, {local_size(rows, std::bit_floor(cap / across)), across}};
}

// The elementwise kernels move 8 BF16 values per work-item when every group of 8 starts at a 16-byte boundary.
inline bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }
inline bool aligned16(const FrameParam& p) {
    return aligned16(p.values) && aligned16(p.table) && (p.rows == 1 || p.stride % 8 == 0);
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels, 128 GRF. No sub-group shuffles or broadcasts. No kernel has a barrier inside a loop.
// ---------------------------------------------------------------------------------------------------------------------
namespace gpu {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace syclex = sycl::ext::oneapi::experimental;
using bf = sycl::ext::oneapi::bfloat16;

inline constexpr int kSg = 16;
inline constexpr int kWg = 64;

struct SpmdKernel {
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>, syclex::sub_group_size<kSg>};
    }
};
struct EsimdKernel {
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template <Element T>
inline float activate(float v, Activation act) {
    const float x = round_as<T>(v);
    if (act == Activation::None) return x;
    return round_as<T>(0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + kGeluCubic * x * x * x))));
}

// Packs rows [first, first + count) of an [N][K] matrix. One work-item per DWORD of the packed tiles.
struct PackVnniKernel : SpmdKernel {
    const uint16_t* rows;       // the first row to pack
    uint16_t* dst;              // the whole packed matrix
    size_t tiles;
    int first, count, K;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_linear_id();
        const size_t total = tiles * 128;
        if (gid >= total) return;
        const size_t blocks = round_up16(K) / 16, tile = gid / 128;
        const int j = static_cast<int>(gid % 128);
        const int row = static_cast<int>(tile / blocks) * 16 + j % 16;
        const int k = static_cast<int>(tile % blocks) * 16 + j / 16 * 2;
        uint16_t* out = dst + (static_cast<size_t>(first / 16) * blocks + tile) * 256 + static_cast<size_t>(j) * 2;
        if (row < count) {
            const uint16_t* src = rows + static_cast<size_t>(row) * static_cast<size_t>(K);
            out[0] = k < K ? src[k] : uint16_t{0};
            out[1] = k + 1 < K ? src[k + 1] : uint16_t{0};
        } else {
            out[0] = uint16_t{0};
            out[1] = uint16_t{0};
        }
    }
};

// Rounds 16 values to T, applies the activation and stores them.
template <class T, Activation Act>
ESIMD_INLINE void store_activated(T* dst, es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
    constexpr bool narrow = std::is_same_v<T, uint16_t>;
    if constexpr (Act == Activation::GeluTanh) {
        if constexpr (narrow) v = es::convert<float>(es::simd<bf, 16>(es::convert<bf>(v)));
        const es::simd<float, 16> z = (v + v * kGeluCubic * v * v) * (2.0f * kSqrt2OverPi);
        // tanh(z / 2) = 1 - 2 / (exp(z) + 1). exp overflows to infinity and underflows to 0 where tanh is +-1.
        const es::simd<float, 16> e = es::exp(z) + 1.0f;
        const es::simd<float, 16> t = 1.0f - 2.0f / e;
        v = v * 0.5f * (t + 1.0f);
    }
    if constexpr (narrow) es::block_store<bf, 16>(reinterpret_cast<bf*>(dst), es::simd<bf, 16>(es::convert<bf>(v)));
    else es::block_store<float, 16>(dst, v);
}

// DPAS operand B for 16 outputs from n0 on and inputs [16 b, 16 b + 16). The sizes of 2D surfaces are minus-1 encoded.
template <WeightLayout Layout>
ESIMD_INLINE es::simd<bf, 256> load_weight_tile(const bf* w, int N, int K, int n0, int b) SYCL_ESIMD_FUNCTION {
    if constexpr (Layout == WeightLayout::Vnni16) {
        const size_t tile = static_cast<size_t>(n0 / 16) * static_cast<size_t>((K + 15) / 16) + static_cast<size_t>(b);
        es::simd<uint64_t, 64> raw = esx::lsc_block_load<uint64_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached,
                                                         esx::cache_hint::cached>(reinterpret_cast<const uint64_t*>(w + tile * 256));
        return es::simd<bf, 256>(raw.template bit_cast_view<bf>());
    } else {
        // The transposed DWORD load yields [8 input pairs][16 outputs][2], which is DPAS operand B.
        const unsigned row_bytes = static_cast<unsigned>(K) * 2u - 1u;
        es::simd<uint32_t, 128> pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
            reinterpret_cast<const uint32_t*>(w), row_bytes, static_cast<unsigned>(N) - 1u, row_bytes, b * 8, n0);
        return pairs.template bit_cast_view<bf>();
    }
}

// How many input tiles ahead of the DPAS the GEMM kernels prefetch. Even, because a cache line of a row holds two input
// tiles; 0 turns prefetching off. Wave-58B Card-4 profiling showed lsc_prefetch_2d inside the main 32x32 loop regressed
// Stage B ff_dn 2.75x and ff_up 1.97x by flooding the LSU queue / evicting live lines, so keep it off (0).
inline constexpr int kPrefetchTiles = 0;
static_assert(kPrefetchTiles >= 0 && kPrefetchTiles % 2 == 0);

// Brings input tiles b and b + 1 of `Rows` rows of A and `Cols` outputs of the weights into L1. Takes no registers beyond the
// message headers. b must be even. Tiles past K are skipped: packed weights may end there.
template <WeightLayout Layout, int Rows, int Cols>
ESIMD_INLINE void prefetch_tiles(const bf* a, const bf* w, int M, int N, int K, int m0, int n0, int b) SYCL_ESIMD_FUNCTION {
    constexpr auto kHint = esx::cache_hint::cached;
    const int blocks = (K + 15) / 16;
    if (b >= blocks) return;
    const unsigned row_bytes = static_cast<unsigned>(K) * 2u - 1u;
    esx::lsc_prefetch_2d<uint32_t, 16, Rows, 1, kHint, kHint>(reinterpret_cast<const uint32_t*>(a), row_bytes,
                                                              static_cast<unsigned>(M) - 1u, row_bytes, b * 8, m0);
    if constexpr (Layout == WeightLayout::RowMajor) {
        esx::lsc_prefetch_2d<uint32_t, 16, Cols, 1, kHint, kHint>(reinterpret_cast<const uint32_t*>(w), row_bytes,
                                                                  static_cast<unsigned>(N) - 1u, row_bytes, b * 8, n0);
    } else {
        const size_t tile_row = static_cast<size_t>(blocks) * 256;
        const bf* tile = w + static_cast<size_t>(n0 / 16) * tile_row + static_cast<size_t>(b) * 256;
#pragma unroll
        for (int c = 0; c < Cols / 16; ++c) {
            esx::lsc_prefetch<uint64_t, 64, esx::lsc_data_size::default_size, kHint, kHint>(reinterpret_cast<const uint64_t*>(tile));
            if (b + 1 < blocks)
                esx::lsc_prefetch<uint64_t, 64, esx::lsc_data_size::default_size, kHint, kHint>(
                    reinterpret_cast<const uint64_t*>(tile + 256));
            if (c + 1 < Cols / 16) tile += tile_row;
        }
    }
}

// One thread computes 32 rows by 32 outputs, register-blocked: per 16 inputs it loads one A tile and two weight tiles and
// issues 8 DPAS. That is 64 GRF of accumulators, 16 of A and 16 of weights, which leaves no room for a second set of tiles;
// prefetching overlaps the memory latency with the DPAS instead. gemm_grid() lays out the threads.
template <class Out, Activation Act, WeightLayout Layout>
struct XmxGemmKernel : EsimdKernel {
    static constexpr int RB = 4, CB = 2, kRows = 8 * RB, kCols = 16 * CB;
    const bf* a;
    const bf* w;
    const bf* bias;
    Out* out;
    int M, N, K;
    int col_outer;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int row_tile = static_cast<int>(col_outer ? it.get_global_id(1) : it.get_global_id(0));
        const int col_tile = static_cast<int>(col_outer ? it.get_global_id(0) : it.get_global_id(1));
        const int n0 = col_tile * kCols, m0 = row_tile * kRows;
        if (m0 >= M || n0 >= N) return;
        const int blocks = (K + 15) / 16;
        const unsigned row_bytes = static_cast<unsigned>(K) * 2u - 1u;      // 2D surfaces are minus-1 encoded

        es::simd<float, 128 * RB * CB> acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            if constexpr (kPrefetchTiles > 0)
                if (b % 2 == 0) prefetch_tiles<Layout, kRows, kCols>(a, w, M, N, K, m0, n0, b + kPrefetchTiles);
            // Rows past M and inputs past K read as zero.
            es::simd<bf, 128 * RB> at = esx::lsc_load_2d<bf, 16, kRows, 1, false, false>(
                a, row_bytes, static_cast<unsigned>(M) - 1u, row_bytes, b * 16, m0);
#pragma unroll
            for (int c = 0; c < CB; ++c) {
                const es::simd<bf, 256> wt = load_weight_tile<Layout>(w, N, K, n0 + c * 16, b);
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const es::simd<bf, 128> rows = at.template select<128, 1>(r * 128);
                    es::simd<float, 128> s = acc.template select<128, 1>((r * CB + c) * 128);
                    s = xmx::dpas<8, 8, float>(s, wt, rows);
                    acc.template select<128, 1>((r * CB + c) * 128) = s;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < CB; ++c) {
            es::simd<float, 16> add = 0.0f;
            if (bias) add = es::convert<float>(es::simd<bf, 16>(es::block_load<bf, 16>(bias + n0 + c * 16)));
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (m0 + r >= M) break;
                const es::simd<float, 16> v = acc.template select<16, 1>((r / 8 * CB + c) * 128 + r % 8 * 16);
                store_activated<Out, Act>(out + static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + n0 + c * 16, v + add);
            }
        }
    }
};

// The same product in tiles of 16 rows by 16 outputs, for the sizes narrow_gemm() picks. The smaller accumulators (16 GRF)
// leave room to load four input tiles at once (32 GRF of A, 32 of weights), so a thread waits for memory once per 64 inputs.
template <class Out, Activation Act, WeightLayout Layout>
struct XmxGemmNarrowKernel : EsimdKernel {
    static constexpr int RB = 2, KB = 4, kRows = 8 * RB, kCols = 16;
    const bf* a;
    const bf* w;
    const bf* bias;
    Out* out;
    int M, N, K;
    int col_outer;

    // Adds inputs [16 b, 16 (b + NB)), in order: the chain of every output is the one XmxGemmKernel computes.
    template <int NB>
    ESIMD_INLINE void accumulate(es::simd<float, 128 * RB>& acc, int m0, int n0, int b) const SYCL_ESIMD_FUNCTION {
        constexpr int kPair = NB > 1 ? 2 : 1;                               // a 2D load returns up to 64 bytes per row
        const unsigned row_bytes = static_cast<unsigned>(K) * 2u - 1u;
        es::simd<bf, 128 * RB * NB> at;                                     // [NB][16 rows][16 inputs]
#pragma unroll
        for (int i = 0; i < NB; i += kPair)
            at.template select<128 * RB * kPair, 1>(i * 128 * RB) = esx::lsc_load_2d<bf, 16, kRows, kPair, false, false>(
                a, row_bytes, static_cast<unsigned>(M) - 1u, row_bytes, (b + i) * 16, m0);
        es::simd<bf, 256 * NB> wt;
#pragma unroll
        for (int i = 0; i < NB; ++i) wt.template select<256, 1>(i * 256) = load_weight_tile<Layout>(w, N, K, n0, b + i);
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const es::simd<bf, 256> tile = wt.template select<256, 1>(i * 256);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const es::simd<bf, 128> rows = at.template select<128, 1>((i * RB + r) * 128);
                es::simd<float, 128> s = acc.template select<128, 1>(r * 128);
                s = xmx::dpas<8, 8, float>(s, tile, rows);
                acc.template select<128, 1>(r * 128) = s;
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int row_tile = static_cast<int>(col_outer ? it.get_global_id(1) : it.get_global_id(0));
        const int col_tile = static_cast<int>(col_outer ? it.get_global_id(0) : it.get_global_id(1));
        const int n0 = col_tile * kCols, m0 = row_tile * kRows;
        if (m0 >= M || n0 >= N) return;
        const int blocks = (K + 15) / 16;

        es::simd<float, 128 * RB> acc = 0.0f;
        int b = 0;
        for (; b + KB <= blocks; b += KB) {
            if constexpr (kPrefetchTiles > 0) {
#pragma unroll
                for (int i = 0; i < KB; i += 2) prefetch_tiles<Layout, kRows, kCols>(a, w, M, N, K, m0, n0, b + 2 * KB + i);
            }
            accumulate<KB>(acc, m0, n0, b);
        }
        for (; b < blocks; ++b) accumulate<1>(acc, m0, n0, b);

        es::simd<float, 16> add = 0.0f;
        if (bias) add = es::convert<float>(es::simd<bf, 16>(es::block_load<bf, 16>(bias + n0)));
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (m0 + r >= M) break;
            const es::simd<float, 16> v = acc.template select<16, 1>(r * 16);
            store_activated<Out, Act>(out + static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + n0, v + add);
        }
    }
};

// Any M, N, K and alignment. One sub-group computes 8 rows by 4 outputs; lane i sums inputs i, i + 16, ...
template <class Out, WeightLayout Layout>
struct SpmdGemmKernel : SpmdKernel {
    static constexpr int MT = 8, NT = 4, kSubGroups = kWg / kSg;
    const uint16_t* a;
    const uint16_t* w;
    const uint16_t* bias;
    Out* out;
    int M, N, K;
    Activation act;

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m0 = static_cast<int>(it.get_group(0)) * MT;
        const int n0 = (static_cast<int>(it.get_group(1)) * kSubGroups + static_cast<int>(sg.get_group_linear_id())) * NT;
        if (n0 >= N) return;
        // Tiles past the last row or output repeat the last one and drop the result, so the loops stay constant.
        float acc[MT][NT] = {};
        for (int k = lane; k < K; k += kSg) {
            float av[MT], wv[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i)
                av[i] = bf16_to_f32(a[weight_index(WeightLayout::RowMajor, sycl::min(m0 + i, M - 1), k, K)]);
#pragma unroll
            for (int j = 0; j < NT; ++j) wv[j] = bf16_to_f32(w[weight_index(Layout, sycl::min(n0 + j, N - 1), k, K)]);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) acc[i][j] = sycl::fma(av[i], wv[j], acc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                float v = sycl::reduce_over_group(sg, acc[i][j], sycl::plus<float>());
                if (lane != 0 || m0 + i >= M || n0 + j >= N) continue;
                if (bias) v += bf16_to_f32(bias[n0 + j]);
                out[static_cast<size_t>(m0 + i) * static_cast<size_t>(N) + static_cast<size_t>(n0 + j)] =
                    store_from_f32<Out>(activate<Out>(v, act));
            }
    }
};

// One thread owns one head of 8 queries and walks the keys 16 at a time with an online FP32 softmax. K and V come straight
// from memory through the transposing and the VNNI-packing 2D loads. HD = 128 keeps its queries in SLM (2 KiB per thread,
// written and read by the same thread) so that the 64 GRF of accumulators leave room.
template <int HD, class Out, bool Gated>
struct BidirAttnKernel : EsimdKernel {
    static_assert(HD == 64 || HD == 128);
    static constexpr int BQ = 8, BK = 16, kTiles = HD / 16;
    static constexpr bool kSlmQuery = HD == 128;
    static constexpr int kMaxLocal = 8;
    static constexpr uint32_t kSlmBytes = kSlmQuery ? kMaxLocal * kTiles * 128 * 2 : 0;
    static_assert(kSlmBytes <= 32 * 1024);

    const bf *q, *k, *v, *gate;
    Out* out;
    int M_q, M_k, heads;
    float scale, gate_scale;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (kSlmQuery) es::slm_init<kSlmBytes>();
        const int m0 = static_cast<int>(it.get_global_id(0)) * BQ, head = static_cast<int>(it.get_global_id(1));
        if (m0 >= M_q) return;      // a block that only pads the last work-group
        const uint32_t slm = static_cast<uint32_t>(it.get_local_id(0)) * (kTiles * 256);
        const unsigned row_bytes = static_cast<unsigned>(heads * HD) * 2u - 1u;
        const unsigned q_last = static_cast<unsigned>(M_q) - 1u, k_last = static_cast<unsigned>(M_k) - 1u;
        const bf* qh = q + head * HD;
        const bf* kh = k + head * HD;
        const bf* vh = v + head * HD;

        [[maybe_unused]] es::simd<bf, kSlmQuery ? 128 : 128 * kTiles> query;
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const es::simd<bf, 128> tile =
                esx::lsc_load_2d<bf, 16, 8, 1, false, false>(qh, row_bytes, q_last, row_bytes, t * 16, m0);
            if constexpr (kSlmQuery) es::slm_block_store<bf, 128>(slm + static_cast<uint32_t>(t) * 256, tile);
            else query.template select<128, 1>(t * 128) = tile;
        }

        constexpr float kLowest = -1.0e38f;
        es::simd<float, 128 * kTiles> acc = 0.0f;
        es::simd<float, BQ> top = kLowest, sum = 0.0f;
        const es::simd<int32_t, BK> lanes(0, 1);

        for (int k0 = 0; k0 < M_k; k0 += BK) {
            es::simd<float, 128> score = 0.0f;
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                es::simd<uint32_t, 128> pairs = esx::lsc_load_2d<uint32_t, 8, BK, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(kh), row_bytes, k_last, row_bytes, t * 8, k0);
                const es::simd<bf, 256> kt = pairs.template bit_cast_view<bf>();
                es::simd<bf, 128> qt;
                if constexpr (kSlmQuery) qt = es::slm_block_load<bf, 128>(slm + static_cast<uint32_t>(t) * 256);
                else qt = query.template select<128, 1>(t * 128);
                score = xmx::dpas<8, 8, float>(score, kt, qt);
            }

            const es::simd_mask<BK> past_end = lanes + k0 >= M_k;
            es::simd<float, 128> prob;
            es::simd<float, BQ> keep;
#pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, BK> s = score.template select<BK, 1>(r * BK);
                s = s * scale;
                s.merge(kLowest, past_end);
                const float before = top[r];
                const float largest = es::hmax<float>(s);
                const float now = largest > before ? largest : before;
                const float shrink = now == before ? 1.0f : static_cast<float>(es::exp(before - now));
                es::simd<float, BK> p = es::exp(s - now);
                p.merge(0.0f, past_end);
                const float total = es::reduce<float>(p, std::plus<>());
                sum[r] = sum[r] * shrink + total;
                top[r] = now;
                keep[r] = shrink;
                prob.template select<BK, 1>(r * BK) = p;
            }
            if ((keep != 1.0f).any()) {
#pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = keep[r];
#pragma unroll
                    for (int t = 0; t < kTiles; ++t) acc.template select<16, 1>(t * 128 + r * 16) *= f;
                }
            }

            // Two BF16 parts carry 16 bits of each probability; one part alone would lose about 0.2% per term.
            const es::simd<bf, 128> p_hi = es::convert<bf>(prob);
            prob -= es::convert<float>(p_hi);
            const es::simd<bf, 128> p_lo = es::convert<bf>(prob);
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                const es::simd<bf, 256> vt =
                    esx::lsc_load_2d<bf, 16, BK, 1, false, true>(vh, row_bytes, k_last, row_bytes, t * 16, k0);
                es::simd<float, 128> s = acc.template select<128, 1>(t * 128);
                s = xmx::dpas<8, 8, float>(s, vt, p_hi);
                s = xmx::dpas<8, 8, float>(s, vt, p_lo);
                acc.template select<128, 1>(t * 128) = s;
            }
        }

        es::simd<float, BQ> factor = 1.0f;
        if constexpr (Gated) {
            const es::simd<uint32_t, BQ> row(0u, 1u);
            const es::simd_mask<BQ> live = row < static_cast<uint32_t>(M_q - m0);
            const es::simd<uint32_t, BQ> offset = row * static_cast<uint32_t>(heads * 2);
            const es::simd<uint16_t, BQ> zero = uint16_t{0};
            const uint16_t* first = reinterpret_cast<const uint16_t*>(gate) + static_cast<size_t>(m0) * static_cast<size_t>(heads) + head;
            es::simd<uint16_t, BQ> bits = es::gather<uint16_t, BQ>(first, offset, live, zero);
            const es::simd<float, BQ> logit = es::convert<float>(es::simd<bf, BQ>(bits.template bit_cast_view<bf>()));
            const es::simd<float, BQ> e = es::exp(es::simd<float, BQ>(logit * -1.0f)) + 1.0f;
            factor = narrow<BQ>(narrow<BQ>(1.0f / e) * gate_scale);
        }
#pragma unroll
        for (int r = 0; r < BQ; ++r) {
            if (m0 + r >= M_q) break;
            const float sr = static_cast<float>(sum[r]);
            const float inv = (sr > 0.0f && sr <= 3.4e38f) ? (1.0f / sr) : 0.0f;
            const float f = factor[r];
            Out* row = out + (static_cast<size_t>(m0 + r) * static_cast<size_t>(heads) + head) * HD;
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                es::simd<float, 16> x = acc.template select<16, 1>(t * 128 + r * 16);
                x = narrow<16>(x * inv);
                store_activated<Out, Activation::None>(row + t * 16, x * f);
            }
        }
    }

    // round_as<Out> for a vector.
    template <int W>
    static ESIMD_INLINE es::simd<float, W> narrow(es::simd<float, W> x) SYCL_ESIMD_FUNCTION {
        if constexpr (std::is_same_v<Out, uint16_t>) return es::convert<float>(es::simd<bf, W>(es::convert<bf>(x)));
        else return x;
    }
};

// 8 BF16 values per work-item in one 16-byte access. p must be 16-byte aligned. The wide paths below apply the same
// expressions to each element as the scalar ones, so both give the same bits.
inline constexpr int kWide = 8;

// UB-free 128-bit load/store via __may_alias__ so icpx emits one OWORD access without strict-aliasing violations.
// (Little-endian: low 16 bits of lane i are element 2*i, high 16 bits are element 2*i+1.)
using WideBf16Alias = uint32_t __attribute__((__may_alias__, __vector_size__(16), __aligned__(16)));

inline void load_wide(const uint16_t* p, float (&v)[kWide]) {
    const WideBf16Alias u = *reinterpret_cast<const WideBf16Alias*>(__builtin_assume_aligned(p, 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = u[i];
        v[2 * i] = bf16_to_f32(static_cast<uint16_t>(w));
        v[2 * i + 1] = bf16_to_f32(static_cast<uint16_t>(w >> 16));
    }
}

inline void store_wide(uint16_t* p, const float (&v)[kWide]) {
    WideBf16Alias u{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = static_cast<uint32_t>(f32_to_bf16(v[2 * i])) |
               (static_cast<uint32_t>(f32_to_bf16(v[2 * i + 1])) << 16);
    }
    *reinterpret_cast<WideBf16Alias*>(__builtin_assume_aligned(p, 16)) = u;
}

// FrameParam::at() for elements d .. d + 7.
inline void load_wide(const FrameParam& p, size_t row, int d, float (&v)[kWide]) {
    load_wide(p.values + row * p.stride + static_cast<size_t>(d), v);
    if (!p.table) return;
    float t[kWide];
    load_wide(p.table + d, t);
#pragma unroll
    for (int i = 0; i < kWide; ++i) v[i] = round_as<uint16_t>(t[i] + v[i]);
}

// The row of p that `token` reads; divides only when it has to, and then in 32 bits.
inline size_t param_row(const FrameParam& p, uint32_t token) {
    if (p.rows == 1) return 0;
    return p.tokens_per_row == 1 ? token : token / static_cast<uint32_t>(p.tokens_per_row);
}

// Dimension 0 walks the vectors, dimension 1 the units of a vector: 8 pairs when `wide`, else one.
template <class T, class Table>
struct RopeKernel : SpmdKernel {
    T* x;
    const Table* cos;
    const Table* sin;
    int half;                   // head_dim / 2
    int units;
    bool wide;

    void operator()(sycl::nd_item<2> it) const {
        const int unit = static_cast<int>(it.get_global_id(1));
        if (unit >= units) return;
        const size_t at = it.get_global_id(0) * static_cast<size_t>(half);
        T* row = x + 2 * at;
        if constexpr (std::is_same_v<T, uint16_t> && std::is_same_v<Table, uint16_t>) {
            if (wide) {
                const size_t first = static_cast<size_t>(unit) * kWide;
                float a[kWide], b[kWide], c[kWide], s[kWide], lo[kWide], hi[kWide];
                load_wide(row + first, a);
                load_wide(row + half + first, b);
                load_wide(cos + at + first, c);
                load_wide(sin + at + first, s);
#pragma unroll
                for (int i = 0; i < kWide; ++i) {
                    lo[i] = round_as<Table>(c[i] * a[i]) - round_as<Table>(s[i] * b[i]);
                    hi[i] = round_as<Table>(s[i] * a[i]) + round_as<Table>(c[i] * b[i]);
                }
                store_wide(row + first, lo);
                store_wide(row + half + first, hi);
                return;
            }
        }
        T* lo = row + unit;
        const float a = load_as_f32(lo[0]), b = load_as_f32(lo[half]);
        const float c = load_as_f32(cos[at + static_cast<size_t>(unit)]), s = load_as_f32(sin[at + static_cast<size_t>(unit)]);
        lo[0] = store_from_f32<T>(round_as<Table>(c * a) - round_as<Table>(s * b));
        lo[half] = store_from_f32<T>(round_as<Table>(s * a) + round_as<Table>(c * b));
    }
};

// Work-item i sums elements i, i + kWg, ... in order. That split and the reduction over the kWg partial sums decide how the
// sum rounds, so neither the work-group size nor the stride may change without changing outputs. The loads are issued 16 at a
// time, which costs one memory latency per 16 terms instead of one per term.
template <class T>
inline float inverse_rms(const sycl::nd_item<1>& it, const T* x, int dim, float eps) {
    constexpr int kAhead = 16;
    float s = 0.0f;
    int d = static_cast<int>(it.get_local_linear_id());
    for (; d + (kAhead - 1) * kWg < dim; d += kAhead * kWg) {
        float v[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) v[i] = load_as_f32(x[d + i * kWg]);
#pragma unroll
        for (int i = 0; i < kAhead; ++i) s = sycl::fma(v[i], v[i], s);
    }
    for (; d < dim; d += kWg) {
        const float v = load_as_f32(x[d]);
        s = sycl::fma(v, v, s);
    }
    s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
    return sycl::rsqrt(s * (1.0f / static_cast<float>(dim)) + eps);
}

// One work-group per token. The second read of x hits the L1 that inverse_rms() just filled.
template <class T>
struct RmsNormKernel : SpmdKernel {
    const T* x;
    const uint16_t* weight;
    T* out;
    int dim;
    float eps;
    bool wide;

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_group(0) * static_cast<size_t>(dim);
        const float inv = inverse_rms(it, x + base, dim, eps);
        if constexpr (std::is_same_v<T, uint16_t>) {
            if (wide) {
                for (int d = static_cast<int>(it.get_local_linear_id()) * kWide; d < dim; d += kWg * kWide) {
                    float v[kWide], g[kWide] = {};
                    load_wide(x + base + static_cast<size_t>(d), v);
                    if (weight) load_wide(weight + d, g);
#pragma unroll
                    for (int i = 0; i < kWide; ++i) v[i] = v[i] * inv * (weight ? g[i] : 1.0f);
                    store_wide(out + base + static_cast<size_t>(d), v);
                }
                return;
            }
        }
        for (int d = static_cast<int>(it.get_local_linear_id()); d < dim; d += kWg)
            out[base + static_cast<size_t>(d)] = store_from_f32<T>(load_as_f32(x[base + static_cast<size_t>(d)]) * inv *
                                                                   (weight ? bf16_to_f32(weight[d]) : 1.0f));
    }
};

template <class T, bool Normalize>
struct AdaLnKernel : SpmdKernel {
    const T* x;
    T* out;
    FrameParam scale, shift;
    int dim;
    float eps;
    bool wide;

    void operator()(sycl::nd_item<1> it) const {
        const size_t token = it.get_group(0), base = token * static_cast<size_t>(dim);
        const size_t sc = param_row(scale, static_cast<uint32_t>(token)), sh = param_row(shift, static_cast<uint32_t>(token));
        float inv = 1.0f;
        if constexpr (Normalize) inv = inverse_rms(it, x + base, dim, eps);
        if constexpr (std::is_same_v<T, uint16_t>) {
            if (wide) {
                for (int d = static_cast<int>(it.get_local_linear_id()) * kWide; d < dim; d += kWg * kWide) {
                    float v[kWide], a[kWide], b[kWide];
                    load_wide(x + base + static_cast<size_t>(d), v);
                    load_wide(scale, sc, d, a);
                    load_wide(shift, sh, d, b);
#pragma unroll
                    for (int i = 0; i < kWide; ++i) v[i] = modulate<T>(round_as<T>(v[i] * inv), a[i], b[i]);
                    store_wide(out + base + static_cast<size_t>(d), v);
                }
                return;
            }
        }
        for (int d = static_cast<int>(it.get_local_linear_id()); d < dim; d += kWg) {
            const float v = round_as<T>(load_as_f32(x[base + static_cast<size_t>(d)]) * inv);
            out[base + static_cast<size_t>(d)] = store_from_f32<T>(modulate<T>(v, scale.at(sc, d), shift.at(sh, d)));
        }
    }
};

// The dimensions walk the gate rows, the tokens of a row, and the units of a token: 8 elements when `wide`, else one.
template <class T, bool RoundProduct>
struct GatedAddKernel : SpmdKernel {
    T* x;
    const T* y;
    FrameParam gate;
    int dim, units;
    bool wide;

    void operator()(sycl::nd_item<3> it) const {
        const int unit = static_cast<int>(it.get_global_id(2));
        if (unit >= units) return;
        const size_t row = it.get_global_id(0);
        const size_t base = (row * static_cast<size_t>(gate.tokens_per_row) + it.get_global_id(1)) * static_cast<size_t>(dim);
        if constexpr (std::is_same_v<T, uint16_t>) {
            if (wide) {
                const int d = unit * kWide;
                float v[kWide], p[kWide], g[kWide];
                load_wide(x + base + static_cast<size_t>(d), v);
                load_wide(y + base + static_cast<size_t>(d), p);
                load_wide(gate, row, d, g);
#pragma unroll
                for (int i = 0; i < kWide; ++i) {
                    p[i] = p[i] * g[i];
                    if constexpr (RoundProduct) p[i] = round_as<T>(p[i]);
                    v[i] = v[i] + p[i];
                }
                store_wide(x + base + static_cast<size_t>(d), v);
                return;
            }
        }
        const size_t i = base + static_cast<size_t>(unit);
        float p = load_as_f32(y[i]) * gate.at(row, unit);
        if constexpr (RoundProduct) p = round_as<T>(p);
        x[i] = store_from_f32<T>(load_as_f32(x[i]) + p);
    }
};

template <class T>
struct GeluKernel : SpmdKernel {
    const T* x;
    T* out;
    const uint16_t* bias;
    size_t total, dim;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        const float v = load_as_f32(x[i]) + (bias ? bf16_to_f32(bias[i % dim]) : 0.0f);
        out[i] = store_from_f32<T>(activate<T>(v, Activation::GeluTanh));
    }
};

template <class T>
struct SiluKernel : SpmdKernel {
    const T* x;
    T* out;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        const float v = load_as_f32(x[i]);
        out[i] = store_from_f32<T>(v / (1.0f + sycl::exp(-v)));
    }
};

// One work-group per token.
template <class T>
struct LayerNormKernel : SpmdKernel {
    const T* x;
    T* out;
    int dim;
    float eps;

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_group(0) * static_cast<size_t>(dim);
        const int lane = static_cast<int>(it.get_local_linear_id());
        const float per_dim = 1.0f / static_cast<float>(dim);
        float sum = 0.0f, square = 0.0f;
        for (int d = lane; d < dim; d += kWg) sum += load_as_f32(x[base + static_cast<size_t>(d)]);
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) * per_dim;
        for (int d = lane; d < dim; d += kWg) {
            const float v = load_as_f32(x[base + static_cast<size_t>(d)]) - mean;
            square = sycl::fma(v, v, square);
        }
        square = sycl::reduce_over_group(it.get_group(), square, sycl::plus<float>());
        const float inv = sycl::rsqrt(square * per_dim + eps);
        for (int d = lane; d < dim; d += kWg)
            out[base + static_cast<size_t>(d)] = store_from_f32<T>((load_as_f32(x[base + static_cast<size_t>(d)]) - mean) * inv);
    }
};

inline void check_queue(const sycl::queue& q) { detail::require(q.is_in_order(), "the queue must be in-order"); }

template <class Kernel, class Out>
sycl::event submit_gemm_tiles(sycl::queue& q, const uint16_t* a, const uint16_t* w, const uint16_t* bias, Out* out, int M,
                              int N, int K) {
    const size_t rows = (static_cast<size_t>(M) + Kernel::kRows - 1) / Kernel::kRows;
    const size_t cols = static_cast<size_t>(N / Kernel::kCols);
    const GemmGrid grid = gemm_grid(rows, cols);
    const sycl::nd_range<2> range({grid.global[0], grid.global[1]}, {grid.local[0], grid.local[1]});
    return q.parallel_for(range, Kernel{{}, reinterpret_cast<const bf*>(a), reinterpret_cast<const bf*>(w),
                                        reinterpret_cast<const bf*>(bias), out, M, N, K, grid.col_outer ? 1 : 0});
}

// The narrow kernel is built only for plain BF16 output, which keeps it to one kernel per weight layout.
template <class Out, Activation Act, WeightLayout Layout>
sycl::event submit_xmx_gemm(sycl::queue& q, const uint16_t* a, const uint16_t* w, const uint16_t* bias, Out* out, int M,
                            int N, int K) {
    if constexpr (Act == Activation::None && std::is_same_v<Out, uint16_t>)
        if (narrow_gemm(M, N)) return submit_gemm_tiles<XmxGemmNarrowKernel<Out, Act, Layout>>(q, a, w, bias, out, M, N, K);
    return submit_gemm_tiles<XmxGemmKernel<Out, Act, Layout>>(q, a, w, bias, out, M, N, K);
}

template <class Out, WeightLayout Layout>
sycl::event submit_gemm(sycl::queue& q, const uint16_t* a, const uint16_t* w, const uint16_t* bias, Out* out, int M, int N,
                        int K, Activation act, GemmRoute route) {
    if (route == GemmRoute::Xmx)
        return act == Activation::GeluTanh
                   ? submit_xmx_gemm<Out, Activation::GeluTanh, Layout>(q, a, w, bias, out, M, N, K)
                   : submit_xmx_gemm<Out, Activation::None, Layout>(q, a, w, bias, out, M, N, K);
    using Kernel = SpmdGemmKernel<Out, Layout>;
    constexpr size_t cols = Kernel::kSubGroups * Kernel::NT;
    const size_t gm = (static_cast<size_t>(M) + Kernel::MT - 1) / Kernel::MT, gn = (static_cast<size_t>(N) + cols - 1) / cols;
    return q.parallel_for(sycl::nd_range<2>({gm, gn * kWg}, {1, kWg}), Kernel{{}, a, w, bias, out, M, N, K, act});
}

} // namespace gpu

// Packs rows [first, first + count) of an [N][K] matrix into dst, which holds the whole packed matrix. `rows` points at row
// `first`. Lets a loader stream a matrix through a small staging buffer: first must be a multiple of 16, and count too
// except at the end.
inline sycl::event launch_pack_bf16_vnni(sycl::queue& q, const uint16_t* rows, uint16_t* dst, int first, int count, int N,
                                         int K) {
    gpu::check_queue(q);
    detail::check_extent(N, K);
    detail::require(rows && dst && first >= 0 && first % 16 == 0 && count > 0 && first < N && count <= N - first &&
                        (count % 16 == 0 || count == N - first),
                    "bad row range to pack");
    const size_t src_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(count), static_cast<size_t>(K), "pack src overflow"), sizeof(uint16_t), "pack src bytes overflow");
    const size_t dst_bytes = detail::checked_mul_sz(weight_elements(WeightLayout::Vnni16, N, K), sizeof(uint16_t), "pack dst bytes overflow");
    detail::require(!detail::ranges_overlap(rows, src_bytes, dst, dst_bytes), "pack source and destination overlap");
    const size_t tiles = round_up16(count) / 16 * (round_up16(K) / 16);
    const size_t total = tiles * 128;
    const size_t grid = (total + gpu::kWg - 1) / gpu::kWg * gpu::kWg;
    return q.parallel_for(sycl::nd_range<1>(grid, gpu::kWg), gpu::PackVnniKernel{{}, rows, dst, tiles, first, count, K});
}

// See cpu_bf16_gemm. out must not overlap a, w, or bias. choose_gemm_route() decides between the XMX kernel and the fallback.
template <Element Out>
sycl::event launch_bf16_xmx_gemm(sycl::queue& q, const uint16_t* a, Bf16Weights w, const uint16_t* bias, Out* out, int M,
                                 int N, int K, Activation act = Activation::None) {
    gpu::check_queue(q);
    detail::check_extent(M, N);
    detail::check_extent(M, K);
    detail::require(a && w.data && out, "null matrix");
    const size_t a_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(K), "gemm a overflow"), sizeof(uint16_t), "gemm a bytes overflow");
    const size_t w_bytes = detail::checked_mul_sz(weight_elements(w.layout, N, K), sizeof(uint16_t), "gemm w bytes overflow");
    const size_t out_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N), "gemm out overflow"), sizeof(Out), "gemm out bytes overflow");
    detail::require(!detail::ranges_overlap(a, a_bytes, out, out_bytes), "gemm output overlaps input A");
    detail::require(!detail::ranges_overlap(w.data, w_bytes, out, out_bytes), "gemm output overlaps weights");
    if (bias)
        detail::require(!detail::ranges_overlap(bias, static_cast<size_t>(N) * sizeof(uint16_t), out, out_bytes),
                        "gemm output overlaps bias");
    const GemmRoute route = choose_gemm_route(reinterpret_cast<uintptr_t>(a), reinterpret_cast<uintptr_t>(w.data),
                                              reinterpret_cast<uintptr_t>(bias), reinterpret_cast<uintptr_t>(out), w.layout,
                                              M, N, K);
    return w.layout == WeightLayout::Vnni16
               ? gpu::submit_gemm<Out, WeightLayout::Vnni16>(q, a, w.data, bias, out, M, N, K, act, route)
               : gpu::submit_gemm<Out, WeightLayout::RowMajor>(q, a, w.data, bias, out, M, N, K, act, route);
}

// See cpu_bidir_attn. Head dimensions 64 and 128; q, k and v must be 64-byte aligned, out must be 16-byte aligned.
// out must not overlap q, k, v, or gate_logits.
template <Element Out>
sycl::event launch_bidir_attn(sycl::queue& q, const uint16_t* query, const uint16_t* key, const uint16_t* value,
                              const uint16_t* gate_logits, Out* out, int M_q, int M_k, int heads, int head_dim,
                              float gate_scale = 1.0f) {
    gpu::check_queue(q);
    detail::check_heads(M_q, heads, head_dim);
    detail::check_heads(M_k, heads, head_dim);
    detail::require(head_dim == 64 || head_dim == 128, "the attention kernel supports head dimensions 64 and 128");
    detail::require(query && key && value && out, "null attention buffer");
    detail::require(std::isfinite(gate_scale), "attention gate_scale must be finite");
    const size_t inner = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t q_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), inner, "attn q overflow"), sizeof(uint16_t), "attn q bytes overflow");
    const size_t kv_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_k), inner, "attn kv overflow"), sizeof(uint16_t), "attn kv bytes overflow");
    const size_t out_bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), inner, "attn out overflow"), sizeof(Out), "attn out bytes overflow");
    detail::require(!detail::ranges_overlap(out, out_bytes, query, q_bytes) &&
                    !detail::ranges_overlap(out, out_bytes, key, kv_bytes) &&
                    !detail::ranges_overlap(out, out_bytes, value, kv_bytes),
                    "attention output overlaps Q, K, or V");
    if (gate_logits)
        detail::require(!detail::ranges_overlap(out, out_bytes, gate_logits,
                                                detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(M_q), static_cast<size_t>(heads), "attn gate overflow"), sizeof(uint16_t), "attn gate bytes overflow")),
                        "attention output overlaps gate logits");
    const uintptr_t bases = reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(key) | reinterpret_cast<uintptr_t>(value);
    detail::require(bases % 64 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0,
                    "attention inputs must be 64-byte aligned, the output 16-byte aligned");
    detail::require(M_q <= (1 << 24) && M_k <= (1 << 24) && static_cast<int64_t>(heads) * head_dim <= (1 << 23),
                    "attention input is too large for a 2D load");
    const auto submit = [&]<int HD, bool Gated>() {
        using Kernel = gpu::BidirAttnKernel<HD, Out, Gated>;
        using gpu::bf;
        const size_t blocks = (static_cast<size_t>(M_q) + Kernel::BQ - 1) / Kernel::BQ;
        // The threads of a work-group share one head's K and V in L1. The grid is padded to whole groups, because an odd block
        // count has no other divisor than 1 (19348 queries are 2419 blocks). Threads are independent: the grouping changes no bits.
        const size_t wg = std::min<size_t>(blocks, Kernel::kMaxLocal);
        const sycl::nd_range<2> range({(blocks + wg - 1) / wg * wg, static_cast<size_t>(heads)}, {wg, 1});
        return q.parallel_for(range, Kernel{{}, reinterpret_cast<const bf*>(query), reinterpret_cast<const bf*>(key),
                                            reinterpret_cast<const bf*>(value), reinterpret_cast<const bf*>(gate_logits), out,
                                            M_q, M_k, heads, 1.0f / std::sqrt(static_cast<float>(HD)), gate_scale});
    };
    if (head_dim == 64) return gate_logits ? submit.template operator()<64, true>() : submit.template operator()<64, false>();
    return gate_logits ? submit.template operator()<128, true>() : submit.template operator()<128, false>();
}

// See cpu_apply_rope_split_half.
template <Element T, Element Table>
sycl::event launch_rope_split_half(sycl::queue& q, T* x, const Table* cos, const Table* sin, int tokens, int heads,
                                   int head_dim) {
    gpu::check_queue(q);
    detail::check_heads(tokens, heads, head_dim);
    detail::require(x && cos && sin, "null RoPE buffer");
    const size_t vectors = static_cast<size_t>(tokens) * static_cast<size_t>(heads);
    const size_t half = static_cast<size_t>(head_dim / 2);
    const size_t total = detail::checked_mul_sz(vectors, half, "rope total overflow");
    const size_t x_bytes = detail::checked_mul_sz(detail::checked_mul_sz(vectors, static_cast<size_t>(head_dim), "rope x overflow"), sizeof(T), "rope x bytes overflow");
    const size_t t_bytes = detail::checked_mul_sz(total, sizeof(Table), "rope table bytes overflow");
    detail::require(!detail::ranges_overlap(x, x_bytes, cos, t_bytes) && !detail::ranges_overlap(x, x_bytes, sin, t_bytes),
                    "RoPE output overlaps cos/sin table");
    const bool wide = std::is_same_v<T, uint16_t> && std::is_same_v<Table, uint16_t> && half % gpu::kWide == 0 && aligned16(x) &&
                      aligned16(cos) && aligned16(sin);
    const size_t units = wide ? half / gpu::kWide : half;
    const RowGrid grid = row_grid(vectors, units, gpu::kWg);
    return q.parallel_for(sycl::nd_range<2>({grid.global[0], grid.global[1]}, {grid.local[0], grid.local[1]}),
                          gpu::RopeKernel<T, Table>{{}, x, cos, sin, head_dim / 2, static_cast<int>(units), wide});
}

// See cpu_rms_norm.
template <Element T>
sycl::event launch_rms_norm(sycl::queue& q, const T* x, const uint16_t* weight, T* out, int tokens, int dim, float eps) {
    gpu::check_queue(q);
    detail::check_extent(tokens, dim);
    detail::check_eps(eps);
    detail::require(x && out, "null RMSNorm buffer");
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "rmsnorm overflow"), sizeof(T), "rmsnorm bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "RMSNorm buffers partially overlap");
    if (weight) detail::require(!detail::ranges_overlap(weight, static_cast<size_t>(dim) * sizeof(uint16_t), out, bytes), "RMSNorm weight overlaps output");
    const bool wide = dim % gpu::kWide == 0 && aligned16(x) && aligned16(weight) && aligned16(out);
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(tokens) * gpu::kWg, gpu::kWg),
                          gpu::RmsNormKernel<T>{{}, x, weight, out, dim, eps, wide});
}

// See cpu_adaln_rms_modulate.
template <Element T>
sycl::event launch_adaln_rms_modulate(sycl::queue& q, const T* x, T* out, const FrameParam& scale, const FrameParam& shift,
                                      int tokens, int dim, float eps = 1e-6f, bool normalize = true) {
    gpu::check_queue(q);
    detail::check_extent(tokens, dim);
    detail::check_eps(eps);
    detail::require(x && out, "null AdaLN buffer");
    detail::check_param(scale, tokens, dim);
    detail::check_param(shift, tokens, dim);
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "adaln overflow"), sizeof(T), "adaln bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "AdaLN buffers partially overlap");
    detail::check_param_no_overlap(scale, tokens, dim, out, bytes);
    detail::check_param_no_overlap(shift, tokens, dim, out, bytes);
    const sycl::nd_range<1> range(static_cast<size_t>(tokens) * gpu::kWg, gpu::kWg);
    const bool wide = dim % gpu::kWide == 0 && aligned16(x) && aligned16(out) && aligned16(scale) && aligned16(shift);
    if (normalize) return q.parallel_for(range, gpu::AdaLnKernel<T, true>{{}, x, out, scale, shift, dim, eps, wide});
    return q.parallel_for(range, gpu::AdaLnKernel<T, false>{{}, x, out, scale, shift, dim, eps, wide});
}

// See cpu_gated_residual_add.
template <Element T>
sycl::event launch_gated_residual_add(sycl::queue& q, T* x, const T* y, const FrameParam& gate, int tokens, int dim,
                                      bool round_product = false) {
    gpu::check_queue(q);
    detail::check_extent(tokens, dim);
    detail::require(x && y, "null residual buffer");
    detail::check_param(gate, tokens, dim);
    const size_t total = detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "residual overflow");
    const size_t bytes = detail::checked_mul_sz(total, sizeof(T), "residual bytes overflow");
    detail::require(!detail::ranges_overlap(x, bytes, y, bytes), "residual input overlaps output");
    detail::check_param_no_overlap(gate, tokens, dim, x, bytes);
    const bool wide = std::is_same_v<T, uint16_t> && dim % gpu::kWide == 0 && aligned16(x) && aligned16(y) && aligned16(gate);
    const int units = wide ? dim / gpu::kWide : dim;
    const RowGrid grid = row_grid(static_cast<size_t>(gate.tokens_per_row), static_cast<size_t>(units), gpu::kWg);
    const sycl::nd_range<3> range({static_cast<size_t>(gate.rows), grid.global[0], grid.global[1]}, {1, grid.local[0], grid.local[1]});
    if (round_product) return q.parallel_for(range, gpu::GatedAddKernel<T, true>{{}, x, y, gate, dim, units, wide});
    return q.parallel_for(range, gpu::GatedAddKernel<T, false>{{}, x, y, gate, dim, units, wide});
}

// See cpu_gelu_tanh.
template <Element T>
sycl::event launch_gelu_tanh(sycl::queue& q, const T* x, T* out, const uint16_t* bias, int rows, int dim) {
    gpu::check_queue(q);
    detail::check_extent(rows, dim);
    detail::require(x && out, "null GELU buffer");
    const size_t total = detail::checked_mul_sz(static_cast<size_t>(rows), static_cast<size_t>(dim), "gelu overflow");
    const size_t bytes = detail::checked_mul_sz(total, sizeof(T), "gelu bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "GELU buffers partially overlap");
    if (bias) detail::require(!detail::ranges_overlap(bias, static_cast<size_t>(dim) * sizeof(uint16_t), out, bytes), "GELU bias overlaps output");
    const size_t grid = (total + gpu::kWg - 1) / gpu::kWg * gpu::kWg;
    return q.parallel_for(sycl::nd_range<1>(grid, gpu::kWg), gpu::GeluKernel<T>{{}, x, out, bias, total, static_cast<size_t>(dim)});
}

// See cpu_silu.
template <Element T>
sycl::event launch_silu(sycl::queue& q, const T* x, T* out, int rows, int dim) {
    gpu::check_queue(q);
    detail::check_extent(rows, dim);
    detail::require(x && out, "null SiLU buffer");
    const size_t total = detail::checked_mul_sz(static_cast<size_t>(rows), static_cast<size_t>(dim), "silu overflow");
    const size_t bytes = detail::checked_mul_sz(total, sizeof(T), "silu bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "SiLU buffers partially overlap");
    const size_t grid = (total + gpu::kWg - 1) / gpu::kWg * gpu::kWg;
    return q.parallel_for(sycl::nd_range<1>(grid, gpu::kWg), gpu::SiluKernel<T>{{}, x, out, total});
}

// See cpu_layer_norm.
template <Element T>
sycl::event launch_layer_norm(sycl::queue& q, const T* x, T* out, int tokens, int dim, float eps) {
    gpu::check_queue(q);
    detail::check_extent(tokens, dim);
    detail::require(std::isfinite(eps) && eps > 0.0f, "LayerNorm epsilon must be finite and positive");
    detail::require(x && out, "null LayerNorm buffer");
    const size_t bytes = detail::checked_mul_sz(detail::checked_mul_sz(static_cast<size_t>(tokens), static_cast<size_t>(dim), "layernorm overflow"), sizeof(T), "layernorm bytes overflow");
    detail::require(x == out || !detail::ranges_overlap(x, bytes, out, bytes), "LayerNorm buffers partially overlap");
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(tokens) * gpu::kWg, gpu::kWg),
                          gpu::LayerNormKernel<T>{{}, x, out, dim, eps});
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::kernels::video
