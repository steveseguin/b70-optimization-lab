#pragma once
// models/minicpmo_token2mel.hpp — Wave-75M5B2: MiniCPM-o 5.5 speech tokens -> 80-bin mel (streaming, FP32).
//
// Clean-room. The math follows the O5 path of llama.cpp-omni tools/omni/token2wav (commit 0f7114f0). One window:
//   tokens -> input_embedding -> upsample Conformer (6 layers at token rate, 2x upsample, 4 layers at mel rate)
//   -> encoder_proj = mu [T][80] -> n_timesteps Euler steps of a 16-block DiT with classifier-free guidance -> mel.
// A window of n tokens gives T = 2 (n - 3) frames, or T = 2 n for the final one, where three zero rows replace the
// lookahead. Callers send 28 tokens, advance by 25, and flush the rest with is_final = true.
//
// Streaming state (P = prompt frames in prompt_cache.gguf, 302):
//   - Conformer K/V, order [old, new]. Token layers keep P / 2 prompt rows + the newest 50, mel layers P + the newest 100.
//     The GGUF stores the token-layer rows twice along the frame axis; only the first half is used.
//   - DiT K/V per (batch, step, layer), order [new, old], right-aligned. At most P + 100 rows stay. With
//     preserve_o5_prompt the P prompt rows are pinned at the right edge and the newest 100 rows sit to their left.
//     Without it (the Python reference crop) the oldest 100 rows are pinned instead.
//   - convolution tails: 2 rows (pre-lookahead) + 4 rows (upsample), and 2 + 2 rows per DiT (batch, step, layer).
//   - noise: upstream O5 does NOT draw fresh noise per window. mt19937{seed} fills one [80][P + 156] canvas, channel-major,
//     with a single normal_distribution, and a window reads columns [r, r + T), r = DiT K/V rows held before it. Once the
//     history is full (r = P + 100) every window reads the same columns.
//
// The part before B70_MINICPMO_CPU_ONLY needs the C++ standard library only. This header reads no process environment.
// Every kernel requests 128 GRFs and SIMD16. No kernel uses SLM or an explicit barrier; the 512-wide norms use work-group
// reductions (sycl::reduce_over_group).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::minicpmo_token2mel {

static constexpr int kChunkMain = 25;
static constexpr int kPreLookahead = 3;
static constexpr int kDt = 28;
static constexpr int kMelChannels = 80;
static constexpr int kMaxCodeVocab = 6561;  // valid speech token IDs [0, 6561)

static constexpr int kDitDepth = 16;
static constexpr int kHeads = 8;
static constexpr int kMaxSteps = 16;             // upstream's bound
static constexpr int kHistoryFrames = 100;       // mel frames kept behind the prompt
static constexpr int kMaxWindowFrames = 2 * kDt; // a final window of 28 tokens

struct Token2MelPaths {
    std::string encoder_gguf, flow_extra_gguf, flow_matching_gguf, prompt_cache_gguf;
};

struct Token2MelConfig {
    float cfg_rate = 0.7f;
    int n_timesteps_override = 0;  // 0 = infer from prompt_cache.gguf; any other value must agree with that file
    bool preserve_o5_prompt = true;
    uint32_t default_seed = 42;    // the seed of the turn that load() opens
};

// steps + 1 values, t_i = 1 - cos((i / steps) * pi / 2).
inline std::vector<float> cosine_t_span(int steps) {
    if (steps < 1 || steps > kMaxSteps) throw std::invalid_argument("MiniCPM-o token2mel: steps out of range");
    constexpr float pi = 3.14159265358979323846f;
    std::vector<float> span(size_t(steps) + 1);
    for (int i = 0; i <= steps; ++i)
        span[size_t(i)] = 1.0f - std::cos((float(i) / float(steps)) * (pi / 2.0f));
    return span;
}

// estimator_cnn_cache has one plane per (step, DiT block). MiniCPM-o 5.5 ships 80 planes = 5 steps, not config.json's 10.
inline int infer_prompt_cache_steps(int64_t cnn_cache_ne2) {
    if (cnn_cache_ne2 <= 0 || cnn_cache_ne2 % kDitDepth != 0 ||
        cnn_cache_ne2 / kDitDepth > std::numeric_limits<int>::max())
        throw std::invalid_argument("MiniCPM-o token2mel: estimator_cnn_cache ne[2] is not a positive multiple of 16");
    return int(cnn_cache_ne2 / kDitDepth);
}

// estimator_att_cache has one plane per (step, DiT block, head).
inline void validate_prompt_cache_att_planes(int steps, int64_t att_cache_ne2) {
    if (steps < 1 || att_cache_ne2 != int64_t(steps) * kDitDepth * kHeads)
        throw std::invalid_argument("MiniCPM-o token2mel: estimator_att_cache ne[2] is not steps * 16 * 8");
}

inline float cfg_combine(float dphi_main, float dphi_cfg, float cfg_rate) {
    return (1.0f + cfg_rate) * dphi_main - cfg_rate * dphi_cfg;
}

// The noise columns of one turn: prompt + history + one window of 56.
inline int noise_canvas_frames(int prompt_frames) {
    if (prompt_frames < 0 || prompt_frames > std::numeric_limits<int>::max() - kHistoryFrames - kMaxWindowFrames)
        throw std::invalid_argument("MiniCPM-o token2mel: prompt_frames out of range");
    return prompt_frames + kHistoryFrames + kMaxWindowFrames;
}

// [80][frames], channel-major, drawn in storage order from one distribution object.
inline std::vector<float> make_noise_canvas(uint32_t seed, int frames) {
    if (frames < 1 || frames > (1 << 20)) throw std::invalid_argument("MiniCPM-o token2mel: invalid noise extent");
    std::mt19937 generator{seed};
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> canvas(size_t(kMelChannels) * size_t(frames));
    for (float& value : canvas) value = normal(generator);
    return canvas;
}

// The start value of one window, time-major [T][80].
inline std::vector<float> noise_window(const std::vector<float>& canvas, int canvas_frames, int first, int T) {
    if (canvas_frames < 1 || canvas.size() != size_t(kMelChannels) * size_t(canvas_frames) || first < 0 || T < 1 ||
        first > canvas_frames || T > canvas_frames - first)
        throw std::invalid_argument("MiniCPM-o token2mel: noise window out of range");
    std::vector<float> out(size_t(T) * kMelChannels);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kMelChannels; ++c)
            out[size_t(t) * kMelChannels + size_t(c)] = canvas[size_t(c) * size_t(canvas_frames) + size_t(first + t)];
    return out;
}

// ESPnet relative positions, [2 * reach - 1][dim]: row i belongs to (query position - key position) = reach - 1 - i.
inline std::vector<float> relative_position_table(int reach, int dim) {
    if (reach < 1 || reach > (1 << 16) || dim < 2 || dim > 4096 || dim % 2)
        throw std::invalid_argument("MiniCPM-o token2mel: invalid position table extent");
    std::vector<float> table((2 * size_t(reach) - 1) * size_t(dim));
    float* center = table.data() + size_t(reach - 1) * size_t(dim);
    const float log_10000 = std::log(10000.0f);
    for (int k = 0; k < dim / 2; ++k) {
        const float frequency = std::exp(-(log_10000 / float(dim)) * float(2 * k));
        for (int position = 0; position < reach; ++position) {
            const float angle = float(position) * frequency;
            const float sine = std::sin(angle), cosine = std::cos(angle);
            const ptrdiff_t offset = ptrdiff_t(position) * dim;
            (center + offset)[2 * k] = -sine;
            (center + offset)[2 * k + 1] = cosine;
            (center - offset)[2 * k] = sine;  // last, so that position 0 holds +0
            (center - offset)[2 * k + 1] = cosine;
        }
    }
    return table;
}

// [cos | sin] embedding of 1000 t for each step, [steps][dim].
inline std::vector<float> timestep_embedding(const std::vector<float>& t_span, int steps, int dim) {
    if (steps < 1 || t_span.size() < size_t(steps) || dim < 2 || dim > 4096 || dim % 2)
        throw std::invalid_argument("MiniCPM-o token2mel: invalid timestep embedding extent");
    const int half = dim / 2;
    std::vector<float> out(size_t(steps) * size_t(dim));
    for (int step = 0; step < steps; ++step) {
        const float t = t_span[size_t(step)] * 1000.0f;
        for (int j = 0; j < half; ++j) {
            const float angle = t * std::exp(-std::log(10000.0f) * float(j) / float(half));
            out[size_t(step) * size_t(dim) + size_t(j)] = std::cos(angle);
            out[size_t(step) * size_t(dim) + size_t(half + j)] = std::sin(angle);
        }
    }
    return out;
}

}  // namespace b70::minicpmo_token2mel

#ifndef B70_MINICPMO_CPU_ONLY

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

#include "gguf.hpp"

namespace b70::minicpmo_token2mel {
namespace detail {

namespace sx = sycl::ext::oneapi::experimental;

inline constexpr int DIM = 512;         // hidden width of the Conformer and the DiT
inline constexpr int FF = 2048;
inline constexpr int HEAD_DIM = 64;
inline constexpr int KV = 2 * HEAD_DIM; // one cache row: K, then V
inline constexpr int SG = 16;
inline constexpr float ATTENTION_SCALE = 0.125f;  // 1 / sqrt(64)

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("MiniCPM-o token2mel: " + message);
}

inline size_t checked_mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) fail("extent overflow");
    return a * b;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernels. Array members of private memory are only indexed by compile-time constants, so they stay in registers.
// ---------------------------------------------------------------------------------------------------------------------

struct KernelProps {
    auto get(sx::properties_tag) const {
        return sx::properties{sycl::ext::intel::experimental::grf_size<128>, sx::sub_group_size<SG>};
    }
};

template <int N, class F>
[[clang::always_inline]] inline void unroll(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

[[clang::always_inline]] inline auto global_ptr(const float* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p);
}
// 16 floats at an address that every lane shares.
[[clang::always_inline]] inline float load16(const sycl::sub_group& sg, const float* p) {
    constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group};
    float v = 0.0f;
    sx::group_load(sg, global_ptr(p), v, striped);
    return v;
}
// 64 floats at a shared address: element j of lane l is p[16 j + l].
[[clang::always_inline]] inline sycl::vec<float, 4> load64(const sycl::sub_group& sg, const float* p) {
    constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group};
    sycl::vec<float, 4> v;
    sx::group_load(sg, global_ptr(p), v, striped);
    return v;
}
[[clang::always_inline]] inline float sg_sum(const sycl::sub_group& sg, float v) {
    return sycl::reduce_over_group(sg, v, sycl::plus<float>());
}

inline sycl::nd_range<1> flat_range(size_t count) { return sycl::nd_range<1>((count + 255) / 256 * 256, 256); }
inline size_t tiles(int count, int tile) { return size_t((count + tile - 1) / tile); }

// y[r][o] = dot(x[r], w[o]) + b[o]. A sub-group owns GEMM_RM rows x GEMM_RN outputs and keeps every sum in registers, so
// the column loop needs neither SLM nor barriers. The GEMM_SGS sub-groups of a work-group share their rows and take
// neighbouring outputs; they never synchronize. Every width in this model is a multiple of 64.
inline constexpr int GEMM_RM = 8, GEMM_RN = 4, GEMM_SGS = 4;
inline constexpr int GEMM_WG = GEMM_SGS * SG, GEMM_WG_OUTPUTS = GEMM_SGS * GEMM_RN;
inline constexpr int GEMM_PER_LANE = GEMM_RM * GEMM_RN / SG;  // results that one lane finishes and stores
static_assert(GEMM_RM > 0 && GEMM_RN > 0 && GEMM_RM * GEMM_RN % SG == 0);

inline sycl::nd_range<2> gemm_range(int rows, int outputs, int matrices = 1) {
    return {{tiles(rows, GEMM_RM), size_t(matrices) * tiles(outputs, GEMM_WG_OUTPUTS) * GEMM_WG}, {1, size_t(GEMM_WG)}};
}

// value[i] = dot(x[r0 + n / GEMM_RN], w[o0 + n % GEMM_RN]), n = i * SG + lane.
[[clang::always_inline]] inline void gemm_tile(const sycl::sub_group& sg, int lane, const float* x, const float* w,
                                               int rows, int columns, int outputs, int r0, int o0,
                                               float (&value)[GEMM_PER_LANE]) {
    // Rows and outputs past the end repeat the last one; the caller does not store their results.
    const float *xr[GEMM_RM], *wr[GEMM_RN];
    unroll<GEMM_RM>([&](auto i) { xr[i] = x + size_t(sycl::min(r0 + int(i), rows - 1)) * size_t(columns); });
    unroll<GEMM_RN>([&](auto j) { wr[j] = w + size_t(sycl::min(o0 + int(j), outputs - 1)) * size_t(columns); });
    float acc[GEMM_RM * GEMM_RN];
    unroll<GEMM_RM * GEMM_RN>([&](auto n) { acc[n] = 0.0f; });
    for (int k = 0; k < columns; k += 64) {
        sycl::vec<float, 4> xv[GEMM_RM], wv[GEMM_RN];
        unroll<GEMM_RM>([&](auto i) { xv[i] = load64(sg, xr[i] + k); });
        unroll<GEMM_RN>([&](auto j) { wv[j] = load64(sg, wr[j] + k); });
        unroll<GEMM_RM>([&](auto i) {
            unroll<GEMM_RN>([&](auto j) {
                unroll<4>([&](auto c) {
                    acc[int(i) * GEMM_RN + int(j)] =
                        sycl::fma(xv[i][int(c)], wv[j][int(c)], acc[int(i) * GEMM_RN + int(j)]);
                });
            });
        });
    }
    unroll<GEMM_PER_LANE>([&](auto i) {
        value[i] = 0.0f;
        unroll<SG>([&](auto l) {
            const float total = sg_sum(sg, acc[int(i) * SG + int(l)]);
            if (lane == int(l)) value[i] = total;
        });
    });
}

// What happens to v = x w^T + b: y = f(v), y += v, or y += v * gate with one gate per output. y never aliases x.
enum class GemmEpi { None, Silu, GeluTanh, LeakyRelu, Add, AddGated };

[[clang::always_inline]] inline float leaky_relu(float v) { return sycl::fmax(v, 0.0f) + 0.01f * sycl::fmin(v, 0.0f); }

template <GemmEpi Epi>
struct Gemm : KernelProps {
    const float *x, *w, *b, *gate;
    float* y;
    int rows, columns, outputs;
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int r0 = int(it.get_group(0)) * GEMM_RM;
        const int o0 = int(it.get_group(1)) * GEMM_WG_OUTPUTS + int(sg.get_group_linear_id()) * GEMM_RN;
        float value[GEMM_PER_LANE];
        gemm_tile(sg, lane, x, w, rows, columns, outputs, r0, o0, value);
        unroll<GEMM_PER_LANE>([&](auto i) {
            const int n = int(i) * SG + lane;
            store(r0 + n / GEMM_RN, o0 + n % GEMM_RN, value[i]);
        });
    }
    [[clang::always_inline]] void store(int row, int output, float v) const {
        if (row >= rows || output >= outputs) return;
        if (b) v += b[output];
        float& out = y[size_t(row) * size_t(outputs) + size_t(output)];
        if constexpr (Epi == GemmEpi::None) out = v;
        else if constexpr (Epi == GemmEpi::Silu) out = v / (1.0f + sycl::exp(-v));
        else if constexpr (Epi == GemmEpi::GeluTanh)
            out = 0.5f * v * (1.0f + sycl::tanh(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
        else if constexpr (Epi == GemmEpi::LeakyRelu) out = leaky_relu(v);
        else if constexpr (Epi == GemmEpi::Add) out += v;
        else out += v * gate[output];
    }
};

// The Q, K and V projections of one input, DIM x DIM each, in one launch. A work-group belongs to one of the three.
struct FusedQkvGemm : KernelProps {
    const float *x, *wq, *wk, *wv, *bq, *bk, *bv;
    float *yq, *yk, *yv;
    int rows;
    void operator()(sycl::nd_item<2> it) const {
        static_assert(DIM % GEMM_WG_OUTPUTS == 0);
        constexpr int per_matrix = DIM / GEMM_WG_OUTPUTS;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int group = int(it.get_group(1)), which = group / per_matrix;
        const int r0 = int(it.get_group(0)) * GEMM_RM;
        const int o0 = group % per_matrix * GEMM_WG_OUTPUTS + int(sg.get_group_linear_id()) * GEMM_RN;
        const float* w = which == 0 ? wq : which == 1 ? wk : wv;
        const float* b = which == 0 ? bq : which == 1 ? bk : bv;
        float* y = which == 0 ? yq : which == 1 ? yk : yv;
        float value[GEMM_PER_LANE];
        gemm_tile(sg, lane, x, w, rows, DIM, DIM, r0, o0, value);
        unroll<GEMM_PER_LANE>([&](auto i) {
            const int n = int(i) * SG + lane, row = r0 + n / GEMM_RN, output = o0 + n % GEMM_RN;
            if (row < rows) y[size_t(row) * DIM + size_t(output)] = b ? value[i] + b[output] : value[i];
        });
    }
};

// The norms over DIM columns: a work-group owns one row, a work-item four neighbouring columns of it.
inline constexpr int NORM_WG = 128;
static_assert(DIM == NORM_WG * 4);

[[clang::always_inline]] inline sycl::vec<float, 4> load_float4(const float* p) {
    sycl::vec<float, 4> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}
[[clang::always_inline]] inline void store_float4(const sycl::vec<float, 4>& v, float* p) {
    v.store(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
}
// (v - mean) / sqrt(variance + eps) over the work-group's row.
[[clang::always_inline]] inline sycl::vec<float, 4> normalize_row(const sycl::nd_item<1>& it, const sycl::vec<float, 4>& v,
                                                                 float eps) {
    const auto group = it.get_group();
    const float mean =
        sycl::reduce_over_group(group, v[0] + v[1] + v[2] + v[3], sycl::plus<float>()) / float(DIM);
    const sycl::vec<float, 4> d = v - mean;
    const float squares = sycl::reduce_over_group(group, d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3],
                                                  sycl::plus<float>());
    const float inv_std = 1.0f / sycl::sqrt(squares / float(DIM) + eps);
    return d * inv_std;
}

// y = (norm(x) * weight + bias) * scale.
struct LayerNorm : KernelProps {
    const float *x, *weight, *bias;
    float* y;
    float eps, scale;
    void operator()(sycl::nd_item<1> it) const {
        const size_t c = it.get_local_id(0) * 4, i = it.get_group(0) * size_t(DIM) + c;
        const sycl::vec<float, 4> n = normalize_row(it, load_float4(x + i), eps);
        store_float4((n * load_float4(weight + c) + load_float4(bias + c)) * scale, y + i);
    }
};

// y = n * (1 + scale) + shift, n = norm(x) without weights. All rows of a DiT step share one modulation vector.
struct AdaNorm : KernelProps {
    const float *x, *shift, *scale;
    float* y;
    float eps;
    void operator()(sycl::nd_item<1> it) const {
        const size_t c = it.get_local_id(0) * 4, i = it.get_group(0) * size_t(DIM) + c;
        const sycl::vec<float, 4> n = normalize_row(it, load_float4(x + i), eps);
        store_float4(n + n * load_float4(scale + c) + load_float4(shift + c), y + i);
    }
};

// Head h of row (b, t) goes to out + b * out_batch + h * out_head + t * out_row, with an optional 64-wide LayerNorm.
// It may work in place: a sub-group reads its 64 values before it writes them.
template <bool Norm>
struct SplitHeads : KernelProps {
    const float *x, *weight, *bias;
    float* out;
    size_t out_batch, out_head, out_row;
    int T;
    void operator()(sycl::nd_item<3> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const size_t b = it.get_group(0), t = it.get_group(1), h = it.get_group(2);
        const sycl::vec<float, 4> v = load64(sg, x + (b * size_t(T) + t) * DIM + h * HEAD_DIM);
        float mean = 0.0f, scale = 1.0f;
        if constexpr (Norm) {
            mean = sg_sum(sg, v[0] + v[1] + v[2] + v[3]) / float(HEAD_DIM);
            float squares = 0.0f;
            unroll<4>([&](auto j) {
                const float centered = v[int(j)] - mean;
                squares = sycl::fma(centered, centered, squares);
            });
            scale = 1.0f / sycl::sqrt(sg_sum(sg, squares) / float(HEAD_DIM) + 1.0e-5f);
        }
        float* row = out + b * out_batch + h * out_head + t * out_row;
        unroll<4>([&](auto j) {
            const int c = int(j) * SG + lane;
            if constexpr (Norm) row[c] = (v[int(j)] - mean) * scale * weight[c] + bias[c];
            else row[c] = v[int(j)];
        });
    }
};

// K/V rows of every (batch, head): row k of a plane is at rows + batch * b + head * h + KV * k.
struct KvView {
    float* rows;
    size_t batch, head;
    int count;
};

// score[b, h][t][k] = (q K_k + ...) / 8. RelPos adds the Transformer-XL terms: ((q + u) K_k + (q + v) P_(qpos - k)) / 8,
// qpos = first_query + t. pos points at the row of relative position 0 in a [2 * reach - 1][DIM] table whose row index
// falls as the relative position rises, so (qpos - k) is (qpos - k) rows before it.
template <bool RelPos>
struct Scores : KernelProps {
    const float* q;
    KvView kv;
    const float *u, *v, *pos;
    float* out;
    size_t pitch;
    int T, first_query;
    void operator()(sycl::nd_item<3> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(it.get_local_id(2));
        const size_t plane = it.get_group(0), b = plane / kHeads, h = plane % kHeads;
        const int t = int(it.get_group(1)), k0 = int(it.get_group(2)) * SG;
        sycl::vec<float, 4> qk = load64(sg, q + (b * size_t(T) + size_t(t)) * DIM + h * HEAD_DIM);
        sycl::vec<float, 4> qp(0.0f);
        if constexpr (RelPos) {
            qp = qk + load64(sg, v + h * HEAD_DIM);
            qk = qk + load64(sg, u + h * HEAD_DIM);
        }
        const float* keys = kv.rows + b * kv.batch + h * kv.head;
        float value = 0.0f;
        for (int j = 0; j < SG; ++j) {
            const int k = k0 + j;
            if (k >= kv.count) break;
            const sycl::vec<float, 4> key = load64(sg, keys + size_t(k) * KV);
            float dot = 0.0f;
            unroll<4>([&](auto c) { dot = sycl::fma(qk[int(c)], key[int(c)], dot); });
            float score = sg_sum(sg, dot);
            if constexpr (RelPos) {
                const sycl::vec<float, 4> p =
                    load64(sg, pos - ptrdiff_t(first_query + t - k) * DIM + ptrdiff_t(h * HEAD_DIM));
                float pdot = 0.0f;
                unroll<4>([&](auto c) { pdot = sycl::fma(qp[int(c)], p[int(c)], pdot); });
                score += sg_sum(sg, pdot);
            }
            if (lane == j) value = score;
        }
        if (k0 + lane < kv.count)
            out[(plane * size_t(T) + size_t(t)) * pitch + size_t(k0 + lane)] = value * ATTENTION_SCALE;
    }
};

struct Softmax : KernelProps {
    float* x;
    size_t pitch;
    int columns;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(it.get_local_id(0));
        float* row = x + it.get_group(0) * pitch;
        float top = -std::numeric_limits<float>::infinity();
        for (int c = lane; c < columns; c += SG) top = sycl::fmax(top, row[c]);
        top = sycl::reduce_over_group(sg, top, sycl::maximum<float>());
        float sum = 0.0f;
        for (int c = lane; c < columns; c += SG) {
            const float e = sycl::exp(row[c] - top);
            row[c] = e;
            sum += e;
        }
        const float scale = 1.0f / sg_sum(sg, sum);
        for (int c = lane; c < columns; c += SG) row[c] *= scale;
    }
};

// y[b][t][h * 64 + d] = sum_k p[b, h][t][k] V[k][d]. A sub-group owns 4 queries x 16 dimensions.
struct Context : KernelProps {
    const float* p;
    KvView kv;
    float* y;
    size_t pitch;
    int T;
    void operator()(sycl::nd_item<3> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(it.get_local_id(2));
        const size_t plane = it.get_group(0), b = plane / kHeads, h = plane % kHeads;
        const int t0 = int(it.get_group(1)) * 4, d0 = int(it.get_group(2)) * SG;
        const float* values = kv.rows + b * kv.batch + h * kv.head + HEAD_DIM + d0;
        const float* weight[4];
        float acc[4];
        unroll<4>([&](auto i) {
            weight[i] = p + (plane * size_t(T) + size_t(sycl::min(t0 + int(i), T - 1))) * pitch;
            acc[i] = 0.0f;
        });
        for (int k = 0; k < kv.count; ++k) {
            const float value = load16(sg, values + size_t(k) * KV);
            unroll<4>([&](auto i) { acc[i] = sycl::fma(weight[i][k], value, acc[i]); });
        }
        unroll<4>([&](auto i) {
            const int t = t0 + int(i);
            if (t < T) y[(b * size_t(T) + size_t(t)) * DIM + h * HEAD_DIM + size_t(d0 + lane)] = acc[i];
        });
    }
};

enum class Activation { mish };  // the others are GemmEpi; a norm sits between conv1 and this one
template <Activation A>
struct Activate : KernelProps {
    float* x;
    size_t count;
    void operator()(sycl::nd_item<1> it) const {
        static_assert(A == Activation::mish);
        const size_t i = it.get_global_linear_id();
        if (i >= count) return;
        const float v = x[i];
        const float softplus = sycl::fmax(v, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(v)));
        x[i] = v * sycl::tanh(softplus);
    }
};

// Row (b, t) of the convolution input, [channel * K + tap], in the layout of a GGUF [out][in][K] weight row. The signal is
// [cache rows | x], with each x row taken `repeat` times. With pad = 0 there is no cache.
// SaveTail also replaces the cache by the last `pad` rows of the same signal, which x alone covers (T >= pad). Only output
// rows 0..pad-1 read the old cache, so group 0 owns all of them and writes the new cache after its last read; group g > 0
// owns row pad - 1 + g. Hence no work-item reads a cache element that another one writes.
template <int K, bool SaveTail>
struct ConvGatherTail : KernelProps {
    const float* x;
    float *cache, *out;
    size_t x_batch, cache_batch, cache_row;
    int T, pad, repeat;
    static size_t groups(int T, int pad) { return size_t(SaveTail ? T - pad + 1 : T); }
    void operator()(sycl::nd_item<3> it) const {
        const size_t b = it.get_group(0), channel = it.get_global_id(2);
        const int group = int(it.get_group(1));
        const float* signal = x + b * x_batch + channel;
        int first = group, last = group + 1;
        if constexpr (SaveTail) {
            first = group ? pad - 1 + group : 0;
            last = pad + group;
        }
        for (int t = first; t < last; ++t) {
            float* row = out + ((b * size_t(T) + size_t(t)) * DIM + channel) * K;
            unroll<K>([&](auto tap) {
                const int source = t + int(tap) - pad;
                row[int(tap)] = source < 0 ? cache[b * cache_batch + size_t(pad + source) * cache_row + channel]
                                           : signal[size_t(source / repeat) * DIM];
            });
        }
        if constexpr (SaveTail) {
            if (group == 0)
                for (int r = 0; r < pad; ++r)
                    cache[b * cache_batch + size_t(r) * cache_row + channel] =
                        signal[size_t((T - pad + r) / repeat) * DIM];
        }
    }
};

struct TokenEmbedding : KernelProps {
    const float* table;
    const int32_t* ids;
    float* out;
    size_t count;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < count) out[i] = table[size_t(ids[i / DIM]) * DIM + i % DIM];
    }
};

// DiT input rows [x | mu | speaker | cond], 80 columns each. Batch 0 is conditioned, batch 1 has x only. cond is zero
// in both for every window after the prompt.
struct DitInput : KernelProps {
    const float *x, *mu, *speaker;
    float* out;
    int T;
    size_t count;
    void operator()(sycl::nd_item<1> it) const {
        const size_t index = it.get_global_linear_id();
        if (index >= count) return;
        const uint32_t i = uint32_t(index), row = i / 320u, column = i % 320u;
        const uint32_t part = column / 80u, c = column % 80u, t = row % uint32_t(T);
        const bool conditioned = row < uint32_t(T);
        float value = 0.0f;
        if (part == 0) value = x[t * 80u + c];
        else if (part == 1 && conditioned) value = mu[t * 80u + c];
        else if (part == 2 && conditioned) value = speaker[c];
        out[index] = value;
    }
};

struct EulerStep : KernelProps {
    float* x;
    const float* dphi;  // [2][T][80]: conditioned, then unconditioned
    float dt, cfg_rate;
    size_t count;       // T * 80
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < count) x[i] += dt * cfg_combine(dphi[i], dphi[count + i], cfg_rate);
    }
};

// Moves `rows` K/V rows inside every plane. The ranges may overlap: one sub-group walks a 16-column strip of a plane
// serially, in the direction that reads each row before anything overwrites it.
struct MoveRows : KernelProps {
    float* base;
    size_t plane;
    int source, target, rows;
    void operator()(sycl::nd_item<2> it) const {
        float* p = base + it.get_group(0) * plane + it.get_global_id(1);
        const bool down = target > source;
        for (int i = 0; i < rows; ++i) {
            const int r = down ? rows - 1 - i : i;
            p[size_t(target + r) * KV] = p[size_t(source + r) * KV];
        }
    }
};

// Compact prompt planes [source_rows][KV] -> live planes with headroom, first `rows` rows.
struct RestoreRows : KernelProps {
    const float* source;
    float* target;
    size_t source_plane, target_plane;
    void operator()(sycl::nd_item<2> it) const {
        const size_t i = it.get_global_id(1);
        target[it.get_global_id(0) * target_plane + i] = source[it.get_global_id(0) * source_plane + i];
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------------------------------

class UsmBlock {
public:
    UsmBlock() = default;
    UsmBlock(const UsmBlock&) = delete;
    UsmBlock& operator=(const UsmBlock&) = delete;
    ~UsmBlock() { release(); }

    void allocate(const sycl::queue& q, size_t bytes) {
        if (pointer_ || !bytes) fail("invalid device allocation");
        const sycl::device device = q.get_device();
        if (bytes > device.get_info<sycl::info::device::global_mem_size>()) fail("allocation exceeds device memory");
        // The driver backs an oversubscribed card with host memory instead of failing, so refuse before that point.
        if (device.has(sycl::aspect::ext_intel_free_memory)) {
            constexpr size_t reserve = size_t(512) << 20;
            const size_t available = device.get_info<sycl::ext::intel::info::device::free_memory>();
            if (available < reserve || bytes > available - reserve) fail("not enough free device memory");
        }
        context_.emplace(q.get_context());
        pointer_ = sycl::aligned_alloc_device(64, bytes, device, *context_);
        if (!pointer_) {
            context_.reset();
            fail("device allocation failed");
        }
        bytes_ = bytes;
    }
    // The caller has drained the queue.
    void release() noexcept {
        if (pointer_) {
            try { sycl::free(pointer_, *context_); } catch (...) {}
        }
        pointer_ = nullptr;
        bytes_ = 0;
        context_.reset();
    }
    uint8_t* data() const noexcept { return static_cast<uint8_t*>(pointer_); }
    size_t size() const noexcept { return bytes_; }

private:
    std::optional<sycl::context> context_;
    void* pointer_ = nullptr;
    size_t bytes_ = 0;
};

struct Linear {
    float *w = nullptr, *b = nullptr;
    int columns = 0, outputs = 0;
};
struct Norm { float *w = nullptr, *b = nullptr; };
struct ConformerLayer {
    Norm norm_mha, norm_ff;
    Linear q, k, v, out, up, down;
    float *bias_u = nullptr, *bias_v = nullptr;
    float* pos = nullptr;  // linear_pos(relative position table), precomputed
};
struct DitBlock {
    Linear q, k, v, out, up, down, conv1, conv2;
    Norm q_norm, k_norm, conv_norm;
    float* modulation = nullptr;  // [steps][9][DIM], precomputed
};

// Collects tensors and scratch buffers, then places them in one allocation and uploads the tensors.
class BlockPlan {
public:
    void scratch(float*& slot, size_t count) { reserve(slot, nullptr, count); }

    void tensor(const GGUFFile& file, const std::string& name, std::initializer_list<uint64_t> shape, float*& slot) {
        const TensorInfo* t = file.find(name);
        if (!t) fail("missing tensor " + name);
        if (t->type != GGML_F32) fail("tensor is not F32: " + name);
        if (shape.size() > 4 || t->n_dims > 4) fail("wrong rank for " + name);
        size_t count = 1, d = 0;
        for (uint64_t expected : shape) {
            if (t->ne[d++] != expected) fail("wrong shape for " + name);
            count = checked_mul(count, size_t(expected));
        }
        for (; d < 4; ++d)
            if (t->ne[d] != 1) fail("wrong shape for " + name);
        if (!t->host_ptr || t->nbytes != checked_mul(count, sizeof(float))) fail("wrong byte extent for " + name);
        reserve(slot, t->host_ptr, count);
    }
    void linear(const GGUFFile& file, const std::string& name, int columns, int outputs, Linear& out, bool bias = true) {
        tensor(file, name + ".weight", {uint64_t(columns), uint64_t(outputs)}, out.w);
        if (bias) tensor(file, name + ".bias", {uint64_t(outputs)}, out.b);
        out.columns = columns;
        out.outputs = outputs;
    }
    void conv(const GGUFFile& file, const std::string& name, int kernel, Linear& out) {
        tensor(file, name + ".weight", {uint64_t(kernel), uint64_t(DIM), uint64_t(DIM)}, out.w);
        tensor(file, name + ".bias", {uint64_t(DIM)}, out.b);
        out.columns = kernel * DIM;
        out.outputs = DIM;
    }
    void norm(const GGUFFile& file, const std::string& name, int width, Norm& out) {
        tensor(file, name + ".weight", {uint64_t(width)}, out.w);
        tensor(file, name + ".bias", {uint64_t(width)}, out.b);
    }

    void commit(sycl::queue& q, UsmBlock& block) {
        block.allocate(q, cursor_);
        std::vector<uint8_t> staging(size_t(8) << 20);
        for (const Entry& e : entries_) {
            uint8_t* target = block.data() + e.offset;
            *e.slot = reinterpret_cast<float*>(target);
            if (!e.source) continue;
            for (size_t done = 0; done < e.bytes;) {
                const size_t n = std::min(staging.size(), e.bytes - done);
                std::memcpy(staging.data(), e.source + done, n);
                q.memcpy(target + done, staging.data(), n);
                q.wait_and_throw();
                done += n;
            }
        }
    }

private:
    struct Entry { float** slot; const uint8_t* source; size_t offset, bytes; };
    std::vector<Entry> entries_;
    size_t cursor_ = 0;

    void reserve(float*& slot, const uint8_t* source, size_t count) {
        const size_t bytes = checked_mul(count, sizeof(float));
        if (!bytes || cursor_ > std::numeric_limits<size_t>::max() - 63) fail("extent overflow");
        const size_t offset = (cursor_ + 63) & ~size_t(63);
        if (bytes > std::numeric_limits<size_t>::max() - offset) fail("extent overflow");
        entries_.push_back({&slot, source, offset, bytes});
        cursor_ = offset + bytes;
    }
};

}  // namespace detail

// One streaming voice session. Not thread-safe. The queue must be in-order; the object keeps a handle to it.
class Token2Mel {
public:
    Token2Mel() = default;
    Token2Mel(const Token2Mel&) = delete;
    Token2Mel& operator=(const Token2Mel&) = delete;
    ~Token2Mel() { free_all(); }

    // Loads the four files and opens a turn with cfg.default_seed.
    void load(sycl::queue& q, const Token2MelPaths& paths, const Token2MelConfig& cfg = {}) {
        if (!q.is_in_order()) throw std::invalid_argument("MiniCPM-o token2mel: queue must be in-order");
        if (!std::isfinite(cfg.cfg_rate)) throw std::invalid_argument("MiniCPM-o token2mel: cfg_rate is not finite");
        if (cfg.n_timesteps_override < 0 || cfg.n_timesteps_override > kMaxSteps)
            throw std::invalid_argument("MiniCPM-o token2mel: n_timesteps_override out of range");
        free_all();
        q_.emplace(q);
        cfg_ = cfg;
        try {
            load_all(paths);
            loaded_ = true;
            begin_turn(cfg.default_seed);
        } catch (...) {
            free_all();
            throw;
        }
    }

    // Puts every streaming cache back to the prompt and rebuilds the noise from mt19937{seed}.
    void begin_turn(uint32_t seed = 42) {
        if (!loaded_) throw std::logic_error("MiniCPM-o token2mel: begin_turn before load");
        usable_ = false;
        sycl::queue& q = *q_;
        try {
            if (noise_.empty() || seed != noise_seed_) {
                noise_ = make_noise_canvas(seed, noise_canvas_frames(prompt_));
                noise_seed_ = seed;
            }
            q.memcpy(conf_cnn_, base_conf_cnn_, size_t(6) * detail::DIM * sizeof(float));
            q.memcpy(est_cnn_, base_est_cnn_, est_cnn_floats() * sizeof(float));
            q.wait_and_throw();
            const size_t base_plane = size_t(prompt_) * detail::KV;
            restore(base_conf_att_, base_plane, token_kv_, size_t(token_capacity_) * detail::KV,
                    size_t(TOKEN_LAYERS) * kHeads, prompt_ / 2);
            restore(base_conf_att_ + size_t(TOKEN_LAYERS) * kHeads * base_plane, base_plane, mel_kv_,
                    size_t(mel_capacity_) * detail::KV, size_t(MEL_LAYERS) * kHeads, prompt_);
            restore(base_est_att_, base_plane, est_kv_ + size_t(mel_capacity_ - prompt_) * detail::KV,
                    size_t(mel_capacity_) * detail::KV, est_planes(), prompt_);
            q.wait_and_throw();
        } catch (...) {
            drain();
            throw;
        }
        token_rows_ = prompt_ / 2;
        est_rows_ = prompt_;
        finalized_ = false;
        conv_tail_ok_ = true;
        usable_ = true;
    }

    // out_mel_bct is [80][out_T]. A final call with n_tokens = 0 only closes the turn (out_T = 0). After a failed call the
    // caches are undefined, and the next call must be begin_turn().
    void process_window(const int32_t* tokens, int n_tokens, bool is_final, std::vector<float>& out_mel_bct, int& out_T) {
        out_mel_bct.clear();
        out_T = 0;
        if (!loaded_) throw std::logic_error("MiniCPM-o token2mel: process_window before load");
        if (!usable_) throw std::logic_error("MiniCPM-o token2mel: an earlier call failed; begin_turn is required");
        if (finalized_) {
            if (n_tokens == 0 && is_final) return;
            throw std::logic_error("MiniCPM-o token2mel: the turn is final; begin_turn is required");
        }
        if (n_tokens == 0 && is_final) {
            finalized_ = true;
            return;
        }
        if (!tokens) throw std::invalid_argument("MiniCPM-o token2mel: null tokens");
        if (n_tokens < (is_final ? 1 : kPreLookahead + 1) || n_tokens > kDt)
            throw std::invalid_argument("MiniCPM-o token2mel: n_tokens must be 4..28, or 1..28 for the final window");
        for (int i = 0; i < n_tokens; ++i)
            if (tokens[i] < 0 || tokens[i] >= kMaxCodeVocab)
                throw std::invalid_argument("MiniCPM-o token2mel: speech token out of range");
        // Upstream rejects this too: a 4-token window leaves one row for a two-row convolution cache.
        if (!conv_tail_ok_)
            throw std::logic_error("MiniCPM-o token2mel: no window can follow a non-final window of 4 tokens");

        sycl::queue& q = *q_;
        const int T1 = is_final ? n_tokens : n_tokens - kPreLookahead, T = 2 * T1;
        const std::vector<float> noise = noise_window(noise_, noise_canvas_frames(prompt_), est_rows_, T);
        std::vector<float> mel(noise.size());
        usable_ = false;
        try {
            q.memcpy(ids_, tokens, size_t(n_tokens) * sizeof(int32_t));
            q.memcpy(x_, noise.data(), noise.size() * sizeof(float));
            encode(n_tokens, is_final);
            for (int step = 0; step < steps_; ++step) euler_step(step, T);
            q.memcpy(mel.data(), x_, mel.size() * sizeof(float));
            if (!is_final) crop_caches(T1);  // nothing reads the caches after the final window
            // The only wait: the queue is in-order, and tokens, noise and mel outlive it (and drain() below).
            q.wait_and_throw();
            for (float v : mel)
                if (!std::isfinite(v)) throw std::runtime_error("MiniCPM-o token2mel: non-finite mel output");
            out_mel_bct.resize(mel.size());
        } catch (...) {
            drain();
            throw;
        }
        for (int c = 0; c < kMelChannels; ++c)
            for (int t = 0; t < T; ++t)
                out_mel_bct[size_t(c) * size_t(T) + size_t(t)] = mel[size_t(t) * kMelChannels + size_t(c)];
        out_T = T;
        conv_tail_ok_ = T1 >= 2;
        finalized_ = is_final;
        usable_ = true;
    }

    void free_all() noexcept {
        drain();
        weights_.release();
        prompt_block_.release();
        state_.release();
        q_.reset();
        noise_.clear();
        steps_ = prompt_ = 0;
        token_rows_ = est_rows_ = 0;
        conv_tail_ok_ = true;
        loaded_ = usable_ = finalized_ = false;
    }

    size_t vram_bytes() const noexcept { return weights_.size() + prompt_block_.size() + state_.size(); }
    int n_timesteps() const noexcept { return steps_; }
    bool loaded() const noexcept { return loaded_; }

private:
    static constexpr int TOKEN_LAYERS = 6, MEL_LAYERS = 4, CONFORMER_LAYERS = TOKEN_LAYERS + MEL_LAYERS;
    static constexpr int SPEAKER_DIM = 192, TIME_DIM = 256, MODULATION = 9 * detail::DIM;
    static constexpr int MAX_ROWS = 2 * kMaxWindowFrames;  // two guidance batches

    using ConformerLayer = detail::ConformerLayer;
    using DitBlock = detail::DitBlock;
    using Epi = detail::GemmEpi;

    std::optional<sycl::queue> q_;
    Token2MelConfig cfg_;
    detail::UsmBlock weights_, prompt_block_, state_;

    float* embedding_ = nullptr;
    detail::Linear embed_, pre_conv1_, pre_conv2_, up_conv_, up_embed_, encoder_proj_, in_proj_, final_;
    detail::Norm embed_norm_, up_embed_norm_, after_norm_;
    std::array<ConformerLayer, CONFORMER_LAYERS> conformer_{};
    std::array<DitBlock, kDitDepth> dit_{};

    // The frozen prompt, in GGUF layout.
    float *base_conf_cnn_ = nullptr, *base_conf_att_ = nullptr, *base_est_cnn_ = nullptr, *base_est_att_ = nullptr;
    // Live caches. K/V planes have room for one window beyond what is kept.
    float *conf_cnn_ = nullptr;  // [6][DIM]: 2 pre-lookahead rows, 4 upsample rows
    float *token_kv_ = nullptr;  // [6][8][token_capacity_][KV], left-aligned
    float *mel_kv_ = nullptr;    // [4][8][mel_capacity_][KV], left-aligned
    float *est_cnn_ = nullptr;   // [2][steps * 16][2][2 * DIM]
    float *est_kv_ = nullptr;    // [2][steps * 16][8][mel_capacity_][KV], right-aligned
    float *speaker_ = nullptr, *final_modulation_ = nullptr;
    // Scratch.
    float *ids_ = nullptr, *x_ = nullptr, *mu_ = nullptr, *dit_in_ = nullptr, *dphi_ = nullptr;
    float *h_ = nullptr, *n_ = nullptr, *a_ = nullptr, *qb_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *ff_ = nullptr, *columns_ = nullptr;
    float* scores_ = nullptr;

    std::vector<float> t_span_, noise_;
    uint32_t noise_seed_ = 0;
    int steps_ = 0, prompt_ = 0, token_capacity_ = 0, mel_capacity_ = 0;
    int token_rows_ = 0;  // rows held per token-layer plane; mel layers hold twice as many
    int est_rows_ = 0;
    bool loaded_ = false, usable_ = false, finalized_ = false, conv_tail_ok_ = true;

    size_t est_batch_planes() const { return size_t(steps_) * kDitDepth * kHeads; }
    size_t est_planes() const { return 2 * est_batch_planes(); }
    size_t est_cnn_floats() const { return size_t(2) * size_t(steps_) * kDitDepth * 2 * 2 * detail::DIM; }

    void drain() noexcept {
        if (!q_) return;
        try { q_->wait(); } catch (...) {}
    }

    // ---- loading ----------------------------------------------------------------------------------------------------

    static void check_file(const GGUFFile& file, const char* architecture, size_t tensors) {
        const auto it = file.meta_s.find("general.architecture");
        if (it == file.meta_s.end() || it->second != architecture)
            detail::fail(std::string("GGUF architecture is not ") + architecture);
        if (file.tensors.size() != tensors)
            detail::fail(std::string("unexpected tensor count in the ") + architecture + " GGUF");
    }

    void load_all(const Token2MelPaths& paths) {
        using detail::DIM;
        using detail::FF;
        using detail::KV;
        using detail::HEAD_DIM;
        const GGUFFile encoder(paths.encoder_gguf, GGUFFile::SingleFileOnly{});
        const GGUFFile extra(paths.flow_extra_gguf, GGUFFile::SingleFileOnly{});
        const GGUFFile flow(paths.flow_matching_gguf, GGUFFile::SingleFileOnly{});
        const GGUFFile prompt(paths.prompt_cache_gguf, GGUFFile::SingleFileOnly{});
        check_file(encoder, "upsample_encoder_v2", 206);
        check_file(extra, "flow_extra", 5);
        check_file(flow, "flow_matching", 394);
        check_file(prompt, "t2w_prompt_cache", 5);

        // The prompt cache fixes the number of steps and the prompt length.
        const TensorInfo& est_cnn = prompt.require("prompt_cache.estimator_cnn_cache");
        const TensorInfo& est_att = prompt.require("prompt_cache.estimator_att_cache");
        if (est_cnn.ne[2] > uint64_t(kMaxSteps) * kDitDepth) detail::fail("too many steps in the prompt cache");
        steps_ = infer_prompt_cache_steps(int64_t(est_cnn.ne[2]));
        if (est_att.ne[2] > uint64_t(kMaxSteps) * kDitDepth * kHeads) detail::fail("too many estimator_att_cache planes");
        validate_prompt_cache_att_planes(steps_, int64_t(est_att.ne[2]));
        if (cfg_.n_timesteps_override && cfg_.n_timesteps_override != steps_)
            detail::fail("n_timesteps_override disagrees with the prompt cache");
        if (est_att.ne[1] < 2 || est_att.ne[1] > 2048 || est_att.ne[1] % 2) detail::fail("invalid prompt length");
        prompt_ = int(est_att.ne[1]);
        token_capacity_ = (prompt_ + kHistoryFrames) / 2 + kDt;
        mel_capacity_ = prompt_ + kHistoryFrames + kMaxWindowFrames;
        t_span_ = cosine_t_span(steps_);

        // `once` holds what is only needed to precompute positions, modulations and the speaker vector.
        detail::BlockPlan keep, frozen, once, state;
        std::array<detail::Linear, CONFORMER_LAYERS> linear_pos;
        std::array<detail::Linear, kDitDepth> modulation;
        detail::Linear time1, time2, final_modulation, speaker_affine;

        keep.tensor(extra, "input_embedding.weight", {uint64_t(DIM), uint64_t(kMaxCodeVocab)}, embedding_);
        keep.linear(extra, "encoder_proj", DIM, kMelChannels, encoder_proj_);
        once.linear(extra, "spk_embed_affine_layer", SPEAKER_DIM, kMelChannels, speaker_affine);

        keep.linear(encoder, "embed.out.0", DIM, DIM, embed_);
        keep.norm(encoder, "embed.out.1", DIM, embed_norm_);
        keep.conv(encoder, "pre_lookahead_layer.conv1", 4, pre_conv1_);
        keep.conv(encoder, "pre_lookahead_layer.conv2", 3, pre_conv2_);
        keep.conv(encoder, "up_layer.conv", 5, up_conv_);
        keep.linear(encoder, "up_embed.out.0", DIM, DIM, up_embed_);
        keep.norm(encoder, "up_embed.out.1", DIM, up_embed_norm_);
        keep.norm(encoder, "after_norm", DIM, after_norm_);
        for (int i = 0; i < CONFORMER_LAYERS; ++i) {
            const std::string p = i < TOKEN_LAYERS ? "encoders." + std::to_string(i) + "."
                                                   : "up_encoders." + std::to_string(i - TOKEN_LAYERS) + ".";
            ConformerLayer& l = conformer_[size_t(i)];
            keep.norm(encoder, p + "norm_mha", DIM, l.norm_mha);
            keep.norm(encoder, p + "norm_ff", DIM, l.norm_ff);
            keep.linear(encoder, p + "self_attn.linear_q", DIM, DIM, l.q);
            keep.linear(encoder, p + "self_attn.linear_k", DIM, DIM, l.k);
            keep.linear(encoder, p + "self_attn.linear_v", DIM, DIM, l.v);
            keep.linear(encoder, p + "self_attn.linear_out", DIM, DIM, l.out);
            keep.tensor(encoder, p + "self_attn.pos_bias_u", {uint64_t(HEAD_DIM), uint64_t(kHeads)}, l.bias_u);
            keep.tensor(encoder, p + "self_attn.pos_bias_v", {uint64_t(HEAD_DIM), uint64_t(kHeads)}, l.bias_v);
            keep.linear(encoder, p + "feed_forward.w_1", DIM, FF, l.up);
            keep.linear(encoder, p + "feed_forward.w_2", FF, DIM, l.down);
            once.linear(encoder, p + "self_attn.linear_pos", DIM, DIM, linear_pos[size_t(i)], false);
        }

        once.linear(flow, "estimator.t_embedder.mlp.0", TIME_DIM, DIM, time1);
        once.linear(flow, "estimator.t_embedder.mlp.2", DIM, DIM, time2);
        keep.linear(flow, "estimator.in_proj", 4 * kMelChannels, DIM, in_proj_);
        for (int i = 0; i < kDitDepth; ++i) {
            const std::string p = "estimator.blocks." + std::to_string(i) + ".";
            DitBlock& d = dit_[size_t(i)];
            keep.linear(flow, p + "attn.to_q", DIM, DIM, d.q);
            keep.linear(flow, p + "attn.to_k", DIM, DIM, d.k);
            keep.linear(flow, p + "attn.to_v", DIM, DIM, d.v);
            keep.norm(flow, p + "attn.q_norm", HEAD_DIM, d.q_norm);
            keep.norm(flow, p + "attn.k_norm", HEAD_DIM, d.k_norm);
            keep.linear(flow, p + "attn.proj", DIM, DIM, d.out);
            keep.linear(flow, p + "mlp.fc1", DIM, FF, d.up);
            keep.linear(flow, p + "mlp.fc2", FF, DIM, d.down);
            keep.conv(flow, p + "conv.block.1", 3, d.conv1);
            keep.norm(flow, p + "conv.block.3", DIM, d.conv_norm);
            keep.conv(flow, p + "conv.block.6", 3, d.conv2);
            once.linear(flow, p + "adaLN_modulation.1", DIM, MODULATION, modulation[size_t(i)]);
        }
        once.linear(flow, "estimator.final_layer.adaLN_modulation.1", DIM, 2 * DIM, final_modulation);
        keep.linear(flow, "estimator.final_layer.linear", DIM, kMelChannels, final_);

        const uint64_t P = uint64_t(prompt_), S = uint64_t(steps_);
        frozen.tensor(prompt, "prompt_cache.conformer_cnn_cache", {uint64_t(DIM), 6}, base_conf_cnn_);
        frozen.tensor(prompt, "prompt_cache.conformer_att_cache",
                      {uint64_t(KV), P, uint64_t(kHeads), uint64_t(CONFORMER_LAYERS)}, base_conf_att_);
        frozen.tensor(prompt, "prompt_cache.estimator_cnn_cache", {uint64_t(2 * DIM), 2, S * kDitDepth, 2}, base_est_cnn_);
        frozen.tensor(prompt, "prompt_cache.estimator_att_cache", {uint64_t(KV), P, S * kDitDepth * kHeads, 2},
                      base_est_att_);

        const size_t token_plane = size_t(token_capacity_) * KV, mel_plane = size_t(mel_capacity_) * KV;
        const int token_reach = token_capacity_, mel_reach = mel_capacity_;
        for (int i = 0; i < CONFORMER_LAYERS; ++i)
            state.scratch(conformer_[size_t(i)].pos,
                          (2 * size_t(i < TOKEN_LAYERS ? token_reach : mel_reach) - 1) * DIM);
        for (DitBlock& d : dit_) state.scratch(d.modulation, size_t(steps_) * MODULATION);
        state.scratch(final_modulation_, size_t(steps_) * 2 * DIM);
        state.scratch(speaker_, kMelChannels);
        state.scratch(conf_cnn_, size_t(6) * DIM);
        state.scratch(token_kv_, size_t(TOKEN_LAYERS) * kHeads * token_plane);
        state.scratch(mel_kv_, size_t(MEL_LAYERS) * kHeads * mel_plane);
        state.scratch(est_cnn_, est_cnn_floats());
        state.scratch(est_kv_, detail::checked_mul(est_planes(), mel_plane));
        static_assert(sizeof(int32_t) == sizeof(float));
        state.scratch(ids_, kDt);
        state.scratch(x_, size_t(kMaxWindowFrames) * kMelChannels);
        state.scratch(mu_, size_t(kMaxWindowFrames) * kMelChannels);
        state.scratch(dit_in_, size_t(MAX_ROWS) * 4 * kMelChannels);
        state.scratch(dphi_, size_t(MAX_ROWS) * kMelChannels);
        for (float** p : {&h_, &n_, &a_, &qb_, &kb_, &vb_}) state.scratch(*p, size_t(MAX_ROWS) * DIM);
        state.scratch(ff_, size_t(MAX_ROWS) * FF);
        state.scratch(columns_, size_t(MAX_ROWS) * 5 * DIM);
        state.scratch(scores_, size_t(2) * kHeads * size_t(kMaxWindowFrames) * score_pitch(mel_capacity_));

        float *positions = nullptr, *time_in = nullptr, *time_mid = nullptr, *time_out = nullptr, *speaker_in = nullptr;
        once.scratch(positions, (2 * size_t(mel_reach) - 1) * DIM);
        once.scratch(time_in, size_t(steps_) * TIME_DIM);
        once.scratch(time_mid, size_t(steps_) * DIM);
        once.scratch(time_out, size_t(steps_) * DIM);
        once.scratch(speaker_in, SPEAKER_DIM);

        // The speaker vector: x / sqrt(sum x^2 + 1e-12), then the affine layer on the device.
        const TensorInfo& speaker_tensor = prompt.require("prompt_cache.spk_cb");
        if (speaker_tensor.type != GGML_F32 || speaker_tensor.ne[0] != uint64_t(SPEAKER_DIM) || speaker_tensor.ne[1] != 1 ||
            speaker_tensor.ne[2] != 1 || speaker_tensor.ne[3] != 1 || !speaker_tensor.host_ptr ||
            speaker_tensor.nbytes != SPEAKER_DIM * sizeof(float))
            detail::fail("wrong type or shape for prompt_cache.spk_cb");
        std::vector<float> speaker(SPEAKER_DIM);
        std::memcpy(speaker.data(), speaker_tensor.host_ptr, speaker_tensor.nbytes);
        float squares = 0.0f;
        for (float v : speaker) squares += v * v;
        if (!std::isfinite(squares)) detail::fail("non-finite speaker vector");
        const float norm = std::sqrt(squares + 1.0e-12f);
        for (float& v : speaker) v /= norm;

        sycl::queue& q = *q_;
        detail::UsmBlock once_block;
        try {
            keep.commit(q, weights_);
            frozen.commit(q, prompt_block_);
            state.commit(q, state_);
            once.commit(q, once_block);

            upload(speaker_in, speaker);
            gemm(speaker_affine, speaker_in, speaker_, 1);

            // The mel-rate table contains the token-rate one: both are centred on relative position 0.
            upload(positions, relative_position_table(mel_reach, DIM));
            for (int i = 0; i < CONFORMER_LAYERS; ++i) {
                const int reach = i < TOKEN_LAYERS ? token_reach : mel_reach;
                gemm(linear_pos[size_t(i)], positions + size_t(mel_reach - reach) * DIM, conformer_[size_t(i)].pos,
                     2 * reach - 1);
            }

            upload(time_in, timestep_embedding(t_span_, steps_, TIME_DIM));
            gemm<Epi::Silu>(time1, time_in, time_mid, steps_);
            gemm<Epi::Silu>(time2, time_mid, time_out, steps_);
            for (int i = 0; i < kDitDepth; ++i)
                gemm(modulation[size_t(i)], time_out, dit_[size_t(i)].modulation, steps_);
            gemm(final_modulation, time_out, final_modulation_, steps_);
            q.wait_and_throw();
        } catch (...) {
            drain();  // before once_block goes away
            throw;
        }
    }

    void upload(float* target, const std::vector<float>& values) {
        q_->memcpy(target, values.data(), values.size() * sizeof(float));
        q_->wait_and_throw();
    }

    // ---- launches ---------------------------------------------------------------------------------------------------

    template <Epi E = Epi::None>
    void gemm(const detail::Linear& m, const float* x, float* y, int rows, const float* gate = nullptr) {
        if (rows < 1 || m.columns < 64 || m.columns % 64 || (E == Epi::AddGated) != (gate != nullptr))
            detail::fail("invalid matrix launch");
        q_->parallel_for(detail::gemm_range(rows, m.outputs),
                         detail::Gemm<E>{{}, x, m.w, m.b, gate, y, rows, m.columns, m.outputs});
    }
    // x -> qb_, kb_, vb_.
    void gemm_qkv(const detail::Linear& q, const detail::Linear& k, const detail::Linear& v, const float* x, int rows) {
        if (rows < 1) detail::fail("invalid matrix launch");
        for (const detail::Linear* m : {&q, &k, &v})
            if (m->columns != detail::DIM || m->outputs != detail::DIM) detail::fail("invalid matrix launch");
        q_->parallel_for(detail::gemm_range(rows, detail::DIM, 3),
                         detail::FusedQkvGemm{{}, x, q.w, k.w, v.w, q.b, k.b, v.b, qb_, kb_, vb_, rows});
    }
    void layer_norm(const detail::Norm& m, const float* x, float* y, int rows, float eps, float scale = 1.0f) {
        q_->parallel_for(sycl::nd_range<1>(size_t(rows) * detail::NORM_WG, detail::NORM_WG),
                         detail::LayerNorm{{}, x, m.w, m.b, y, eps, scale});
    }
    void ada_norm(const float* x, const float* shift, const float* scale, float* y, int rows) {
        q_->parallel_for(sycl::nd_range<1>(size_t(rows) * detail::NORM_WG, detail::NORM_WG),
                         detail::AdaNorm{{}, x, shift, scale, y, 1.0e-6f});
    }
    template <detail::Activation A>
    void activate(float* x, size_t count) {
        q_->parallel_for(detail::flat_range(count), detail::Activate<A>{{}, x, count});
    }
    // norm == nullptr copies.
    void split_heads(const float* x, const detail::Norm* norm, float* out, size_t batch, size_t head, size_t row,
                     int batches, int T) {
        const sycl::nd_range<3> range({size_t(batches), size_t(T), size_t(kHeads) * detail::SG},
                                      {1, 1, size_t(detail::SG)});
        if (norm) q_->parallel_for(range, detail::SplitHeads<true>{{}, x, norm->w, norm->b, out, batch, head, row, T});
        else q_->parallel_for(range, detail::SplitHeads<false>{{}, x, nullptr, nullptr, out, batch, head, row, T});
    }
    static size_t score_pitch(int columns) { return detail::tiles(columns, detail::SG) * detail::SG; }
    // scores_ holds the scores; the merged heads go to y. A layer pointer selects relative positions.
    void attention(const float* query, const detail::KvView& kv, const ConformerLayer* relative, int reach,
                   int first_query, float* y, int batches, int T) {
        const size_t planes = size_t(batches) * kHeads, pitch = score_pitch(kv.count);
        const sycl::nd_range<3> range({planes, size_t(T), pitch}, {1, 1, size_t(detail::SG)});
        if (relative)
            q_->parallel_for(range, detail::Scores<true>{{}, query, kv, relative->bias_u, relative->bias_v,
                                                         relative->pos + size_t(reach - 1) * detail::DIM, scores_, pitch,
                                                         T, first_query});
        else
            q_->parallel_for(range, detail::Scores<false>{{}, query, kv, nullptr, nullptr, nullptr, scores_, pitch, T, 0});
        q_->parallel_for(sycl::nd_range<1>(planes * size_t(T) * detail::SG, detail::SG),
                         detail::Softmax{{}, scores_, pitch, kv.count});
        q_->parallel_for(sycl::nd_range<3>({planes, detail::tiles(T, 4), size_t(detail::HEAD_DIM)},
                                           {1, 1, size_t(detail::SG)}),
                         detail::Context{{}, scores_, kv, y, pitch, T});
    }
    // T output rows per batch from a signal with `pad` cached rows in front. save_tail moves the cache on by T rows.
    template <int K>
    void conv_gather(const float* x, size_t x_batch, float* cache, size_t cache_batch, size_t cache_row, int batches, int T,
                     int pad, int repeat, bool save_tail) {
        if (save_tail && (pad < 1 || T < pad)) detail::fail("window too short for a convolution cache");
        const auto launch = [&](const auto& kernel) {
            q_->parallel_for(sycl::nd_range<3>({size_t(batches), kernel.groups(T, pad), size_t(detail::DIM)},
                                               {1, 1, size_t(8 * detail::SG)}),
                             kernel);
        };
        if (save_tail)
            launch(detail::ConvGatherTail<K, true>{{}, x, cache, columns_, x_batch, cache_batch, cache_row, T, pad,
                                                   repeat});
        else
            launch(detail::ConvGatherTail<K, false>{{}, x, cache, columns_, x_batch, cache_batch, cache_row, T, pad,
                                                   repeat});
    }
    void move_rows(float* base, size_t plane, size_t planes, int source, int target, int rows) {
        if (rows < 1 || source == target) return;
        q_->parallel_for(sycl::nd_range<2>({planes, size_t(detail::KV)}, {1, size_t(detail::SG)}),
                         detail::MoveRows{{}, base, plane, source, target, rows});
    }
    void restore(const float* source, size_t source_plane, float* target, size_t target_plane, size_t planes, int rows) {
        q_->parallel_for(sycl::nd_range<2>({planes, size_t(rows) * detail::KV}, {1, size_t(detail::KV)}),
                         detail::RestoreRows{{}, source, target, source_plane, target_plane});
    }

    // ---- encoder ----------------------------------------------------------------------------------------------------

    // tokens in ids_ -> mu_ [2 * T1][80]. The hidden state is h_.
    void encode(int n_tokens, bool is_final) {
        using detail::DIM;
        const float width_scale = std::sqrt(float(DIM));
        const size_t embedded = size_t(n_tokens) * DIM;
        q_->parallel_for(detail::flat_range(embedded),
                         detail::TokenEmbedding{{}, embedding_, reinterpret_cast<const int32_t*>(ids_), a_, embedded});
        gemm(embed_, a_, n_, n_tokens);
        layer_norm(embed_norm_, n_, h_, n_tokens, 1.0e-5f, width_scale);
        int rows = n_tokens;
        if (is_final) {
            q_->fill(h_ + embedded, 0.0f, size_t(kPreLookahead) * DIM);
            rows += kPreLookahead;
        }

        // Pre-lookahead: a valid (uncached) 4-tap convolution that looks 3 rows ahead, then a causal 3-tap one.
        const int T1 = rows - kPreLookahead, T2 = 2 * T1;
        const bool save_tails = T1 >= 2;
        conv_gather<4>(h_, 0, nullptr, 0, 0, 1, T1, 0, 1, false);
        gemm<Epi::LeakyRelu>(pre_conv1_, columns_, n_, T1);
        conv_gather<3>(n_, 0, conf_cnn_, 0, DIM, 1, T1, 2, 1, save_tails);
        gemm<Epi::Add>(pre_conv2_, columns_, h_, T1);

        for (int i = 0; i < TOKEN_LAYERS; ++i)
            conformer_layer(conformer_[size_t(i)], token_kv_ + size_t(i) * kHeads * size_t(token_capacity_) * detail::KV,
                            token_capacity_, token_rows_, T1);

        // Each row twice, then a causal 5-tap convolution whose cache is at the upsampled rate.
        float* up_cache = conf_cnn_ + size_t(2) * DIM;
        conv_gather<5>(h_, 0, up_cache, 0, DIM, 1, T2, 4, 2, save_tails);
        gemm(up_conv_, columns_, n_, T2);
        gemm(up_embed_, n_, a_, T2);
        layer_norm(up_embed_norm_, a_, h_, T2, 1.0e-5f, width_scale);

        for (int i = 0; i < MEL_LAYERS; ++i)
            conformer_layer(conformer_[size_t(TOKEN_LAYERS + i)],
                            mel_kv_ + size_t(i) * kHeads * size_t(mel_capacity_) * detail::KV, mel_capacity_,
                            2 * token_rows_, T2);
        layer_norm(after_norm_, h_, n_, T2, 1.0e-5f);
        gemm(encoder_proj_, n_, mu_, T2);
    }

    void conformer_layer(const ConformerLayer& l, float* kv, int capacity, int held, int T) {
        const size_t head = size_t(capacity) * detail::KV;
        layer_norm(l.norm_mha, h_, n_, T, 1.0e-12f);
        gemm_qkv(l.q, l.k, l.v, n_, T);
        float* fresh = kv + size_t(held) * detail::KV;
        split_heads(kb_, nullptr, fresh, 0, head, detail::KV, 1, T);
        split_heads(vb_, nullptr, fresh + detail::HEAD_DIM, 0, head, detail::KV, 1, T);
        // The position table reaches capacity - 1 rows either way, as the K/V planes do.
        attention(qb_, detail::KvView{kv, 0, head, held + T}, &l, capacity, held, a_, 1, T);
        gemm<Epi::Add>(l.out, a_, h_, T);
        layer_norm(l.norm_ff, h_, n_, T, 1.0e-12f);
        gemm<Epi::Silu>(l.up, n_, ff_, T);
        gemm<Epi::Add>(l.down, ff_, h_, T);
    }

    // ---- flow matching ----------------------------------------------------------------------------------------------

    void euler_step(int step, int T) {
        using detail::DIM;
        const int rows = 2 * T;
        const size_t inputs = size_t(rows) * 4 * kMelChannels, outputs = size_t(T) * kMelChannels;
        q_->parallel_for(detail::flat_range(inputs), detail::DitInput{{}, x_, mu_, speaker_, dit_in_, T, inputs});
        gemm(in_proj_, dit_in_, h_, rows);
        for (int layer = 0; layer < kDitDepth; ++layer) dit_block(step, layer, T);
        const float* modulation = final_modulation_ + size_t(step) * 2 * DIM;
        ada_norm(h_, modulation, modulation + DIM, n_, rows);
        gemm(final_, n_, dphi_, rows);
        const float dt = t_span_[size_t(step) + 1] - t_span_[size_t(step)];
        q_->parallel_for(detail::flat_range(outputs), detail::EulerStep{{}, x_, dphi_, dt, cfg_.cfg_rate, outputs});
    }

    void dit_block(int step, int layer, int T) {
        using detail::DIM;
        using detail::KV;
        const DitBlock& d = dit_[size_t(layer)];
        const int rows = 2 * T;
        const size_t slot = size_t(step) * kDitDepth + size_t(layer);
        // Order in the file: shift, scale, gate for attention, then for the MLP, then for the convolution.
        const float* m = d.modulation + size_t(step) * MODULATION;
        const float *attn = m, *mlp = m + 3 * DIM, *conv = m + 6 * DIM;

        ada_norm(h_, attn, attn + DIM, n_, rows);
        gemm_qkv(d.q, d.k, d.v, n_, rows);
        const size_t head = size_t(mel_capacity_) * KV, batch = est_batch_planes() * head;
        const int total = est_rows_ + T;
        float* kv = est_kv_ + slot * kHeads * head + size_t(mel_capacity_ - total) * KV;  // the new rows come first
        split_heads(qb_, &d.q_norm, qb_, size_t(T) * DIM, detail::HEAD_DIM, DIM, 2, T);
        split_heads(kb_, &d.k_norm, kv, batch, head, KV, 2, T);
        split_heads(vb_, nullptr, kv + detail::HEAD_DIM, batch, head, KV, 2, T);
        attention(qb_, detail::KvView{kv, batch, head, total}, nullptr, 0, 0, a_, 2, T);
        gemm<Epi::AddGated>(d.out, a_, h_, rows, attn + 2 * DIM);

        float* tail = est_cnn_ + slot * 4 * DIM;  // [2 rows][conv1 input | conv2 input]
        const size_t tail_batch = size_t(steps_) * kDitDepth * 4 * DIM, x_batch = size_t(T) * DIM, tail_row = 2 * DIM;
        ada_norm(h_, conv, conv + DIM, n_, rows);
        conv_gather<3>(n_, x_batch, tail, tail_batch, tail_row, 2, T, 2, 1, true);
        gemm(d.conv1, columns_, a_, rows);
        layer_norm(d.conv_norm, a_, n_, rows, 1.0e-5f);
        activate<detail::Activation::mish>(n_, size_t(rows) * DIM);
        conv_gather<3>(n_, x_batch, tail + DIM, tail_batch, tail_row, 2, T, 2, 1, true);
        gemm<Epi::AddGated>(d.conv2, columns_, h_, rows, conv + 2 * DIM);

        ada_norm(h_, mlp, mlp + DIM, n_, rows);
        gemm<Epi::GeluTanh>(d.up, n_, ff_, rows);
        gemm<Epi::AddGated>(d.down, ff_, h_, rows, mlp + 2 * DIM);
    }

    // Accounts for a window of T1 token rows / 2 * T1 mel rows and drops what no longer fits.
    void crop_caches(int T1) {
        const size_t token_plane = size_t(token_capacity_) * detail::KV, mel_plane = size_t(mel_capacity_) * detail::KV;
        const int limit = prompt_ + kHistoryFrames;

        const int token_total = token_rows_ + T1, token_limit = limit / 2;
        if (token_total > token_limit) {  // [prompt | newest history]
            move_rows(token_kv_, token_plane, size_t(TOKEN_LAYERS) * kHeads, token_total - kHistoryFrames / 2, prompt_ / 2,
                      kHistoryFrames / 2);
            move_rows(mel_kv_, mel_plane, size_t(MEL_LAYERS) * kHeads, 2 * token_total - kHistoryFrames, prompt_,
                      kHistoryFrames);
        }
        token_rows_ = std::min(token_total, token_limit);

        const int total = est_rows_ + 2 * T1;
        if (total > limit) {  // [newest | pinned tail]: the tail stays, the newest rows close the gap
            const int pinned = cfg_.preserve_o5_prompt ? prompt_ : kHistoryFrames;
            move_rows(est_kv_, mel_plane, est_planes(), mel_capacity_ - total, mel_capacity_ - limit, limit - pinned);
        }
        est_rows_ = std::min(total, limit);
    }
};

}  // namespace b70::minicpmo_token2mel

#endif  // B70_MINICPMO_CPU_ONLY
